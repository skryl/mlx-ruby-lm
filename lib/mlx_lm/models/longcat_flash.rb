# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "shared/latent_attention"

module MlxLm
  module Models
    module LongcatFlash
      class ModelArgs < BaseModelArgs
        field :model_type, default: "longcat_flash"
        field :attention_method
        field :zero_expert_type
        field :hidden_size
        field :ffn_hidden_size
        field :moe_topk
        field :expert_ffn_hidden_size
        field :n_routed_experts
        field :zero_expert_num
        field :num_layers
        field :vocab_size
        field :max_position_embeddings
        field :num_attention_heads
        field :kv_lora_rank
        field :q_lora_rank
        field :qk_rope_head_dim
        field :qk_nope_head_dim
        field :v_head_dim
        field :routed_scaling_factor
        field :rms_norm_eps
        field :rope_theta
        field :mla_scale_q_lora
        field :mla_scale_kv_lora
        field :attention_bias
        field :norm_topk_prob, default: false
        field :router_bias, default: false
        field :rope_scaling, default: nil

        ALIASES = {
          "hidden_dim" => "hidden_size", "intermediate_size" => "ffn_hidden_size",
          "num_hidden_layers" => "num_layers", "num_heads" => "num_attention_heads",
          "num_local_experts" => "n_routed_experts", "num_experts" => "n_routed_experts",
          "moe_intermediate_size" => "expert_ffn_hidden_size", "top_k" => "moe_topk",
          "num_experts_per_tok" => "moe_topk",
        }.freeze

        def self.from_dict(params)
          normalized = params.transform_keys(&:to_s)
          ALIASES.each do |source, target|
            normalized[target] ||= normalized[source] if normalized.key?(source)
          end
          super(normalized)
        end

        def initialize(**kwargs)
          super
          @zero_expert_type ||= "identity"
          @zero_expert_num ||= 0
          @routed_scaling_factor ||= 1.0
          @moe_topk ||= 1
          @expert_ffn_hidden_size ||= @ffn_hidden_size
          @rms_norm_eps ||= 1e-5
          @rope_theta ||= 10_000.0
          @max_position_embeddings ||= 2048
        end

        alias num_hidden_layers num_layers
        alias num_experts_per_tok moe_topk
        alias moe_intermediate_size expert_ffn_hidden_size
        alias intermediate_size ffn_hidden_size
      end

      class LongcatFlashMLA < Shared::LatentAttention
        def initialize(args)
          super(args, eps: 1e-5, bias: args.attention_bias, scaling: args.rope_scaling, traditional: true,
                scale_query: args.mla_scale_q_lora, scale_latent: args.mla_scale_kv_lora)
        end
      end

      class LongcatFlashMLP < Shared::GatedMLP
        def initialize(args, is_expert = false)
          super(args.hidden_size, is_expert ? args.expert_ffn_hidden_size : args.ffn_hidden_size)
        end
      end

      class LongcatFlashTopkRouter < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.moe_topk
          @norm_topk_prob = args.norm_topk_prob
          @scaling_factor = args.routed_scaling_factor
          dim = args.n_routed_experts + args.zero_expert_num
          self.classifier = MLX::NN::Linear.new(args.hidden_size, dim, bias: args.router_bias)
          self.e_score_correction_bias = MLX::Core.zeros([dim])
        end

        def call(x)
          mx = MLX::Core
          scores = mx.softmax(classifier.call(x), -1)
          corrected = scores + e_score_correction_bias
          indices = mx.stop_gradient(mx.argpartition(corrected, -@top_k, -1)[:ellipsis, -@top_k..])
          weights = mx.take_along_axis(scores, indices, -1)
          weights = weights / (weights.sum(axis: -1, keepdims: true) + 1e-20) if @norm_topk_prob
          [indices, (weights * @scaling_factor).astype(x.dtype)]
        end
      end

      class LongcatFlashMoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          raise ArgumentError, "Expected identity experts" unless args.zero_expert_type == "identity"

          @n_routed_experts = args.n_routed_experts
          self.router = LongcatFlashTopkRouter.new(args)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.expert_ffn_hidden_size, @n_routed_experts
          )
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          indices, weights = router.call(x)
          identity = indices >= @n_routed_experts
          # Identity experts have no weights. Gather a valid regular expert
          # index, then zero its contribution before summing across ranks.
          regular = switch_mlp.call(x, mx.where(identity, 0, indices))
          regular_weights = mx.where(identity, 0.0, weights)
          output = (regular * mx.expand_dims(regular_weights, -1)).sum(axis: -2)
          output = mx.all_sum(output, group: @sharding_group) if @sharding_group
          output + x * mx.where(identity, weights, 0.0).sum(axis: -1, keepdims: true)
        end
      end

      class LongcatFlashDecoderLayer < MLX::NN::Module
        def initialize(args)
          super()
          self.mlp = LongcatFlashMoE.new(args)
          self.self_attn = Array.new(2) { LongcatFlashMLA.new(args) }
          self.mlps = Array.new(2) { LongcatFlashMLP.new(args) }
          self.input_layernorm = Array.new(2) { MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps) }
          self.post_attention_layernorm = Array.new(2) { MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps) }
        end

        def call(x, mask: nil, cache: nil)
          shortcut = nil
          2.times do |i|
            x = x + self_attn[i].call(input_layernorm[i].call(x), mask: mask, cache: cache&.[](i))
            normalized = post_attention_layernorm[i].call(x)
            shortcut = mlp.call(normalized) if i.zero?
            x = x + mlps[i].call(normalized)
          end
          x + shortcut
        end
      end

      class LongcatFlashModel < MLX::NN::Module
        def initialize(args, ngram: nil)
          super()
          if ngram
            self.ngram_embeddings = ngram
          else
            self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          end
          self.layers = Array.new(args.num_layers) { LongcatFlashDecoderLayer.new(args) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          if self[:ngram_embeddings]
            h = ngram_embeddings.call(inputs, cache: cache&.first)
            cache = cache&.drop(1)
          else
            h = embed_tokens.call(inputs)
          end
          mask = Models.create_attention_mask(h, cache&.first&.[](0), return_array: true)
          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: cache&.[](i))
          end
          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args, decoder: LongcatFlashModel)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = decoder.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil)
          lm_head.call(model.call(inputs, cache: cache))
        end

        def layers
          model.layers
        end

        def quant_predicate
          ->(path, _) { path.end_with?("classifier") ? {group_size: 64, bits: 8} : true }
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") }
        end

        def sanitize(weights)
          result = weights.reject { |key, _| key.start_with?("model.mtp") }
          args.num_layers.times do |i|
            prefix = "model.layers.#{i}"
            Shared::Experts.stack!(result, "#{prefix}.mlp", args.n_routed_experts)
            2.times { |j| Shared::LatentAttention.absorb_weights!(result, "#{prefix}.self_attn.#{j}", args) }
          end
          result
        end

        def make_cache
          layers.map { CacheList.new(KVCache.new, KVCache.new) }
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.each { |attention| attention.shard(group) }
            layer.mlps.each { |mlp| Shared.shard_mlp(mlp, group) }
            layer.mlp.sharding_group = group
            Shared.shard_mlp(layer.mlp.switch_mlp, group, in_place: true)
          end
          self
        end
      end

      Models.register("longcat_flash", Model, ModelArgs)
    end
  end
end

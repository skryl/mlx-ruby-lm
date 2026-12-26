# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "shared/fp8"
require_relative "shared/latent_attention"

module MlxLm
  module Models
    module DeepseekV32
      class ModelArgs < BaseModelArgs
        field :model_type, default: "deepseek_v32"
        field :vocab_size, default: 102_400
        field :hidden_size, default: 4096
        field :index_head_dim, default: 128
        field :index_n_heads, default: 64
        field :index_topk, default: 2048
        field :intermediate_size, default: 11_008
        field :moe_intermediate_size, default: 1407
        field :num_hidden_layers, default: 30
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: 32
        field :n_shared_experts, default: nil
        field :n_routed_experts, default: nil
        field :routed_scaling_factor, default: 1.0
        field :kv_lora_rank, default: 512
        field :q_lora_rank, default: 1536
        field :qk_rope_head_dim, default: 64
        field :v_head_dim, default: 128
        field :qk_nope_head_dim, default: 128
        field :topk_method, default: "noaux_tc"
        field :scoring_func, default: "sigmoid"
        field :norm_topk_prob, default: true
        field :n_group, default: 1
        field :topk_group, default: 1
        field :num_experts_per_tok, default: 1
        field :moe_layer_freq, default: 1
        field :first_k_dense_replace, default: 0
        field :max_position_embeddings, default: 2048
        field :rms_norm_eps, default: 1e-6
        field :rope_theta, default: 10000.0
        field :rope_scaling, default: nil
        field :attention_bias, default: false
        field :indexer_rope_interleave, default: false

        def shared_indexer?(_layer_idx) = false
      end

      class Indexer < MLX::NN::Module
        def initialize(args)
          super()
          @n_heads = args.index_n_heads
          @head_dim = args.index_head_dim
          @index_topk = args.index_topk
          @scale = @n_heads**-0.5 * @head_dim**-0.5
          self.wq_b = MLX::NN::Linear.new(args.q_lora_rank, @n_heads * @head_dim, bias: false)
          self.wk = MLX::NN::Linear.new(args.hidden_size, @head_dim, bias: false)
          self.k_norm = MLX::NN::LayerNorm.new(@head_dim)
          self.weights_proj = MLX::NN::Linear.new(args.hidden_size, @n_heads, bias: false)
          self.rope = Models.initialize_rope(
            args.qk_rope_head_dim, args.rope_theta, args.indexer_rope_interleave,
            args.rope_scaling, max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, qr, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          offset = cache&.offset || 0
          k = k_norm.call(wk.call(x)).reshape(batch, 1, length, @head_dim)
          k = rope.call(k, offset: offset)
          # The indexer only needs keys. Decouple the unused value buffer
          # from the projection graph as the two caches grow.
          k, = cache.update_and_fetch(k, mx.zeros_like(k)) if cache
          return if k.shape[2] <= @index_topk

          q = wq_b.call(qr).reshape(batch, length, @n_heads, @head_dim).swapaxes(1, 2)
          q = rope.call(q, offset: offset)
          scores = mx.maximum(mx.matmul(q, k.swapaxes(-1, -2)), 0)
          weights = (weights_proj.call(x) * @scale).swapaxes(-1, -2)
          scores = scores * mx.expand_dims(weights, -1)
          scores = scores.sum(axis: 1, keepdims: true)
          scores = mx.where(mask, scores, -Float::INFINITY) if mask
          mx.argpartition(scores, -@index_topk, -1)[:ellipsis, -@index_topk..]
        end
      end

      class DeepseekV32Attention < Shared::LatentAttention
        def initialize(args, shared_indexer: false)
          super(args, eps: 1e-6, bias: args.attention_bias, scaling: args.rope_scaling, traditional: true)
          self.indexer = Indexer.new(args) unless shared_indexer
        end

        def call(x, mask: nil, cache: nil, previous_indices: nil)
          kv_cache = cache&.[](0)
          index_cache = cache&.[](1)
          super(x, mask: mask, cache: kv_cache) do |qr, latent, k_pe|
            indices = self[:indexer] ? indexer.call(x, qr, mask: mask, cache: index_cache) : previous_indices
            yield indices if block_given?
            # Even short contexts that skip sparse selection must evaluate
            # the indexer's key updates for subsequent decode steps.
            latent = MLX::Core.depends(latent, [index_cache.keys, index_cache.values]) if index_cache
            select_keys(latent, k_pe, mask, indices)
          end
        end

        private

        def select_keys(latent, k_pe, mask, indices)
          return [latent, k_pe, mask] unless indices

          mx = MLX::Core
          indices = mx.stop_gradient(indices)
          shape = indices.shape[0...-1] + [latent.shape[2]]
          if indices.shape[2] == 1
            # A single decode step can gather the small set of selected
            # keys. During prefill each query has a different selection.
            idx = mx.expand_dims(indices[:all, :all, 0, :all], -1)
            latent, k_pe = [latent, k_pe].map do |keys|
              ids = mx.broadcast_to(idx, idx.shape[0...-1] + [keys.shape.last])
              mx.take_along_axis(keys, ids, 2)
            end
            mask = mx.take_along_axis(mx.broadcast_to(mask, shape), indices, -1) if mask
          else
            selected = mx.put_along_axis(mx.zeros(shape, mx.bool_), indices, mx.array(true), -1)
            mask = mask ? mx.logical_and(selected, mask) : selected
          end
          [latent, k_pe, mask]
        end
      end

      class DeepseekV32MLP < Shared::GatedMLP
        def initialize(args, hidden_size: nil, intermediate_size: nil)
          super(hidden_size || args.hidden_size, intermediate_size || args.intermediate_size)
        end
      end

      def self.group_expert_select(gates, bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob)
        mx = MLX::Core
        scores = mx.sigmoid(gates.astype(mx.float32))
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: bias, n_group: n_group, topk_group: topk_group, mask_value: 0.0,
          normalize: top_k > 1 && norm_topk_prob, epsilon: 0.0
        )
        [indices, weights * routed_scaling_factor]
      end

      class MoEGate < MLX::NN::Module
        def initialize(args)
          super()
          raise ArgumentError, "Unsupported topk method #{args.topk_method}" unless args.topk_method == "noaux_tc"

          @args = args
          self.weight = MLX::Core.zeros([args.n_routed_experts, args.hidden_size])
          self.e_score_correction_bias = MLX::Core.zeros([args.n_routed_experts])
        end

        def call(x)
          DeepseekV32.group_expert_select(
            MLX::Core.matmul(x, weight.T), e_score_correction_bias, @args.num_experts_per_tok,
            @args.n_group, @args.topk_group, @args.routed_scaling_factor, @args.norm_topk_prob
          )
        end
      end

      class DeepseekV32MoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
          )
          self.gate = MoEGate.new(args)
          if args.n_shared_experts
            self.shared_experts = DeepseekV32MLP.new(
              args, intermediate_size: args.moe_intermediate_size * args.n_shared_experts
            )
          end
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          indices, scores = gate.call(x)
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(scores, -1)).sum(axis: -2).astype(y.dtype)
          y = y + shared_experts.call(x) if self[:shared_experts]
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end
      end

      class DeepseekV32DecoderLayer < Shared::PreNormBlock
        def initialize(args, layer_idx)
          routed = args.n_routed_experts && layer_idx >= args.first_k_dense_replace &&
                   (layer_idx % args.moe_layer_freq).zero?
          mlp = routed ? DeepseekV32MoE.new(args) : DeepseekV32MLP.new(args)
          super(args, DeepseekV32Attention.new(args, shared_indexer: args.shared_indexer?(layer_idx)), mlp)
        end

        def call(x, mask: nil, cache: nil, previous_indices: nil, &block)
          r = self_attn.call(
            input_layernorm.call(x), mask: mask, cache: cache, previous_indices: previous_indices, &block
          )
          h = x + r
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class DeepseekV32Model < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DeepseekV32DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first&.[](0), return_array: true)
          h = receive_hidden(h)
          # GLM-5.2 reuses the previous selection within this forward pass.
          # Keep it local so batched requests cannot reuse stale indices.
          indices = nil
          pipeline_layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: cache&.[](i), previous_indices: indices) do |next_ids|
              indices = next_ids
            end
          end
          norm.call(send_hidden(h, cache&.last&.[](0)))
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = DeepseekV32Model.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          lm_head.call(model.call(inputs, cache: cache, input_embeddings: input_embeddings))
        end

        def sanitize(weights)
          filtered = weights.reject do |key, _|
            match = key.match(/\Amodel\.layers\.(\d+)(?:\.|\z)/)
            (match && match[1].to_i >= args.num_hidden_layers) || key.end_with?("rotary_emb.inv_freq")
          end
          result = Shared.dequantize_fp8_weights(filtered)
          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}"
            Shared::Experts.stack!(result, "#{prefix}.mlp", args.n_routed_experts)
            Shared::LatentAttention.absorb_weights!(result, "#{prefix}.self_attn", args)
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.mlp
            if mlp.is_a?(DeepseekV32MoE)
              mlp.sharding_group = group
              Shared.shard_mlp(mlp.shared_experts, group, in_place: true) if mlp[:shared_experts]
              Shared.shard_mlp(mlp.switch_mlp, group, in_place: true)
            else
              Shared.shard_mlp(mlp, group)
            end
          end
          self
        end

        def layers
          model.pipeline_layers
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") }
        end

        def make_cache
          layers.map do |layer|
            layer.self_attn[:indexer] ? CacheList.new(KVCache.new, KVCache.new) : CacheList.new(KVCache.new)
          end
        end
      end

      Models.register("deepseek_v32", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "rope_utils"

module MlxLm
  module Models
    module DeepseekV2
      class ModelArgs < BaseModelArgs
        field :model_type, default: "deepseek_v2"
        field :vocab_size, default: 102_400
        field :hidden_size, default: 4096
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
        field :topk_method, default: "gready"
        field :n_group, default: nil
        field :topk_group, default: nil
        field :num_experts_per_tok, default: nil
        field :moe_layer_freq, default: 1
        field :first_k_dense_replace, default: 0
        field :max_position_embeddings, default: 2048
        field :rms_norm_eps, default: 1e-6
        field :rope_theta, default: 10_000.0
        field :rope_scaling, default: nil
        field :attention_bias, default: false

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
        end
      end

      class DeepseekV2YarnRotaryEmbedding < Models::YarnRoPE
        def initialize(dim, **options)
          super(dim, traditional: true, **options)
        end
      end

      # DeepSeek V2 expands the compressed keys before writing them to
      # the cache. V3 instead keeps the shared low-rank state in its cache.
      class DeepseekV2Attention < MLX::NN::Module
        attr_reader :num_heads, :q_lora_rank

        def initialize(args)
          super()
          dim = args.hidden_size
          @num_heads = args.num_attention_heads
          @q_lora_rank = args.q_lora_rank
          @kv_rank = args.kv_lora_rank
          @nope_dim = args.qk_nope_head_dim
          @head_dim = @nope_dim + args.qk_rope_head_dim
          if @q_lora_rank
            self.q_a_proj = MLX::NN::Linear.new(dim, @q_lora_rank, bias: args.attention_bias)
            self.q_a_layernorm = MLX::NN::RMSNorm.new(@q_lora_rank, eps: 1e-6)
            self.q_b_proj = MLX::NN::Linear.new(@q_lora_rank, @num_heads * @head_dim, bias: false)
          else
            self.q_proj = MLX::NN::Linear.new(dim, @num_heads * @head_dim, bias: false)
          end
          self.kv_a_proj_with_mqa = MLX::NN::Linear.new(
            dim, @kv_rank + args.qk_rope_head_dim, bias: args.attention_bias
          )
          self.kv_a_layernorm = MLX::NN::RMSNorm.new(@kv_rank, eps: 1e-6)
          self.kv_b_proj = MLX::NN::Linear.new(@kv_rank, @num_heads * (@nope_dim + args.v_head_dim), bias: false)
          self.o_proj = MLX::NN::Linear.new(@num_heads * args.v_head_dim, dim, bias: args.attention_bias)
          scaling = args.rope_scaling || {}
          @scale = Models.apply_yarn_mscale(@head_dim**-0.5, scaling.merge("type" => "yarn"))
          options = scaling.slice("original_max_position_embeddings", "beta_fast", "beta_slow",
                                  "mscale", "mscale_all_dim").transform_keys(&:to_sym)
          self.rope = DeepseekV2YarnRotaryEmbedding.new(
            args.qk_rope_head_dim, max_position_embeddings: args.max_position_embeddings,
            base: args.rope_theta, scaling_factor: scaling.fetch("factor", 1.0), **options
          )
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          q = @q_lora_rank ? q_b_proj.call(q_a_layernorm.call(q_a_proj.call(x))) : q_proj.call(x)
          q = q.reshape(batch, length, @num_heads, @head_dim).swapaxes(1, 2)
          q_nope, q_pe = mx.split(q, [@nope_dim], -1)
          latent, k_pe = mx.split(kv_a_proj_with_mqa.call(x), [@kv_rank], -1)
          kv = kv_b_proj.call(kv_a_layernorm.call(latent)).reshape(batch, length, @num_heads, -1).swapaxes(1, 2)
          k_nope, values = mx.split(kv, [@nope_dim], -1)
          offset = cache&.offset || 0
          q_pe = rope.call(q_pe, offset: offset)
          k_pe = rope.call(mx.expand_dims(k_pe, 1), offset: offset)
          queries = mx.concatenate([q_nope, q_pe], -1)
          keys = mx.concatenate([k_nope, mx.repeat(k_pe, @num_heads, 1)], -1)
          keys, values = cache.update_and_fetch(keys, values) if cache
          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          o_proj.call(output.swapaxes(1, 2).reshape(batch, length, -1))
        end

        def shard(group)
          query = @q_lora_rank ? :q_b_proj : :q_proj
          self[query] = MLX::NN.shard_linear(self[query], "all-to-sharded", group: group)
          self.kv_b_proj = MLX::NN.shard_linear(kv_b_proj, "all-to-sharded", group: group)
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @num_heads /= group.size
        end
      end

      class DeepseekV2MLP < Shared::GatedMLP
        def initialize(args, hidden_size: nil, intermediate_size: nil)
          super(hidden_size || args.hidden_size, intermediate_size || args.intermediate_size)
        end
      end

      class MoEGate < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.weight = MLX::Core.zeros([args.n_routed_experts, args.hidden_size])
        end

        def call(x)
          mx = MLX::Core
          scores = mx.softmax(mx.matmul(x, weight.T), axis: -1, precise: true)
          if @args.topk_method == "group_limited_greedy" && @args.n_group > @args.topk_group
            grouped = mx.unflatten(scores, -1, [@args.n_group, -1])
            maxima = grouped.max(axis: -1, keepdims: true)
            drop = @args.n_group - @args.topk_group
            groups = mx.argpartition(maxima, drop - 1, -2)[:ellipsis, 0...drop, :all]
            grouped = mx.put_along_axis(grouped, mx.stop_gradient(groups), mx.array(0.0, scores.dtype), -2)
            scores = grouped.reshape(scores.shape)
          end
          indices, weights = Shared::Experts.select(scores, @args.num_experts_per_tok)
          [indices, weights * @args.routed_scaling_factor]
        end
      end

      class DeepseekV2MoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args, gate: MoEGate.new(args))
          super()
          self.gate = gate
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
          )
          if args.n_shared_experts
            self.shared_experts = DeepseekV2MLP.new(
              args, intermediate_size: args.moe_intermediate_size * args.n_shared_experts
            )
          end
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          indices, weights = gate.call(x)
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(weights, -1)).sum(axis: -2).astype(y.dtype)
          y = y + shared_experts.call(x) if self[:shared_experts]
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end

        def shard(group)
          @sharding_group = group
          Shared.shard_mlp(shared_experts, group, in_place: true) if self[:shared_experts]
          Shared.shard_mlp(switch_mlp, group, in_place: true)
        end
      end

      class DeepseekV2DecoderLayer < Shared::PreNormBlock
        def initialize(args, layer_idx, attention: DeepseekV2Attention, moe: DeepseekV2MoE)
          routed = args.n_routed_experts && layer_idx >= args.first_k_dense_replace &&
                   (layer_idx % args.moe_layer_freq).zero?
          super(args, attention.new(args), routed ? moe.new(args) : DeepseekV2MLP.new(args))
        end
      end

      class DeepseekV2Model < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args, layer_class: DeepseekV2DecoderLayer, array_mask: false)
          super()
          @array_mask = array_mask
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| layer_class.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first, return_array: @array_mask)
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: cache&.[](i))
          end
          norm.call(send_hidden(h, cache&.last))
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args, decoder: DeepseekV2Model)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = decoder.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          lm_head.call(model.call(inputs, cache: cache, input_embeddings: input_embeddings))
        end

        def layers
          model.pipeline_layers
        end

        def sanitize(weights)
          result = weights.dup
          args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", args.n_routed_experts)
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.mlp
            mlp.is_a?(DeepseekV2MoE) ? mlp.shard(group) : Shared.shard_mlp(mlp, group)
          end
          self
        end
      end

      Models.register("deepseek_v2", Model, ModelArgs)
    end

    DeepSeekV2 = DeepseekV2 unless const_defined?(:DeepSeekV2)
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/causal_conv"
require_relative "activations"
require_relative "gated_delta"
require_relative "rope_utils"

module MlxLm
  module Models
    module OLMoHybrid
      class ModelArgs < BaseModelArgs
        field :model_type, default: "olmo_hybrid"
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :rms_norm_eps
        field :vocab_size
        field :max_position_embeddings
        field :linear_num_key_heads
        field :linear_num_value_heads
        field :linear_key_head_dim
        field :linear_value_head_dim
        field :linear_conv_kernel_dim
        field :linear_allow_neg_eigval
        field :tie_word_embeddings
        field :attention_bias
        field :layer_norm_epsilon, default: 1e-5
        field :head_dim, default: nil
        field :layer_types, default: nil
        field :rope_parameters, default: nil
        field :rope_theta, default: 10000.0

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
          @rope_theta = @rope_parameters.fetch("rope_theta", 10_000.0) if @rope_parameters
          @layer_types ||= Array.new(@num_hidden_layers) { |i| i % 4 == 3 ? "full_attention" : "linear_attention" }
        end
      end

      class RMSNormGated < MLX::NN::RMSNorm
        def call(x, gate)
          Activations.precise_swiglu(x, gate, super(x))
        end
      end

      class GatedDeltaNet < MLX::NN::Module
        def initialize(args)
          super()
          @key_dim = args.linear_key_head_dim
          @value_dim = args.linear_value_head_dim
          @allow_neg_eigval = args.linear_allow_neg_eigval
          dim = args.hidden_size
          keys = @key_dim * args.linear_num_key_heads
          values = @value_dim * args.linear_num_value_heads
          kernel = args.linear_conv_kernel_dim
          self.q_proj = MLX::NN::Linear.new(dim, keys, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, keys, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, values, bias: false)
          self.a_proj = MLX::NN::Linear.new(dim, args.linear_num_value_heads, bias: false)
          self.b_proj = MLX::NN::Linear.new(dim, args.linear_num_value_heads, bias: false)
          self.g_proj = MLX::NN::Linear.new(dim, values, bias: false)
          self.o_proj = MLX::NN::Linear.new(values, dim, bias: false)
          self.q_conv1d = Shared.depthwise_conv(keys, kernel)
          self.k_conv1d = Shared.depthwise_conv(keys, kernel)
          self.v_conv1d = Shared.depthwise_conv(values, kernel)
          self.A_log = MLX::Core.zeros([args.linear_num_value_heads])
          self.dt_bias = MLX::Core.zeros([args.linear_num_value_heads])
          self.o_norm = RMSNormGated.new(@value_dim, eps: args.layer_norm_epsilon)
        end

        def call(x, mask: nil, cache: nil)
          b, l, = x.shape
          q = MLX::NN.silu(Shared.causal_conv(q_proj.call(x), q_conv1d, cache, 0)).reshape(b, l, -1, @key_dim)
          k = MLX::NN.silu(Shared.causal_conv(k_proj.call(x), k_conv1d, cache, 1)).reshape(b, l, -1, @key_dim)
          v = MLX::NN.silu(Shared.causal_conv(v_proj.call(x), v_conv1d, cache, 2)).reshape(b, l, -1, @value_dim)
          q, k = GatedDelta.normalize_qk(q, k, inv_scale: @key_dim**-0.5, eps: 1e-6)
          out, state = GatedDelta.gated_delta_update(
            q, k, v, a_proj.call(x), b_proj.call(x), self.A_log, dt_bias, cache&.[](3), mask,
            use_kernel: !training, allow_neg_eigval: @allow_neg_eigval
          )
          if cache
            cache[3] = state
            cache.advance(l)
          end
          gate = g_proj.call(x).reshape(-1, @value_dim)
          out = o_norm.call(out.reshape(-1, @value_dim), gate)
          o_proj.call(out.reshape(b, l, -1))
        end
      end

      class Attention < Shared::QKNormAttention
        def initialize(args)
          super(args, qkv_bias: args.attention_bias, output_bias: args.attention_bias, norm: nil)
          self.q_norm = MLX::NN::RMSNorm.new(n_heads * head_dim, eps: args.rms_norm_eps)
          self.k_norm = MLX::NN::RMSNorm.new(n_kv_heads * head_dim, eps: args.rms_norm_eps)
          if args.rope_theta
            self.rope = Models.initialize_rope(
              head_dim, args.rope_theta, false, max_position_embeddings: args.max_position_embeddings
            )
          end
        end

        private

        # OLMo normalizes over the entire projection, before splitting heads.
        def normalize_qk(q, k)
          [q_norm.call(q), k_norm.call(k)]
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size)
        end
      end

      class LinearAttentionDecoderLayer < Shared::PreNormBlock
        def initialize(args)
          super(args, GatedDeltaNet.new(args), MLP.new(args), attention_name: :linear_attn)
        end
      end

      class FullAttentionDecoderLayer < MLX::NN::Module
        def initialize(args)
          super()
          self.self_attn = Attention.new(args)
          self.mlp = MLP.new(args)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_feedforward_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + post_attention_layernorm.call(self_attn.call(x, mask: mask, cache: cache))
          h + post_feedforward_layernorm.call(mlp.call(h))
        end
      end

      class OlmoHybridModel < Shared::MixedDecoder
        def initialize(args)
          super(args) do |i|
            if args.layer_types[i] == "linear_attention"
              LinearAttentionDecoderLayer.new(args)
            else
              FullAttentionDecoderLayer.new(args)
            end
          end
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, OlmoHybridModel.new(args))
        end

        def sanitize(weights)
          weights.each_with_object({}) do |(key, value), result|
            next if args.tie_word_embeddings && key == "lm_head.weight"

            if key.include?("conv1d.weight") && value.ndim == 3 && value.shape[-1] != 1
              value = value.moveaxis(2, 1)
            end
            result[key] = value
          end
        end
      end

      Models.register("olmo_hybrid", Model, ModelArgs)
    end
  end
end

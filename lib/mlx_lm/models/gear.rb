# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/causal_conv"
require_relative "rope_utils"

module MlxLm
  module Models
    module Gear
      class ModelArgs < BaseModelArgs
        field :model_type, default: "gear"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :rms_norm_eps
        field :layer_types
        field :max_position_embeddings, default: nil
        field :hidden_activation, default: "gelu_pytorch_tanh"
        field :attention_bias, default: false
        field :attention_dropout, default: 0.0
        field :query_pre_attn_scalar, default: nil
        field :sliding_window, default: 512
        field :conv_L_cache, default: 3
        field :rope_theta, default: 1000000.0
        field :rope_local_base_freq, default: 10000.0
        field :rope_scaling, default: nil
        field :tie_word_embeddings, default: true
        field :final_logit_softcapping, default: nil
        field :attn_logit_softcapping, default: nil
        field :use_bidirectional_attention, default: false

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @query_pre_attn_scalar ||= @head_dim
          @layer_types ||= Array.new(@num_hidden_layers, "full_attention")
          unless @layer_types.length == @num_hidden_layers
            raise ArgumentError, "Expected #{@num_hidden_layers} layer types, got #{@layer_types.length}"
          end
          raise ArgumentError, "Gear bidirectional attention is not supported" if @use_bidirectional_attention
        end
      end

      class GearRMSNorm < MLX::NN::Module
        def initialize(dims, eps: 1e-6)
          super()
          @eps = eps
          self.weight = MLX::Core.zeros([dims])
        end

        def call(x)
          MLX::Core.rms_norm(x, (weight + 1.0).astype(x.dtype), @eps)
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args)
          activation = case args.hidden_activation
          when "gelu_pytorch_tanh", "gelu_new", "gelu_fast" then :gelu_approx
          when "gelu" then :gelu
          when "silu", "swish" then :silu
          else raise ArgumentError, "Unsupported Gear activation #{args.hidden_activation.inspect}"
          end
          super(args.hidden_size, args.intermediate_size, activation: activation)
        end
      end

      class Attention < Shared::QKNormAttention
        def initialize(args, layer_idx)
          super(args, qkv_bias: args.attention_bias, output_bias: args.attention_bias, norm: GearRMSNorm)
          @scale = args.query_pre_attn_scalar**-0.5
          @softcap = args.attn_logit_softcapping
          local = args.layer_types[layer_idx] == "sliding_attention"
          self.rope = Models.initialize_rope(
            head_dim, local ? args.rope_local_base_freq : args.rope_theta, false,
            local ? nil : args.rope_scaling, max_position_embeddings: args.max_position_embeddings
          )
        end

        private

        def attend(q, k, v, mask, cache)
          return super unless @softcap && !@softcap.zero?

          mx = MLX::Core
          repeats = n_heads / n_kv_heads
          if repeats > 1
            k = mx.repeat(k, repeats, 1)
            v = mx.repeat(v, repeats, 1)
          end
          scores = mx.matmul(q * @scale, k.swapaxes(-1, -2))
          scores = mx.tanh(scores / @softcap) * @softcap
          if mask
            if mask.is_a?(String)
              q_len, k_len = scores.shape.last(2)
              mask = mx.expand_dims(mx.arange(k_len - q_len, k_len), -1) >= mx.arange(k_len)
            end
            scores = mask.dtype == mx.bool_ ? mx.where(mask, scores, mx.finfo(scores.dtype).min) : scores + mask
          end
          mx.matmul(mx.softmax(scores, axis: -1, precise: true), v)
        end
      end

      class ConvKVGatedMixer < MLX::NN::Module
        def initialize(args)
          super()
          @head_dim = args.head_dim
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          dim = args.hidden_size
          kv_dim = @n_kv_heads * @head_dim
          bias = args.attention_bias
          self.key_conv = Shared.depthwise_conv(kv_dim, args.conv_L_cache, bias: bias)
          self.value_conv = Shared.depthwise_conv(kv_dim, args.conv_L_cache, bias: bias)
          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: bias)
          self.k_proj = MLX::NN::Linear.new(dim, kv_dim, bias: bias)
          self.v_proj = MLX::NN::Linear.new(dim, kv_dim, bias: bias)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: bias)
          self.q_norm = GearRMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.k_norm = GearRMSNorm.new(@head_dim, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          b, l, = x.shape
          x = mx.where(mx.expand_dims(mask, -1), x, 0) if mask
          q = q_norm.call(q_proj.call(x).reshape(b, l, @n_heads, @head_dim))
          k = k_norm.call(k_proj.call(x).reshape(b, l, @n_kv_heads, @head_dim))
          k = Shared.causal_conv(k.reshape(b, l, -1), key_conv, cache, 0)
          v = Shared.causal_conv(v_proj.call(x), value_conv, cache, 1)
          cache&.advance(l)
          repeats = @n_heads / @n_kv_heads
          k = mx.repeat(k.reshape(b, l, @n_kv_heads, @head_dim), repeats, 2)
          v = mx.repeat(v.reshape(b, l, @n_kv_heads, @head_dim), repeats, 2)
          o_proj.call((mx.sigmoid(q * k) * v).reshape(b, l, -1))
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :attention_type

        def initialize(args, layer_idx)
          super()
          @attention_type = args.layer_types[layer_idx]
          if @attention_type == "conv_mixer"
            self.local_mixer = ConvKVGatedMixer.new(args)
          else
            self.self_attn = Attention.new(args, layer_idx)
          end
          self.mlp = MLP.new(args)
          self.input_layernorm = GearRMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = GearRMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.pre_feedforward_layernorm = GearRMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_feedforward_layernorm = GearRMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          mixer = @attention_type == "conv_mixer" ? local_mixer : self_attn
          mixed = mixer.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + post_attention_layernorm.call(mixed)
          h + post_feedforward_layernorm.call(mlp.call(pre_feedforward_layernorm.call(h)))
        end
      end

      class GearModel < Shared::MixedDecoder
        def initialize(args)
          super(args, norm: GearRMSNorm) { |i| DecoderLayer.new(args, i) }
          @embed_scale = Math.sqrt(args.hidden_size)
        end

        def embed(inputs)
          super * @embed_scale
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, GearModel.new(args))
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = super
          cap = args.final_logit_softcapping
          cap && !cap.zero? ? MLX::Core.tanh(out / cap) * cap : out
        end

        def sanitize(weights)
          weights.each_with_object({}) do |(key, value), result|
            next if key.include?("rotary_emb.inv_freq") || key.end_with?("embed_scale")
            next if args.tie_word_embeddings && key == "lm_head.weight"

            if key.end_with?("key_conv.weight", "value_conv.weight") && value.ndim == 3 && value.shape[1] == 1
              value = value.swapaxes(1, 2)
            end
            result[key] = value
          end
        end
      end

      Models.register("gear", Model, ModelArgs)
    end
  end
end

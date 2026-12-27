# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"
require_relative "shared/causal_conv"
require_relative "ssm"

module MlxLm
  module Models
    module Plamo2
      class ModelArgs < BaseModelArgs
        field :model_type, default: "plamo2"
        field :hidden_size, default: 4096
        field :num_hidden_layers, default: 32
        field :rms_norm_eps, default: 1e-6
        field :tie_word_embeddings, default: true
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: 4
        field :hidden_size_per_head, default: 128
        field :max_position_embeddings, default: 2048
        field :attention_window_size, default: 2048
        field :full_attention_idx, default: nil
        field :mamba_d_state, default: 64
        field :mamba_d_conv, default: 4
        field :mamba_num_heads, default: 64
        field :mamba_step, default: 2
        field :mamba_chunk_size, default: 256
        field :mamba_enabled, default: true
        field :intermediate_size, default: 13_312
        field :vocab_size, default: 32_000
      end

      class RMSNorm < MLX::NN::Module
        def initialize(hidden_size, eps: 1e-6, offset: 1.0)
          super()
          @eps, @offset = eps, offset
          self.weight = MLX::Core.zeros([hidden_size])
        end

        def call(x)
          MLX::Core.rms_norm(x, weight + @offset, @eps)
        end
      end

      class Mamba < MLX::NN::Module
        def initialize(config)
          super()
          mx = MLX::Core
          @heads = config.mamba_num_heads
          @head_dim = config.hidden_size_per_head
          @state_dim = config.mamba_d_state
          @width = @heads * @head_dim
          @eps = config.rms_norm_eps
          time_dim = [64, config.hidden_size / 16].max
          self.in_proj = MLX::NN::Linear.new(config.hidden_size, 2 * @width, bias: false)
          self.conv1d = Shared.depthwise_conv(@width, config.mamba_d_conv)
          self.bcdt_proj = MLX::NN::Linear.new(@width, time_dim + 2 * @state_dim, bias: false)
          self.dt_proj = MLX::NN::Linear.new(time_dim, @heads, bias: false)
          self.dt_bias = mx.zeros([@heads])
          self.A_log = mx.log(mx.arange(1, @heads + 1, 1, mx.float32))
          self.D = mx.ones([@heads])
          self.dt_norm_weight = mx.ones([time_dim])
          self.B_norm_weight = mx.ones([@state_dim])
          self.C_norm_weight = mx.ones([@state_dim])
          self.out_proj = MLX::NN::Linear.new(@width, config.hidden_size, bias: false)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          # The checkpoint interleaves each head's gate and convolution input.
          gate, projected = mx.split(in_proj.call(x).reshape(batch, length, @heads, -1), 2, -1)
          conv = Shared.causal_conv(projected.reshape(batch, length, @width), conv1d, cache, 0, mask: mask)
          hidden = MLX::NN.silu(conv)
          b, c, dt = mx.split(bcdt_proj.call(hidden), [@state_dim, 2 * @state_dim], -1)
          b = mx.rms_norm(b, self.B_norm_weight, @eps).reshape(batch, length, 1, @state_dim)
          c = mx.rms_norm(c, self.C_norm_weight, @eps).reshape(batch, length, 1, @state_dim)
          dt = dt_proj.call(mx.rms_norm(dt, dt_norm_weight, @eps))
          out, state = SSM.ssm_update(
            hidden.reshape(batch, length, @heads, @head_dim), self.A_log, b, c, self.D, dt, dt_bias,
            state: cache&.[](1), mask: mask, lengths: cache&.lengths
          )
          if cache
            cache[1] = state
            cache.advance(length)
          end
          out_proj.call(Activations.swiglu(gate, out).reshape(batch, length, @width))
        end
      end

      class Attention < MLX::NN::Module
        def initialize(config)
          super()
          @heads = config.num_attention_heads
          @kv_heads = config.num_key_value_heads
          @head_dim = config.hidden_size_per_head
          @scale = @head_dim**-0.5
          self.qkv_proj = MLX::NN::Linear.new(config.hidden_size, (@heads + 2 * @kv_heads) * @head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@heads * @head_dim, config.hidden_size, bias: false)
          self.q_weight = MLX::Core.ones([@heads, @head_dim])
          self.k_weight = MLX::Core.ones([@kv_heads, @head_dim])
          self.rope = MLX::NN::RoPE.new(@head_dim)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          qkv = qkv_proj.call(x).reshape(batch, length, @heads + 2 * @kv_heads, @head_dim)
          q, k, v = mx.split(qkv, [@heads, @heads + @kv_heads], 2).map { |t| t.swapaxes(1, 2) }
          q = mx.rms_norm(q, nil, 1e-6) * mx.expand_dims(q_weight, 1)
          k = mx.rms_norm(k, nil, 1e-6) * mx.expand_dims(k_weight, 1)
          offset = cache&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          o_proj.call(out.swapaxes(1, 2).reshape(batch, length, -1))
        end
      end

      class MLP < MLX::NN::Module
        def initialize(config)
          super()
          self.gate_up_proj = MLX::NN::Linear.new(config.hidden_size, config.intermediate_size * 2, bias: false)
          self.down_proj = MLX::NN::Linear.new(config.intermediate_size, config.hidden_size, bias: false)
        end

        def call(x)
          gate, up = MLX::Core.split(gate_up_proj.call(x), 2, -1)
          down_proj.call(Activations.swiglu(gate, up))
        end
      end

      class PlamoDecoderLayer < MLX::NN::Module
        attr_reader :is_mamba

        def initialize(config, is_mamba:)
          super()
          @is_mamba = is_mamba
          self.mixer = is_mamba ? Mamba.new(config) : Attention.new(config)
          self.mlp = MLP.new(config)
          dim, eps = config.hidden_size, config.rms_norm_eps
          self.pre_mixer_norm = RMSNorm.new(dim, eps: eps)
          self.post_mixer_norm = RMSNorm.new(dim, eps: eps, offset: 0.2)
          self.pre_mlp_norm = RMSNorm.new(dim, eps: eps)
          self.post_mlp_norm = RMSNorm.new(dim, eps: eps, offset: 5**-1.5)
        end

        def call(x, cache: nil, mask: nil)
          mixed = mixer.call(pre_mixer_norm.call(x), cache: cache, mask: mask)
          h = x + post_mixer_norm.call(mixed)
          h + post_mlp_norm.call(mlp.call(pre_mlp_norm.call(h)))
        end
      end

      def self.is_mamba(config, index)
        return false unless config.mamba_enabled
        raise ArgumentError, "mamba_step must be greater than 1" unless config.mamba_step > 1

        midpoint = config.mamba_step / 2
        return index != config.num_hidden_layers - 1 if config.num_hidden_layers <= midpoint

        index % config.mamba_step != midpoint
      end

      class PlamoDecoder < MLX::NN::Module
        def initialize(config)
          super()
          self.layers = Array.new(config.num_hidden_layers) do |i|
            PlamoDecoderLayer.new(config, is_mamba: Plamo2.is_mamba(config, i))
          end
          @ssm_idx = layers.index(&:is_mamba)
          @fa_idx = layers.index { |layer| !layer.is_mamba }
        end

        def call(x, cache: nil)
          attn_mask = Models.create_attention_mask(x, cache&.[](@fa_idx)) if @fa_idx
          mamba_mask = Models.create_ssm_mask(x, cache&.[](@ssm_idx)) if @ssm_idx
          layers.each_with_index do |layer, i|
            x = layer.call(x, mask: layer.is_mamba ? mamba_mask : attn_mask, cache: cache&.[](i))
          end
          x
        end
      end

      class PlamoModel < MLX::NN::Module
        def initialize(config)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(config.vocab_size, config.hidden_size)
          self.layers = PlamoDecoder.new(config)
          self.norm = RMSNorm.new(config.hidden_size, eps: config.rms_norm_eps)
        end

        def embedding_layer = embed_tokens

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          norm.call(layers.call(h, cache: cache))
        end
      end

      class Model < Shared::CausalLM
        alias config args

        def initialize(config)
          super(config, PlamoModel.new(config))
        end

        def sanitize(weights)
          weights.to_h do |key, value|
            value = value.swapaxes(1, 2) if key.end_with?("conv1d.weight") && value.shape[-1] != 1
            [key, value]
          end
        end

        def make_cache
          layers.map { |layer| layer.is_mamba ? ArraysCache.new(2) : KVCache.new }
        end

        def layers = model.layers.layers
      end

      Models.register("plamo2", Model, ModelArgs)
    end
  end
end

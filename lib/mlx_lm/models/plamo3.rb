# frozen_string_literal: true

require_relative "cache"
require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module Plamo3
      class ModelArgs < BaseModelArgs
        field :model_type, default: "plamo3"
        field :hidden_size, default: 4096
        field :num_hidden_layers, default: 32
        field :rms_norm_eps, default: 1e-6
        field :tie_word_embeddings, default: true
        field :scale_embedding, default: false
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: 4
        field :head_dim, default: 128
        field :max_position_embeddings, default: 2048
        field :window_size, default: 2048
        field :sliding_window, default: nil
        field :sliding_window_pattern, default: 8
        field :rope_theta, default: 1_000_000
        field :rope_local_theta, default: 10_000
        field :rope_scaling_factor, default: nil
        field :initial_context_length, default: nil
        field :intermediate_size, default: 13_312
        field :vocab_size, default: 32_000
        field :image_token_id, default: nil
        field :image_feature_size, default: nil
        field :image_proj_type, default: "linear"
        field :linear_type, default: "normal"

        def initialize(**kwargs)
          super
          @window_size = @sliding_window if @sliding_window
          if scaled_rope? && @initial_context_length.nil?
            raise ArgumentError, "Scaled RoPE requires initial_context_length"
          end
        end

        def scaled_rope? = !@rope_scaling_factor.nil? && @rope_scaling_factor != 1

        # Older checkpoints count only the tokens preceding the current one.
        def attention_window_size = @rope_scaling_factor.nil? ? @window_size + 1 : @window_size
      end

      def self.is_full_attention(args, layer_idx)
        ((layer_idx + 1) % args.sliding_window_pattern).zero?
      end

      class RMSNorm < MLX::NN::Module
        def initialize(dim, eps: 1e-6, offset: 1.0)
          super()
          self.weight = MLX::Core.zeros([dim])
          @eps = eps
          @offset = offset
        end

        def scale = weight + @offset
        def call(x) = MLX::Core.rms_norm(x, scale, @eps)
      end

      class Attention < MLX::NN::Module
        attr_reader :full_attn

        def initialize(args, index)
          super()
          @heads = args.num_attention_heads
          @kv_heads = args.num_key_value_heads
          @dim = args.head_dim
          raise ArgumentError, "Attention heads must be divisible by KV heads" unless (@heads % @kv_heads).zero?

          q_width = @heads * @dim
          kv_width = @kv_heads * @dim
          @splits = [q_width, q_width + kv_width]
          self.qkv_proj = MLX::NN::Linear.new(args.hidden_size, q_width + 2 * kv_width, bias: false)
          self.o_proj = MLX::NN::Linear.new(q_width, args.hidden_size, bias: false)
          self.q_norm = RMSNorm.new(@dim, eps: args.rms_norm_eps)
          self.k_norm = RMSNorm.new(@dim, eps: args.rms_norm_eps)
          @full_attn = Plamo3.is_full_attention(args, index)
          base = @full_attn ? args.rope_theta : args.rope_local_theta
          scaling = if @full_attn && args.scaled_rope?
            {
              "rope_type" => "yarn", "factor" => args.rope_scaling_factor,
              "original_max_position_embeddings" => args.initial_context_length, "truncate" => false
            }
          end
          self.rope = Models.initialize_rope(
            @dim, base, false, scaling, max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, = x.shape
          q, k, v = MLX::Core.split(qkv_proj.call(x), @splits, -1)
          q = q_norm.call(q.reshape(b, l, @heads, @dim).swapaxes(1, 2))
          k = k_norm.call(k.reshape(b, l, @kv_heads, @dim).swapaxes(1, 2))
          v = v.reshape(b, l, @kv_heads, @dim).swapaxes(1, 2)
          offset = cache&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = cache.update_and_fetch(k, v) if cache
          y = Models.scaled_dot_product_attention(q, k, v, mask: mask, scale: @dim**-0.5, cache: cache)
          o_proj.call(y.swapaxes(1, 2).reshape(b, l, -1))
        end
      end

      class MLP < MLX::NN::Module
        def initialize(args)
          super()
          self.gate_up_proj = MLX::NN::Linear.new(args.hidden_size, 2 * args.intermediate_size, bias: false)
          self.down_proj = MLX::NN::Linear.new(args.intermediate_size, args.hidden_size, bias: false)
        end

        def call(x)
          gate, value = MLX::Core.split(gate_up_proj.call(x), 2, -1)
          down_proj.call(Activations.swiglu(gate, value))
        end
      end

      class Plamo3DecoderLayer < MLX::NN::Module
        def initialize(args, index)
          super()
          self.mixer = Attention.new(args, index)
          self.mlp = MLP.new(args)
          dim = args.hidden_size
          eps = args.rms_norm_eps
          self.pre_mixer_norm = RMSNorm.new(dim, eps: eps)
          self.post_mixer_norm = RMSNorm.new(dim, eps: eps, offset: 0.2)
          self.pre_mlp_norm = RMSNorm.new(dim, eps: eps)
          self.post_mlp_norm = RMSNorm.new(dim, eps: eps, offset: 5**-1.5)
        end

        def full_attn = mixer.full_attn

        def call(x, mask: nil, cache: nil)
          h = x + post_mixer_norm.call(mixer.call(pre_mixer_norm.call(x), mask: mask, cache: cache))
          h + post_mlp_norm.call(mlp.call(pre_mlp_norm.call(h)))
        end
      end

      class Plamo3Decoder < MLX::NN::Module
        def initialize(args)
          super()
          @window_size = args.attention_window_size
          self.layers = Array.new(args.num_hidden_layers) { |i| Plamo3DecoderLayer.new(args, i) }
        end

        def call(x, cache: nil)
          masks = {}
          layers.each_with_index do |layer, i|
            c = cache&.[](i)
            window = layer.full_attn ? nil : @window_size
            masks[window] = Models.create_attention_mask(x, c, window_size: window) unless masks.key?(window)
            x = layer.call(x, cache: c, mask: masks[window])
          end
          x
        end
      end

      class Plamo3Model < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          @embedding_scale = Math.sqrt(args.hidden_size) if args.scale_embedding
          self.layers = Plamo3Decoder.new(args)
          self.norm = RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          x = input_embeddings || embed_tokens.call(inputs)
          x = x * @embedding_scale if @embedding_scale && !input_embeddings
          norm.call(layers.call(x, cache: cache))
        end
      end

      class Model < MLX::NN::Module
        def initialize(config)
          super()
          @config = config
          self.model_type = config.model_type
          self.model = Plamo3Model.new(config)
          unless config.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(config.hidden_size, config.vocab_size, bias: false)
          end
        end

        def sanitize(weights)
          @config.tie_word_embeddings ? weights.except("lm_head.weight") : weights
        end

        def make_cache
          layers.map { |layer| layer.full_attn ? KVCache.new : RotatingKVCache.new(max_size: @config.window_size) }
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          @config.tie_word_embeddings ? model.embed_tokens.as_linear(out) : lm_head.call(out)
        end

        def layers = model.layers.layers
      end

      Models.register("plamo3", Model, ModelArgs)
    end
  end
end

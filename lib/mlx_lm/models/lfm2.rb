# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/causal_conv"
require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module Lfm2
      class ModelArgs < BaseModelArgs
        field :model_type, default: "lfm2"
        field :vocab_size, default: 32000
        field :hidden_size, default: 4096
        field :num_hidden_layers, default: 32
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: nil
        field :max_position_embeddings, default: 2048
        field :norm_eps, default: 1e-6
        field :conv_bias, default: false
        field :conv_L_cache, default: 4
        field :block_dim, default: nil
        field :block_ff_dim, default: nil
        field :block_multiple_of, default: 256
        field :block_ffn_dim_multiplier, default: nil
        field :block_auto_adjust_ff_dim, default: false
        field :rope_theta, default: 1_000_000.0
        field :rope_parameters, default: nil
        field :full_attn_idxs, default: nil
        field :layer_types, default: nil
        field :intermediate_size, default: nil

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters.fetch("rope_theta", @rope_theta) if @rope_parameters
          @num_key_value_heads ||= @num_attention_heads
          @block_dim ||= @hidden_size
          @block_ff_dim ||= @intermediate_size
          raise ArgumentError, "Config must specify block_ff_dim or intermediate_size" unless @block_ff_dim

          @full_attn_idxs ||= Array(@layer_types).each_index.select { |i| @layer_types[i] == "full_attention" }
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()

          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.hidden_size / @n_heads
          @scale = @head_dim**(-0.5)

          self.q_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.norm_eps)
          self.k_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.norm_eps)

          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.out_proj = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: false)

          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            args.rope_theta,
            false,
            nil,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, _d = x.shape

          queries = q_proj.call(x)
          keys = k_proj.call(x)
          values = v_proj.call(x)

          queries = q_layernorm.call(queries.reshape([b, l, @n_heads, @head_dim])).transpose([0, 2, 1, 3])
          keys = k_layernorm.call(keys.reshape([b, l, @n_kv_heads, @head_dim])).transpose([0, 2, 1, 3])
          values = values.reshape([b, l, @n_kv_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @n_heads * @head_dim])
          out_proj.call(output)
        end
      end

      class ShortConv < MLX::NN::Module
        def initialize(args, _layer_idx)
          super()
          dim = args.hidden_size
          self.conv = Shared.depthwise_conv(dim, args.conv_L_cache, bias: args.conv_bias)
          self.in_proj = MLX::NN::Linear.new(dim, 3 * dim, bias: args.conv_bias)
          self.out_proj = MLX::NN::Linear.new(dim, dim, bias: args.conv_bias)
        end

        def call(x, mask: nil, cache: nil)
          b, c, values = MLX::Core.split(in_proj.call(x), 3, -1)
          mixed = Shared.causal_conv(b * values, conv, cache, 0, mask: mask)
          cache.advance(x.shape[1]) if cache
          out_proj.call(c * mixed)
        end
      end

      class MLP < MLX::NN::Module
        def initialize(dim, ff_dim, multiple_of, auto_adjust_ff_dim, ffn_dim_multiplier)
          super()
          if auto_adjust_ff_dim
            ff_dim = 2 * ff_dim / 3
            ff_dim = (ff_dim * ffn_dim_multiplier).to_i if ffn_dim_multiplier
            ff_dim = multiple_of * ((ff_dim + multiple_of - 1) / multiple_of)
          end
          self.w1 = MLX::NN::Linear.new(dim, ff_dim, bias: false)
          self.w3 = MLX::NN::Linear.new(dim, ff_dim, bias: false)
          self.w2 = MLX::NN::Linear.new(ff_dim, dim, bias: false)
        end

        def call(x)
          w2.call(Activations.swiglu(w1.call(x), w3.call(x)))
        end
      end

      class Lfm2DecoderLayer < MLX::NN::Module
        attr_reader :is_attention_layer

        def initialize(args, layer_idx)
          super()
          @is_attention_layer = args.full_attn_idxs.include?(layer_idx)
          if @is_attention_layer
            self.self_attn = Attention.new(args)
          else
            self.conv = ShortConv.new(args, layer_idx)
          end
          self.feed_forward = build_mlp(args, layer_idx)
          self.operator_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
          self.ffn_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          mixer = @is_attention_layer ? self_attn : conv
          h = x + mixer.call(operator_norm.call(x), mask: mask, cache: cache)
          h + feed_forward.call(ffn_norm.call(h))
        end

        private

        def build_mlp(args, _layer_idx)
          MLP.new(
            args.block_dim, args.block_ff_dim, args.block_multiple_of,
            args.block_auto_adjust_ff_dim, args.block_ffn_dim_multiplier
          )
        end
      end

      class Lfm2Model < MLX::NN::Module
        attr_reader :fa_idx, :conv_idx

        def initialize(args, layer_class: Lfm2DecoderLayer)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| layer_class.new(args, i) }
          self.embedding_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
          @fa_idx = layers.index(&:is_attention_layer)
          @conv_idx = layers.index { |layer| !layer.is_attention_layer }
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          attn_mask = Models.create_attention_mask(h, cache&.[](@fa_idx)) if @fa_idx
          conv_mask = Models.create_ssm_mask(h, cache&.[](@conv_idx)) if @conv_idx
          layers.each_with_index do |layer, i|
            mask = layer.is_attention_layer ? attn_mask : conv_mask
            h = layer.call(h, mask: mask, cache: cache&.[](i))
          end
          embedding_norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args, decoder: Lfm2Model)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = decoder.new(args)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          model.embed_tokens.as_linear(h)
        end

        def sanitize(weights)
          weights.to_h do |name, value|
            if name.include?("conv.weight") && value.ndim == 3 && value.shape[-1] > value.shape[1]
              value = value.swapaxes(1, 2)
            end
            [name, value]
          end
        end

        def layers
          model.layers
        end

        def make_cache
          layers.map { |layer| layer.is_attention_layer ? KVCache.new : ArraysCache.new(1) }
        end
      end

      Models.register("lfm2", Model, ModelArgs)
    end
  end
end

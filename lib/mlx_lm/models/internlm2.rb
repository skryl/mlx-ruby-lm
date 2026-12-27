# frozen_string_literal: true

require_relative "activations"
require_relative "../model_args"
require_relative "../models"
require_relative "base"
require_relative "rope_utils"

module MlxLm
  module Models
    module InternLM2
      DynamicNTKScalingRoPE = Models::DynamicNTKScalingRoPE

      class ModelArgs < BaseModelArgs
        field :model_type, default: "internlm2"
        field :hidden_size, default: 4096
        field :num_hidden_layers, default: 32
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: nil
        field :intermediate_size, default: 11008
        field :vocab_size, default: 103168
        field :rms_norm_eps, default: 1e-6
        field :rope_theta, default: 10000.0
        field :rope_traditional, default: false
        field :rope_scaling, default: nil
        field :bias, default: true
        field :tie_word_embeddings, default: false
        field :max_position_embeddings, default: 32768

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          return unless @rope_scaling && !@rope_scaling.empty?

          unless @rope_scaling.key?("factor") && @rope_scaling.key?("type")
            raise ArgumentError, "rope_scaling must contain factor and type"
          end
          unless %w[linear dynamic].include?(@rope_scaling["type"])
            raise ArgumentError, "InternLM2 supports linear or dynamic RoPE scaling"
          end
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @groups = @n_heads / @n_kv_heads
          @head_dim = dim / @n_heads
          @scale = @head_dim**(-0.5)

          # Combined QKV projection
          total_qkv = (@n_heads + 2 * @n_kv_heads) * @head_dim
          self.wqkv = MLX::NN::Linear.new(dim, total_qkv, bias: args.bias)
          self.wo = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: args.bias)

          self.rope = Models.initialize_rope(
            @head_dim, args.rope_theta, args.rope_traditional, args.rope_scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, = x.shape
          # Each KV group stores its query heads followed by its key and value.
          qkv = wqkv.call(x).reshape(b, l, @n_kv_heads, @groups + 2, @head_dim)
          queries = qkv[:ellipsis, 0...@groups, :all].reshape(b, l, @n_heads, @head_dim).swapaxes(1, 2)
          keys = qkv[:ellipsis, -2, :all].swapaxes(1, 2)
          values = qkv[:ellipsis, -1, :all].swapaxes(1, 2)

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
          wo.call(output)
        end
      end

      class MLP < MLX::NN::Module
        def initialize(dim, hidden_dim)
          super()
          self.w1 = MLX::NN::Linear.new(dim, hidden_dim, bias: false)
          self.w2 = MLX::NN::Linear.new(hidden_dim, dim, bias: false)
          self.w3 = MLX::NN::Linear.new(dim, hidden_dim, bias: false)
        end

        def call(x)
          w2.call(Activations.swiglu(w1.call(x), w3.call(x)))
        end
      end

      class TransformerBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.attention = Attention.new(args)
          self.feed_forward = MLP.new(args.hidden_size, args.intermediate_size)
          self.attention_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.ffn_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          r = attention.call(attention_norm.call(x), mask: mask, cache: cache)
          h = x + r
          r = feed_forward.call(ffn_norm.call(h))
          h + r
        end
      end

      class InternLM2Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.tok_embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { TransformerBlock.new(args) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = tok_embeddings.call(inputs)
          layer_cache = cache || [nil] * layers.length

          mask = Models.create_attention_mask(h, layer_cache.first)

          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: layer_cache[i])
          end

          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args, :model_type

        def initialize(args)
          super()
          @args = args
          @model_type = args.model_type
          self.model = InternLM2Model.new(args)
          unless args.tie_word_embeddings
            self.output = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil)
          out = model.call(inputs, cache: cache)
          if @args.tie_word_embeddings
            model.tok_embeddings.as_linear(out)
          else
            output.call(out)
          end
        end

        def sanitize(weights)
          weights.reject { |k, _| k.include?("attention.rope.inv_freq") }
        end

        def layers
          model.layers
        end
      end

      Models.register("internlm2", Model, ModelArgs)
    end
  end
end

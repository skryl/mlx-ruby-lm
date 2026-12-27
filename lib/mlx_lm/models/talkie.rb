# frozen_string_literal: true

require_relative "activations"
require_relative "base"

module MlxLm
  module Models
    module Talkie
      class ModelArgs < BaseModelArgs
        field :model_type, default: "talkie"
        field :hidden_size, default: 5120
        field :num_hidden_layers, default: 40
        field :num_attention_heads, default: 40
        field :head_dim, default: 128
        field :intermediate_size, default: 13_696
        field :vocab_size, default: 65_540
        field :rope_theta, default: 1_000_000.0
        field :max_position_embeddings, default: 2048
        field :rms_norm_eps, default: 2.0**-23
      end

      def self.rms_norm(x, eps)
        MLX::Core.rms_norm(x, nil, eps)
      end

      class HeadGain < MLX::NN::Module
        def initialize(heads)
          super()
          self.head_g = MLX::Core.ones([heads])
        end

        def call(x) = x * head_g.astype(x.dtype).reshape(1, -1, 1, 1)
      end

      class ActGain < MLX::NN::Module
        def initialize(value = 1.0)
          super()
          self.a_g = MLX::Core.full([1], value)
        end

        def call(x) = x * a_g.astype(x.dtype)
      end

      class WeightGain < MLX::NN::Module
        def initialize
          super()
          self.w_g = MLX::Core.ones([1])
        end

        def call(x) = x * w_g.astype(x.dtype)
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()
          @n_heads = args.num_attention_heads
          @head_dim = args.head_dim
          @eps = args.rms_norm_eps
          dim = args.hidden_size
          width = @n_heads * @head_dim
          self.attn_query = MLX::NN::Linear.new(dim, width, bias: false)
          self.attn_key = MLX::NN::Linear.new(dim, width, bias: false)
          self.attn_value = MLX::NN::Linear.new(dim, width, bias: false)
          self.attn_resid = MLX::NN::Linear.new(width, dim, bias: false)
          self.head_gain = HeadGain.new(@n_heads)
          # Talkie's rotation has the opposite sign to NeoX.
          mx = MLX::Core
          self._freqs = -mx.power(args.rope_theta.to_f, mx.arange(0, @head_dim, 2, mx.float32) / @head_dim)
        end

        def call(x, mask: nil, cache: nil)
          b, l, = x.shape
          q, k, v = [attn_query, attn_key, attn_value].map do |proj|
            proj.call(x).reshape(b, l, @n_heads, @head_dim).swapaxes(1, 2)
          end
          q, k = [q, k].map do |tensor|
            rotated = MLX::Core.rope(tensor, @head_dim, false, nil, 1.0, cache&.offset || 0, _freqs)
            Talkie.rms_norm(rotated, @eps)
          end
          q = head_gain.call(q)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @head_dim**-0.5, mask: mask)
          attn_resid.call(out.swapaxes(1, 2).reshape(b, l, -1))
        end
      end

      class MLP < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          hidden = args.intermediate_size
          self.mlp_gate = MLX::NN::Linear.new(dim, hidden, bias: false)
          self.mlp_linear = MLX::NN::Linear.new(dim, hidden, bias: false)
          self.mlp_resid = MLX::NN::Linear.new(hidden, dim, bias: false)
        end

        def call(x)
          mlp_resid.call(Activations.swiglu(mlp_gate.call(x), mlp_linear.call(x)))
        end
      end

      class TransformerBlock < MLX::NN::Module
        def initialize(args)
          super()
          gain = (2 * args.num_hidden_layers)**-0.5
          @eps = args.rms_norm_eps
          self.attn = Attention.new(args)
          self.attn_gain = ActGain.new(gain)
          self.mlp = MLP.new(args)
          self.mlp_gain = ActGain.new(gain)
          self.embed_skip = ActGain.new(0.0)
        end

        def call(embedding, x, mask: nil, cache: nil)
          x = x + attn_gain.call(attn.call(Talkie.rms_norm(x, @eps), mask: mask, cache: cache))
          x + mlp_gain.call(mlp.call(Talkie.rms_norm(x, @eps))) + embed_skip.call(embedding)
        end
      end

      class TalkieModel < MLX::NN::Module
        def initialize(args)
          super()
          @eps = args.rms_norm_eps
          self.embed = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.blocks = Array.new(args.num_hidden_layers) { TransformerBlock.new(args) }
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          x = Talkie.rms_norm(input_embeddings || embed.call(inputs), @eps)
          embedding = x
          mask = Models.create_attention_mask(x, cache&.first)
          blocks.each_with_index do |block, i|
            x = block.call(embedding, x, mask: mask, cache: cache&.[](i))
          end
          Talkie.rms_norm(x, @eps)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = TalkieModel.new(args)
          self.lm_head = MLX::Core.zeros([args.vocab_size, args.hidden_size])
          self.lm_head_gain = WeightGain.new
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          lm_head_gain.call(MLX::Core.matmul(out, lm_head.transpose))
        end

        def sanitize(weights)
          weights.reject { |name, _| name.include?("rotary") || name.end_with?("cos", "sin") }
        end

        def layers = model.blocks
      end

      Models.register("talkie", Model, ModelArgs)
    end
  end
end

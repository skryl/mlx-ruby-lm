# frozen_string_literal: true

require_relative "rope_utils"
require_relative "base"

module MlxLm
  module Models
    module GPTJ
      class ModelArgs < BaseModelArgs
        field :model_type, default: "gptj"
        field :n_embd, default: 4096
        field :vocab_size, default: 50_400
        field :layer_norm_epsilon, default: 1e-5
        field :n_positions, default: 2048
        field :n_head, default: 16
        field :rotary_dim, default: 64
        field :n_layer, default: 28
      end

      class GPTJAttention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.n_embd
          @heads = args.n_head
          @head_dim, remainder = dim.divmod(@heads)
          raise ArgumentError, "n_embd must be divisible by n_head" unless remainder.zero?

          rotary = args.rotary_dim || @head_dim
          raise ArgumentError, "Invalid rotary_dim" unless rotary.even? && rotary <= @head_dim

          self.k_proj = MLX::NN::Linear.new(dim, dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, dim, bias: false)
          self.q_proj = MLX::NN::Linear.new(dim, dim, bias: false)
          self.out_proj = MLX::NN::Linear.new(dim, dim, bias: false)
          self.rope = Models.initialize_rope(rotary, 10_000, true, max_position_embeddings: args.n_positions)
        end

        def call(inputs, mask: nil, cache: nil)
          b, l, dim = inputs.shape
          q, k, v = [q_proj, k_proj, v_proj].map do |layer|
            layer.call(inputs).reshape(b, l, @heads, @head_dim).swapaxes(1, 2)
          end
          offset = cache&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, scale: @head_dim**-0.5, mask: mask, cache: cache)
          out_proj.call(out.swapaxes(1, 2).reshape(b, l, dim))
        end
      end

      class GPTJMLP < MLX::NN::Module
        def initialize(args)
          super()
          self.fc_in = MLX::NN::Linear.new(args.n_embd, 4 * args.n_embd)
          self.fc_out = MLX::NN::Linear.new(4 * args.n_embd, args.n_embd)
        end

        def call(x)
          fc_out.call(MLX::NN.gelu_approx(fc_in.call(x)))
        end
      end

      class GPTJBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.ln_1 = MLX::NN::LayerNorm.new(args.n_embd, eps: args.layer_norm_epsilon)
          self.attn = GPTJAttention.new(args)
          self.mlp = GPTJMLP.new(args)
        end

        def call(inputs, mask: nil, cache: nil)
          h = ln_1.call(inputs)
          attn.call(h, mask: mask, cache: cache) + mlp.call(h) + inputs
        end
      end

      class GPTJModel < MLX::NN::Module
        def initialize(args)
          super()
          self.wte = MLX::NN::Embedding.new(args.vocab_size, args.n_embd)
          self.h = Array.new(args.n_layer) { GPTJBlock.new(args) }
          self.ln_f = MLX::NN::LayerNorm.new(args.n_embd, eps: args.layer_norm_epsilon)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          x = input_embeddings || wte.call(inputs)
          mask = Models.create_attention_mask(x, cache&.first)
          h.each_with_index { |layer, i| x = layer.call(x, mask: mask, cache: cache&.[](i)) }
          ln_f.call(x)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = GPTJModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.n_embd, args.vocab_size)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          lm_head.call(model.call(inputs, cache: cache, input_embeddings: input_embeddings))
        end

        def sanitize(weights)
          weights.reject { |name, _| name.match?(/\.attn\.(masked_)?bias\z/) }
                 .transform_keys { |name| name.sub(/\Atransformer\./, "model.") }
        end

        def layers = model.h
      end

      Models.register("gptj", Model, ModelArgs)
    end
  end
end

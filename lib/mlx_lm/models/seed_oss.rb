require_relative "shared/dense_attention"
require_relative "shared/projections"

module MlxLm
  module Models
    module SeedOSS
      class ModelArgs < BaseModelArgs
        field :model_type, default: "seed_oss"
        field :hidden_size, default: 4096
        field :num_hidden_layers, default: 32
        field :intermediate_size, default: 11008
        field :num_attention_heads, default: 32
        field :rms_norm_eps, default: 1e-6
        field :vocab_size, default: 151936
        field :num_key_value_heads, default: nil
        field :head_dim, default: nil
        field :max_position_embeddings, default: nil
        field :attention_bias, default: false
        field :attention_out_bias, default: false
        field :mlp_bias, default: false
        field :rope_theta, default: 10000.0
        field :rope_traditional, default: false
        field :rope_scaling, default: nil
        field :tie_word_embeddings, default: true

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
        end
      end

      class Attention < MLX::NN::Module
        include Shared::DenseAttention

        def initialize(args)
          super()

          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**(-0.5)

          input_bias = args.attention_bias
          output_bias = args.attention_out_bias

          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: input_bias)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: input_bias)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: input_bias)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: output_bias)

          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            args.rope_theta,
            args.rope_traditional,
            args.rope_scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end
      end

      class MLP < MLX::NN::Module
        def initialize(dim, hidden_dim, bias: false)
          super()
          self.gate_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: bias)
          self.down_proj = MLX::NN::Linear.new(hidden_dim, dim, bias: bias)
          self.up_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: bias)
        end

        def call(x)
          Shared::Projections.gated_mlp(x, gate_proj, up_proj, down_proj)
        end
      end

      class TransformerBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.self_attn = Attention.new(args)
          self.mlp = MLP.new(args.hidden_size, args.intermediate_size, bias: args.mlp_bias)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          r = self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + r
          r = mlp.call(post_attention_layernorm.call(h))
          h + r
        end
      end

      class SeedModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { TransformerBlock.new(args) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          layer_cache = cache || [nil] * layers.length

          mask = Models.create_attention_mask(h, layer_cache.first)

          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: layer_cache[i])
          end

          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = SeedModel.new(args)
          self.tie_word_embeddings = args.tie_word_embeddings
          unless args.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil)
          h = model.call(inputs, cache: cache)
          if tie_word_embeddings
            model.embed_tokens.as_linear(h)
          else
            lm_head.call(h)
          end
        end

        def sanitize(weights)
          weights.delete("lm_head.weight") if tie_word_embeddings
          weights
        end

        def layers
          model.layers
        end
      end

      Models.register("seed_oss", Model, ModelArgs)
    end
  end
end

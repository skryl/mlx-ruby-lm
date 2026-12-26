# frozen_string_literal: true

require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module Apertus
      class ModelArgs < BaseModelArgs
        field :model_type
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :mlp_bias, default: false
        field :num_attention_heads
        field :attention_bias, default: false
        field :rms_norm_eps
        field :vocab_size
        field :num_key_value_heads, default: nil
        field :max_position_embeddings
        field :rope_theta, default: nil
        field :post_norm, default: false
        field :qk_norm, default: true
        field :tie_word_embeddings, default: false
        field :rope_traditional, default: false
        field :rope_scaling, default: nil
        field :rope_parameters, default: nil
        field :output_vocab_size, default: nil

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          if @rope_parameters
            @rope_theta = @rope_parameters.fetch("rope_theta", @rope_theta)
            @rope_scaling ||= @rope_parameters
          end
          raise ArgumentError, "Apertus requires rope_theta or rope_parameters.rope_theta" unless @rope_theta

          @output_vocab_size ||= @vocab_size
        end
      end

      class ApertusMLP < MLX::NN::Module
        def initialize(args)
          super()
          self.up_proj = MLX::NN::Linear.new(
            args.hidden_size,
            args.intermediate_size,
            bias: args.mlp_bias
          )
          self.down_proj = MLX::NN::Linear.new(
            args.intermediate_size,
            args.hidden_size,
            bias: args.mlp_bias
          )
          self.act_fn = Activations::XieLU.new
        end

        def call(x)
          down_proj.call(act_fn.call(up_proj.call(x)))
        end
      end

      class ApertusAttention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          @num_attention_heads = args.num_attention_heads
          @num_key_value_heads = args.num_key_value_heads
          @head_dim = dim / @num_attention_heads
          @scale = @head_dim**(-0.5)

          self.q_proj = MLX::NN::Linear.new(dim, @num_attention_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @num_key_value_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @num_key_value_heads * @head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@num_attention_heads * @head_dim, dim, bias: false)

          self.q_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.k_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            args.rope_theta,
            args.rope_traditional,
            args.rope_scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, _d = x.shape

          queries = q_proj.call(x)
          keys = k_proj.call(x)
          values = v_proj.call(x)

          queries = q_norm.call(queries.reshape([b, l, @num_attention_heads, @head_dim])).transpose([0, 2, 1, 3])
          keys = k_norm.call(keys.reshape([b, l, @num_key_value_heads, @head_dim])).transpose([0, 2, 1, 3])
          values = values.reshape([b, l, @num_key_value_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @num_attention_heads * @head_dim])
          o_proj.call(output)
        end
      end

      class ApertusDecoderLayer < MLX::NN::Module
        def initialize(args)
          super()
          self.self_attn = ApertusAttention.new(args)
          self.mlp = ApertusMLP.new(args)
          self.attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.feedforward_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + self_attn.call(attention_layernorm.call(x), mask: mask, cache: cache)
          h + mlp.call(feedforward_layernorm.call(h))
        end
      end

      class ApertusModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { ApertusDecoderLayer.new(args) }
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
        def initialize(args, text: args, decoder: ApertusModel.new(text))
          super()
          self.args = args
          self.model_type = args.model_type
          self.model = decoder
          @text = text
          unless text.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(text.hidden_size, text.output_vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil)
          out = language_model.call(inputs, cache: cache)
          return lm_head.call(out) unless @text.tie_word_embeddings

          # Apertus 1.5 reads image and audio tokens but only predicts text.
          logits = language_model.embed_tokens.as_linear(out)
          @text.output_vocab_size < @text.vocab_size ? logits[:ellipsis, 0...@text.output_vocab_size] : logits
        end

        def sanitize(weights)
          mx = MLX::Core
          weights = weights.dup
          weights.delete("lm_head.weight") if @text.tie_word_embeddings
          weights.each do |k, v|
            if k.end_with?("alpha_p") || k.end_with?("alpha_n")
              weights[k] = mx.squeeze(v)
            end
          end
          weights
        end

        def layers
          language_model.layers
        end

        private

        def language_model
          model
        end
      end

      Models.register("apertus", Model, ModelArgs)
    end
  end
end

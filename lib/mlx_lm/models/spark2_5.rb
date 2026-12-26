# frozen_string_literal: true

require_relative "shared/decoder"

module MlxLm
  module Models
    module Spark2_5
      class ModelArgs < BaseModelArgs
        field :model_type, default: "spark2_5"
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :vocab_size
        field :sliding_window
        field :rope_parameters
        field :layer_types, default: nil
        field :rms_norm_eps, default: 1e-6
        field :max_position_embeddings, default: 8192
        field :attention_bias, default: false
        field :mlp_bias, default: false
        field :hidden_act, default: "gelu"
        field :gate_attn_act_mode, default: "sigmoid"
        field :headwise_attn_output_gate, default: true
        field :tie_word_embeddings, default: true

        def initialize(**kwargs)
          super
          @layer_types ||= Array.new(@num_hidden_layers) { |i| i % 4 == 3 ? "full_attention" : "sliding_attention" }
          unless @layer_types.length == @num_hidden_layers
            raise ArgumentError, "layer_types length must match num_hidden_layers"
          end
          unsupported = @layer_types - %w[sliding_attention full_attention]
          raise ArgumentError, "Unsupported layer types #{unsupported.uniq.inspect}" unless unsupported.empty?

          missing = @layer_types.uniq - (@rope_parameters || {}).keys
          raise ArgumentError, "Missing RoPE parameters for layer types #{missing.inspect}" unless missing.empty?
          unless @num_key_value_heads.positive? && (@num_attention_heads % @num_key_value_heads).zero?
            raise ArgumentError, "num_attention_heads must be divisible by num_key_value_heads"
          end
          raise ArgumentError, "num_attention_heads * head_dim must be positive" unless (@num_attention_heads * @head_dim).positive?

          @layer_types.uniq.each do |type|
            dims = rotary_dims(type)
            unless dims.between?(1, @head_dim) && dims.even?
              raise ArgumentError, "Invalid rotary dimension #{dims} for #{type} with head_dim=#{@head_dim}"
            end
          end
          raise ArgumentError, "Spark2_5 requires GELU" unless @hidden_act == "gelu"
          raise ArgumentError, "Spark2_5 requires head-wise attention output gates" unless @headwise_attn_output_gate
          raise ArgumentError, "Spark2_5 requires sigmoid attention gates" unless @gate_attn_act_mode == "sigmoid"
        end

        def rotary_dims(type)
          (@head_dim * @rope_parameters[type].fetch("partial_rotary_factor", 1.0).to_f).to_i
        end
      end

      class Attention < MLX::NN::Module
        attr_reader :is_sliding

        def initialize(args, layer_idx)
          super()
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          @q_size = args.num_attention_heads * @head_dim
          @kv_size = args.num_key_value_heads * @head_dim
          type = args.layer_types[layer_idx]
          @is_sliding = type == "sliding_attention"
          dim = args.hidden_size
          bias = args.attention_bias
          self.q_k_v_proj = MLX::NN::Linear.new(dim, @q_size + 2 * @kv_size, bias: bias)
          self.g_proj = MLX::NN::Linear.new(dim, args.num_attention_heads, bias: bias)
          self.out_proj = MLX::NN::Linear.new(@q_size, dim, bias: bias)
          base = args.rope_parameters[type].fetch("rope_theta", 10_000.0).to_f
          self.rope = MLX::NN::RoPE.new(args.rotary_dims(type), traditional: false, base: base)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          b, l, = x.shape
          q, k, v = mx.split(q_k_v_proj.call(x), [@q_size, @q_size + @kv_size], -1).map do |part|
            mx.contiguous(part.reshape(b, l, -1, @head_dim).swapaxes(1, 2))
          end
          offset = cache&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = cache.update_and_fetch(k, v) if cache
          output = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          output = mx.contiguous(output.swapaxes(1, 2))
          gate = mx.sigmoid(g_proj.call(x).astype(mx.float32)).astype(output.dtype)
          out_proj.call((output * mx.expand_dims(gate, -1)).reshape(b, l, -1))
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size, bias: args.mlp_bias, activation: :gelu)
        end
      end

      class TransformerBlock < Shared::PreNormBlock
        def initialize(args, layer_idx)
          super(args, Attention.new(args, layer_idx), MLP.new(args))
        end

        def is_sliding
          self_attn.is_sliding
        end
      end

      class Spark2_5Model < Shared::MixedDecoder
        def initialize(args)
          super(args, embedding: :embedding) { |i| TransformerBlock.new(args, i) }
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, Spark2_5Model.new(args))
        end

        def quant_predicate
          ->(path, _) { !path.end_with?("self_attn.g_proj") }
        end

        def sanitize(weights)
          result = weights.reject { |key, _| key.include?("rotary_emb.inv_freq") }
          if result.key?("model.embed_tokens.weight") && !result.key?("model.embedding.weight")
            result["model.embedding.weight"] = result.delete("model.embed_tokens.weight")
          end
          result.delete("lm_head.weight") if args.tie_word_embeddings
          result
        end
      end

      Models.register("spark2_5", Model, ModelArgs)
    end
  end
end

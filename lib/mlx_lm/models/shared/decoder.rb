# frozen_string_literal: true

require_relative "../../model_args"
require_relative "../../models"
require_relative "../cache"
require_relative "projections"

module MlxLm
  module Models
    module Shared
      class GatedMLP < MLX::NN::Module
        include LayerReaders::GatedMLP

        SILU = MLX::NN.method(:silu)
        private_constant :SILU

        def initialize(dim, hidden_dim, bias: false, activation: :silu)
          super()
          @activation = MLX::NN.method(activation)
          self.gate_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: bias)
          self.up_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: bias)
          self.down_proj = MLX::NN::Linear.new(hidden_dim, dim, bias: bias)
        end

        def call(x)
          return Projections.gated_mlp(x, gate_proj, up_proj, down_proj) if @activation == SILU

          down_proj.call(@activation.call(gate_proj.call(x)) * up_proj.call(x))
        end
      end

      # Grouped-query attention with per-head query and key normalization.
      class QKNormAttention < MLX::NN::Module
        include LayerReaders::Attention

        attr_reader :n_heads, :n_kv_heads, :head_dim

        def initialize(args, heads: args.num_attention_heads, qkv_bias: false,
                       output_bias: false, norm: MLX::NN::RMSNorm)
          super()
          @n_heads = heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          dim = args.hidden_size
          self.q_proj = MLX::NN::Linear.new(dim, heads * @head_dim, bias: qkv_bias)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: qkv_bias)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: qkv_bias)
          self.o_proj = MLX::NN::Linear.new(heads * @head_dim, dim, bias: output_bias)
          if norm
            self.q_norm = norm.new(@head_dim, eps: args.rms_norm_eps)
            self.k_norm = norm.new(@head_dim, eps: args.rms_norm_eps)
          end
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          b, l, = x.shape
          q, k, v = project_heads(x, b, l)
          if self[:rope]
            offset = cache&.offset || 0
            rotation = rope
            q = rotation.call(q, offset: offset)
            k = rotation.call(k, offset: offset)
          end
          result = if cache && method(:attend).owner == QKNormAttention
            Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: mask)
          else
            # Custom attention rules expect the live views from the cache.
            k, v = cache.update_and_fetch(k, v) if cache
            attend(q, k, v, mask, cache)
          end
          output = mx.transpose(result, Projections::HEAD_AXES)
          o_proj.call(mx.reshape(gate_output(x, output), [b, l, -1]))
        end

        private

        def project_heads(x, b, l)
          if (generation = GPUTraceCache.key(x)) && method(:normalize_qk).owner == QKNormAttention
            projected = Projections.project_heads(
              x, q_proj, k_proj, v_proj, @n_heads, @n_kv_heads, @head_dim, q_norm, k_norm, generation: generation
            )
            return projected if projected
          end

          # Some models normalize across all heads or apply learned scales.
          # Preserve the hook's original flat inputs and order of invocation.
          mx = MLX::Core
          q, k = normalize_qk(q_proj.call(x), k_proj.call(x))
          kv_shape = [b, l, @n_kv_heads, @head_dim]
          axes = Projections::HEAD_AXES
          [mx.transpose(mx.reshape(q, [b, l, @n_heads, @head_dim]), axes),
           mx.transpose(mx.reshape(k, kv_shape), axes),
           mx.transpose(mx.reshape(v_proj.call(x), kv_shape), axes)]
        end

        def normalize_qk(q, k)
          b, l, = q.shape
          [q_norm.call(MLX::Core.reshape(q, [b, l, @n_heads, @head_dim])),
           k_norm.call(MLX::Core.reshape(k, [b, l, @n_kv_heads, @head_dim]))]
        end

        def attend(q, k, v, mask, cache)
          Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
        end

        def gate_output(_x, output)
          output
        end
      end

      class PreNormBlock < MLX::NN::Module
        include LayerReaders::PreNorm

        def initialize(args, attention, mlp, attention_name: :self_attn)
          super()
          @attention_name = attention_name
          self[attention_name] = attention
          self.mlp = mlp
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + self[@attention_name].call(input_layernorm.call(x), mask: mask, cache: cache)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      # Create each mask once, before advancing the corresponding layer caches.
      class MixedDecoder < MLX::NN::Module
        attr_reader :args, :layer_types

        def initialize(args, embedding: :embed_tokens, norm: MLX::NN::RMSNorm, norm_name: :norm,
                       layer_types: args.layer_types, array_mask: false)
          super()
          @args = args
          @layer_types = layer_types
          @array_mask = array_mask
          @embedding_name = embedding
          self[embedding] = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| yield i }
          @norm_name = norm_name
          self[norm_name] = norm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def embedding_layer
          self[@embedding_name]
        end

        def embed(inputs)
          embedding_layer.call(inputs)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed(inputs)
          masks = {}
          @layer_types.each_with_index do |type, i|
            next if masks.key?(type)

            c = cache&.[](i)
            masks[type] = case type
            when "full_attention"
              Models.create_attention_mask(h, c, return_array: @array_mask)
            when "sliding_attention"
              Models.create_attention_mask(h, c, window_size: @args.sliding_window)
            when "linear_attention", "conv_mixer", "conv"
              Models.create_ssm_mask(h, c)
            else
              raise ArgumentError, "Unsupported layer type #{type.inspect}"
            end
          end
          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: masks[@layer_types[i]], cache: cache&.[](i))
          end
          self[@norm_name].call(h)
        end
      end

      class CausalLM < MLX::NN::Module
        attr_reader :args

        def initialize(args, decoder)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = decoder
          unless args.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          @args.tie_word_embeddings ? model.embedding_layer.as_linear(h) : lm_head.call(h)
        end

        def layers
          model.layers
        end

        def make_cache
          model.layer_types.map do |type|
            case type
            when "full_attention" then KVCache.new
            when "sliding_attention" then RotatingKVCache.new(max_size: @args.sliding_window)
            when "linear_attention" then ArraysCache.new(4)
            when "conv_mixer" then ArraysCache.new(2)
            when "conv" then ArraysCache.new(1)
            end
          end
        end
      end
    end
  end
end

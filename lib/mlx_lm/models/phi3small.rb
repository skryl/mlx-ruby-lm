# frozen_string_literal: true

require_relative "shared/gpu_trace_cache"

module MlxLm
  module Models
    module Phi3small
      GEGLU_TRACES = Shared::GPUTraceCache.new
      private_constant :GEGLU_TRACES

      class ModelArgs < BaseModelArgs
        field :model_type, default: "phi3small"
        field :hidden_size
        field :dense_attention_every_n_layers
        field :ff_intermediate_size
        field :gegelu_limit
        field :num_hidden_layers
        field :num_attention_heads
        field :layer_norm_epsilon
        field :vocab_size
        field :num_key_value_heads
        field :mup_attn_multiplier, default: 1.0
        field :mup_use_scaling, default: true
        field :mup_embedding_multiplier, default: 10.0
        field :mup_width_multiplier, default: 8.0
        field :rope_embedding_base, default: 1_000_000.0
        field :rope_position_scale, default: 1.0
        field :blocksparse_block_size, default: 64
        field :blocksparse_num_local_blocks, default: 16
        field :blocksparse_vert_stride, default: 8

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
        end
      end

      def self.gegelu(x, limit)
        # The two projections interleave their channels in the checkpoint.
        branches = x.reshape([*x.shape[0...-1], -1, 2])
        gate, linear = branches[:ellipsis, 0], branches[:ellipsis, 1]
        if limit.is_a?(Numeric) && (generation = Shared::GPUTraceCache.key(x))
          graph = GEGLU_TRACES.fetch(generation, limit) { gegelu_graph(limit) }
          return graph.call(gate, linear)
        end
        gegelu_ops(gate, linear, limit)
      end

      def self.gegelu_graph(limit)
        MLX::Core.native_compile(->(gate, linear) { gegelu_ops(gate, linear, limit) }, nil, nil, true)
      end

      def self.gegelu_ops(gate, linear, limit)
        mx = MLX::Core
        gate = mx.where(mx.isinf(gate), gate, mx.minimum(gate, limit))
        linear = mx.where(mx.isinf(linear), linear, mx.clip(linear, -limit, limit))
        gate * mx.sigmoid(gate * 1.702) * (linear + 1.0)
      end
      private_class_method :gegelu_graph, :gegelu_ops

      class Attention < MLX::NN::Module
        def initialize(args, layer_idx)
          super()

          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @n_q_per_kv = @n_heads / @n_kv_heads
          @head_dim = dim / @n_heads

          self.query_key_value = MLX::NN::Linear.new(
            dim,
            (@n_heads + 2 * @n_kv_heads) * @head_dim
          )
          self.dense = MLX::NN::Linear.new(dim, dim)

          norm_factor = if args.mup_use_scaling
            @head_dim / args.mup_attn_multiplier.to_f
          else
            Math.sqrt(@head_dim)
          end
          @scale = 1.0 / norm_factor

          self.rope = MLX::NN::RoPE.new(
            @head_dim,
            traditional: false,
            base: args.rope_embedding_base,
            scale: args.rope_position_scale
          )

          @block_sparse = (layer_idx % args.dense_attention_every_n_layers).zero?
          @block_size = args.blocksparse_block_size
          @local_blocks = args.blocksparse_num_local_blocks
          @stride = args.blocksparse_vert_stride
          if @block_sparse && ![32, 64].include?(@block_size)
            raise ArgumentError, "Unsupported block size #{@block_size}"
          end
        end

        def block_sparse_mask(length, kv_length)
          mx = MLX::Core
          kv_blocks = (kv_length + @block_size - 1) / @block_size
          q_blocks = (length + @block_size - 1) / @block_size
          rows = mx.arange(kv_blocks - q_blocks, kv_blocks).reshape(1, -1, 1)
          columns = mx.arange(kv_blocks).reshape(1, 1, -1)
          heads = mx.arange(1, @n_heads + 1).reshape(-1, 1, 1)
          stripes = mx.equal(mx.remainder(columns + heads, @stride), 0)
          local = mx.less(rows - columns, @local_blocks)
          blocks = mx.logical_and(mx.greater_equal(rows, columns), mx.logical_or(local, stripes))
          blocks = blocks.reshape(@n_kv_heads, @n_q_per_kv, q_blocks, kv_blocks)
          dense = mx.repeat(mx.repeat(blocks, @block_size, -1), @block_size, -2)
          [blocks, dense[:ellipsis, -length.., 0...kv_length]]
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          b, l, _d = x.shape

          qkv = query_key_value.call(x).reshape(b, l, @n_kv_heads, @n_q_per_kv + 2, @head_dim)
          queries = qkv[:ellipsis, 0...-2, :all].reshape(b, l, @n_heads, @head_dim).transpose([0, 2, 1, 3])
          keys = qkv[:ellipsis, -2, :all].transpose([0, 2, 1, 3])
          values = qkv[:ellipsis, -1, :all].transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = if @block_sparse
            block_sparse_attention(queries, keys, values, cache, mask)
          else
            Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          end
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @n_heads * @head_dim])
          dense.call(output)
        end

        private

        def block_sparse_attention(queries, keys, values, cache, mask)
          mx = MLX::Core
          batch, _, length, = queries.shape
          if cache.respond_to?(:bits)
            keys, values = [keys, values].map do |state|
              mx.dequantize(*state, group_size: cache.group_size, bits: cache.bits)
            end
          end
          grouped = (queries * @scale).reshape(batch, @n_kv_heads, @n_q_per_kv, length, @head_dim)
          scores = mx.matmul(grouped, mx.expand_dims(keys, 2).swapaxes(-1, -2))
          if mask
            mask = mx.expand_dims(mask, -3) if mask.ndim == 4
            scores = scores + mask
          end
          # A single query block attends to the final key block and every
          # preceding block in its local window, regardless of head stripes.
          kv_length = keys.shape[-2]
          if length > @block_size || kv_length > @local_blocks * @block_size
            _, permitted = block_sparse_mask(length, kv_length)
            scores = mx.where(permitted, scores, -Float::INFINITY)
          end
          out = mx.matmul(mx.softmax(scores, axis: -1, precise: true), mx.expand_dims(values, 2))
          out.reshape(batch, @n_heads, length, @head_dim)
        end
      end

      class MLP < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          @hidden_dim = args.ff_intermediate_size
          @limit = args.gegelu_limit
          self.up_proj = MLX::NN::Linear.new(dim, 2 * @hidden_dim)
          self.down_proj = MLX::NN::Linear.new(@hidden_dim, dim)
        end

        def call(x)
          down_proj.call(Phi3small.gegelu(up_proj.call(x), @limit))
        end
      end

      class TransformerBlock < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          self.self_attn = Attention.new(args, layer_idx)
          self.mlp = MLP.new(args)
          self.input_layernorm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.layer_norm_epsilon)
          self.post_attention_layernorm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.layer_norm_epsilon)
        end

        def call(x, mask: nil, cache: nil)
          r = self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + r
          r = mlp.call(post_attention_layernorm.call(h))
          h + r
        end
      end

      class Phi3Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |layer_idx| TransformerBlock.new(args, layer_idx) }
          self.final_layernorm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.layer_norm_epsilon)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          h = h * @args.mup_embedding_multiplier if @args.mup_embedding_multiplier

          layer_cache = cache || [nil] * layers.length
          mask = Models.create_attention_mask(h, layer_cache[0], return_array: true)

          layers.each_with_index do |layer, layer_idx|
            h = layer.call(h, mask: mask, cache: layer_cache[layer_idx])
          end

          final_layernorm.call(h)
        end
      end

      class Model < MLX::NN::Module
        DUMMY_TOKEN_IDS = ([100_256, 100_258, 100_259, 100_260, 100_264, 100_265] + (100_267...100_352).to_a).freeze

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Phi3Model.new(args)
          ids = DUMMY_TOKEN_IDS.select { |id| id < args.vocab_size }
          @dummy_tokens = MLX::Core.array(ids, MLX::Core.int32) unless ids.empty?
        end

        def call(inputs, cache: nil)
          out = project_logits(model.call(inputs, cache: cache))
          out[:ellipsis, @dummy_tokens] = -Float::INFINITY if @dummy_tokens
          out
        end

        def sanitize(weights)
          weights.reject do |key, _|
            key_name = key.to_s
            key_name.include?("self_attn.rotary_emb.inv_freq") ||
              key_name.include?("rotary_emb.inv_freq") ||
              key_name.include?("position_embeddings.inv_freq")
          end
        end

        def layers
          model.layers
        end

        private

        # Scale the dense projection in its matrix multiply to avoid retaining
        # an extra full-vocabulary tensor. Custom and quantized embeddings own
        # their projection and still receive the original hidden states.
        def project_logits(hidden)
          embedding = model.embed_tokens
          width = @args.mup_width_multiplier
          if width.is_a?(Numeric) && !width.zero? && embedding.instance_of?(MLX::NN::Embedding) &&
              embedding.method(:as_linear).owner == MLX::NN::Embedding
            mx = MLX::Core
            return mx.addmm(mx.array(0.0, hidden.dtype), hidden, embedding.weight.T, 1.0 / width, 0.0)
          end

          logits = embedding.as_linear(hidden)
          width ? logits / width : logits
        end
      end

      Models.register("phi3small", Model, ModelArgs)
    end
  end
end

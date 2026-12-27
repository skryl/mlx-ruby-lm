# frozen_string_literal: true

module MlxLm
  module Models
    module_function

    def position_ids(length, offset)
      offset = offset.reshape(-1, 1) if offset.is_a?(MLX::Core::Array) && offset.ndim.positive?
      MLX::Core.arange(length) + offset
    end

    def create_causal_mask(n, offset: 0, window_size: nil, right_padding: nil, left_padding: nil)
      mx = MLX::Core
      rows = mx.arange(offset, offset + n).reshape([n, 1])
      columns = mx.arange(offset + n).reshape([1, offset + n])
      mask = mx.greater_equal(rows, columns)
      mask = mx.logical_and(mask, mx.less(rows, columns + window_size)) if window_size
      if right_padding
        limit = mx.subtract(offset + n, right_padding.reshape([-1, 1, 1, 1]))
        mask = mx.logical_and(mask, mx.less(columns, limit))
      end
      if left_padding
        mask = mx.logical_and(mask, mx.greater_equal(columns, left_padding.reshape([-1, 1, 1, 1])))
      end
      mask
    end

    def create_attention_mask(h, cache = nil, window_size: nil, return_array: false)
      n = h.respond_to?(:shape_at) ? h.shape_at(1) : h.shape[1]
      if cache.respond_to?(:make_mask)
        return cache.make_mask(n, return_array: return_array, window_size: window_size)
      end
      return nil if n == 1
      return "causal" unless return_array || (window_size && n > window_size)

      create_causal_mask(n, window_size: window_size)
    end

    def create_ssm_mask(h, cache = nil)
      return unless cache.respond_to?(:make_mask)

      cache.make_mask(h.respond_to?(:shape_at) ? h.shape_at(1) : h.shape[1])
    end

    def update_and_attend(queries, keys, values, cache:, scale:, mask: nil, sinks: nil)
      if cache && cache.instance_of?(KVCache) && MLX::Core::Fast.respond_to?(:prefix_attention) &&
         !cache.respond_to?(:bits) && cache.method(:update_and_fetch).owner == KVCache &&
         cache.method(:keys_and_values).owner == KVCache && keys.size.positive?
        if cache.respond_to?(:try_update_attention) && cache.singleton_methods.empty?
          result = cache.try_update_attention(queries, keys, values, scale, mask, sinks)
          return result if result
        end
        keys, values = cache.update_and_fetch(keys, values, prefix: false)
        return MLX::Core::Fast.prefix_attention(
          queries, keys, values, cache.offset, scale: scale, mask: mask, sinks: sinks
        )
      end

      keys, values = cache.update_and_fetch(keys, values) if cache
      scaled_dot_product_attention(queries, keys, values, cache: cache, scale: scale, mask: mask, sinks: sinks)
    end

    def scaled_dot_product_attention(queries, keys, values, cache: nil, scale:, mask: nil, sinks: nil)
      if cache.respond_to?(:bits)
        raise ArgumentError, "Quantized attention does not support sinks" if sinks

        return quantized_scaled_dot_product_attention(
          queries, keys, values, scale: scale, mask: mask,
          group_size: cache.group_size, bits: cache.bits
        )
      end
      MLX::Core.scaled_dot_product_attention(queries, keys, values, scale: scale, mask: mask, sinks: sinks)
    end

    def quantized_scaled_dot_product_attention(queries, keys, values, scale:, mask: nil, group_size: 64, bits: 8)
      mx = MLX::Core
      batch, heads, length, dim = queries.shape
      kv_heads = keys.first.shape[-3]
      repeats, remainder = heads.divmod(kv_heads)
      raise ArgumentError, "Query heads must be a multiple of KV heads" unless remainder.zero?

      q = queries * scale
      if repeats > 1
        q = q.reshape([batch, kv_heads, repeats, length, dim])
        keys = keys.map { |x| mx.expand_dims(x, -3) }
        values = values.map { |x| mx.expand_dims(x, -3) }
      end
      scores = mx.quantized_matmul(q, *keys, transpose: true, group_size: group_size, bits: bits)
      if mask
        mask = create_causal_mask(length, offset: scores.shape[-1] - length) if mask == "causal"
        mask = mx.expand_dims(mask, -3) if repeats > 1 && mask.ndim > 3
        scores = if mask.dtype == mx.bool_
          mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else
          scores + mask
        end
      end

      scores = mx.softmax(scores, axis: -1, precise: true)
      out = mx.quantized_matmul(scores, *values, transpose: false, group_size: group_size, bits: bits)
      out.reshape([batch, heads, length, -1])
    end

    def gather_last_axis(x, group)
      width = x.shape[-1]
      parts = MLX::Core.all_gather(x.reshape([-1, width]), group: group)
      parts = parts.reshape([group.size, -1, width]).transpose([1, 0, 2])
      parts.reshape([*x.shape[0...-1], group.size * width])
    end
  end
end

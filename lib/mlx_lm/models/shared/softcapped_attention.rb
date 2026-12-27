# frozen_string_literal: true

require_relative "../activations"
require_relative "../base"

module MlxLm
  module Models
    module Shared
      # Apply the soft cap before the mask and softmax. Group query rows
      # sharing each KV head so even a long cache needs no repeated keys or
      # values. Restore individual heads before applying a per-head mask.
      def self.softcapped_attention(q, k, v, scale:, cap:, mask:, cache:)
        mx = MLX::Core
        if cache.respond_to?(:bits)
          k, v = [k, v].map { |packed| mx.dequantize(*packed, group_size: cache.group_size, bits: cache.bits) }
        end

        batch, heads, length, dim = q.shape
        _, kv_heads, total, = k.shape
        rows = (heads / kv_heads) * length
        q = q * scale
        q = q.reshape(batch, kv_heads, rows, dim) if heads != kv_heads
        scores = mx.matmul(q, k.swapaxes(-1, -2))
        scores = scores.reshape(batch, heads, length, total) if heads != kv_heads
        scores = Activations.softcap(scores, cap)
        if mask
          mask = Models.create_causal_mask(length, offset: total - length) if mask.is_a?(String)
          scores = mask.dtype == mx.bool_ ? mx.where(mask, scores, mx.finfo(scores.dtype).min) : scores + mask
        end
        weights = mx.softmax(scores, axis: -1, precise: true)
        weights = weights.reshape(batch, kv_heads, rows, total) if heads != kv_heads
        output = mx.matmul(weights, v)
        heads == kv_heads ? output : output.reshape(batch, heads, length, dim)
      end
    end
  end
end

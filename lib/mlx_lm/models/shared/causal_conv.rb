# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      def self.depthwise_conv(dim, kernel_size, bias: false)
        MLX::NN::Conv1d.new(dim, dim, kernel_size, groups: dim, bias: bias)
      end

      # Preserve only the last kernel_size - 1 inputs for each sequence. With
      # right padding, the last valid token can be different in every row.
      def self.causal_conv(x, conv, cache, slot, mask: nil)
        mx = MLX::Core
        b, length, dim = x.shape
        keep = conv.weight.shape[1] - 1
        x = mx.where(mx.expand_dims(mask, -1), x, 0) if mask
        previous = cache&.[](slot) || mx.zeros([b, keep, dim], x.dtype)
        padded = mx.concatenate([previous, x], 1)
        if cache
          cache[slot] = if keep.zero?
            previous
          elsif cache.lengths
            ends = mx.clip(cache.lengths, 0, length)
            positions = mx.expand_dims(ends, 1) + mx.arange(keep)
            mx.take_along_axis(padded, mx.expand_dims(positions, -1), 1)
          else
            mx.contiguous(padded[:all, -keep.., :all])
          end
        end
        conv.call(padded)
      end
    end
  end
end

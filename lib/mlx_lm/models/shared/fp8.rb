# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # Some checkpoints use a scalar or a scale per row. The original
      # DeepSeek FP8 format has one inverse scale per 128 x 128 tile.
      def self.dequantize_fp8(weight, scale)
        mx = MLX::Core
        weight = mx.from_fp8(weight, dtype: mx.bfloat16)
        if scale.ndim <= weight.ndim && scale.shape.reverse.zip(weight.shape.reverse).all? { |s, w| s == 1 || s == w }
          return (weight * scale).astype(mx.bfloat16)
        end

        rows, cols = weight.shape
        block = 128
        weight = mx.pad(weight, [[0, -rows % block], [0, -cols % block]])
        height, width = weight.shape
        tiled = weight.reshape(height / block, block, width / block, block)
        scaled = tiled * mx.expand_dims(scale, [1, 3])
        scaled.reshape(height, width)[0...rows, 0...cols].astype(mx.bfloat16)
      end

      def self.dequantize_fp8_weights(weights)
        result = weights.dup
        weights.each do |key, scale|
          next unless key.end_with?("weight_scale_inv")

          name = key.delete_suffix("_scale_inv")
          result[name] = dequantize_fp8(weights.fetch(name), scale)
          result.delete(key)
        end
        result
      end
    end
  end
end

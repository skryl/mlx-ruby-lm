# frozen_string_literal: true

require_relative "lora"

module MlxLm
  module Tuner
    module Magnitude
      private

      def row_norm(values)
        mx = MLX::Core
        v = values.astype(mx.float32)
        mx.sqrt(mx.maximum(mx.sum(v * v, -1), 1e-12))
      end

      def normalized(weight)
        weight * (m / row_norm(weight)).astype(weight.dtype).reshape(-1, 1)
      end
    end

    class DoRALinear < LoRALinear
      include Magnitude

      def initialize(...)
        super
        set_linear(linear)
      end

      def set_linear(layer)
        self.linear = layer
        self.m = row_norm(Quantize.dequantized_weight(layer))
      end

      def call(x)
        mx = MLX::Core
        weight = Quantize.dequantized_weight(linear)
        y = mx.matmul(x, weight.T) + delta(x)
        denominator = mx.stop_gradient(row_norm(unscaled_weight(weight)))
        output = (m / denominator).astype(x.dtype) * y
        linear["bias"] ? output + linear.bias : output
      end

      private

      alias unscaled_weight adapted_weight

      def adapted_weight(weight)
        normalized(super)
      end
    end

    class DoRAEmbedding < LoRAEmbedding
      include Magnitude

      def initialize(...)
        super
        set_embedding(embedding)
      end

      def set_embedding(layer)
        self.embedding = layer
        self.m = row_norm(Quantize.dequantized_weight(layer))
      end

      def call(x)
        mx = MLX::Core
        y = embedding.call(x)
        z = delta(x)
        denominator = mx.stop_gradient(row_norm(y + z))
        factor = (mx.take(m, x, 0) / denominator).astype(y.dtype)
        (y + dropout.call(z).astype(y.dtype)) * mx.expand_dims(factor, -1)
      end

      def as_linear(x)
        weight = unscaled_weight(Quantize.dequantized_weight(embedding))
        denominator = MLX::Core.stop_gradient(row_norm(weight))
        super * (m / denominator).astype(x.dtype)
      end

      private

      alias unscaled_weight adapted_weight

      def adapted_weight(weight)
        normalized(super)
      end
    end
  end
end

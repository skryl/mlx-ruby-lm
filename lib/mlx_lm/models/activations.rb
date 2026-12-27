# frozen_string_literal: true

module MlxLm
  module Models
    module Activations
      COMPILE_DISABLED = ENV.key?("MLX_DISABLE_COMPILE")
      private_constant :COMPILE_DISABLED

      module_function

      # Fusing on CPU would require a working JIT toolchain on the host.
      def compile_on_gpu?
        !COMPILE_DISABLED && MLX::Core.default_device.type == :gpu
      end

      def swiglu(gate, x)
        return MLX::NN.silu(gate) * x unless compile_on_gpu?

        # Inputs and output are flat tensors, so we can skip PyTree traversal
        # and use the same shapeless trace for prefill, decode and MoE gates.
        @swiglu ||= MLX::Core.native_compile(->(g, v) { MLX::NN.silu(g) * v }, nil, nil, true)
        @swiglu.call(gate, x)
      end

      def precise_swiglu(h, gate, x)
        mx = MLX::Core
        swiglu(gate.astype(mx.float32), x.astype(mx.float32)).astype(h.dtype)
      end

      def swiglu_oai(gate, x, alpha: 1.702, limit: 7.0)
        mx = MLX::Core
        gate = mx.minimum(gate, limit)
        x = mx.clip(x, -limit, limit)
        (x + 1.0) * (gate * mx.sigmoid(gate * alpha))
      end

      class SwigluOAI < MLX::NN::Module
        def initialize(alpha: 1.702, limit: 7.0)
          super()
          @alpha = alpha
          @limit = limit
        end

        def call(x, gate)
          Activations.swiglu_oai(gate, x, alpha: @alpha, limit: @limit)
        end
      end

      def xielu(x, alpha_p, alpha_n, beta, eps)
        if compile_on_gpu? && [alpha_p, alpha_n, beta, eps].all? { |a| a.is_a?(MLX::Core::Array) }
          @xielu ||= MLX::Core.native_compile(method(:xielu_ops), nil, nil, true)
          return @xielu.call(x, alpha_p, alpha_n, beta, eps)
        end

        xielu_ops(x, alpha_p, alpha_n, beta, eps)
      end

      def xielu_ops(x, alpha_p, alpha_n, beta, eps)
        mx = MLX::Core
        alpha_p = MLX::NN.softplus(alpha_p)
        alpha_n = beta + MLX::NN.softplus(alpha_n)

        linear = beta * x
        mx.where(
          mx.greater(x, 0.0),
          alpha_p * mx.square(x) + linear,
          (mx.expm1(mx.minimum(x, eps)) - x) * alpha_n + linear
        )
      end
      private_class_method :xielu_ops

      class XieLU < MLX::NN::Module
        def initialize(
          alpha_p_init: 0.8,
          alpha_n_init: 0.8,
          beta: 0.5,
          eps: -1e-6
        )
          super()
          mx = MLX::Core
          alpha_p_tensor = mx.array(alpha_p_init)
          alpha_n_tensor = mx.array(alpha_n_init - beta)

          self.alpha_p = mx.log(mx.exp(alpha_p_tensor) - 1.0)
          self.alpha_n = mx.log(mx.exp(alpha_n_tensor) - 1.0)
          self.beta = mx.array(beta)
          self.eps = mx.array(eps)
        end

        def call(x)
          Activations.xielu(x, alpha_p, alpha_n, beta, eps)
        end
      end
    end
  end
end

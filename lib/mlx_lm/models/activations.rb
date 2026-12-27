# frozen_string_literal: true

require_relative "shared/gpu_trace_cache"

module MlxLm
  module Models
    module Activations
      TRACES = Shared::GPUTraceCache.new
      private_constant :TRACES

      module_function

      def swiglu(gate, x)
        generation = Shared::GPUTraceCache.key(gate)
        return MLX::NN.silu(gate) * x unless generation && Shared::GPUTraceCache.key(x) == generation

        # Inputs and output are flat tensors, so we can skip PyTree traversal
        # and use the same shapeless trace for prefill, decode and MoE gates.
        graph = TRACES.fetch(generation, :swiglu) do
          MLX::Core.native_compile(->(g, v) { MLX::NN.silu(g) * v }, nil, nil, true)
        end
        graph.call(gate, x)
      end

      def precise_swiglu(h, gate, x)
        mx = MLX::Core
        swiglu(gate.astype(mx.float32), x.astype(mx.float32)).astype(h.dtype)
      end

      def softcap(logits, cap)
        if cap.is_a?(Numeric) && (generation = Shared::GPUTraceCache.key(logits))
          graph = TRACES.fetch(generation, [:softcap, cap]) { softcap_graph(cap) }
          return graph.call(logits)
        end

        MLX::Core.tanh(logits / cap) * cap
      end

      # Capture only the numeric limit. The same trace accepts changing
      # batches, prompt lengths, attention scores and vocabulary sizes.
      def softcap_graph(cap)
        MLX::Core.native_compile(->(logits) { MLX::Core.tanh(logits / cap) * cap }, nil, nil, true)
      end
      private_class_method :softcap_graph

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
        generation = Shared::GPUTraceCache.key(x)
        if generation && [alpha_p, alpha_n, beta, eps].all? { |a| Shared::GPUTraceCache.key(a) == generation }
          graph = TRACES.fetch(generation, :xielu) do
            MLX::Core.native_compile(method(:xielu_ops), nil, nil, true)
          end
          return graph.call(x, alpha_p, alpha_n, beta, eps)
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

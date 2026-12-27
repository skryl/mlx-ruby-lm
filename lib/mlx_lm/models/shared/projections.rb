# frozen_string_literal: true

require_relative "../activations"

module MlxLm
  module Models
    module Shared
      # Reuse MLX traces across layers without capturing a model or any of its
      # parameters. A new set of weights, including quantization metadata, is
      # supplied on each invocation.
      class Projections
        HEAD_AXES = [0, 2, 1, 3].freeze

        class << self
          def gated_mlp(x, gate, up, down)
            if Activations.compile_on_gpu? && x.ndim == 3
              graph = graph_for(gate, up, down)
              return graph.call(x, gate, up, down) if graph
            end

            down.call(Activations.swiglu(gate.call(x), up.call(x)))
          end

          def project_heads(x, q, k, v, heads, kv_heads, head_dim, q_norm, k_norm)
            if q_norm || k_norm
              return unless standard?(q_norm, MLX::NN::RMSNorm) && standard?(k_norm, MLX::NN::RMSNorm)
              return unless (eps = q_norm.eps) == k_norm.eps
            end
            graph_for(q, k, v, heads, kv_heads, head_dim, eps)&.call(x, q, k, v, q_norm, k_norm)
          end

          private

          def graph_for(a, b, c, heads = nil, kv_heads = nil, head_dim = nil, eps = nil)
            if a.instance_of?(MLX::NN::QuantizedLinear)
              group_size = a.group_size
              bits = a.bits
              return unless affine?(a, group_size, bits) && affine?(b, group_size, bits) && affine?(c, group_size, bits)
            elsif !(dense?(a) && dense?(b) && dense?(c))
              return
            end

            @graphs ||= {}
            key = [group_size, bits, heads, kv_heads, head_dim, eps]
            @graphs[key] ||= new(*key)
          end

          # Adapters, sharded layers, custom projection hooks and bias terms
          # retain the ordinary layer call path, even after a warm cache hit.
          def standard?(layer, klass)
            layer.instance_of?(klass) && layer.method(:call).owner == klass
          end

          def dense?(layer)
            standard?(layer, MLX::NN::Linear) && !layer.state.key?("bias")
          end

          def affine?(layer, group_size, bits)
            standard?(layer, MLX::NN::QuantizedLinear) && !layer.state.key?("bias") &&
              layer.mode == "affine" && layer.group_size == group_size && layer.bits == bits
          end
        end

        def initialize(group_size, bits, heads, kv_heads, head_dim, eps)
          @group_size = group_size
          @bits = bits
          @heads = heads
          @kv_heads = kv_heads
          @head_dim = head_dim
          @eps = eps
        end

        def call(x, a, b, c, q_norm = nil, k_norm = nil)
          params = if @group_size
            [a.weight, a.scales, a.biases, b.weight, b.scales, b.biases, c.weight, c.scales, c.biases]
          else
            [a.weight, b.weight, c.weight]
          end
          params.push(q_norm.weight, k_norm.weight) if @eps
          compiled(x).call(x, *params)
        end

        private

        # Retain one prompt size alongside the single-token graph. Prompt
        # lengths can vary arbitrarily, and a separate static trace for every
        # length would grow without bound. Each trace still specializes on
        # dtype, weight shapes and stream. Transforms retrace the Ruby graph.
        def compiled(x)
          batch, length, = x.shape
          return @decode ||= MLX::Core.native_compile(method(:trace)) if batch == 1 && length == 1

          if @batch != batch || @length != length
            @prefill = MLX::Core.native_compile(method(:trace))
            @batch = batch
            @length = length
          end
          @prefill
        end

        def trace(x, *params)
          q_weight, k_weight = params.pop(2) if @eps
          a, b, c = params.each_slice(@group_size ? 3 : 1).to_a
          return linear(MLX::NN.silu(linear(x, *a)) * linear(x, *b), *c) unless @heads

          mx = MLX::Core
          batch, length, = x.shape
          q = mx.reshape(linear(x, *a), [batch, length, @heads, @head_dim])
          k = mx.reshape(linear(x, *b), [batch, length, @kv_heads, @head_dim])
          v = mx.reshape(linear(x, *c), [batch, length, @kv_heads, @head_dim])
          q = mx.rms_norm(q, q_weight, @eps) if @eps
          k = mx.rms_norm(k, k_weight, @eps) if @eps
          [mx.transpose(q, HEAD_AXES), mx.transpose(k, HEAD_AXES), mx.transpose(v, HEAD_AXES)]
        end

        def linear(x, weight, scales = nil, biases = nil)
          return MLX::Core.matmul(x, weight.T) unless @group_size

          MLX::Core.quantized_matmul(x, weight, scales, biases, true, @group_size, @bits, "affine")
        end
      end
    end
  end
end

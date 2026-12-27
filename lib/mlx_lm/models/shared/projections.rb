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
        TRACES = GPUTraceCache.new
        private_constant :TRACES

        class << self
          def gated_mlp(x, gate, up, down)
            if (generation = GPUTraceCache.key(x)) && x.ndim == 3
              graph = graph_for(generation, gate, up, down)
              return graph.mlp(x, gate, up, down) if graph
            end

            down.call(Activations.swiglu(gate.call(x), up.call(x)))
          end

          def standard_rotation?(rotation)
            standard?(rotation, MLX::NN::RoPE) && rotation.respond_to?(:freqs) && rotation.freqs.nil?
          end

          # Without an output layer this returns Q, K and V for a cache or
          # custom attention rule. Ordinary cache-free attention can include
          # SDPA and the output projection in the same trace.
          def project_heads(x, q, k, v, heads, kv_heads, head_dim, q_norm, k_norm,
                            generation:, rotation: nil, offset: 0, output: nil, scale: nil, causal: false)
            if q_norm || k_norm
              return unless standard?(q_norm, MLX::NN::RMSNorm) && standard?(k_norm, MLX::NN::RMSNorm)
              return unless (eps = q_norm.eps) == k_norm.eps
            end
            rotary = [rotation.dims, rotation.traditional, rotation.base, rotation.scale] if rotation
            graph = graph_for(
              generation, q, k, v, output, heads: heads, kv_heads: kv_heads, head_dim: head_dim,
              eps: eps, rotary: rotary, scale: scale, causal: causal
            )
            graph&.call(x, q, k, v, q_norm, k_norm, offset, output)
          end

          private

          def graph_for(generation, a, b, c, output = nil, heads: nil, kv_heads: nil, head_dim: nil,
                        eps: nil, rotary: nil, scale: nil, causal: false)
            if a.instance_of?(MLX::NN::QuantizedLinear)
              group_size = a.group_size
              bits = a.bits
              return unless affine?(a, group_size, bits) && affine?(b, group_size, bits) && affine?(c, group_size, bits)
              return if output && !affine?(output, group_size, bits)
            elsif !(dense?(a) && dense?(b) && dense?(c) && (!output || dense?(output)))
              return
            end

            return TRACES.fetch(generation, :dense_mlp) { new(nil, nil) } unless heads || group_size

            key = heads ? [group_size, bits, heads, kv_heads, head_dim, eps, rotary, scale, causal] : [group_size, bits]
            TRACES.fetch(generation, key) { new(*key) }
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

        def initialize(group_size, bits, heads = nil, kv_heads = nil, head_dim = nil,
                       eps = nil, rotary = nil, scale = nil, causal = false)
          @group_size = group_size
          @bits = bits
          @heads = heads
          @kv_heads = kv_heads
          @head_dim = head_dim
          @eps = eps
          @rotary = rotary
          @scale = scale
          @mask = "causal" if causal
        end

        def mlp(x, gate, up, down)
          fn = compiled(x)
          return fn.call(x, gate.weight, up.weight, down.weight) unless @group_size

          fn.call(x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                  down.weight, down.scales, down.biases)
        end

        def call(x, a, b, c, q_norm, k_norm, offset, output)
          params = attention_parameters(a, b, c, q_norm, k_norm, offset, output)
          compiled(x).call(x, *params)
        end

        private

        def attention_parameters(a, b, c, q_norm, k_norm, offset, output)
          params = if @group_size
            [a.weight, a.scales, a.biases, b.weight, b.scales, b.biases, c.weight, c.scales, c.biases]
          else
            [a.weight, b.weight, c.weight]
          end
          params.push(q_norm.weight, k_norm.weight) if @eps
          if output
            params << output.weight
            params.push(output.scales, output.biases) if @group_size
          elsif @rotary
            params << position(offset)
          end
          params
        end

        # All layers at a decode step share a scalar position. Keep only the
        # last integer, and always pass a batched position tensor through.
        def position(offset)
          return offset if offset.is_a?(MLX::Core::Array)

          last = @position
          return last.last if last && last.first == offset

          value = MLX::Core.array(offset, dtype: MLX::Core.int32)
          @position = [offset, value]
          value
        end

        # Retain one prompt size alongside the single-token graph. Prompt
        # lengths can vary arbitrarily, and a separate static trace for every
        # length would grow without bound. Each trace still specializes on
        # dtype, weight shapes and stream. Transforms retrace the Ruby graph.
        def compiled(x)
          batch = x.shape_at(0)
          length = x.shape_at(1)
          return @decode ||= MLX::Core.native_compile(method(:trace)) if batch == 1 && length == 1

          if @batch != batch || @length != length
            @prefill = MLX::Core.native_compile(method(:trace))
            @batch = batch
            @length = length
          end
          @prefill
        end

        def trace(x, *params)
          if @scale
            output = params.pop(@group_size ? 3 : 1)
            offset = 0
          elsif @rotary
            offset = params.pop
          end
          q_weight, k_weight = params.pop(2) if @eps
          a, b, c = params.each_slice(@group_size ? 3 : 1).to_a
          return gated(x, a, b, c) unless @heads

          mx = MLX::Core
          batch, length, = x.shape
          q = mx.reshape(linear(x, *a), [batch, length, @heads, @head_dim])
          k = mx.reshape(linear(x, *b), [batch, length, @kv_heads, @head_dim])
          v = mx.reshape(linear(x, *c), [batch, length, @kv_heads, @head_dim])
          q = mx.rms_norm(q, q_weight, @eps) if @eps
          k = mx.rms_norm(k, k_weight, @eps) if @eps
          q = mx.transpose(q, HEAD_AXES)
          k = mx.transpose(k, HEAD_AXES)
          v = mx.transpose(v, HEAD_AXES)
          if @rotary
            q = mx.rope(q, *@rotary, offset)
            k = mx.rope(k, *@rotary, offset)
          end
          return [q, k, v] unless output

          out = Models.scaled_dot_product_attention(q, k, v, scale: @scale, mask: @mask)
          output_projection(out, batch, length, output)
        end

        def output_projection(out, batch, length, output)
          mx = MLX::Core
          out = mx.transpose(out, HEAD_AXES) unless length == 1
          linear(mx.reshape(out, [batch, length, @heads * @head_dim]), *output)
        end

        def gated(x, gate, up, down)
          linear(MLX::NN.silu(linear(x, *gate)) * linear(x, *up), *down)
        end

        def linear(x, weight, scales = nil, biases = nil)
          return MLX::Core.matmul(x, weight.T) unless @group_size

          MLX::Core.quantized_matmul(x, weight, scales, biases, true, @group_size, @bits, "affine")
        end
      end
    end
  end
end

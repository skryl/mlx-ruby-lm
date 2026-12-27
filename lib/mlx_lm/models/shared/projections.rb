# frozen_string_literal: true

require_relative "../activations"
require_relative "layer_readers"

module MlxLm
  module Models
    module Shared
      # Reuse MLX traces across layers without capturing a model or any of its
      # parameters. A new set of weights, including quantization metadata, is
      # supplied on each invocation.
      class Projections
        HEAD_AXES = [0, 2, 1, 3].freeze
        TRACES = GPUTraceCache.new
        FUSED_REPLAY = MLX::Core::Fast.respond_to?(:compile_graph) &&
          MLX::Core::Fast.method(:compile_graph).parameters.include?([:key, :fuse])
        private_constant :TRACES, :FUSED_REPLAY

        class << self
          def gated_mlp(x, gate, up, down)
            if (generation = GPUTraceCache.key(x)) && x.ndim == 3
              graph = graph_for(generation, gate, up, down)
              return graph.mlp(x, gate, up, down) if graph
            end

            down.call(Activations.swiglu(gate.call(x), up.call(x)))
          end

          def standard_rotation?(rotation)
            standard?(rotation, MLX::NN::RoPE) && GPUTraceCache.original_call?(MLX::NN::RoPE) &&
              rotation.respond_to?(:freqs) && rotation.freqs.nil?
          end

          # Without an output layer this returns Q, K and V for a cache or
          # custom attention rule. Ordinary cache-free attention can include
          # SDPA and the output projection in the same trace.
          def project_heads(x, q, k, v, heads, kv_heads, head_dim, q_norm, k_norm,
                            generation:, rotation: nil, offset: 0, output: nil, scale: nil, causal: false)
            if q_norm || k_norm
              return unless standard?(q_norm, MLX::NN::RMSNorm) && standard?(k_norm, MLX::NN::RMSNorm)
              return unless GPUTraceCache.original_call?(MLX::NN::RMSNorm)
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
            end
            return unless compatible_group?(a, b, c, group_size, bits)
            return if output && !projection?(output, group_size, bits)
            bias = a.state.key?("bias")
            output_bias = output && output.state.key?("bias")

            return TRACES.fetch(generation, :dense_mlp) { new(nil, nil) } unless heads || group_size || bias

            key = [group_size, bits, bias]
            key.push(heads, kv_heads, head_dim, eps, rotary, output_bias, scale, causal) if heads
            TRACES.fetch(generation, key) { new(*key) }
          end

          # Adapters, sharded layers, custom hooks and mixed bias layouts
          # retain the ordinary layer call path, even after a warm cache hit.
          def standard?(layer, klass)
            layer.instance_of?(klass) && layer.method(:call).owner == klass
          end

          def compatible_group?(a, b, c, group_size, bits)
            return false unless GPUTraceCache.original_call?(group_size ? MLX::NN::QuantizedLinear : MLX::NN::Linear)
            return false unless projection?(a, group_size, bits) && projection?(b, group_size, bits) &&
              projection?(c, group_size, bits)

            bias = a.state.key?("bias")
            b.state.key?("bias") == bias && c.state.key?("bias") == bias
          end

          def projection?(layer, group_size, bits)
            return standard?(layer, MLX::NN::Linear) unless group_size

            standard?(layer, MLX::NN::QuantizedLinear) &&
              layer.mode == "affine" && layer.group_size == group_size && layer.bits == bits
          end
        end

        def initialize(group_size, bits, bias = false, heads = nil, kv_heads = nil, head_dim = nil,
                       eps = nil, rotary = nil, output_bias = false, scale = nil, causal = false)
          @group_size = group_size
          @bits = bits
          @bias = bias
          @output_bias = output_bias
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
          if @bias
            params = []
            append_group(params, gate, up, down, true)
            return fn.call(x, *params)
          end
          return fn.call(x, gate.weight, up.weight, down.weight) unless @group_size

          fn.call(x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                  down.weight, down.scales, down.biases)
        end

        def call(x, a, b, c, q_norm, k_norm, offset, output)
          params = attention_parameters(a, b, c, q_norm, k_norm, offset, output)
          compiled(x).call(x, *params)
        end

        private

        # Quantization offsets ("biases") and an additive output bias
        # ("bias") are separate live tensors.
        def append_projection(params, layer, bias)
          params << layer.weight
          params.push(layer.scales, layer.biases) if @group_size
          params << layer.bias if bias
        end

        def append_group(params, a, b, c, bias)
          append_projection(params, a, bias)
          append_projection(params, b, bias)
          append_projection(params, c, bias)
        end

        def stride(bias)
          (@group_size ? 3 : 1) + (bias ? 1 : 0)
        end

        def attention_parameters(a, b, c, q_norm, k_norm, offset, output)
          params = []
          append_group(params, a, b, c, @bias)
          params.push(q_norm.weight, k_norm.weight) if @eps
          if output
            append_projection(params, output, @output_bias)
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

        # Replay only the pure projections on either side of a live cache.
        # A recording failure retries this segment alone, never the KV write.
        def cached_projection(x, input, params)
          if FUSED_REPLAY && !@replay_failed && x.shape_at(0) == 1 && x.shape_at(1) == 1
            begin
              @replay ||= MLX::Core::Fast.compile_graph(method(:trace), fuse: true)
              return @replay.call(x, input, *params)
            rescue RuntimeError => error
              raise unless error.message.start_with?("[compile_graph]")

              @replay = nil
              @replay_failed = true
            end
          end
          compiled(x).call(x, input, *params)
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

        def trace(x, *params, cache: nil)
          if @scale
            output = params.pop(stride(@output_bias))
            offset = 0
          elsif @rotary
            offset = params.pop
          end
          q_weight, k_weight = params.pop(2) if @eps
          a, b, c = params.each_slice(stride(@bias)).to_a
          return gated(x, a, b, c) unless @heads

          mx = MLX::Core
          batch, length, = x.shape
          if b
            q, k, v = linear(x, a), linear(x, b), linear(x, c)
          elsif @rotary && !@eps && !output && batch == 1 && length == 1
            # Packed Q and K are adjacent and use the same position. With
            # one token and no per-head normalization, rotate them together
            # and split the result into views for attention and the KV cache.
            heads = @heads + @kv_heads
            qk, v = mx.split(linear(x, a), [heads * @head_dim], -1)
            qk = mx.rope(mx.reshape(qk, [1, heads, 1, @head_dim]), *@rotary, offset)
            q, k = mx.split(qk, [@heads], 1)
            return [q, k, mx.reshape(v, [1, @kv_heads, 1, @head_dim])]
          else
            ends = [@heads * @head_dim, (@heads + @kv_heads) * @head_dim]
            q, k, v = mx.split(linear(x, a), ends, -1)
          end
          q = mx.reshape(q, [batch, length, @heads, @head_dim])
          k = mx.reshape(k, [batch, length, @kv_heads, @head_dim])
          v = mx.reshape(v, [batch, length, @kv_heads, @head_dim])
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

          out = Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: @mask)
          output_projection(out, batch, length, output)
        end

        def output_projection(out, batch, length, output)
          mx = MLX::Core
          out = mx.transpose(out, HEAD_AXES) unless length == 1
          linear(mx.reshape(out, [batch, length, @heads * @head_dim]), output)
        end

        def gated(x, gate, up, down)
          if up
            linear(MLX::NN.silu(linear(x, gate)) * linear(x, up), down)
          else
            left, right = MLX::Core.split(linear(x, gate), 2, -1)
            linear(MLX::NN.silu(left) * right, down)
          end
        end

        def linear(x, params)
          mx = MLX::Core
          unless @group_size
            weight, bias = params
            return bias ? mx.addmm(bias, x, weight.T) : mx.matmul(x, weight.T)
          end

          weight, scales, biases, bias = params
          output = mx.quantized_matmul(x, weight, scales, biases, true, @group_size, @bits, "affine")
          bias ? mx.add(output, bias) : output
        end
      end
    end
  end
end

# frozen_string_literal: true

require_relative "trace_cache"

module MlxLm
  module Models
    module Shared
      # Below this width dispatch costs can outweigh the savings, especially
      # when a half-precision input needs to be promoted for accumulation.
      MIN_DECODE_CHANNELS = 1024
      CONV_TRACES = TraceCache.new
      private_constant :MIN_DECODE_CHANNELS, :CONV_TRACES

      def self.depthwise_conv(dim, kernel_size, bias: false)
        MLX::NN::Conv1d.new(dim, dim, kernel_size, groups: dim, bias: bias)
      end

      # Preserve only the last kernel_size - 1 inputs for each sequence. With
      # right padding, the last valid token can be different in every row.
      def self.causal_conv(x, conv, cache, slot, mask: nil)
        mx = MLX::Core
        b, length, dim = x.shape
        weight = conv.weight
        keep = weight.shape[1] - 1
        x = mx.where(mx.expand_dims(mask, -1), x, 0) if mask
        previous = cache&.[](slot) || mx.zeros([b, keep, dim], x.dtype)
        if length == 1 && dim >= MIN_DECODE_CHANNELS && keep.positive? && cache && !cache.lengths &&
            (step = decode_depthwise(x, previous, conv, weight, keep))
          out, cache[slot] = step
          return out
        end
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

      def self.decode_depthwise(x, previous, conv, weight, keep)
        mx = MLX::Core
        return unless mx::Fast.respond_to?(:compile_graph) && mx.default_device.type == :cpu
        return unless conv.instance_of?(MLX::NN::Conv1d) && conv.method(:call).owner == MLX::NN::Conv1d
        return unless defined?(Inference) && Inference.original_forward?(MLX::NN::Conv1d)
        return unless conv.stride == 1 && conv.padding == 0 && conv.dilation == 1
        return unless (generation = mx.compile_key(x))

        params = [previous, weight]
        params << conv.bias if conv.state.key?("bias")
        return unless params.all? { |input| mx.compile_key(input) == generation }

        channels = x.shape_at(-1)
        return unless conv.groups == channels && weight.ndim == 3
        return unless weight.shape_at(0) == channels && weight.shape_at(2) == 1
        return unless previous.shape == [x.shape_at(0), keep, channels]
        dtype = x.dtype
        return unless dtype == weight.dtype && previous.dtype == dtype
        return unless dtype == mx.float32 || dtype == mx.float16 || dtype == mx.bfloat16

        key = [channels, keep, params.length]
        graph = CONV_TRACES.fetch(generation, key) { mx::Fast.compile_graph(method(:depthwise_step)) }
        graph.call(x, *params)
      end
      private_class_method :decode_depthwise

      # A single token completes exactly one window per channel. Accumulate
      # in float32 like Conv1d, then cast the output before adding the bias.
      def self.depthwise_step(x, previous, weight, bias = nil)
        mx = MLX::Core
        padded = mx.concatenate([previous, x], 1)
        kernel = weight.transpose([2, 1, 0]).astype(mx.float32)
        out = (padded.astype(mx.float32) * kernel).sum(axis: 1, keepdims: true).astype(x.dtype)
        out = out + bias if bias
        [out, mx.contiguous(padded[:all, 1.., :all])]
      end
      private_class_method :depthwise_step
    end
  end
end

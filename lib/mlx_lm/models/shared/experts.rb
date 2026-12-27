# frozen_string_literal: true

require_relative "../switch_layers"

module MlxLm
  module Models
    module Shared
      module Experts
        TRACES = GPUTraceCache.new
        private_constant :TRACES

        module_function

        # Bias and group filtering only affect selection. Weights come from
        # the original scores, including when a correction bias is negative.
        def select(scores, k, bias: nil, n_group: 1, topk_group: 1,
                   mask_value: -Float::INFINITY, normalize: false, epsilon: 1e-20)
          if (generation = GPUTraceCache.key(scores)) && (bias.nil? || bias.is_a?(MLX::Core::Array)) &&
              mask_value.is_a?(Numeric) && epsilon.is_a?(Numeric)
            key = [k, n_group, topk_group, mask_value, !!normalize, epsilon]
            traces = TRACES.fetch(generation, key) { selection_traces(key) }
            graph = traces.compiled(scores)
            return bias ? graph.call(scores, bias) : graph.call(scores)
          end

          select_scores(scores, bias, k, n_group, topk_group, mask_value, normalize, epsilon)
        end

        # Capture only the routing configuration. The score and bias tensors
        # must stay live when users replace weights between calls.
        def selection_traces(config)
          SwitchLayers::RoutingTraces.new(->(scores, bias = nil) { select_scores(scores, bias, *config) })
        end
        private_class_method :selection_traces

        def select_scores(scores, bias, k, n_group, topk_group, mask_value, normalize, epsilon)
          mx = MLX::Core
          selection = bias ? scores + bias : scores
          drop = n_group - topk_group
          if drop.positive?
            grouped = selection.reshape(*scores.shape[0...-1], n_group, -1)
            totals = mx.topk(grouped, 2, -1).sum(axis: -1, keepdims: true)
            groups = mx.argpartition(totals, drop - 1, -2)[:ellipsis, 0...drop, :all]
            masked = mx.put_along_axis(grouped, mx.stop_gradient(groups), mx.array(mask_value, scores.dtype), -2)
            selection = masked.reshape(selection.shape)
          end
          indices = mx.stop_gradient(mx.argpartition(-selection, k - 1, -1)[:ellipsis, 0...k])
          values = mx.take_along_axis(scores, indices, -1)
          values = values / (values.sum(axis: -1, keepdims: true) + epsilon) if normalize
          [indices, values]
        end
        private_class_method :select_scores

        def stack!(weights, prefix, count, source: "experts", target: "switch_mlp",
                   projections: %w[gate_proj up_proj down_proj], suffixes: %w[weight scales biases])
          projections.each do |projection, destination|
            destination ||= projection
            suffixes.each do |suffix|
              leaf = "#{projection}.#{suffix}"
              next unless weights.key?("#{prefix}.#{source}.0.#{leaf}")

              tensors = Array.new(count) { |i| weights.delete("#{prefix}.#{source}.#{i}.#{leaf}") }
              weights["#{prefix}.#{target}.#{destination}.#{suffix}"] = MLX::Core.stack(tensors)
            end
          end
          weights
        end
      end
    end
  end
end

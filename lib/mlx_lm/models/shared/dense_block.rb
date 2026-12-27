# frozen_string_literal: true

require_relative "dense_attention"
require_relative "projection_rows"

module MlxLm
  module Models
    module Shared
      # Pre-norm decoder with grouped-query attention and a gated SiLU MLP.
      # Supply each parameter on every call. Only the layer settings and
      # graph are shared between blocks.
      class DenseBlock < Projections
        TRACES = GPUTraceCache.new
        private_constant :TRACES

        # Cache the argument layout of a stock decoder between single-token
        # calls. Positions and KV buffers belong to the caller and are never
        # captured. Validate the module tree and live parameters before reuse.
        class DecodePlan
          def initialize(block, generation, graph, before, after)
            @owner = block
            @generation = generation
            @graph = graph
            @before = before
            @after = after
          end

          def install(parts, projections, rows)
            return if parts.any?(&:training)

            @classes = parts.map(&:class).uniq
            dependencies = parts + parts.map(&:state) + @before + @after
            rows&.each { |group| dependencies.concat(group.slices) }
            projections.each do |layer|
              dependencies << layer.mode if layer.instance_of?(MLX::NN::QuantizedLinear)
            end
            # The owner's own instance variables are included in the guard.
            @owner.instance_variable_set(:@_decode_plan, self)
            @guard = MLX::Core.capture_guard(dependencies)
            @owner.instance_variable_set(:@_decode_plan, nil) unless @guard
          end

          def current?(owner, generation)
            @owner.equal?(owner) && @generation == generation && @guard&.unchanged? &&
              @classes.all? { |klass| Inference.original_forward?(klass) }
          end

          def call(x, cache)
            @graph.decode(x, nil, cache, @before, @after)
          end
        end
        private_constant :DecodePlan

        class << self
          def call(block, x, attention_class, mlp_class, mask, cache)
            generation = GPUTraceCache.key(x)
            eligible = generation && x.ndim == 3 && (mask.nil? || "causal" == mask) &&
              (cache.nil? || (cache.instance_of?(KVCache) && cache.singleton_methods.empty?))
            decode = eligible && cache && mask.nil? && x.shape_at(0) == 1 && x.shape_at(1) == 1 &&
              !block.training && !block.frozen?
            if (plan = block.instance_variable_get(:@_decode_plan))
              return plan.call(x, cache) if decode && plan.current?(block, generation)

              block.instance_variable_set(:@_decode_plan, nil) unless block.frozen?
            end
            if eligible
              result = apply(generation, block, x, attention_class, mlp_class, mask, cache, decode)
              return result if result
            end

            h = x + block.self_attn.call(block.input_layernorm.call(x), mask: mask, cache: cache)
            h + block.mlp.call(block.post_attention_layernorm.call(h))
          end

          private

          def apply(generation, block, x, attention_class, mlp_class, mask, cache, decode)
            attention = block.self_attn
            return unless attention.instance_of?(attention_class) && attention.method(:call).owner == DenseAttention
            mlp = block.mlp
            return unless standard?(mlp, mlp_class)
            return unless GPUTraceCache.original_call?(attention_class) && GPUTraceCache.original_call?(mlp_class)

            first = block.input_layernorm
            second = block.post_attention_layernorm
            return unless standard?(first, MLX::NN::RMSNorm) && standard?(second, MLX::NN::RMSNorm)
            return unless GPUTraceCache.original_call?(MLX::NN::RMSNorm)
            return unless first.eps == second.eps

            rotation = attention.rope
            return unless standard_rotation?(rotation)
            if attention.normalize_qk
              q_norm = attention.q_norm
              k_norm = attention.k_norm
              return unless standard?(q_norm, MLX::NN::RMSNorm) && standard?(k_norm, MLX::NN::RMSNorm)
              return unless (eps = q_norm.eps) == k_norm.eps
            end

            layers = [attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj,
                      mlp.gate_proj, mlp.up_proj, mlp.down_proj]
            q, k, v, output, gate, up, down = layers
            if q.instance_of?(MLX::NN::QuantizedLinear)
              group = q.group_size
              bits = q.bits
            end
            return unless compatible_group?(q, k, v, group, bits) && projection?(output, group, bits)
            return unless compatible_group?(gate, up, down, group, bits)

            cache_mode = fresh_prompt?(cache, x) ? :prefill : :append if cache
            if decode && (qkv = ProjectionRows.find(q, k, v)) &&
                (gate_up = ProjectionRows.find(gate, up))
              rows = [qkv, gate_up]
              cache_mode = :packed
            end
            rotary = [rotation.dims, rotation.traditional, rotation.base, rotation.scale]
            key = [group, bits, q.state.key?("bias"), attention.n_heads, attention.n_kv_heads, attention.head_dim,
                   eps, rotary, output.state.key?("bias"), attention.scale, cache_mode != :append && !mask.nil?,
                   first.eps, gate.state.key?("bias"), cache_mode]
            graph = TRACES.fetch(generation, key) { new(*key) }
            if cache_mode == :append || rows
              before, after = graph.arguments(first, second, q_norm, k_norm, layers, rows)
              if decode && MLX::Core.respond_to?(:capture_guard) && Inference.original_forward?(block.class)
                parts = [block, attention, mlp, rotation, first, second, q_norm, k_norm, *layers].compact
                DecodePlan.new(block, generation, graph, before, after).install(parts, layers, rows)
              end
              graph.decode(x, mask, cache, before, after)
            else
              graph.run(x, first, second, q_norm, k_norm, cache, layers)
            end
          end

          def fresh_prompt?(cache, x)
            cache.offset.equal?(0) && cache.keys.nil? && cache.values.nil? && x.shape_at(1) > 1 &&
              !cache.respond_to?(:bits) && cache.method(:update_and_fetch).owner == KVCache &&
              cache.method(:keys_and_values).owner == KVCache && cache.method(:state=).owner == KVCache
          end
        end

        # For a live cache only the projections on either side are pure.
        # Read the current position before appending, then let the ordinary
        # cache update and attention logic choose the correct prefix.
        class InputProjections < Projections
          def initialize(*config, norm_eps)
            super(*config)
            @norm_eps = norm_eps
          end

          def run(x, offset, params)
            cached_projection(x, position(offset), params)
          end

          private

          def trace(x, offset, weight, *params)
            super(MLX::Core.rms_norm(x, weight, @norm_eps), *params, offset)
          end
        end
        private_constant :InputProjections

        def initialize(*config, norm_eps, mlp_bias, cache_mode)
          super(*config)
          @norm_eps = norm_eps
          @mlp_bias = mlp_bias
          @initial = cache_mode == :prefill
          @packed = cache_mode == :packed
          if cache_mode == :append || @packed
            @inputs = InputProjections.new(
              @group_size, @bits, @bias, @heads, @kv_heads, @head_dim, @eps, @rotary, norm_eps
            )
          end
        end

        def arguments(first, second, q_norm, k_norm, layers, rows)
          q, k, v, output, gate, up, down = layers
          before = [first.weight]
          rows ? before.concat(rows.first.params) : append_group(before, q, k, v, @bias)
          before.push(q_norm.weight, k_norm.weight) if @eps
          after = [second.weight]
          append_projection(after, output, @output_bias)
          if rows
            after.concat(rows.last.params)
            append_projection(after, down, @mlp_bias)
          else
            append_group(after, gate, up, down, @mlp_bias)
          end
          [before, after]
        end

        def decode(x, mask, cache, before, after)
          q, k, v = @inputs.run(x, cache.offset, before)
          input = Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: mask)
          cached_projection(x, input, after)
        end

        def run(x, first, second, q_norm, k_norm, cache, layers)
          q, k, v, output, gate, up, down = layers
          params = attention_parameters(q, k, v, q_norm, k_norm, 0, output)
          append_group(params, gate, up, down, @mlp_bias)
          result = compiled(x).call(x, first.weight, second.weight, *params)
          return result unless @initial

          output, keys, values = result
          cache.state = [keys, values, x.shape_at(1)]
          output
        end

        private

        def trace(x, input, second, *params)
          width = stride(@mlp_bias)
          if @packed
            gate, down = params.pop(2 * width).each_slice(width).to_a
          else
            gate, up, down = params.pop(3 * width).each_slice(width).to_a
          end
          # An empty cache has no external buffers to mutate. Trace the
          # ordinary cache allocation and attention, returning the resulting
          # state as outputs alongside the hidden state.
          initial = KVCache.new if @initial
          attended = if @inputs
            output_projection(input, x.shape_at(0), x.shape_at(1), params)
          else
            super(MLX::Core.rms_norm(x, input, @norm_eps), *params, cache: initial)
          end
          h = x + attended
          output = h + gated(MLX::Core.rms_norm(h, second, @norm_eps), gate, up, down)
          initial ? [output, initial.keys, initial.values] : output
        end
      end
    end
  end
end

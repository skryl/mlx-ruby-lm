# frozen_string_literal: true

require_relative "dense_attention"

module MlxLm
  module Models
    module Shared
      # Pre-norm decoder with grouped-query attention and a gated SiLU MLP.
      # Supply each parameter on every call. Only the layer settings and
      # graph are shared between blocks.
      class DenseBlock < Projections
        TRACES = GPUTraceCache.new
        private_constant :TRACES

        class << self
          def call(block, x, attention_class, mlp_class, mask, cache)
            if (generation = GPUTraceCache.key(x)) && x.ndim == 3 && (mask.nil? || "causal" == mask) &&
                (cache.nil? || (cache.instance_of?(KVCache) && cache.singleton_methods.empty?))
              result = apply(generation, block, x, attention_class, mlp_class, mask, cache)
              return result if result
            end

            h = x + block.self_attn.call(block.input_layernorm.call(x), mask: mask, cache: cache)
            h + block.mlp.call(block.post_attention_layernorm.call(h))
          end

          private

          def apply(generation, block, x, attention_class, mlp_class, mask, cache)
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
            rotary = [rotation.dims, rotation.traditional, rotation.base, rotation.scale]
            key = [group, bits, q.state.key?("bias"), attention.n_heads, attention.n_kv_heads, attention.head_dim,
                   eps, rotary, output.state.key?("bias"), attention.scale, cache_mode != :append && !mask.nil?,
                   first.eps, gate.state.key?("bias"), cache_mode]
            graph = TRACES.fetch(generation, key) { new(*key) }
            graph.run(x, first, second, q_norm, k_norm, mask, cache, layers)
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

          def run(x, norm, q, k, v, q_norm, k_norm, offset)
            params = attention_parameters(q, k, v, q_norm, k_norm, offset, nil)
            compiled(x).call(x, norm.weight, *params)
          end

          private

          def trace(x, weight, *params)
            super(MLX::Core.rms_norm(x, weight, @norm_eps), *params)
          end
        end
        private_constant :InputProjections

        def initialize(*config, norm_eps, mlp_bias, cache_mode)
          super(*config)
          @norm_eps = norm_eps
          @mlp_bias = mlp_bias
          @initial = cache_mode == :prefill
          if cache_mode == :append
            @inputs = InputProjections.new(
              @group_size, @bits, @bias, @heads, @kv_heads, @head_dim, @eps, @rotary, norm_eps
            )
          end
        end

        def run(x, first, second, q_norm, k_norm, mask, cache, layers)
          q, k, v, output, gate, up, down = layers
          if @inputs
            q, k, v = @inputs.run(x, first, q, k, v, q_norm, k_norm, cache.offset)
            input = Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: mask)
            params = []
            append_projection(params, output, @output_bias)
          else
            input = first.weight
            params = attention_parameters(q, k, v, q_norm, k_norm, 0, output)
          end
          append_group(params, gate, up, down, @mlp_bias)
          result = compiled(x).call(x, input, second.weight, *params)
          return result unless @initial

          output, keys, values = result
          cache.state = [keys, values, x.shape_at(1)]
          output
        end

        private

        def trace(x, input, second, *params)
          width = stride(@mlp_bias)
          gate, up, down = params.pop(3 * width).each_slice(width).to_a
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

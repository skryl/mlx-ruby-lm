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

            first = block.input_layernorm
            second = block.post_attention_layernorm
            return unless standard?(first, MLX::NN::RMSNorm) && standard?(second, MLX::NN::RMSNorm)
            return unless first.eps == second.eps

            rotation = attention.rope
            return unless standard_rotation?(rotation)
            if attention.normalize_qk
              q_norm = attention.q_norm
              k_norm = attention.k_norm
              return unless standard?(q_norm, MLX::NN::RMSNorm) && standard?(k_norm, MLX::NN::RMSNorm)
              return unless (eps = q_norm.eps) == k_norm.eps
            end

            q = attention.q_proj
            layers = [q, attention.k_proj, attention.v_proj, attention.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj]
            if q.instance_of?(MLX::NN::QuantizedLinear)
              group = q.group_size
              bits = q.bits
              return unless layers.all? { |layer| affine?(layer, group, bits) }
            else
              return unless layers.all? { |layer| dense?(layer) }
            end

            rotary = [rotation.dims, rotation.traditional, rotation.base, rotation.scale]
            key = [group, bits, attention.n_heads, attention.n_kv_heads, attention.head_dim, eps,
                   rotary, attention.scale, cache.nil? && !mask.nil?, first.eps, !cache.nil?]
            graph = TRACES.fetch(generation, key) { new(*key) }
            graph.run(x, first, second, q_norm, k_norm, mask, cache, layers)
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

        def initialize(*config, norm_eps, cached)
          super(*config)
          @norm_eps = norm_eps
          if cached
            @inputs = InputProjections.new(@group_size, @bits, @heads, @kv_heads, @head_dim, @eps, @rotary, norm_eps)
          end
        end

        def run(x, first, second, q_norm, k_norm, mask, cache, layers)
          q, k, v, output, gate, up, down = layers
          if @inputs
            q, k, v = @inputs.run(x, first, q, k, v, q_norm, k_norm, cache.offset)
            input = Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: mask)
            params = @group_size ? [output.weight, output.scales, output.biases] : [output.weight]
          else
            input = first.weight
            params = attention_parameters(q, k, v, q_norm, k_norm, 0, output)
          end
          if @group_size
            params.push(gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                        down.weight, down.scales, down.biases)
          else
            params.push(gate.weight, up.weight, down.weight)
          end
          compiled(x).call(x, input, second.weight, *params)
        end

        private

        def trace(x, input, second, *params)
          stride = @group_size ? 3 : 1
          gate, up, down = params.pop(3 * stride).each_slice(stride).to_a
          attended = if @inputs
            output_projection(input, x.shape_at(0), x.shape_at(1), params)
          else
            super(MLX::Core.rms_norm(x, input, @norm_eps), *params)
          end
          h = x + attended
          h + gated(MLX::Core.rms_norm(h, second, @norm_eps), gate, up, down)
        end
      end
    end
  end
end

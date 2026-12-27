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
            if !cache && (mask.nil? || "causal" == mask) && (generation = GPUTraceCache.key(x)) && x.ndim == 3
              result = apply(generation, block, x, attention_class, mlp_class, mask)
              return result if result
            end

            h = x + block.self_attn.call(block.input_layernorm.call(x), mask: mask, cache: cache)
            h + block.mlp.call(block.post_attention_layernorm.call(h))
          end

          private

          def apply(generation, block, x, attention_class, mlp_class, mask)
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
                   rotary, attention.scale, !mask.nil?, first.eps]
            graph = TRACES.fetch(generation, key) { new(*key) }
            graph.run(x, first, second, q_norm, k_norm, *layers)
          end
        end

        def initialize(*config, norm_eps)
          super(*config)
          @norm_eps = norm_eps
        end

        def run(x, first, second, q_norm, k_norm, q, k, v, output, gate, up, down)
          params = attention_parameters(q, k, v, q_norm, k_norm, 0, output)
          if @group_size
            params.push(gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                        down.weight, down.scales, down.biases)
          else
            params.push(gate.weight, up.weight, down.weight)
          end
          compiled(x).call(x, first.weight, second.weight, *params)
        end

        private

        def trace(x, first, second, *params)
          stride = @group_size ? 3 : 1
          gate, up, down = params.pop(3 * stride).each_slice(stride).to_a
          normalized = MLX::Core.rms_norm(x, first, @norm_eps)
          h = x + super(normalized, *params)
          h + gated(MLX::Core.rms_norm(h, second, @norm_eps), gate, up, down)
        end
      end
    end
  end
end

# frozen_string_literal: true

require_relative "../base"
require_relative "projections"

module MlxLm
  module Models
    module Shared
      # Standard grouped-query attention used by Llama and Qwen3.
      module DenseAttention
        include LayerReaders::Attention

        attr_reader :n_heads, :n_kv_heads, :head_dim, :scale, :normalize_qk

        def rope = @state.fetch("rope") { super }

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          rotation = rope
          if (generation = GPUTraceCache.key(x))
            standard_rope = Projections.standard_rotation?(rotation)
            complete = standard_rope && !cache && (mask.nil? || "causal" == mask)
            projected = Projections.project_heads(
              x, q_proj, k_proj, v_proj, @n_heads, @n_kv_heads, @head_dim,
              @normalize_qk && q_norm, @normalize_qk && k_norm,
              generation: generation, rotation: standard_rope ? rotation : nil, offset: cache&.offset || 0,
              output: complete ? o_proj : nil, scale: complete ? @scale : nil, causal: complete && !mask.nil?
            )
            return projected if complete && projected
          end

          q, k, v = projected || project_heads(x, batch, length)
          unless standard_rope && projected
            if cache
              offset = cache.offset
              q = rotation.call(q, offset: offset)
              k = rotation.call(k, offset: offset)
            else
              q = rotation.call(q)
              k = rotation.call(k)
            end
          end

          output = Models.update_and_attend(q, k, v, cache: cache, scale: @scale, mask: mask)
          output = mx.transpose(output, Projections::HEAD_AXES) unless length == 1
          o_proj.call(mx.reshape(output, [batch, length, @n_heads * @head_dim]))
        end

        private

        def project_heads(x, batch, length)
          mx = MLX::Core
          q = q_proj.call(x)
          k = k_proj.call(x)
          v = v_proj.call(x)

          # Moving a singleton sequence axis past the heads does not change
          # element order. Keep the usual input shape for custom normalizers.
          if length == 1 && !@normalize_qk
            kv_shape = [batch, @n_kv_heads, 1, @head_dim]
            return [mx.reshape(q, [batch, @n_heads, 1, @head_dim]), mx.reshape(k, kv_shape), mx.reshape(v, kv_shape)]
          end

          kv_shape = [batch, length, @n_kv_heads, @head_dim]
          q = mx.reshape(q, [batch, length, @n_heads, @head_dim])
          k = mx.reshape(k, kv_shape)
          q = q_norm.call(q) if @normalize_qk
          k = k_norm.call(k) if @normalize_qk
          axes = Projections::HEAD_AXES
          [mx.transpose(q, axes), mx.transpose(k, axes), mx.transpose(mx.reshape(v, kv_shape), axes)]
        end
      end
    end
  end
end

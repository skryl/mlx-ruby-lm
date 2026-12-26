# frozen_string_literal: true

module MlxLm
  # Portable MLX expressions for the fused operations in mlx-lm.
  module Kernels
    module_function

    def expert_routing(logits, expert_bias, top_k:, multiplier:, score_eps:, route_scale:)
      mx = MLX::Core
      raise ArgumentError, "Invalid number of experts" unless (1..logits.shape[-1]).cover?(top_k)

      scores = mx.sigmoid(logits.astype(mx.float32) * multiplier)
      order = mx.argsort(-(scores + expert_bias), -1)
      indices = mx.split(order, [top_k], -1).first
      weights = mx.take_along_axis(scores, indices, -1)
      [indices, weights / (mx.sum(weights, -1, true) + score_eps) * route_scale]
    end

    def norm_add_norm(branch, stream, alpha:, beta:, post_weight:, post_eps:, next_norm:)
      mx = MLX::Core
      x = post_weight ? post_weight * branch : branch
      h = alpha * stream.astype(mx.float32) + beta * mx.rms_norm(x, nil, post_eps)
      [h, next_norm && pre_norm(h, next_norm, dtype: branch.dtype)]
    end

    def pre_norm(stream, norm, dtype:)
      norm.call(stream).astype(dtype)
    end

    def post_expert_norm_combine(experts, weights, norm_weight:, eps:)
      mx = MLX::Core
      normalized = mx.rms_norm(norm_weight * experts, nil, eps)
      mx.sum(normalized * mx.expand_dims(weights, -1), -2).astype(experts.dtype)
    end

    def qk_norm(qkvg, n_heads:, n_kv_heads:, head_dim:, eps:, query_scale:)
      mx = MLX::Core
      tokens = qkvg.shape[0...-1]
      q, k, = mx.split(qkvg, [n_heads * head_dim, (n_heads + n_kv_heads) * head_dim], -1)
      q = mx.rms_norm(q.reshape([*tokens, n_heads, head_dim]), nil, eps)
      k = mx.rms_norm(k.reshape([*tokens, n_kv_heads, head_dim]), nil, eps)
      [(q.astype(mx.float32) * query_scale).astype(qkvg.dtype), k]
    end

    def qk_norm_rope(qkvg, rope_base:, offset:, **options)
      mx = MLX::Core
      qk_norm(qkvg, **options).map do |x|
        x = mx.swapaxes(x, -2, -3)
        x = mx.rope(x, x.shape[-1], true, rope_base, 1.0, offset)
        mx.swapaxes(x, -2, -3)
      end
    end

    def rms_norm_sigmoid_gate(x, gate, eps:)
      mx = MLX::Core
      y = mx.rms_norm(x.astype(mx.float32), nil, eps)
      y = mx.swapaxes(y, 1, 2).reshape(gate.shape)
      (y * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
    end
  end
end

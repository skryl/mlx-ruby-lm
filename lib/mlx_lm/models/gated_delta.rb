module MlxLm
  module Models
    module GatedDelta
      module_function

      def compute_g(a_log, a, dt_bias)
        mx = MLX::Core
        decay = mx.exp(a_log.astype(mx.float32)) * MLX::NN.softplus(a + dt_bias)
        mx.exp(-decay)
      end

      def compute_lower_bound_g(a_log, a, dt_bias, lower_bound)
        mx = MLX::Core
        z = mx.exp(a_log.astype(mx.float32)) * (a.astype(mx.float32) + dt_bias)
        mx.exp(mx.sigmoid(z) * lower_bound)
      end

      def normalize_qk(q, k, inv_scale:, eps:)
        mx = MLX::Core
        rms_eps = eps * inv_scale**2
        [mx.rms_norm(q, nil, rms_eps) * inv_scale**2, mx.rms_norm(k, nil, rms_eps) * inv_scale]
      end

      def gated_delta_kernel(q, k, v, g, beta, state, mask = nil)
        # The native primitive zeros masked outputs. The LM API only masks the state update.
        return gated_delta_ops(q, k, v, g, beta, state, mask) if mask

        MLX::Core.gated_delta_update(q, k, v, g, beta, state)
      end

      def gated_delta_ops(q, k, v, g, beta, state = nil, mask = nil)
        mx = MLX::Core
        bsz, steps, hk, dk = q.shape
        v_shape = v.shape
        hv = v_shape[-2]
        dv = v_shape[-1]

        state ||= mx.zeros([bsz, hv, dv, dk], mx.float32)

        repeat_factor = hv / hk
        if repeat_factor > 1
          q = mx.repeat(q, repeat_factor, -2)
          k = mx.repeat(k, repeat_factor, -2)
        end

        q_steps = mx.split(q, steps, 1).map { |x| mx.squeeze(x, 1) }
        k_steps = mx.split(k, steps, 1).map { |x| mx.squeeze(x, 1) }
        v_steps = mx.split(v, steps, 1).map { |x| mx.squeeze(x, 1) }
        g_steps = mx.split(g, steps, 1).map { |x| mx.squeeze(x, 1) }
        beta_steps = mx.split(beta, steps, 1).map { |x| mx.squeeze(x, 1) }
        mask_steps =
          if mask.nil?
            nil
          elsif mask.ndim == 1
            [mask]
          else
            mx.split(mask, steps, 1).map { |x| mx.squeeze(x, 1) }
          end

        ys = []
        steps.times do |t|
          y, state = _gated_delta_step_ops(
            q_steps[t],
            k_steps[t],
            v_steps[t],
            g_steps[t],
            beta_steps[t],
            state,
            mask_steps&.[](t)
          )
          ys << y
        end

        [mx.stack(ys, 1), state]
      end

      def gated_delta_update(
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        state = nil,
        mask = nil,
        use_kernel: true,
        lower_bound: nil,
        allow_neg_eigval: false
      )
        beta = MLX::Core.sigmoid(b)
        beta = beta * 2.0 if allow_neg_eigval
        g = if lower_bound.nil?
          compute_g(a_log, a, dt_bias)
        else
          compute_lower_bound_g(a_log, a, dt_bias, lower_bound)
        end

        if use_kernel
          gated_delta_kernel(q, k, v, g, beta, state, mask)
        else
          gated_delta_ops(q, k, v, g, beta, state, mask)
        end
      end

      def _gated_delta_step_ops(q, k, v, g, beta, state, mask = nil)
        mx = MLX::Core
        old_state = state

        decay = case g.ndim
        when 2
          mx.expand_dims(g, [2, 3])
        when 3
          mx.expand_dims(g, 2)
        else
          raise ArgumentError, "Unsupported gating shape #{g.shape.inspect}"
        end

        state = state * decay
        k_expanded = mx.expand_dims(k, 2)
        kv_mem = (state * k_expanded).sum(-1)
        delta = (v - kv_mem) * mx.expand_dims(beta, -1)
        state = state + k_expanded * mx.expand_dims(delta, -1)
        y = (state * mx.expand_dims(q, 2)).sum(-1)

        unless mask.nil?
          mask_shape = [mask.shape[0]] + [1] * (state.ndim - 1)
          state = mx.where(mask.reshape(mask_shape), state, old_state)
        end

        [y.astype(q.dtype), state]
      end
      private_class_method :_gated_delta_step_ops
    end
  end
end

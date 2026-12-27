# frozen_string_literal: true

module MlxLm
  module Models
    module SSM
      module_function

      def compute_dt(dt, dt_bias, time_step_limit = [0.001, 100.0])
        mx = MLX::Core
        dt = MLX::NN.softplus(dt.astype(mx.float32) + dt_bias)
        mx.clip(dt, *time_step_limit)
      end

      def segsum(x, mask: nil)
        mx = MLX::Core
        length = x.shape[-1]
        if mask
          mask = mx.expand_dims(mask, 1)
          x = x * mask
        end

        x = mx.broadcast_to(mx.expand_dims(x, -1), [*x.shape, length])
        sums = mx.cumsum(mx.tril(x, -1), -2)
        return sums unless mask

        valid = mx.expand_dims(mask, -1) * mx.expand_dims(mask, -2)
        mx.where(valid, sums, -Float::INFINITY)
      end

      # Structured state space duality. Each chunk combines a causal attention
      # matrix for its own tokens with the recurrence carried from earlier chunks.
      def ssm_attn(
        x, a_log, b, c, d, dt, dt_bias,
        state: nil, time_step_limit: [0.001, 100.0], mask: nil, lengths: nil, step: 256
      )
        mx = MLX::Core
        batch, length, heads, = x.shape
        dt = compute_dt(dt, dt_bias, time_step_limit)
        dt = mx.broadcast_to(dt, [batch, length, heads]) if dt.ndim == 2
        dta = dt * -mx.exp(a_log).astype(dt.dtype).reshape(1, 1, heads)
        dta = dta * mx.expand_dims(mask, -1) if mask
        dtx = mx.expand_dims(dt, -1) * x

        if length <= step
          y, state = ssm_chunk(dtx, dta, b, c, state, mask, lengths)
          y = y.astype(x.dtype)
        else
          outputs = []
          0.step(length - 1, step) do |start|
            range = start...[start + step, length].min
            y, state = ssm_chunk(
              dtx[:all, range], dta[:all, range], b[:all, range], c[:all, range],
              state, mask&.[](:all, range), lengths
            )
            outputs << y.astype(x.dtype)
            lengths = lengths - step if lengths
          end
          y = mx.concatenate(outputs, 1)
        end
        [y + x * d.reshape(1, 1, heads, 1), state]
      end

      def ssm_chunk(dtx, dta, b, c, state, mask, lengths)
        mx = MLX::Core
        batch, length, heads, head_dim = dtx.shape
        groups, state_dim = b.shape.last(2)
        repeats = heads / groups

        cb = mx.matmul(c.swapaxes(1, 2), b.transpose([0, 2, 3, 1]))
        decay = mx.exp(segsum(dta.swapaxes(1, 2), mask: mask))
        if groups == 1 || repeats == 1
          scores = cb * decay
        else
          grouped = decay.reshape(batch, groups, repeats, length, length)
          scores = (mx.expand_dims(cb, 2) * grouped).reshape(batch, heads, length, length)
        end
        attention = mx.tril(scores)
        out = mx.matmul(attention, dtx.swapaxes(1, 2)).swapaxes(1, 2)

        # The cache ends at each sequence's last valid row before right padding.
        last = if lengths
          pos = mx.clip(lengths - 1, 0, length - 1).reshape(batch, 1, 1, 1)
          mx.take_along_axis(decay, pos, 2)
        else
          decay[:all, :all, -1.., :all]
        end
        weighted = dtx * last.transpose([0, 3, 1, 2])
        # Heads in a group share the input and output mixing matrices. Treat
        # their channels as rows, avoiding copies of either matrix per head.
        channels = repeats * head_dim
        weighted = weighted.reshape(batch, length, groups, channels)
        next_state = mx.matmul(weighted.transpose([0, 2, 3, 1]), b.swapaxes(1, 2))
        next_state = next_state.reshape(batch, heads, head_dim, state_dim)
        if state
          cumulative = mx.exp(mx.cumsum(dta, -2))
          next_state = next_state + cumulative[:all, -1].reshape(batch, heads, 1, 1) * state
          grouped_state = state.reshape(batch, groups, channels, state_dim)
          previous = mx.matmul(c.swapaxes(1, 2), grouped_state.swapaxes(-1, -2))
          previous = previous.swapaxes(1, 2).reshape(batch, length, heads, head_dim)
          out = out + mx.expand_dims(cumulative, -1) * previous
          next_state = mx.where((lengths < 0).reshape(batch, 1, 1, 1), state, next_state) if lengths
        end
        [out, next_state]
      end
      private_class_method :ssm_chunk

      def make_ssm_kernel
        mx = MLX::Core
        return unless mx.metal_is_available

        # Each SIMD group updates one channel of one head and reduces its
        # contribution to the output across the state dimension.
        mx::Fast.metal_kernel(
          name: "ssm_update", input_names: %w[X A_log B C D dt prev],
          output_names: %w[out next_state], source: <<~METAL
            uint n = thread_position_in_grid.z;
            uint h = n % Heads;
            uint channel = n * HeadDim + thread_position_in_grid.y;
            uint group = n / HeadsPerGroup;
            float delta = float(dt[n]);
            float decay = fast::exp(-fast::exp(float(A_log[h])) * delta);
            float x = float(X[channel]);
            float sum = 0.0f;
            for (uint i = thread_index_in_simdgroup; i < StateDim; i += 32) {
              uint pos = channel * StateDim + i;
              uint mix = group * StateDim + i;
              float updated = decay * float(prev[pos]) + x * delta * float(B[mix]);
              next_state[pos] = U(updated);
              sum += updated * float(C[mix]);
            }
            sum = simd_sum(sum);
            if (thread_index_in_simdgroup == 0) {
              out[channel] = T(sum + x * float(D[h]));
            }
          METAL
        )
      end

      # Keep a single CPU decode plan. Only the numeric clamp limits are
      # captured. State, weights and activations are fresh on every token,
      # and the runtime re-records on changes to shape, dtype or stream.
      def decode_plan(time_step_limit)
        limits = time_step_limit.dup.freeze
        [limits, MLX::Core::Fast.compile_graph(->(*inputs) { step_ops(*inputs, limits) })]
      end
      private_class_method :decode_plan

      def ssm_update_kernel(x, a_log, b, c, d, dt, dt_bias, state, time_step_limit = [0.001, 100.0])
        mx = MLX::Core
        if mx::Fast.respond_to?(:compile_graph) && mx.default_device.type == :cpu &&
            time_step_limit.is_a?(Array) && time_step_limit.size == 2 && time_step_limit.all?(Numeric) &&
            [x, a_log, b, c, d, dt, dt_bias, state].all? { |input| mx.compile_key(input) }
          plan = @decode
          plan = @decode = decode_plan(time_step_limit) unless plan && plan.first == time_step_limit
          return plan.last.call(x, a_log, b, c, d, dt, dt_bias, state)
        end

        step_ops(x, a_log, b, c, d, dt, dt_bias, state, time_step_limit)
      end

      def step_ops(x, a_log, b, c, d, dt, dt_bias, state, time_step_limit)
        mx = MLX::Core
        batch, length, heads, head_dim = x.shape
        raise ArgumentError, "single-token SSM update requires length 1" unless length == 1

        groups, state_dim = b.shape.last(2)
        repeats = heads / groups
        dt = compute_dt(dt, dt_bias, time_step_limit)
        dt = mx.broadcast_to(dt, [batch, length, heads]) if dt.ndim == 2
        if mx.metal_is_available && mx.default_device.type == :gpu && x.respond_to?(:tracer?) &&
            [x, a_log, b, c, d, dt, state].none?(&:tracer?)
          @kernel ||= make_ssm_kernel
          return @kernel.call(
            inputs: [x, a_log, b, c, d, dt, state], output_shapes: [x.shape, state.shape],
            output_dtypes: [x.dtype, state.dtype], grid: [32, head_dim, heads * batch],
            threadgroup: [32, 8, 1], template: [
              ["T", x.dtype], ["U", state.dtype], ["HeadDim", head_dim], ["StateDim", state_dim],
              ["Heads", heads], ["HeadsPerGroup", repeats],
            ]
          )
        end

        # Broadcast each group's input vector once across its channels.
        # The readout is a matrix product over the updated state.
        delta = dt.reshape(batch, heads, 1, 1)
        decay = mx.exp(-delta * mx.exp(a_log.astype(mx.float32)).reshape(1, heads, 1, 1))
        channels = repeats * head_dim
        input = x.astype(mx.float32).reshape(batch, heads, head_dim, 1) * delta
        previous = (decay * state).reshape(batch, groups, channels, state_dim)
        updated = previous + input.reshape(batch, groups, channels, 1) * b.reshape(batch, groups, 1, state_dim)
        out = mx.matmul(c.reshape(batch, groups, 1, state_dim), updated.swapaxes(-1, -2)).reshape(x.shape)
        out = out + x * d.reshape(1, 1, heads, 1)
        [out.astype(x.dtype), updated.reshape(state.shape).astype(state.dtype)]
      end
      private_class_method :step_ops

      def ssm_update(
        hidden_states, a_log, b, c, d, dt, dt_bias,
        state: nil, time_step_limit: [0.001, 100.0], mask: nil, lengths: nil
      )
        if hidden_states.shape[1] == 1 && state && !mask && !lengths
          return ssm_update_kernel(hidden_states, a_log, b, c, d, dt, dt_bias, state, time_step_limit)
        end

        ssm_attn(
          hidden_states, a_log, b, c, d, dt, dt_bias,
          state: state, time_step_limit: time_step_limit, mask: mask, lengths: lengths
        )
      end
    end
  end
end

# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      module Recurrent
        module_function

        # Keep each sequence of intermediate states below about 16 MiB in
        # float32, or one token for a state larger than that. The carry across
        # chunks is the last valid state for each row.
        def chunks(inputs, state, mask, state_size)
          batch, length, = inputs.first.shape
          step = [4_194_304 / [batch * state_size, 1].max, 1].max
          return yield(*inputs, state, mask) if length <= step

          outputs = []
          0.step(length - 1, step) do |start|
            range = start...[start + step, length].min
            parts = inputs.map { |input| input[:all, range] }
            output, state = yield(*parts, state, mask&.[](:all, range))
            outputs << output
          end
          [MLX::Core.concatenate(outputs, 1), state]
        end

        # h[t] = a[t] * h[t-1] + x[t]. Keep a singleton time dimension on
        # each step to avoid a separate gather and reshape per input per token.
        def affine_scan(x, a, state, mask = nil)
          mx = MLX::Core
          batch, length, = x.shape
          if length == 1 && !mask
            y = state ? a * mx.expand_dims(state, 1) + x : x
            return [y, mx.squeeze(y, 1)]
          end

          gains = mx.split(a, length, 1)
          valid = mx.split(mask.reshape(batch, length, *([1] * (x.ndim - 2))), length, 1) if mask
          state = mx.expand_dims(state, 1) if state
          states = mx.split(x, length, 1).each_with_index.map do |input, i|
            updated = state ? gains[i] * state + input : input
            # The proposed output remains visible for a padded token even
            # though its state update is discarded.
            state = valid ? mx.where(valid[i], updated, state || mx.zeros_like(updated)) : updated
            updated
          end
          [mx.concatenate(states, 1), mx.squeeze(state, 1)]
        end
      end
    end
  end
end

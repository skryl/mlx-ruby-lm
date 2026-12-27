# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/models/shared/recurrent"
require_relative "../../lib/mlx_lm/models/rwkv7"

class RecurrentScanTest < Minitest::Test
  MX = MLX::Core
  Scan = MlxLm::Models::Shared::Recurrent

  def setup
    MX.random_seed(47)
  end

  def test_masked_chunks_keep_previous_state_across_boundaries
    x, a = Array.new(2) { random([2, 9, 3, 2]) }
    mask = MX.array([[true, false, false, true, false, true, false, false, true], [false] * 9])
    [nil, random([2, 3, 2])].each do |initial|
      state = initial || MX.zeros([2, 3, 2])
      outputs = Array.new(9) do |i|
        y = a[:all, i] * state + x[:all, i]
        state = MX.where(mask[:all, i].reshape(2, 1, 1), y, state)
        y
      end

      # A large reported state size forces the small example through the
      # same chunk boundaries, including the final single-token chunk.
      lengths = []
      y, carry = Scan.chunks([x, a], initial, mask, 1 << 20) do |part, gains, previous, valid|
        lengths << part.shape[1]
        Scan.affine_scan(part, gains, previous, valid)
      end
      assert_equal [2, 2, 2, 2, 1], lengths
      assert_close MX.stack(outputs, 1), y
      assert_close state, carry
    end
  end

  def test_affine_scan_and_gradient_match_single_token_steps
    x, a = Array.new(2) { random([2, 5, 4]) }
    steps = lambda do |input|
      state = nil
      ys = Array.new(5) do |i|
        y, state = Scan.affine_scan(input[:all, i..i], a[:all, i..i], state)
        y
      end
      MX.concatenate(ys, 1)
    end
    batch = ->(input) { Scan.affine_scan(input, a, nil).first }
    assert_close steps.call(x), batch.call(x)
    assert_close MX.grad(->(input) { steps.call(input).sum }).call(x),
                 MX.grad(->(input) { batch.call(input).sum }).call(x)
  end

  def test_masked_rwkv_retains_state_while_returning_all_outputs
    rwkv = MlxLm::Models::Rwkv7
    inputs = Array.new(6) { random([2, 4, 2, 4]) }
    mask = MX.array([[true, false, true, false], [false, false, false, false]])
    state = random([2, 2, 4, 4])
    output, carry = rwkv.wkv7_kernel(*inputs, state, mask: mask)
    steps = Array.new(4) do |i|
      y, updated = rwkv.wkv7_step_ops(*inputs.map { |x| x[:all, i] }, state)
      state = MX.where(mask[:all, i].reshape(2, 1, 1, 1), updated, state)
      MX.squeeze(y, -1)
    end
    assert_close MX.stack(steps, 1), output
    assert_close state, carry
  end

  private

  def random(shape)
    MX.random_uniform(shape, -0.3, 0.3, MX.float32)
  end

  def assert_close(expected, actual)
    assert_equal expected.shape, actual.shape
    assert_operator (expected - actual).abs.max.item, :<, 1e-5
  end
end

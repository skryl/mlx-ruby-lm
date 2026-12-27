# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/models/ssm"

class SsmAttentionUpdatePathsTest < Minitest::Test
  include ParityTestHelpers

  def test_compute_dt_applies_softplus_and_clip
    mx = MLX::Core

    dt = mx.array([[-10.0, 0.0, 10.0]], dtype: mx.float32)
    dt_bias = mx.array([[0.0, 0.0, 0.0]], dtype: mx.float32)

    out = MlxLm::Models::SSM.compute_dt(dt, dt_bias, [0.1, 1.0])
    actual = out.tolist.flatten

    expected = [-10.0, 0.0, 10.0].map do |v|
      softplus = Math.log(1.0 + Math.exp(v))
      [[softplus, 0.1].max, 1.0].min
    end

    expected.zip(actual).each do |e, a|
      assert_in_delta e, a, 1e-5
    end
  end

  def test_segsum_masked_positions_become_negative_infinity
    mx = MLX::Core

    x = mx.array([[[1.0, 2.0, 3.0]]], dtype: mx.float32)
    mask = mx.array([[1, 1, 0]], dtype: mx.float32)

    out = MlxLm::Models::SSM.segsum(x, mask: mask)
    values = out.tolist

    assert_equal 1, values.length
    assert_equal 1, values[0].length

    # Any relation touching masked index 2 should be -inf in the masked segsum output.
    row = values[0][0]
    assert row[2][0].infinite?
    assert row[2][1].infinite?
    assert row[2][2].infinite?
  end

  def test_ssm_attn_shapes
    mx = MLX::Core

    batch = 1
    seq = 3
    heads = 2
    head_dim = 2
    groups = 1
    state_dim = 3

    x = mx.random_uniform([batch, seq, heads, head_dim], -0.5, 0.5, mx.float32)
    a_log = mx.random_uniform([heads], -0.2, 0.2, mx.float32)
    b = mx.random_uniform([batch, seq, groups, state_dim], -0.5, 0.5, mx.float32)
    c = mx.random_uniform([batch, seq, groups, state_dim], -0.5, 0.5, mx.float32)
    d = mx.random_uniform([heads], -0.2, 0.2, mx.float32)
    dt = mx.random_uniform([batch, seq, heads], 0.01, 0.2, mx.float32)
    dt_bias = mx.zeros([heads], mx.float32)

    y, state = MlxLm::Models::SSM.ssm_attn(
      x, a_log, b, c, d, dt, dt_bias
    )

    assert_equal [batch, seq, heads, head_dim], y.shape
    assert_equal [batch, heads, head_dim, state_dim], state.shape
  end

  def test_ssm_update_dispatches_to_attn_path
    mx = MLX::Core

    x = mx.random_uniform([1, 2, 2, 2], -0.5, 0.5, mx.float32)
    a_log = mx.random_uniform([2], -0.2, 0.2, mx.float32)
    b = mx.random_uniform([1, 2, 1, 3], -0.5, 0.5, mx.float32)
    c = mx.random_uniform([1, 2, 1, 3], -0.5, 0.5, mx.float32)
    d = mx.random_uniform([2], -0.2, 0.2, mx.float32)
    dt = mx.random_uniform([1, 2, 2], 0.01, 0.2, mx.float32)
    dt_bias = mx.zeros([2], mx.float32)

    y, state = MlxLm::Models::SSM.ssm_update(x, a_log, b, c, d, dt, dt_bias)

    assert_equal [1, 2, 2, 2], y.shape
    assert_equal [1, 2, 2, 3], state.shape
  end

  def test_chunked_grouped_ssm_with_unequal_lengths_matches_python
    mx = MLX::Core
    expected = python_eval(<<~PYTHON)
      import json, math
      import mlx.core as mx
      from mlx_lm.models.ssm import ssm_attn

      def values(*shape):
          return (mx.arange(math.prod(shape), dtype=mx.float32).reshape(shape) % 17 - 8) / 16

      x = values(2, 7, 4, 3)
      b = values(2, 7, 2, 5)
      lengths = mx.array([4, 7])
      out, state = ssm_attn(
          x, values(4), b, -b, values(4), values(2, 7, 4), values(4),
          state=values(2, 4, 3, 5), time_step_limit=(0.1, 0.9),
          mask=mx.arange(7) < lengths[:, None], lengths=lengths, step=3
      )
      print(json.dumps([out.tolist(), state.tolist()]))
    PYTHON
    lengths = mx.array([4, 7])
    b = values(2, 7, 2, 5)
    actual = MlxLm::Models::SSM.ssm_attn(
      values(2, 7, 4, 3), values(4), b, -b, values(4), values(2, 7, 4), values(4),
      state: values(2, 4, 3, 5), time_step_limit: [0.1, 0.9],
      mask: mx.arange(7) < lengths.reshape(2, 1), lengths: lengths, step: 3
    )
    expected.zip(actual).each { |ref, tensor| assert_arrays_close(ref, tensor.to_a) }
  end

  def test_one_step_update_matches_full_recurrence
    ssm = MlxLm::Models::SSM
    mx = MLX::Core
    dt = values(2, 4, 4)
    args = values(4)
    # Upstream Metal assigns state_dim / 32 elements to each SIMD lane.
    # The model fixtures use a full tile. Ruby also supports shorter states.
    [[3, 5], [8, 32]].each do |head_dim, state_dim|
      x = values(2, 4, 4, head_dim)
      b = values(2, 4, 2, state_dim)
      state = values(2, 4, head_dim, state_dim)
      expected, expected_state = ssm.ssm_attn(x, args, b, -b, args, dt, args, state: state)
      pieces = Array.new(4) do |i|
        step = b[:all, i..i]
        y, state = ssm.ssm_update_kernel(x[:all, i..i], args, step, -step, args, dt[:all, i..i], args, state)
        y
      end
      assert_arrays_close(expected.to_a, mx.concatenate(pieces, 1).to_a)
      assert_arrays_close(expected_state.to_a, state.to_a)
    end
  end

  def test_grouped_prefill_matches_cached_steps_with_shared_time_deltas
    ssm = MlxLm::Models::SSM
    mx = MLX::Core
    x = values(2, 7, 6, 4)
    dt = values(7, 6)
    heads = values(6)
    initial = values(2, 6, 4, 5)
    [1, 2, 3, 6].each do |groups|
      b = values(2, 7, groups, 5)
      c = b * 0.5 + 0.1
      state = initial
      pieces = Array.new(7) do |i|
        y, state = ssm.ssm_update_kernel(
          x[:all, i..i], heads, b[:all, i..i], c[:all, i..i], heads, dt[i..i], heads, state
        )
        y
      end
      expected = mx.concatenate(pieces, 1)
      [3, 7, 256].each do |step|
        out, carry = ssm.ssm_attn(x, heads, b, c, heads, dt, heads, state: initial, step: step)
        assert_operator (out - expected).abs.max.item, :<, 1e-5
        assert_operator (carry - state).abs.max.item, :<, 1e-5
      end
    end
  end

  def test_decoding_uses_current_state_mixing_weights_and_clip_limits
    ssm = MlxLm::Models::SSM
    x = values(2, 1, 4, 8)
    heads = values(4)
    state = values(2, 4, 8, 32)
    limits = [0.1, 1.0]
    [1.0, 1.0, 0.3, 1.0].each_with_index do |high, i|
      limits[1] = high
      b = values(2, 1, 2, 32) + i * 0.01
      args = [x, heads, b, -b, heads, values(2, 1, 4), heads]
      expected = ssm.ssm_attn(*args, state: state, time_step_limit: limits)
      actual = ssm.ssm_update_kernel(*args, state, limits)
      expected.zip(actual).each { |a, b| assert_operator (a - b).abs.max.item, :<, 1e-5 }
      state = actual.last
    end
  end

  def test_state_and_bias_gradients_after_decode_warmup
    mx = MLX::Core
    ssm = MlxLm::Models::SSM
    x = values(1, 1, 4, 8)
    heads = values(4)
    b = values(1, 1, 2, 32)
    args = [x, heads, b, -b, heads, values(1, 1, 4)]
    state = values(1, 4, 8, 32)
    mx.eval(*ssm.ssm_update_kernel(*args, heads, state))
    reference = ->(s, bias) { ssm.ssm_attn(*args, bias, state: s).first.sum }
    decode = ->(s, bias) { ssm.ssm_update_kernel(*args, bias, s).first.sum }
    expected, actual = [reference, decode].map { |loss| mx.grad(->(s) { loss.call(s, heads) }).call(state) }
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
    expected, actual = [reference, decode].map { |loss| mx.grad(->(bias) { loss.call(state, bias) }).call(heads) }
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
  end

  private

  def values(*shape)
    mx = MLX::Core
    (mx.arange(0, shape.reduce(:*), 1, mx.float32).reshape(shape) % 17 - 8) / 16
  end
end

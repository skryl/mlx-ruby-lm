# frozen_string_literal: true

require_relative "../test_helper"

class Sampling032Test < Minitest::Test
  include ParityTestHelpers

  Samplers = MlxLm::SampleUtils
  MX = MLX::Core

  def test_filters_match_python_at_ties_and_with_unnormalized_inputs
    logits = [[-2.0, -0.3, -2.0, -1.0, -2.0], [-0.01, -0.02, -0.03, -2.0, -0.5]]
    expected = python_eval(<<~PY)
      import json
      import mlx.core as mx
      from mlx_lm.sample_utils import apply_top_p, apply_min_p, apply_top_k, apply_xtc
      x = mx.array(#{logits.to_json}, dtype=mx.float16)
      out = [apply_top_p(x, 0.75), apply_min_p(x, 0.9, 2), apply_top_k(x, 2),
             apply_xtc(x, 1.0, 0.05, [1]), apply_xtc(x, 1.0, 0.5, [])]
      print(json.dumps([mx.isfinite(y).tolist() for y in out]))
    PY
    x = MX.array(logits, dtype: MX.float16)
    actual = [
      Samplers.apply_top_p(x, 0.75), Samplers.apply_min_p(x, 0.9, 2), Samplers.apply_top_k(x, 2),
      Samplers.apply_xtc(x, 1.0, 0.05, [1]), Samplers.apply_xtc(x, 1.0, 0.5, [])
    ]
    assert_equal expected, actual.map { |y| MX.isfinite(y).to_a }
    assert_equal [1, 0], Samplers.greedy_sampler(x).to_a
    assert_same x, Samplers.apply_min_p(x, 0.0)
    assert_raises(ArgumentError) { Samplers.apply_min_p(x, 0.1, 0) }
    assert_raises(ArgumentError) { Samplers.apply_top_k(x, 5) }
    assert_raises(ArgumentError) { Samplers.apply_xtc(x, 1.1, 0.3) }
    assert_raises(ArgumentError) { Samplers.apply_xtc(x, 0.1, 0.8) }
  end

  def test_logit_bias_repetition_presence_and_frequency_with_repeated_ids
    expected = python_eval(<<~PY)
      import json
      import mlx.core as mx
      from mlx_lm.sample_utils import make_logits_processors
      y = mx.array([[0.0, 3.0, -1.0, 1.0], [2.0, 2.0, 1.0, 1.0]])
      for process in make_logits_processors({0: -0.2, 1: 0.5}, 2.0, 4, 0.6, 3, -0.4, 5):
          y = process(mx.array([2, 3, 2, 1, 1]), y)
      print(json.dumps(y.tolist()))
    PY
    processors = Samplers.make_logits_processors(
      logit_bias: {"0" => -0.2, 1 => 0.5}, repetition_penalty: 2.0, repetition_context_size: 4,
      presence_penalty: 0.6, presence_context_size: 3, frequency_penalty: -0.4, frequency_context_size: 5
    )
    assert_equal 4, processors.length
    tokens = [2, 3, 2, 1, 1]
    [tokens, MX.array(tokens, dtype: MX.uint32)].each do |history|
      x = MX.array([[0.0, 3.0, -1.0, 1.0], [2.0, 2.0, 1.0, 1.0]])
      y = processors.reduce(x) { |logits, processor| processor.call(history, logits) }
      assert_arrays_close(expected, y.to_a)
    end
    assert_empty Samplers.make_logits_processors(logit_bias: {}, frequency_penalty: 0)
  end
end

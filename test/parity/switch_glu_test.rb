# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/tuner/lora"

class SwitchGluTest < Minitest::Test
  MX = MLX::Core
  Layers = MlxLm::Models::SwitchLayers

  def setup
    MX.random_seed(71)
  end

  def test_sorted_and_unsorted_routes_across_decode_and_variable_prompts
    [false, true].each do |quantized|
      layer = build(quantized: quantized)
      [[1, 1], [1, 3], [2, 16], [2, 17], [6], [1, 1]].each do |shape|
        x, indices = inputs(*shape)
        assert_close reference(layer, x, indices), layer.call(x, indices)
      end
    end
  end

  def test_live_scales_weights_and_indices_on_repeated_calls
    x, indices = inputs(1, 6)
    [false, true].each do |quantized|
      layer = build(quantized: quantized)
      MX.eval(layer.call(x, indices))
      if quantized
        layer.gate_proj.scales = layer.gate_proj.scales * 0.5
        layer.down_proj.biases = layer.down_proj.biases + 0.1
      else
        layer.up_proj.weight = layer.up_proj.weight + 0.25
      end
      changed = (indices + 1) % 4
      assert_close reference(layer, x, changed), layer.call(x, changed)
    end
  end

  def test_custom_projections_activations_and_bias_after_warmup
    layer = build
    x, indices = inputs(2, 5)
    MX.eval(layer.call(x, indices))
    layer.gate_proj.bias = MX.ones([4, 64])
    assert_close reference(layer, x, indices), layer.call(x, indices)

    layer = build
    MX.eval(layer.call(x, indices))
    layer.up_proj.define_singleton_method(:call) do |*args, **options|
      super(*args, **options) + 0.25
    end
    assert_close reference(layer, x, indices), layer.call(x, indices)

    layer = build
    layer.activation.define_singleton_method(:call) { |up, gate| up - gate }
    assert_close reference(layer, x, indices), layer.call(x, indices)

    layer = build
    adapter = MlxLm::Tuner::LoRASwitchLinear.from_base(layer.down_proj, r: 2, scale: 1.0)
    adapter.lora_b = MX.ones_like(adapter.lora_b) * 0.125
    layer.down_proj = adapter
    assert_close reference(layer, x, indices), layer.call(x, indices)
  end

  def test_group_selection_keeps_live_bias_separate_from_normalized_scores
    router = MlxLm::Models::Shared::Experts
    scores = MX.array([[0.3, 0.4, 0.2, 0.1]])
    bias = MX.array([-2.0, -3.0, -1.0, -1.0])
    options = {n_group: 2, topk_group: 1, normalize: true, epsilon: 0.125}
    [nil, bias, nil].each do |correction|
      indices, values = router.select(scores, 2, bias: correction, **options)
      selected = correction ? [2, 3] : [0, 1]
      assert_equal selected, indices.to_a.first.sort
      denominator = selected.sum { |i| scores.to_a.first[i] } + options[:epsilon]
      indices.to_a.first.zip(values.to_a.first).each do |i, value|
        assert_in_delta scores.to_a.first[i] / denominator, value, 1e-6
      end
    end
    grad = MX.grad(->(input) { router.select(input, 2, bias: bias).last.sum }).call(scores)
    assert_close MX.array([[0.0, 0.0, 1.0, 1.0]]), grad
  end

  def test_class_level_projection_replacement_after_warmup
    layer = build
    x, indices = inputs(1, 3)
    MX.eval(layer.call(x, indices))
    klass = Layers::SwitchLinear
    original = klass.instance_method(:call)
    calls = 0
    begin
      klass.define_method(:call) do |*args, **options|
        calls += 1
        original.bind_call(self, *args, **options)
      end
      MX.eval(layer.call(x, indices))
      assert_equal 3, calls
    ensure
      klass.define_method(:call, original)
    end
  end

  def test_input_gradients
    layer = build
    x, indices = inputs(1, 5)
    expected = MX.grad(->(input) { reference(layer, input, indices).sum }).call(x)
    actual = MX.grad(->(input) { layer.call(input, indices).sum }).call(x)
    assert_close expected, actual
  end

  private

  def build(quantized: false)
    layer = Layers::SwitchGLU.new(32, 64, 4)
    if quantized
      %w[gate_proj up_proj down_proj].each do |key|
        layer[key] = layer[key].to_quantized(group_size: 32, bits: 4)
      end
    end
    layer.eval
  end

  def inputs(*shape)
    x = MX.random_uniform([*shape, 32], -0.5, 0.5, MX.float32)
    indices = (MX.arange(shape.reduce(:*) * 2) * 3 % 4).reshape(*shape, 2)
    [x, indices]
  end

  # Independent unsorted dispatch, even above the sorting threshold.
  def reference(layer, x, indices)
    input = MX.expand_dims(x, [-2, -3])
    up = layer.up_proj.call(input, indices)
    gate = layer.gate_proj.call(input, indices)
    MX.squeeze(layer.down_proj.call(layer.activation.call(up, gate), indices), -2)
  end

  def assert_close(expected, actual)
    assert_equal expected.shape, actual.shape
    assert_equal expected.dtype, actual.dtype
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
  end
end

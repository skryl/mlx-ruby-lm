# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/models/shared/causal_conv"

class CausalConvTest < Minitest::Test
  MX = MLX::Core
  Shared = MlxLm::Models::Shared

  def test_cached_depthwise_windows_use_live_weights_and_float_accumulation
    [MX.float32, MX.float16, MX.bfloat16].each do |dtype|
      [[1, 3, 1024, false], [2, 4, 2048, true]].each do |batch, width, channels, bias|
        conv = Shared.depthwise_conv(channels, width, bias: bias)
        conv.bias = values([channels], dtype) if bias
        cache = MlxLm::ArraysCache.new(1)
        cache[0] = values([batch, channels, width - 1], dtype).swapaxes(1, 2)
        # Both the channel slice and the checkpoint's kernel are strided.
        x = values([batch, 1, 2 * channels], dtype)[:all, :all, (0...2 * channels).step(2)]
        3.times do |i|
          conv.weight = values([width, channels, 1], dtype, i).swapaxes(0, 1)
          window = MX.concatenate([cache[0], x], 1)
          expected = conv.call(window)
          actual = Shared.causal_conv(x, conv, cache, 0)
          assert_equal dtype, actual.dtype
          assert MX.array_equal(expected, actual)
          assert MX.array_equal(window[:all, 1.., :all], cache[0])
        end
      end
    end
  end

  def test_custom_and_grouped_convolutions_keep_layer_dispatch
    channels = 1024
    x = values([2, 1, channels], MX.float32)
    conv = Shared.depthwise_conv(channels, 3)
    cache = MlxLm::ArraysCache.new(1)
    Shared.causal_conv(x, conv, cache, 0)
    conv.define_singleton_method(:call) { |input| super(input) + 2.0 }
    grouped = MLX::NN::Conv1d.new(channels, channels, 3, groups: channels / 2, stride: 2)
    [conv, grouped].each do |layer|
      window = MX.concatenate([cache[0], x], 1)
      actual = Shared.causal_conv(x, layer, cache, 0)
      assert MX.array_equal(layer.call(window), actual)
      assert MX.array_equal(window[:all, 1.., :all], cache[0])
    end
  end

  def test_redefined_conv1d_class_is_called_after_warmup
    conv = Shared.depthwise_conv(1024, 4)
    cache = MlxLm::ArraysCache.new(1)
    x = values([1, 1, 1024], MX.float32)
    MX.eval(Shared.causal_conv(x, conv, cache, 0))
    klass = MLX::NN::Conv1d
    original = klass.instance_method(:call)
    calls = 0
    begin
      klass.define_method(:call) do |input|
        calls += 1
        original.bind_call(self, input)
      end
      MX.eval(Shared.causal_conv(x, conv, cache, 0))
      assert_equal 1, calls
    ensure
      klass.define_method(:call, original)
    end
  end

  def test_short_prompt_and_uneven_decode_preserve_valid_history
    conv = Shared.depthwise_conv(1024, 4)
    cache = MlxLm::ArraysCache.new(1)
    prompt = values([2, 3, 1024], MX.float32)
    Shared.causal_conv(prompt, conv, cache, 0)
    assert MX.array_equal(prompt, cache[0])

    x = values([2, 1, 1024], MX.float32)
    cache.lengths = MX.array([0, 1])
    Shared.causal_conv(x, conv, cache, 0, mask: MX.array([[false], [true]]))
    assert MX.array_equal(prompt[0], cache[0][0])
    assert MX.array_equal(MX.concatenate([prompt[1, 1..], x[1]], 0), cache[0][1])
  end

  private

  def values(shape, dtype, offset = 0)
    x = MX.arange(0, shape.reduce(:*), 1, MX.float32)
    (((x + offset) % 101 - 50) / 64).reshape(shape).astype(dtype)
  end
end

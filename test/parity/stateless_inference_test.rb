# frozen_string_literal: true

require_relative "../test_helper"

class StatelessInferenceTest < Minitest::Test
  MX = MLX::Core
  Llama = MlxLm::Models::Llama
  Inference = MlxLm::Models::Shared::Inference

  def setup
    @args = Llama::ModelArgs.new(hidden_size: 16, num_hidden_layers: 2, num_attention_heads: 2,
                                intermediate_size: 32, vocab_size: 16)
    @model = Llama::Model.new(@args).eval
    @input = MX.array([[1, 3, 0]], dtype: MX.int32)
  end

  def test_repeated_inputs_do_not_reuse_values_and_the_graph_is_bounded
    expected = eager
    warm
    assert_close expected, @model.call(@input)
    graph = active_graph
    refute_nil graph if eligible?
    other = MX.array([[2, 1, 4]], dtype: MX.int32)
    assert_close eager(other), @model.call(other)
    assert_same graph, active_graph
    refute MX.array_equal(expected, @model.call(other))

    shorter = MX.array([[1]], dtype: MX.int32)
    assert_close eager(shorter), @model.call(shorter)
    assert_nil active_graph
    warm(shorter)
    refute_same graph, active_graph if eligible?
  end

  def test_changed_parameters_and_scalar_settings
    warm
    layer = @model.model.norm
    layer.weight = MX.zeros_like(layer.weight)
    assert_close eager, @model.call(@input)
    assert_nil active_graph
    warm
    layer.weight[0] = 1.0
    assert_close eager, @model.call(@input)
    assert_nil active_graph
    warm
    layer.eps = 0.7
    assert_close eager, @model.call(@input)
    assert_nil active_graph
    warm
    @model.layers.reverse!
    assert_close eager, @model.call(@input)
    assert_nil active_graph
  end

  def test_no_trace_for_cache_embeddings_training_hooks_or_unknown_subclasses
    layer = @model.model.norm
    cache = @model.make_cache
    @model.call(@input, cache: cache)
    assert_equal [3, 3], cache.map(&:offset)
    embeddings = @model.model.embed_tokens.call(@input)
    5.times { @model.call(@input, input_embeddings: embeddings) }
    assert_nil active_graph
    @model.train
    warm
    assert_nil active_graph
    @model.eval
    warm

    calls = 0
    layer.define_singleton_method(:call) { |x| calls += 1; super(x) + 1.0 }
    expected = eager
    warm
    assert_close expected, @model.call(@input)
    assert_equal 8, calls
    assert_nil active_graph

    @model = Llama::Model.new(@args).eval
    custom = Class.new(MLX::NN::RMSNorm) do
      def call(x) = super + 0.5
    end
    @model.model.norm = custom.new(16).eval
    warm
    assert_nil active_graph
    assert_close eager, @model.call(@input)

    @model = Class.new(Llama::Model).new(@args).eval
    warm
    assert_nil active_graph
  end

  def test_runtime_toggles_and_transforms_use_the_live_layers
    warm
    graph = active_graph
    MX.disable_compile
    begin
      assert_close eager, @model.call(@input)
    ensure
      MX.enable_compile
    end
    warm
    refute_same graph, active_graph if eligible?
    layer = @model.model.norm
    saved = layer.weight
    fn = lambda do |w|
      layer.weight = w
      begin
        MX.sum(@model.call(@input))
      ensure
        layer.weight = saved
      end
    end
    gradient = MX.grad(fn).call(saved)
    assert_equal saved.shape, gradient.shape
    assert MX.any(MX.abs(gradient) > 0.0).item
    assert_same saved, layer.weight
    assert_close eager, @model.call(@input)
    ir = MLX::ONNX.export_graph_ir(@model.method(:call), @input)
    assert_includes ir.fetch("nodes").map { |node| node.fetch("op") }, "Matmul"
  ensure
    MX.disable_compile if ENV.key?("MLX_DISABLE_COMPILE")
  end

  private

  def eligible?
    MX.respond_to?(:compile_key) && MX.compile_key(@input) &&
      (MX.default_device.type == :gpu || MX::Fast.respond_to?(:compile_graph))
  end

  def active_graph
    @model.instance_variable_get(:@_inference_plan)&.instance_variable_get(:@graph)
  end

  def warm(x = @input)
    6.times { MX.eval(@model.call(x)) }
  end

  def eager(x = @input)
    @model.call(x, input_embeddings: @model.model.embed_tokens.call(x))
  end

  def assert_close(expected, actual)
    assert_equal expected.shape, actual.shape
    assert_equal expected.dtype, actual.dtype
    assert MX.allclose(expected, actual, atol: 1e-4, rtol: 1e-4)
  end
end


# frozen_string_literal: true

require_relative "../main_model_parity_helpers"

class Lfm3Test < Minitest::Test
  include MainModelParityHelpers

  def test_gated_full_and_sliding_attention_with_convolution
    model = assert_main_reference("lfm3")
    caches = model.make_cache
    assert_equal [MlxLm::ArraysCache, MlxLm::RotatingKVCache, MlxLm::KVCache],
                 caches.map(&:class)
    assert_instance_of MlxLm::Models::ProportionalRoPE, model.layers.last.self_attn.rope
    assert_equal 4, caches[1].max_size
  end

  def test_tied_checkpoint_prefix_gate_and_convolution
    mx = MLX::Core
    cfg = main_model_config("lfm3").merge("tie_word_embeddings" => true, "use_sandwich_norm" => false)
    klass, args_class = MlxLm::Models.get_classes(cfg)
    model = klass.new(args_class.from_dict(cfg))
    weights = MLX::Utils.tree_flatten(model.parameters).to_h
    refute weights.keys.any? { |k| k.include?(".post_") }
    checkpoint = weights.to_h do |key, value|
      value = value.transpose(0, 2, 1) if key.end_with?("conv.weight")
      ["language_model." + key.sub(".self_attn.gate_proj.", ".self_attn.g_proj."), value]
    end
    checkpoint["language_model.lm_head.weight"] = mx.zeros([1])
    model.load_weights(model.sanitize(checkpoint), strict: true)
    tokens = mx.array([[1, 4, 5, 3, 7, 2]])
    output = model.call(tokens)
    embedded = model.model.embed_tokens.call(tokens)
    assert_arrays_close output.to_a, model.call(nil, input_embeddings: embedded).to_a
    cache = model.make_cache
    parts = tokens.shape[1].times.map { |i| model.call(tokens[:all, i..i], cache: cache) }
    assert_arrays_close output.to_a, mx.concatenate(parts, 1).to_a, atol: 1e-4
  end
end

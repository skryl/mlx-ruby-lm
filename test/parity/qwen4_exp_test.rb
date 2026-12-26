
# frozen_string_literal: true

require_relative "../main_model_parity_helpers"

class Qwen4ExpTest < Minitest::Test
  include MainModelParityHelpers

  def test_upstream_sparse_attention_recurrent_and_ngram_cache
    model = assert_main_reference("qwen4_exp")
    cache = model.make_cache
    assert_equal [MlxLm::ArraysCache, MlxLm::CacheList], cache.map(&:class)
    assert_equal 4, cache.first.cache.size
    assert_equal 2, cache.last.caches.size
    refute model.quant_predicate.call("model.layers.0.mlp.gate", nil)
    assert model.quant_predicate.call("model.layers.0.mlp.switch_mlp.gate_proj", nil)
  end

  def test_gathered_queries_match_dense_mask_and_left_padded_decode
    mx = MLX::Core
    model = with_checkpoint("sparse_prefill_min_context" => 0)
    dense = with_checkpoint("sparse_attention" => false)
    # Cross the 128-query chunk boundary and force selection above the budget.
    input = (mx.arange(133).reshape(1, 133) * 3 + 1) % 31
    actual = model.call(input, input_embeddings: model.model.embed_tokens.call(input))
    expected = dense.call(input)
    assert_operator (actual - expected).abs.max.item, :<, 1e-4

    tokens = mx.array([[0, 0, 1, 3, 5, 7, 2, 11], [2, 4, 6, 8, 10, 12, 14, 16]])
    padding = [2, 0]
    cache = [
      MlxLm::ArraysCache.new(4, left_padding: padding),
      MlxLm::CacheList.new(*Array.new(2) { MlxLm::BatchKVCache.new(left_padding: padding) }),
    ]
    model.call(tokens[:all, 0...-1], cache: cache)
    decoded = model.call(tokens[:all, -1..], cache: cache)
    padding.each_with_index do |pad, i|
      reference = dense.call(tokens[i..i, pad..])
      assert_arrays_close reference[0, -1].to_a, decoded[i, 0].to_a, atol: 1e-4
    end
  end

  def test_checkpoint_conversion_and_ngram_constants
    mx = MLX::Core
    model = with_checkpoint
    converted = MLX::Utils.tree_flatten(model.parameters).to_h
    base = "model.layers.0."
    ple = base + "ple.ple_embedding."
    table = ple + "ngram_embedding."
    table_data = mx.concatenate(Array.new(4) { |h| converted.fetch("#{table}#{h}.weight") }, 0)
    head = base + "attn_hyper_connection."
    mlp = base + "mlp."
    routed = mlp + "switch_mlp."
    # Unfold one layer into HF names and a pair of equal-sized table shards.
    source = converted.reject { |key, _| key.start_with?(table, routed) }
    source[mlp + "experts.gate_up_proj"] = mx.concatenate(
      [converted.fetch(routed + "gate_proj.weight"), converted.fetch(routed + "up_proj.weight")], -2
    )
    source[mlp + "experts.down_proj"] = converted.fetch(routed + "down_proj.weight")
    source[head + "input_mix_weight_down.weight"], source[head + "block_inject_weight.weight"] =
      mx.split(source.fetch(head + "input_mix_weight_down.weight"), [4], 0)
    mx.split(table_data, 2, 0).each_with_index { |v, i| source["#{table}shard_#{i}.weight"] = v }
    # These are the upstream values for the fixture's seed and vocabulary.
    source[ple + "layer_multipliers"] = mx.array(
      [256496738022509279, 251627398771002343, 55314113489879221], dtype: mx.int64
    )
    source[ple + "ngram_heads_vocab_sizes"] = mx.array([17, 19, 23, 29])
    source[ple + "ngram_heads_offsets"] = mx.array([0, 17, 36, 59])
    source = source.to_h do |key, value|
      value = value - 1.0 if key.end_with?(*model.class::FOLD_ONE)
      value = value.transpose(0, 2, 1) if key.end_with?("conv1d.weight")
      [key.sub(/\Amodel\./, "model.language_model."), value]
    end
    source["model.visual.proj.weight"] = source["mtp.unused"] = mx.zeros([1])
    restored = model.sanitize(source)
    assert_equal converted.keys.sort, restored.keys.sort
    converted.each { |key, value| assert_operator (value - restored.fetch(key)).abs.max.item, :<, 1e-6, key }
    model.load_weights(restored, strict: true)
    wrong = source.merge("model.language_model.layers.0.ple.ple_embedding.layer_multipliers" => mx.zeros([3]))
    assert_raises(ArgumentError) { model.sanitize(wrong) }
  end

  def test_per_sequence_history_and_sigmoid_gate
    mx = MLX::Core
    model = with_checkpoint("output_gate_type" => "sigmoid")
    tokens = mx.array([[1, 4, 2, 9, 5, 8], [4, 5, 6, 7, 1, 3]])
    cache = model.make_cache
    cache.first.prepare(lengths: [4, 6])
    model.call(tokens, cache: cache)
    # A right-padded row retains only tokens up through its true length.
    assert_equal [[2, 9], [1, 3]], (cache.first[3] ^ 2).to_a
    assert_equal [2, 6, 32], cache.first[2].shape
    full = model.call(tokens)
    cache = model.make_cache
    steps = tokens.shape[1].times.map { |i| model.call(tokens[:all, i..i], cache: cache) }
    assert_arrays_close full.to_a, mx.concatenate(steps, 1).to_a, atol: 1e-4
  end

  private

  def with_checkpoint(overrides = {})
    cfg = main_model_config("qwen4_exp")
    cfg.fetch("text_config").merge!(overrides)
    klass, args = MlxLm::Models.get_classes(cfg)
    model = klass.new(args.from_dict(cfg))
    model.load_weights(File.join(MAIN_FIXTURES, "qwen4_exp.safetensors"), strict: true)
    model.eval
    model
  end
end

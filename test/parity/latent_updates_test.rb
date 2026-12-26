# frozen_string_literal: true

require_relative "../model_parity_helpers"

class LatentUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/latent_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_alternate_attention_routing_and_shared_layer_settings
    yarn = CONFIGS.fetch("deepseek_v2").fetch("rope_scaling")
    configs = {
      "deepseek_v2" => CONFIGS.fetch("deepseek_v2").merge(
        "q_lora_rank" => 8, "topk_method" => "greedy", "n_shared_experts" => nil
      ),
      "deepseek_v3" => CONFIGS.fetch("deepseek_v3").merge(
        "q_lora_rank" => nil, "rope_scaling" => yarn, "norm_topk_prob" => false, "num_experts_per_tok" => 1
      ),
      "glm4_moe_lite" => CONFIGS.fetch("glm4_moe_lite").merge(
        "q_lora_rank" => nil, "rope_scaling" => yarn, "n_shared_experts" => nil, "attention_bias" => true
      ),
      "glm4_moe" => CONFIGS.fetch("glm4_moe").merge(
        "n_shared_experts" => nil, "use_qk_norm" => false, "attention_bias" => false
      ),
      "dots1" => CONFIGS.fetch("dots1").merge("tie_word_embeddings" => false, "num_experts_per_tok" => 1),
      "Klear" => CONFIGS.fetch("Klear").merge("mlp_only_layers" => [], "norm_topk_prob" => false),
      "longcat_flash" => CONFIGS.fetch("longcat_flash").merge(
        "zero_expert_num" => 0, "norm_topk_prob" => false, "router_bias" => false, "rope_scaling" => yarn
      ),
      "longcat_flash_ngram" => CONFIGS.fetch("longcat_flash_ngram").merge(
        "emb_neighbor_num" => 2, "emb_split_num" => 1, "moe_topk" => 1
      ),
      "kimi_linear" => CONFIGS.fetch("kimi_linear").merge(
        "qk_rope_head_dim" => 0, "qk_nope_head_dim" => nil, "v_head_dim" => nil, "tie_word_embeddings" => true,
        "moe_router_activation_func" => "softmax", "num_shared_experts" => 0, "moe_renormalize" => false,
        "linear_attn_config" => {"kda_layers" => [2], "num_heads" => 4, "head_dim" => 4}
      ),
      "gemma3n" => CONFIGS.fetch("gemma3n").merge(
        "text_config" => CONFIGS.fetch("gemma3n").fetch("text_config").merge(
          "activation_sparsity_pattern" => nil, "intermediate_size" => 24, "num_kv_shared_layers" => 0,
          "altup_active_idx" => 1, "altup_correct_scale" => false, "altup_coef_clip" => nil,
          "final_logit_softcapping" => nil
        )
      ),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_prompt_cache_round_trip_and_sharding
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    CONFIGS.each_key do |name|
      mx.random_seed(19)
      model = build_model(name)
      # Gemma 3n reads shared KV only when a cache has been supplied.
      expected = model.call(tokens, cache: MlxLm::Cache.make_prompt_cache(model))
      cache = MlxLm::Cache.make_prompt_cache(model)
      prefill = model.call(tokens[:all, 0...2], cache: cache)
      Dir.mktmpdir do |dir|
        path = File.join(dir, "prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        cache = MlxLm::Cache.load_prompt_cache(path)
      end
      middle = model.call(tokens[:all, 2...5], cache: cache)
      last = model.call(tokens[:all, 5..], cache: cache)
      actual = mx.concatenate([prefill, middle, last], 1)
      assert_operator (actual - expected).abs.max.item, :<, 1e-4, name
      next unless model.respond_to?(:shard)

      model.shard
      assert_operator (model.call(tokens) - expected).abs.max.item, :<, 1e-4, name
    end
  end

  def test_cache_layout_and_pipeline_partitions
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[deepseek_v2 deepseek_v3 glm4_moe_lite].each do |name|
      model = build_model(name)
      cache = MlxLm::Cache.make_prompt_cache(model)
      model.call(tokens, cache: cache)
      heads = name == "deepseek_v2" ? 4 : 1
      k, v = cache.first.keys_and_values
      assert_equal [2, heads, 6, 8], k.shape
      assert_equal [2, heads, 6, 4], v.shape
      group = Struct.new(:size, :rank).new(2, 1)
      model.model.pipeline(group)
      model.shard(group)
      assert_equal 1, model.layers.length
      attention = model.layers.first.self_attn
      assert_equal 2, attention.num_heads
      assert_equal [2, 8, 4], attention.embed_q.weight.shape unless name == "deepseek_v2"
    end
    model = build_model("longcat_flash")
    caches = model.make_cache
    model.call(tokens, cache: caches)
    caches.each { |pair| assert_equal [6, 6], pair.caches.map(&:offset) }
  end

  def test_gemma_shared_positions_and_per_layer_embeddings
    mx = MLX::Core
    model = build_model("gemma3n")
    lm = model.language_model
    assert_equal [0, 1, 0, 1], lm.layer_idx_to_cache_idx
    cache = model.make_cache
    assert_equal [MlxLm::RotatingKVCache, MlxLm::KVCache], cache.map(&:class)
    tokens = mx.array(TOKENS, dtype: mx.int32)
    embeddings = lm.embed_tokens.call(tokens) * Math.sqrt(lm.config.hidden_size)
    expected = model.call(tokens, cache: cache)
    assert_equal [6, 6], cache.map(&:offset)
    actual = model.call(tokens, cache: model.make_cache, input_embeddings: embeddings)
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
    # Token IDs outside the per-layer vocabulary use its zero entry.
    per_layer = lm.get_per_layer_inputs(mx.array([[0, 8, 31]], dtype: mx.int32))
    assert_equal per_layer[0, 0].to_a, per_layer[0, 1].to_a
    assert_equal per_layer[0, 0].to_a, per_layer[0, 2].to_a
    assert_operator actual.abs.max.item, :<=, 4.0
  end

  def test_group_selection_uses_unbiased_weights_and_identity_experts
    mx = MLX::Core
    gates = mx.array([[[0.1, 0.2, 1.0, 2.0]]])
    bias = mx.array([1.5, 1.0, 0.0, 0.0])
    indices, weights = MlxLm::Models::Dots1.group_expert_select(gates, bias, 2, 2, 1, 1.5, true)
    assert_equal [[[0, 1]]], indices.to_a
    uncorrected = mx.sigmoid(gates[:ellipsis, 0...2])
    expected = uncorrected / uncorrected.sum(axis: -1, keepdims: true) * 1.5
    assert_operator (expected - weights).abs.max.item, :<, 1e-6

    moe = build_model("longcat_flash").layers.first.mlp
    moe.router.e_score_correction_bias = mx.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0])
    x = mx.arange(0, 32, 1, mx.float32).reshape(2, 1, 16) / 32
    assert_operator (moe.call(x) - x * 1.25).abs.max.item, :<, 1e-5
  end

  def test_sparse_layers_after_dense_prefix_and_kimi_conversion
    mx = MLX::Core
    weights = {}
    4.times do |i|
      %w[gate_proj up_proj down_proj].each do |proj|
        weights["model.layers.1.mlp.experts.#{i}.#{proj}.weight"] = mx.ones([2, 2]) * i
      end
    end
    %w[dots1 Klear].each do |name|
      stacked = build_model(name).sanitize(weights.dup)
      assert_equal 3, stacked.length
      assert_equal [0, 1, 2, 3], stacked.fetch("model.layers.1.mlp.experts.up_proj.weight")[:all, 0, 0].to_a
    end
    model = build_model("kimi_linear", "tie_word_embeddings" => true)
    prefix = "model.layers.0.self_attn"
    moe = "model.layers.1.block_sparse_moe"
    weights = {
      "#{prefix}.q_conv1d.weight" => mx.ones([16, 1, 3]),
      "#{prefix}.dt_bias" => mx.ones([2, 8]),
      "#{moe}.gate.weight" => mx.ones([4, 16]),
      "#{moe}.gate.e_score_correction_bias" => mx.ones([4]),
      "#{moe}.shared_experts.up_proj.weight" => mx.ones([12, 16]),
      "model.mtp.1.weight" => mx.ones([4]),
      "lm_head.weight" => mx.ones([32, 16]),
    }
    4.times { |i| weights["#{moe}.experts.#{i}.w2.weight"] = mx.ones([16, 12]) }
    converted = model.sanitize(weights)
    assert_equal 6, converted.size
    assert_equal [16, 3, 1], converted.fetch("#{prefix}.q_conv.conv.weight").shape
    assert_equal [16], converted.fetch("#{prefix}.dt_bias").shape
    mlp = "model.layers.1.mlp"
    assert_equal [4, 16], converted.fetch("#{mlp}.gate.weight").shape
    assert_equal [4], converted.fetch("#{mlp}.e_score_correction_bias").shape
    assert_equal [12, 16], converted.fetch("#{mlp}.shared_experts.up_proj.weight").shape
    assert_equal [4, 16, 12], converted.fetch("#{mlp}.switch_mlp.down_proj.weight").shape
    refute model.cast_predicate.call("#{prefix}.A_log")
    refute model.cast_predicate.call("#{prefix}.dt_bias")
    refute model.cast_predicate.call("#{mlp}.e_score_correction_bias")
    assert_equal 8, model.quant_predicate.call("#{mlp}.gate", nil).fetch("bits")
  end

  def test_packed_and_fp8_checkpoint_weights
    mx = MLX::Core
    model = build_model("deepseek_v3")
    prefix = "model.layers.0.self_attn"
    result = model.sanitize(
      "#{prefix}.kv_b_proj.weight_scale_inv" => mx.array([[1.5]]),
      "#{prefix}.kv_b_proj.weight" => mx.to_fp8(mx.ones([32, 8])),
      "#{prefix}.rotary_emb.inv_freq" => mx.ones([2]),
      "model.layers.61.mlp.weight" => mx.ones([2]),
      "lm_head.weight_shape" => mx.array([32, 16]),
      "lm_head.weight_packed" => mx.ones([32, 2], mx.int32),
      "lm_head.weight_scale" => mx.ones([32, 1]) * 0.25
    )
    assert_equal 5, result.size
    assert_equal [4, 8, 4], result.fetch("#{prefix}.embed_q.weight").shape
    assert_equal mx.bfloat16, result.fetch("#{prefix}.unembed_out.weight").dtype
    assert_equal 1.5, result.fetch("#{prefix}.unembed_out.weight")[0, 0, 0].item
    assert_equal mx.uint32, result.fetch("lm_head.weight").dtype
    assert_equal(-2.0, result.fetch("lm_head.biases")[0, 0].item)
  end

  def test_quantized_absorption_preserves_split_and_group_size
    mx = MLX::Core
    prefix = "model.layers.0.self_attn"
    overrides = {"kv_lora_rank" => 32, "qk_nope_head_dim" => 32, "v_head_dim" => 16}
    original = mx.arange(0, 192 * 32, 1, mx.float32).reshape(192, 32) / 64
    packed = mx.quantize(original, group_size: 32, bits: 4)
    raw = mx.dequantize(*packed, group_size: 32, bits: 4).reshape(4, 48, 32)
    wk, wv = mx.split(raw, [32], 1)
    expected = {"embed_q" => wk.swapaxes(1, 2), "unembed_out" => wv}
    suffixes = %w[weight scales biases]
    %w[deepseek_v3 glm4_moe_lite longcat_flash kimi_linear].each do |name|
      path = name == "longcat_flash" ? "#{prefix}.1" : prefix
      weights = suffixes.zip(packed).to_h.transform_keys { |s| "#{path}.kv_b_proj.#{s}" }
      converted = build_model(name, overrides).sanitize(weights)
      assert_equal 6, converted.size
      expected.each do |key, tensor|
        reference = mx.quantize(mx.contiguous(tensor), group_size: 32, bits: 4)
        suffixes.zip(reference).each do |suffix, value|
          actual = converted.fetch("#{path}.#{key}.#{suffix}")
          assert mx.array_equal(value, actual), "#{name} #{key} #{suffix}"
        end
      end
    end
  end

  def test_right_padded_convolution_and_ngram_context
    mx = MLX::Core
    lengths = [2, 5]
    tokens = mx.array(TOKENS, dtype: mx.int32)
    kimi = build_model("kimi_linear")
    longcat = build_model("longcat_flash_ngram")
    %w[kimi_linear longcat_flash_ngram].each do |name|
      if name == "kimi_linear"
        layer = kimi.layers.first.self_attn
        inputs = kimi.model.embed_tokens.call(tokens)
        cache = kimi.make_cache.first
        cache.prepare(lengths: lengths)
        layer.call(inputs[:all, 0...5], mask: cache.make_mask(5), cache: cache)
      else
        layer = longcat.model.ngram_embeddings
        inputs = tokens
        cache = longcat.make_cache.first
        cache.prepare(lengths: lengths)
        layer.call(inputs[:all, 0...5], cache: cache)
      end
      cache.finalize
      decoded = layer.call(inputs[:all, -1..], cache: cache)
      lengths.each_with_index do |length, i|
        row = inputs[i...(i + 1)]
        reference = layer.call(mx.concatenate([row[:all, 0...length], row[:all, -1..]], 1))
        assert_operator (decoded[i, 0] - reference[0, -1]).abs.max.item, :<, 1e-5, name
      end
    end
  end

  private

  def build_model(name, overrides = {})
    config = CONFIGS.fetch(name).merge(overrides)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model = model_class.new(args_class.from_dict(config))
    model.eval
    model
  end
end

# frozen_string_literal: true

require_relative "../model_parity_helpers"

class MixtureUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/mixture_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_alternate_routing_and_attention_paths
    configs = {
      "deepseek_v32" => CONFIGS.fetch("deepseek_v32").merge(
        "index_topk" => 32, "n_shared_experts" => nil, "num_experts_per_tok" => 1,
        "rope_scaling" => {"type" => "yarn", "factor" => 4, "mscale_all_dim" => 0.5,
                           "original_max_position_embeddings" => 32}
      ),
      "nemotron_h" => CONFIGS.fetch("nemotron_h").merge(
        "hybrid_override_pattern" => "*EM-", "moe_latent_size" => nil, "n_shared_experts" => nil,
        "mlp_bias" => false, "time_step_limit" => [0.01, 0.25]
      ),
      "minimax" => CONFIGS.fetch("minimax").merge("use_qk_norm" => false, "tie_word_embeddings" => true),
      "lfm2_moe" => CONFIGS.fetch("lfm2_moe").merge(
        "use_expert_bias" => false, "norm_topk_prob" => false, "full_attn_idxs" => [1]
      ),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_sparse_and_recurrent_cache_round_trip
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[deepseek_v32 glm_moe_dsa nemotron_h lfm2_moe].each do |name|
      mx.random_seed(19)
      model = build_model(name)
      full = model.call(tokens)
      cache = model.make_cache
      # The sparse models initially have fewer keys than the indexer's top-k.
      prefill = model.call(tokens[:all, 0...2], cache: cache)
      Dir.mktmpdir do |dir|
        path = File.join(dir, "prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        cache = MlxLm::Cache.load_prompt_cache(path)
      end
      middle = model.call(tokens[:all, 2...5], cache: cache)
      last = model.call(tokens[:all, 5..], cache: cache)
      actual = mx.concatenate([prefill, middle, last], 1)
      assert_operator (actual - full).abs.max.item, :<, 1e-4, name
    end
  end

  def test_left_padded_indexer_masks
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    model = build_model("deepseek_v32")
    caches = model.layers.map do
      MlxLm::CacheList.new(*Array.new(2) { MlxLm::BatchKVCache.new(left_padding: [0, 2]) })
    end
    model.call(tokens[:all, 0...-1], cache: caches)
    decoded = model.call(tokens[:all, -1..], cache: caches)
    [0, 2].each_with_index do |padding, i|
      sequence = tokens[i...(i + 1), padding..]
      expected = model.call(sequence)[0, -1]
      assert_operator (decoded[i, 0] - expected).abs.max.item, :<, 1e-4
    end
  end

  def test_tensor_and_pipeline_partitions
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[minimax deepseek_v32 glm_moe_dsa].each do |name|
      model = build_model(name)
      expected = model.call(tokens)
      model.shard
      assert_operator (model.call(tokens) - expected).abs.max.item, :<, 1e-4, name
    end
    group = Struct.new(:size, :rank).new(2, 1)
    mini = build_model("minimax")
    mini.layers.first.self_attn.k_norm.weight = mx.arange(0, 16, 1, mx.float32)
    mini.shard(group)
    assert_equal (8...16).to_a, mini.layers.first.self_attn.k_norm.weight.to_a
    assert_equal [16], mini.layers.first.self_attn.q_norm.weight.shape
    model = build_model("deepseek_v32")
    model.model.pipeline(group)
    model.shard(group)
    assert_equal 1, model.make_cache.length
    assert_equal [2, 8, 4], model.layers.first.self_attn.embed_q.weight.shape
  end

  def test_checkpoint_conversion_and_precision_exceptions
    mx = MLX::Core
    model = build_model("deepseek_v32")
    prefix = "model.layers.0.self_attn"
    result = model.sanitize(
      "#{prefix}.kv_b_proj.weight_scale_inv" => mx.array([[1.5]]),
      "#{prefix}.kv_b_proj.weight" => mx.to_fp8(mx.ones([32, 8])),
      "model.layers.2.mlp.weight" => mx.ones([8, 8])
    )
    assert_equal 2, result.size
    assert_equal [4, 8, 4], result.fetch("#{prefix}.embed_q.weight").shape
    assert_equal 1.5, result.fetch("#{prefix}.unembed_out.weight")[0, 0, 0].item
    refute model.cast_predicate.call("model.layers.1.mlp.gate.e_score_correction_bias")

    model = build_model("minimax")
    prefix = "model.layers.0.block_sparse_moe"
    weights = {}
    4.times do |i|
      weights["#{prefix}.experts.#{i}.w3.weight"] = mx.to_fp8(mx.ones([8, 4]))
      weights["#{prefix}.experts.#{i}.w3.weight_scale_inv"] = mx.array([[0.5 + i]])
    end
    stacked = model.sanitize(weights).fetch("#{prefix}.switch_mlp.up_proj.weight")
    assert_equal [0.5, 1.5, 2.5, 3.5], stacked[:all, 0, 0].to_a
    assert_equal mx.bfloat16, stacked.dtype

    model = build_model("nemotron_h")
    refute model.cast_predicate.call("backbone.layers.0.mixer.A_log")
    assert_empty model.sanitize("mtp.layers.0.weight" => mx.ones([4, 4]))
    assert_raises(ArgumentError) { build_model("nemotron_h", "layer_types" => ["unknown"]) }
    legacy = build_model("nemotron_h", "layers_block_type" => %w[attention conv mamba])
    assert_equal %w[* M M], legacy.args.hybrid_override_pattern
    assert_equal 3, legacy.args.num_hidden_layers
  end

  def test_granite_and_mixtral_checkpoint_controls
    mx = MLX::Core
    head = {"lm_head.weight" => mx.ones([32, 16])}
    assert_empty build_model("granite").sanitize(head)
    assert_empty build_model("mixtral").sanitize(head)
    assert_equal head, build_model("granitemoe").sanitize(head)
    expected = {group_size: 64, bits: 8}
    assert_equal expected, build_model("granite").quant_predicate.call("model.layers.0.self_attn.o_proj", nil)
    assert_equal expected, build_model("granitemoe").quant_predicate.call("block_sparse_moe.router.layer", nil)
    assert_equal expected, build_model("lfm2_moe").quant_predicate.call("feed_forward.gate", nil)
  end

  private

  def build_model(name, overrides = {})
    config = CONFIGS.fetch(name).merge(overrides)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model_class.new(args_class.from_dict(config))
  end
end

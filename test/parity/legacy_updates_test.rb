# frozen_string_literal: true

require_relative "../model_parity_helpers"

class LegacyUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/legacy_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_alternate_norms_expert_routing_and_projection_shapes
    configs = {
      "baichuan_m1" => CONFIGS.fetch("baichuan_m1").merge(
        "num_swa_attention_heads" => 2, "num_swa_key_value_heads" => 1
      ),
      "cohere" => CONFIGS.fetch("cohere").merge(
        "num_key_value_heads" => 1, "use_qk_norm" => true, "attention_bias" => true, "layer_norm_bias" => true
      ),
      "ernie4_5_moe" => CONFIGS.fetch("ernie4_5_moe").merge(
        "num_hidden_layers" => 3, "head_dim" => 16, "moe_layer_interval" => 2, "use_bias" => true,
        "moe_k" => 2, "moe_num_experts" => 4, "moe_num_shared_experts" => 0, "moe_gate_act" => "sigmoid",
        "moe_layer_start_index" => [1, 2], "moe_layer_end_index" => [1, 2], "tie_word_embeddings" => true
      ),
      "gemma" => CONFIGS.fetch("gemma").merge("rope_traditional" => true, "head_dim" => 16),
      "gpt_neox" => CONFIGS.fetch("gpt_neox").merge("use_parallel_residual" => false),
      "mamba2" => CONFIGS.fetch("mamba2").merge(
        "use_conv_bias" => false, "use_bias" => false, "n_groups" => 1, "tie_word_embeddings" => false
      ),
      "recurrent_gemma" => CONFIGS.fetch("recurrent_gemma").merge(
        "embeddings_scale_by_sqrt_dim" => false, "block_types" => %w[attention recurrent recurrent]
      ),
      "solar_open" => CONFIGS.fetch("solar_open").merge(
        "num_experts_per_tok" => 2, "use_qk_norm" => true, "tie_word_embeddings" => false
      ),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_chunked_prefill_across_window_and_cache_restore
    mx = MLX::Core
    tokens = mx.arange(32).reshape(2, 16)
    CONFIGS.each_key do |name|
      mx.random_seed(42)
      model = build_model(name)
      expected = model.call(tokens)
      cache = MlxLm::Cache.make_prompt_cache(model)
      prefix = model.call(tokens[:all, 0...7], cache: cache)
      Dir.mktmpdir do |dir|
        path = File.join(dir, "cache.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        cache = MlxLm::Cache.load_prompt_cache(path)
      end
      middle = model.call(tokens[:all, 7...15], cache: cache)
      last = model.call(tokens[:all, -1..], cache: cache)
      actual = mx.concatenate([prefix, middle, last], 1)
      assert_operator (actual - expected).abs.max.item, :<, 1e-4, name
      if model.respond_to?(:shard)
        model.shard
        assert_operator (model.call(tokens) - expected).abs.max.item, :<, 1e-4, name
      end
    end
  end

  def test_gpt_neox_sanitize_resolves_both_residual_norms_and_output_projection
    model = build_model("gpt_neox")
    params = MLX::Utils.tree_flatten(model.parameters).to_h
    raw = params.transform_keys do |key|
      key.delete_prefix("model.").sub(/^h\./, "gpt_neox.layers.")
    end
    %w[bias masked_bias rotary_emb.inv_freq].each do |leaf|
      raw["gpt_neox.layers.0.attention.#{leaf}"] = MLX::Core.zeros([1])
    end
    restored = model.sanitize(raw)
    assert_equal params.keys.sort, restored.keys.sort
    assert_equal params.keys.sort, model.sanitize(restored).keys.sort
    assert_same params.fetch("model.embed_out.weight"), restored.fetch("model.embed_out.weight")
    assert restored.key?("model.h.0.input_layernorm.weight")
    assert restored.key?("model.h.0.post_attention_layernorm.weight")
  end

  def test_checkpoint_parameter_case_and_older_ruby_spellings
    tensor = MLX::Core.ones([2, 4])
    pairs = {
      "baichuan_m1" => {"model.layers.0.self_attn.w_pack.weight" => "model.layers.0.self_attn.W_pack.weight"},
      "mamba2" => {
        "backbone.layers.0.mixer.a_log" => "backbone.layers.0.mixer.A_log",
        "backbone.layers.0.mixer.d" => "backbone.layers.0.mixer.D",
      },
    }
    pairs.each do |name, mapping|
      model = build_model(name)
      params = MLX::Utils.tree_flatten(model.parameters).to_h
      normalized = model.sanitize(mapping.transform_values { tensor })
      mapping.each_value do |key|
        assert params.key?(key)
        assert_same tensor, normalized.fetch(key)
        assert_same tensor, model.sanitize(normalized).fetch(key)
      end
    end
  end

  def test_kimi_checkpoints_keep_language_model_namespace_and_absorb_kv_projection
    mx = MLX::Core
    %w[kimi_k25 kimi_vl].each do |name|
      model = build_model(name)
      prefix = "language_model.model.layers.1"
      weights = {
        "vision_tower.weight" => mx.ones([1]),
        "#{prefix}.self_attn.kv_b_proj.weight" => mx.arange(256).reshape(32, 8),
      }
      4.times { |i| weights["#{prefix}.mlp.experts.#{i}.gate_proj.weight"] = mx.full([12, 16], i) }
      normalized = model.sanitize(weights)
      assert_equal [4, 8, 4], normalized.fetch("#{prefix}.self_attn.embed_q.weight").shape
      assert_equal [4, 4, 8], normalized.fetch("#{prefix}.self_attn.unembed_out.weight").shape
      assert_equal [4, 12, 16], normalized.fetch("#{prefix}.mlp.switch_mlp.gate_proj.weight").shape
      assert_equal 3, normalized.size
      assert_equal normalized.keys.sort, model.sanitize(normalized).keys.sort
      refute model.cast_predicate.call("#{prefix}.mlp.gate.e_score_correction_bias")
    end
  end

  private

  def build_model(name)
    config = CONFIGS.fetch(name)
    klass, args_class = MlxLm::Models.get_classes(config)
    model = klass.new(args_class.from_dict(config))
    model.eval
    model
  end
end

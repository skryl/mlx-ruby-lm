# frozen_string_literal: true

require_relative "../model_parity_helpers"

class NativeTransformersTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/transformers_032.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11]].freeze

  def test_new_and_updated_transformers_match_python_weights
    assert_reference_models(CONFIGS.keys - ["prism_hadamard_qwen35"])
  end

  def test_new_checkpoint_layouts_and_caches
    models = CONFIGS.transform_values do |config|
      model_class, args_class = MlxLm::Models.get_classes(config)
      model_class.new(args_class.from_dict(config))
    end
    assert_equal ["model.wte.weight"], models["gptj"].sanitize(
      "transformer.wte.weight" => 0, "transformer.h.0.attn.masked_bias" => 0
    ).keys
    assert_equal ["model.embed.weight"], models["talkie"].sanitize(
      "model.embed.weight" => 0, "model.rotary.freqs" => 0, "model.cos" => 0
    ).keys
    assert_equal 4, models["nanbeige"].make_cache.length
    assert_equal [MlxLm::RotatingKVCache, MlxLm::KVCache], models["plamo3"].make_cache.map(&:class)
    assert_equal [MlxLm::KVCache, MlxLm::RotatingKVCache], models["llama"].make_cache.map(&:class)
    assert_raises(NotImplementedError) do
      MlxLm::Models::Nanbeige::ModelArgs.from_dict(CONFIGS["nanbeige"].merge("loop_share_kv" => true))
    end
  end

  def test_gemma4_text_embedding_only_calls_and_kv_reuse
    gemma = MlxLm::Models::Gemma4Text
    model = gemma::Model.new(gemma::ModelArgs.from_dict(CONFIGS.fetch("gemma4_text")))
    tokens = MLX::Core.array(TOKENS)
    embeddings = model.model.embed_tokens.call(tokens)
    assert_arrays_close(model.call(tokens).to_a, model.call(nil, input_embeddings: embeddings).to_a)
    assert_equal [0, 1, 0, 1], model.model.previous_kvs
    assert_equal [MlxLm::RotatingKVCache, MlxLm::KVCache], model.make_cache.map(&:class)
    refute model.layers.last.self_attn["k_proj"]
    refute model.layers.last.self_attn["v_proj"]
  end

  def test_gemma4_multimodal_checkpoint_remapping_and_expert_split
    gemma = MlxLm::Models::Gemma4
    model = gemma::Model.new(gemma::ModelArgs.from_dict(CONFIGS.fetch("gemma4")))
    cleaned = model.sanitize(
      "model.language_model.layers.0.experts.gate_up_proj" => MLX::Core.ones([4, 64, 16]),
      "model.language_model.layers.0.experts.down_proj" => MLX::Core.ones([4, 16, 32]),
      "model.vision_embedder.proj.weight" => nil,
      "audio_tower.weight" => nil
    )
    prefix = "language_model.model.layers.0.experts.switch_glu"
    assert_equal 3, cleaned.size
    assert_equal [4, 32, 16], cleaned.fetch("#{prefix}.gate_proj.weight").shape
    assert_equal [4, 32, 16], cleaned.fetch("#{prefix}.up_proj.weight").shape
    assert_equal [4, 16, 32], cleaned.fetch("#{prefix}.down_proj.weight").shape
    assert_equal cleaned.keys, model.sanitize(cleaned).keys
    assert_equal({group_size: 64, bits: 8}, model.quant_predicate.call("layers.0.router.proj", nil))
  end

  def test_config_aliases_and_independent_defaults
    models = MlxLm::Models
    assert_equal models::Gemma4::Model, models.get_classes(model_type: "gemma4_unified").first
    assert_equal models::BailingMoeV3::Model, models.get_classes(
      model_type: "bailing_hybrid", architectures: ["BailingMoeV3ForCausalLM"]
    ).first
    args = models::Qwen3::ModelArgs.from_dict(rope_parameters: {rope_theta: 123.0})
    assert_equal 123.0, args.rope_theta
    models::Qwen3Moe::ModelArgs.new.mlp_only_layers << 1
    assert_empty models::Qwen3Moe::ModelArgs.new.mlp_only_layers
  end
end

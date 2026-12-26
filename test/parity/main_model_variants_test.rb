# frozen_string_literal: true

require_relative "../main_model_parity_helpers"

class MainModelVariantsTest < Minitest::Test
  include MainModelParityHelpers

  %w[
    plamo3_yarn mistral_defaults mistral_medium minimax_m31 glm_52 ernie_bias
    cohere_scaled gemma_scaled mixtral_scaled phi_scaled stablelm_scaled starcoder2_scaled
  ].each do |name|
    define_method("test_#{name}") do
      assert_main_reference("variants/#{name}", raw_checkpoint: true)
    end
  end

  def test_mistral_medium_converted_fp8_sharding_and_dequantization
    name = "variants/mistral_medium"
    model = assert_main_reference(name, raw_checkpoint: true, checkpoint: "#{name}.converted")
    layer = model.layers.first
    assert_instance_of MlxLm::Models::Ministral3::Fp8Linear, layer.self_attn.q_proj
    assert_equal [32], layer.self_attn.q_proj.output_scale.shape
    assert_equal [16], layer.self_attn.k_proj.output_scale.shape
    assert_equal [32], layer.mlp.up_proj.output_scale.shape
    assert_empty model.language_model.lm_head.output_scale.shape
    tokens = MLX::Core.array([[1, 3, 5, 7]], dtype: MLX::Core.int32)
    logits = model.call(tokens)
    model.shard
    assert_operator (logits - model.call(tokens)).abs.max.item, :<, 1e-4
    MlxLm::LoadUtils.dequantize_model(model)
    assert_instance_of MLX::NN::Linear, layer.self_attn.q_proj
    assert_operator (logits - model.call(tokens)).abs.max.item, :<, 1e-4
  end

  def test_fp8_output_scales_follow_sharded_rows
    mx = MLX::Core
    group = Struct.new(:size, :rank).new(2, 1)
    fp8 = MlxLm::Models::Ministral3::Fp8Linear
    rows = fp8.new(64, 32, per_row: true)
    rows.output_scale = mx.arange(32).astype(mx.float32)
    rows.shard("all-to-sharded", group)
    assert_equal [16, 16], rows.weight.shape
    assert_equal [16, 2], rows.scales.shape
    assert_equal (16...32).to_a, rows.output_scale.to_a
    columns = fp8.new(64, 32, per_row: false)
    columns.shard("sharded-to-all", group)
    assert_equal [32, 8], columns.weight.shape
    assert_equal [32, 1], columns.scales.shape
    assert_empty columns.output_scale.shape
  end

  def test_mistral_omitted_heads_and_nested_tie_override
    args = MlxLm::Models::Mistral3::ModelArgs.new(
      model_type: "llava", text_config: {model_type: "mistral", tie_word_embeddings: false},
      tie_word_embeddings: true
    )
    assert_equal 32, args.text_config["num_attention_heads"]
    assert_equal 8, args.text_config["num_key_value_heads"]
    assert_equal 14_336, args.text_config["intermediate_size"]
    refute args.text_config["tie_word_embeddings"]
    small = MlxLm::Models::Mistral3::ModelArgs.new(
      text_config: {model_type: "mistral", num_attention_heads: 4}
    )
    assert_equal 4, small.text_config["num_key_value_heads"]
  end

  def test_plamo3_embedding_scaling_and_window_policy
    model_class = MlxLm::Models::Plamo3
    args = model_class::ModelArgs
    assert_raises(ArgumentError) { args.new(rope_scaling_factor: 2.0) }
    assert_equal 5, args.new(window_size: 4).attention_window_size
    assert_equal 4, args.new(window_size: 4, rope_scaling_factor: 1.0).attention_window_size
    config = args.from_dict(main_model_config("variants/plamo3_yarn"))
    model = model_class::Model.new(config)
    tokens = MLX::Core.array([[2, 7, 8, 9]], dtype: MLX::Core.int32)
    embeddings = model.model.embed_tokens.call(tokens) * Math.sqrt(config.hidden_size)
    injected = model.call(tokens, input_embeddings: embeddings)
    assert_operator (model.call(tokens) - injected).abs.max.item, :<, 1e-5
  end

  def test_glm52_indexer_patterns_and_cache_layout
    args = MlxLm::Models::GlmMoeDsa::ModelArgs
    pattern = %w[full full shared full shared full]
    assert_equal pattern, args.new(num_hidden_layers: 6, index_topk_freq: 2).indexer_types
    assert_equal pattern, args.new(num_hidden_layers: 6, index_topk_pattern: "FFSFSF").indexer_types
    assert_equal pattern, args.new(num_hidden_layers: 6, index_topk_pattern: pattern).indexer_types
    config = args.from_dict(main_model_config("variants/glm_52"))
    model = MlxLm::Models::GlmMoeDsa::Model.new(config)
    assert_equal [2, 1], model.make_cache.map { |cache| cache.caches.length }
    assert_nil model.layers.last.self_attn[:indexer]
  end

  def test_minimax_m31_scales_and_router_precision
    config = main_model_config("variants/minimax_m31")
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    weights = MLX::Core.load(File.join(MAIN_FIXTURES, "variants/minimax_m31.safetensors"))
    clean = model.sanitize(weights)
    prefix = "language_model.model.layers.0.block_sparse_moe"
    refute clean.keys.any? { |key| key.include?(".experts.") }
    %w[gate_proj up_proj down_proj].each do |projection|
      scale = clean.fetch("#{prefix}.switch_mlp.#{projection}.global_scale")
      assert_equal [4], scale.shape
      assert_equal MLX::Core.float32, scale.dtype
    end
    refute model.cast_predicate.call("#{prefix}.gate.weight")
    refute model.cast_predicate.call("#{prefix}.e_score_correction_bias")
    assert model.cast_predicate.call("#{prefix}.shared_experts.up_proj.weight")
  end
end

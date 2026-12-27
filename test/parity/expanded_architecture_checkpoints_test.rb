# frozen_string_literal: true

require_relative "../test_helper"

class ExpandedArchitectureCheckpointsTest < Minitest::Test
  MX = MLX::Core
  MODELS = MlxLm::Models
  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/expanded_architectures.json", __dir__)))

  def test_mistral4_fp8_blocks_and_packed_affine_weights
    model = build_model("mistral4")
    prefix = "model.layers.0.mlp"
    weights = {
      "#{prefix}.gate_proj.weight" => MX.to_fp8(MX.ones([129, 130])),
      "#{prefix}.gate_proj.weight_scale_inv" => MX.array([[1.0, 2.0], [3.0, 4.0]]),
      "#{prefix}.up_proj.weight_scale_inv" => MX.array(0.25),
      "#{prefix}.up_proj.weight" => MX.to_fp8(MX.ones([8, 8])),
      "#{prefix}.down_proj.weight_packed" => MX.ones([4, 16], MX.uint8),
      "#{prefix}.down_proj.weight_scale" => MX.ones([4, 1]) * 0.5,
      "#{prefix}.down_proj.weight_shape" => MX.array([4, 32]),
      "#{prefix}.down_proj.activation_scale" => MX.array(2.0),
      "model.layers.0.self_attn.rotary_emb.inv_freq" => MX.ones([2]),
    }
    result = model.sanitize(weights)
    assert_equal 5, result.size
    gate = result.fetch("#{prefix}.gate_proj.weight")
    assert_equal MX.bfloat16, gate.dtype
    assert_equal [129, 130], gate.shape
    assert_equal [1, 2, 3, 4], [gate[0, 0], gate[0, -1], gate[-1, 0], gate[-1, -1]].map(&:item)
    assert_equal 0.25, result.fetch("#{prefix}.up_proj.weight")[0, 0].item
    assert_equal [4, 4], result.fetch("#{prefix}.down_proj.weight").shape
    assert_equal(-4.0, result.fetch("#{prefix}.down_proj.biases")[0, 0].item)
  end

  def test_mistral4_absorbs_quantized_key_value_projection_per_head
    model = build_model("mistral4", "kv_lora_rank" => 32, "qk_nope_head_dim" => 32)
    prefix = "model.layers.0.self_attn"
    source = MX.arange(0, 4 * 36 * 32, 1, MX.float32).reshape(4 * 36, 32) % 16
    parts = MX.quantize(source, group_size: 32, bits: 4)
    result = model.sanitize(%w[weight scales biases].zip(parts).to_h { |part, x| ["#{prefix}.kv_b_proj.#{part}", x] })
    assert_equal 6, result.size
    %w[embed_q unembed_out].each do |name|
      packed = %w[weight scales biases].map { |part| result.fetch("#{prefix}.#{name}.#{part}") }
      weights = MX.dequantize(*packed, group_size: 32, bits: 4)
      keys, values = MX.split(source.reshape(4, 36, 32), [32], 1)
      expected = name == "embed_q" ? keys.swapaxes(1, 2) : values
      assert_operator (weights - expected).abs.max.item, :<, 1e-4
    end
  end

  def test_shared_expert_stacking_and_grouped_router
    %w[bailing_hybrid bailing_moe_v3 laguna mellum].each do |name|
      model = build_model(name)
      prefix = "model.layers.1.mlp"
      weights = (0...4).to_h { |i| ["#{prefix}.experts.#{i}.up_proj.weight", MX.ones([8, 16]) * i] }
      clean = model.sanitize(weights)
      stacked = clean.fetch("#{prefix}.switch_mlp.up_proj.weight")
      assert_equal [4, 8, 16], stacked.shape, name
      assert_equal [0, 1, 2, 3], stacked[:all, 0, 0].to_a, name
    end
    indices, scores = MODELS::Shared::Experts.select(
      MX.array([[0.3, 0.4, 0.2, 0.1]]), 2, bias: MX.array([-2.0, -3.0, -1.0, -1.0]),
      n_group: 2, topk_group: 1, normalize: true
    )
    assert_equal [2, 3], indices.to_a.first.sort
    weights = indices.to_a.first.zip(scores.to_a.first).to_h
    assert_in_delta 2.0 / 3, weights.fetch(2), 1e-5
    assert_in_delta 1.0 / 3, weights.fetch(3), 1e-5
  end

  def test_kimi_k3_fuses_projection_and_convolution_channels
    model = build_model("kimi_k3")
    layer = "model.layers.0"
    prefix = "#{layer}.self_attn"
    weights = {
      "#{prefix}.A_log" => MX.arange(8).reshape(1, 8),
      "#{prefix}.dt_bias" => MX.ones([1, 4]),
      "#{layer}.self_attention_res.norm_weight" => MX.ones([16]),
      "vision_model.norm" => MX.zeros([16]),
      "model.layers.3.mlp.gate.weight" => MX.zeros([4, 16]),
    }
    %w[q k v].each_with_index do |key, i|
      weights["#{prefix}.#{key}_proj.weight"] = MX.ones([16, 16]) * i
      weights["#{prefix}.#{key}_conv1d.weight"] = MX.ones([16, 1, 3]) * i
    end
    result = model.sanitize(weights)
    assert_equal 5, result.size
    assert result.key?("language_model.#{layer}.self_attention_res_norm.weight")
    fused = "language_model.#{prefix}"
    assert_equal [48, 3, 1], result.fetch("#{fused}.qkv_conv.conv.weight").shape
    assert_equal [0, 1, 2], result.fetch("#{fused}.qkv_proj.weight").reshape(3, 16, 16)[:all, 0, 0].to_a
    assert_equal [0, 1, 2, 3], result.fetch("#{fused}.A_log").to_a
    assert_equal [4], result.fetch("#{fused}.dt_bias").shape
    model.model.pipeline(Struct.new(:size, :rank).new(2, 0))
    assert_equal 1, model.model.in_blocks
    assert_equal 1, model.layers.size
    assert_equal [MlxLm::ArraysCache], model.make_cache.map(&:class)
  end

  def test_minimax_splits_shared_expert_and_packed_gate_up
    model = build_model("minimax_m3_vl")
    prefix = "language_model.model.layers.1.block_sparse_moe"
    weights = {
      "#{prefix}.switch_mlp.gate_up_proj.weight" => MX.arange(5 * 8 * 4).reshape(5, 8, 4),
      "#{prefix}.switch_mlp.gate_up_proj.scales" => MX.ones([5, 8, 1]),
      "#{prefix}.switch_mlp.down_proj.weight" => MX.ones([5, 16, 8], MX.uint8),
      "#{prefix}.switch_mlp.down_proj.weight_scale_inv" => MX.ones([5, 16, 1]),
      "vision_tower.proj.weight" => MX.ones([8, 8]),
    }
    result = model.sanitize(weights)
    assert_equal 12, result.size
    assert_equal [4, 4, 4], result.fetch("#{prefix}.switch_mlp.gate_proj.weight").shape
    assert_equal [4, 1], result.fetch("#{prefix}.shared_experts.gate_proj.scales").shape
    assert_equal [16, 2], result.fetch("#{prefix}.shared_experts.down_proj.weight").shape
    assert_equal 144, result.fetch("#{prefix}.shared_experts.up_proj.weight")[0, 0].item
  end

  def test_muse_spark_interleaves_rope_rows_and_converts_nvfp4_scales
    model = build_model("muse_spark")
    prefix = "model.language_model.layers.0"
    moe = "#{prefix}.mlp.experts"
    weights = {
      "#{prefix}.post_attention_residual_gate.gate" => MX.zeros([1]),
      "#{prefix}.input_layernorm.weight" => MX.zeros([16]),
      "#{moe}.gate_up_proj" => MX.ones([4, 32, 8], MX.uint8),
      "#{moe}.gate_up_proj_weight_scale" => MX.ones([4, 32, 1], MX.uint8),
      "#{moe}.gate_up_proj_weight_scale_2" => MX.ones([4, 2]) * MX.array([1.0, 2.0]),
      "#{moe}.gate_up_proj_input_scale" => MX.array(1.0),
      "model.audio_tower.weight" => MX.zeros([2, 2]),
    }
    %w[q k v gate].each_with_index do |part, i|
      weights["#{prefix}.self_attn.#{part}_proj.weight"] = MX.arange(4).reshape(4, 1) + 4 * i
    end
    result = model.sanitize(weights)
    rows = result.fetch("#{prefix}.self_attn.qkvg_proj.weight")
    assert_equal [0, 2, 1, 3, 4, 6, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15], rows.reshape(-1).to_a
    assert_equal [4, 16, 2], result.fetch("#{moe}.gate_proj.weight").shape
    assert_equal [4, 16, 1], result.fetch("#{moe}.up_proj.scales").shape
    assert_equal [5376.0] * 4, result.fetch("#{moe}.up_proj.global_scale").to_a
    assert_in_delta Math.sqrt(0.75), result.fetch("#{prefix}.add_attn_alpha").item, 1e-6
    assert_equal 0.5, result.fetch("#{prefix}.add_attn_beta").item
    assert_equal [1.0] * 16, model.sanitize(result).fetch("#{prefix}.input_layernorm.weight").to_a
    refute result.keys.any? { |key| key.include?("audio_tower") || key.end_with?("input_scale") }
  end

  def test_deepseek_v41_repack_and_rename
    model = build_model("deepseek_v41")
    weights = {
      "embed.weight" => MX.zeros([32, 32]),
      "layers.0.attn.wo_a.weight" => MX.ones([16, 64], MX.uint8),
      "layers.0.attn.wo_a.scale" => MX.array([[0.5, 2.0]]),
      "layers.0.ffn.gate.bias" => MX.ones([4]),
      "layers.0.ffn.gate.bias_vl" => MX.ones([4]),
      "layers.0.hc_attn_fn" => MX.ones([15, 96]),
      "layers.1.attn.compressor.norm.weight" => MX.ones([32]),
      "layers.1.engram.weight" => MX.ones([32]),
      "vision.embed" => MX.ones([32]),
    }
    4.times do |i|
      weights["layers.0.ffn.experts.#{i}.w3.weight"] = MX.ones([16, 16], MX.uint8)
      weights["layers.0.ffn.experts.#{i}.w3.scale"] = MX.ones([16, 1], MX.uint8)
    end
    result = model.sanitize(weights)
    assert_same result, model.sanitize(result)
    assert_equal 8, result.size
    assert result.key?("model.embed_tokens.weight")
    assert result.key?("model.layers.0.mlp.gate.e_score_correction_bias")
    assert result.key?("model.layers.0.attn_hc.fn")
    assert result.key?("model.layers.1.self_attn.compressor.kv_norm.weight")
    assert_equal [2, 8, 16], result.fetch("model.layers.0.self_attn.o_a_proj.weight").shape
    assert_equal [126, 128], result.fetch("model.layers.0.self_attn.o_a_proj.scales")[1, -1].to_a
    assert_equal [4, 16, 4], result.fetch("model.layers.0.mlp.experts.switch_mlp.up_proj.weight").shape
    assert_raises(ArgumentError) { model.sanitize("layers.0.ffn.experts.0.w1.weight" => MX.ones([1])) }
  end

  def test_deepseek_v41_pipeline_layout_packs_different_dtypes_and_empty_groups
    pipeline = MODELS::DeepseekV41::PipelineState
    args = MODELS::DeepseekV41::ModelArgs.from_dict(CONFIGS.fetch("deepseek_v41"))
    assert_equal({compress_kv: 1, topk_idx: 2}, pipeline.crossing(args, 3))
    assert_equal({compress_kv: 4, index_k: 4, candidates: 4}, pipeline.crossing(args, 5))
    [2, 3, 5].each do |boundary|
      crossing = pipeline.crossing(args, boundary)
      [0, 1, 7].each do |start|
        layout = pipeline.layout(args, crossing, 1, 1, start, MX.bfloat16)
        parts = layout.map { |_, shape, dtype| MX.ones(shape, dtype) }
        packed = pipeline.pack(parts)
        assert_equal 0, packed.size % 8
        restored = pipeline.unpack(packed, layout)
        layout.zip(parts).each do |(name, shape, dtype), part|
          value = restored.fetch(name)
          assert_equal shape, value.shape
          assert_equal dtype, value.dtype
          assert_equal part.to_a, value.to_a
        end
      end
    end
  end

  def test_initial_gla_chunk_matches_repeated_chunks
    MX.random_seed(37)
    q, k = Array.new(2) { MX.uniform([2, 3, 17, 4]) }
    v = MX.uniform([2, 3, 17, 6])
    g = MX.array([-0.1, -0.3, -0.6])
    gla = MODELS::BailingHybrid.method(:recurrent_gla)
    single = gla.call(q, k, v, g, scale: 0.5)
    chunks = gla.call(q, k, v, g, scale: 0.5, chunk: 6)
    single.zip(chunks).each do |x, y|
      assert_equal x.shape, y.shape
      assert_operator (x - y).abs.max.item, :<, 1e-5
    end
  end

  def test_recurrent_gla_masked_chunks_match_individual_updates
    MX.random_seed(24)
    q, k = Array.new(2) { MX.uniform([2, 3, 11, 4]) }
    v = MX.uniform([2, 3, 11, 6])
    g = MX.array([-0.1, -0.3, -0.6])
    mask = MX.arange(11) < MX.array([[9], [6]])
    gla = MODELS::BailingHybrid.method(:recurrent_gla)
    output, state = gla.call(q, k, v, g, scale: 0.5, mask: mask, chunk: 4)
    previous = nil
    pieces = Array.new(11) do |i|
      inputs = [q, k, v].map { |tensor| tensor[:all, :all, i..i] }
      y, previous = gla.call(*inputs, g, scale: 0.5, h: previous, mask: mask[:all, i..i])
      y
    end
    assert_operator (MX.concatenate(pieces, 2) - output).abs.max.item, :<, 1e-5
    assert_operator (state - previous).abs.max.item, :<, 1e-5
  end

  def test_config_validation_and_text_tower_filters
    spark = CONFIGS.fetch("spark2_5")
    assert_raises(ArgumentError) { MODELS::Spark2_5::ModelArgs.from_dict(spark.merge("rope_parameters" => {})) }
    assert_raises(ArgumentError) { build_model("spark2_5", "num_key_value_heads" => 3) }
    assert_raises(ArgumentError) { build_model("bailing_hybrid", "partial_rotary_factor" => 0.75) }
    assert_raises(ArgumentError) { build_model("deepseek_v41", "engram_layer_ids" => [1]) }
    filtered = build_model("muse_glimmer").sanitize(
      "model.language_model.embed_tokens.weight" => MX.ones([32, 16]),
      "language_model.lm_head.weight" => MX.ones([32, 16]),
      "vision_projection.weight" => MX.ones([16, 16])
    )
    assert_equal %w[model.embed_tokens.weight lm_head.weight], filtered.keys
  end

  private

  def build_model(name, overrides = {})
    config = CONFIGS.fetch(name).merge(overrides)
    model_class, args_class = MODELS.get_classes(config)
    model_class.new(args_class.from_dict(config))
  end
end

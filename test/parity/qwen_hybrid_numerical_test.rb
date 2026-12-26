# frozen_string_literal: true

require_relative "../model_parity_helpers"

class QwenHybridNumericalTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/qwen_hybrid.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9], [2, 4, 6, 8, 10]].freeze

  def test_hybrid_decoders
    assert_reference_models(%w[qwen3_next qwen3_5 qwen3_5_moe])
  end

  def test_padding_preserves_the_last_valid_convolution_and_recurrent_states
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    lengths = [3, 5]
    CONFIGS.each_key do |name|
      model = build_model(name)
      cache = model.make_cache
      assert_equal [MlxLm::ArraysCache, MlxLm::KVCache, MlxLm::ArraysCache], cache.map(&:class)
      cache.grep(MlxLm::ArraysCache).each { |entry| entry.prepare(lengths: lengths) }
      batched = model.call(tokens, cache: cache)
      lengths.each_with_index do |length, row|
        single = model.make_cache
        expected = model.call(tokens[row..row, 0...length], cache: single)
        assert_operator (batched[row..row, 0...length] - expected).abs.max.item, :<, 1e-4, name
        [0, 2].each do |index|
          2.times do |slot|
            delta = cache[index][slot][row..row] - single[index][slot]
            assert_operator delta.abs.max.item, :<, 1e-4, "#{name} layer #{index} state #{slot}"
          end
        end
      end
    end
  end

  def test_text_embeddings_and_single_rank_sharding
    tokens = MLX::Core.array(TOKENS, dtype: MLX::Core.int32)
    %w[qwen3_5 qwen3_5_moe].each do |name|
      model = build_model(name)
      embedded = model.model.embed_tokens.call(tokens)
      expected = model.call(tokens)
      assert_operator (model.call(nil, input_embeddings: embedded) - expected).abs.max.item, :<, 1e-5
      model.shard
      assert_operator (model.call(tokens) - expected).abs.max.item, :<, 1e-5
    end
  end

  def test_qwen35_shards_grouped_projections_and_replicates_single_kv_head
    config = CONFIGS.fetch("qwen3_5")
    config = config.merge("text_config" => config.fetch("text_config").merge("num_key_value_heads" => 1))
    model = build_model("qwen3_5", config)
    kv = model.layers[1].self_attn.k_proj.weight
    qkv = model.layers.first.linear_attn.in_proj_qkv.weight
    model.shard(Struct.new(:size, :rank).new(2, 1))
    linear = model.layers.first.linear_attn
    assert_equal [1, 2], [linear.num_k_heads, linear.num_v_heads]
    assert_equal [28, 3, 1], linear.conv1d.weight.shape
    expected = MLX::Core.concatenate([qkv[8...16], qkv[24...32], qkv[44...56]], 0)
    assert_equal expected.to_a, linear.in_proj_qkv.weight.to_a
    assert_equal kv.to_a, model.layers[1].self_attn.k_proj.weight.to_a
    assert_equal [16, 32], model.language_model.lm_head.weight.shape
  end

  def test_pipeline_stage_with_only_linear_layers
    CONFIGS.each_key do |name|
      model = build_model(name)
      model.model.pipeline(Struct.new(:size, :rank).new(2, 0), split: [1, 2])
      assert_equal [0, nil], [model.model.ssm_idx, model.model.fa_idx]
      assert_equal [MlxLm::ArraysCache], model.make_cache.map(&:class)
    end
  end

  def test_qwen35_sanitizes_hugging_face_weights_once
    mx = MLX::Core
    model = build_model("qwen3_5_moe")
    attention = "model.language_model.layers.0.linear_attn"
    converted = model.sanitize({
      "#{attention}.conv1d.weight" => mx.zeros([56, 1, 3]),
      "#{attention}.norm.weight" => mx.zeros([6]),
      "model.language_model.norm.weight" => mx.zeros([32]),
      "model.visual.weights" => mx.ones([1]),
      "vision_tower.proj.weight" => mx.ones([1]),
      "mtp.layers.0.weight" => mx.ones([1]),
    })
    assert_equal 3, converted.size
    assert_equal [56, 3, 1], converted.fetch("language_model.model.layers.0.linear_attn.conv1d.weight").shape
    assert_equal [0.0] * 6, converted.fetch("language_model.model.layers.0.linear_attn.norm.weight").to_a
    norm = "language_model.model.norm.weight"
    assert_equal [1.0] * 32, model.sanitize(converted).fetch(norm).to_a
    assert_equal({group_size: 64, bits: 8}, model.quant_predicate.call("layers.0.mlp.shared_expert_gate", nil))
    refute model.cast_predicate.call("layers.0.linear_attn.A_log")
    assert_nil build_model("qwen3_5").quant_predicate
  end

  def test_rejects_non_integral_value_head_groups
    config = CONFIGS.fetch("qwen3_5_moe").merge("linear_num_value_heads" => 3)
    assert_raises(ArgumentError) { build_model("qwen3_5_moe", config) }
  end

  private

  def build_model(name, config = CONFIGS.fetch(name))
    MLX::Core.random_seed(27)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model = model_class.new(args_class.from_dict(config))
    model.eval
    model
  end
end

# frozen_string_literal: true

require_relative "../model_parity_helpers"

class HybridUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/hybrid_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_alternate_projections_and_hybrid_schedules
    configs = {
      "afm7" => CONFIGS.fetch("afm7").merge("num_kv_reuse_layers" => 0),
      "falcon_h1" => CONFIGS.fetch("falcon_h1").merge(
        "mamba_rms_norm" => false, "tie_word_embeddings" => true, "mamba_proj_bias" => false, "projectors_bias" => true
      ),
      "bailing_moe_linear" => CONFIGS.fetch("bailing_moe_linear").merge(
        "hidden_size" => 24, "num_attention_heads" => 3, "num_key_value_heads" => 1,
        "num_hidden_layers" => 5, "layer_group_size" => 2, "group_norm_size" => 3,
        "moe_router_enable_shared_expert" => false, "score_function" => "softmax",
        "use_qk_norm" => false, "tie_word_embeddings" => true
      ),
      "jamba" => CONFIGS.fetch("jamba").merge(
        "tie_word_embeddings" => true, "num_experts" => 1, "mamba_dt_rank" => 3,
        "layers_block_type" => %w[attention mamba attention]
      ),
      "plamo2" => CONFIGS.fetch("plamo2").merge("tie_word_embeddings" => false, "mamba_enabled" => false),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_mixed_cache_round_trips_and_per_layer_states
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    CONFIGS.each_key do |name|
      mx.random_seed(42)
      model = build_model(name)
      cache = model.make_cache
      expected = model.call(tokens)
      prefill = model.call(tokens[:all, 0...2], cache: cache)
      Dir.mktmpdir do |dir|
        path = File.join(dir, "cache.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        cache = MlxLm::Cache.load_prompt_cache(path)
      end
      middle = model.call(tokens[:all, 2...5], cache: cache)
      decoded = model.call(tokens[:all, 5..], cache: cache)
      assert_operator (mx.concatenate([prefill, middle, decoded], 1) - expected).abs.max.item, :<, 1e-4, name
      case name
      when "afm7"
        assert_equal [6, 6], cache.map(&:offset)
        assert_equal 6, cache.last.keys_and_values.first.shape[2]
      when "falcon_h1"
        assert_equal 3, cache.length
        cache.each do |pair|
          assert_equal [2, 2, 160], pair[0][0].shape
          assert_equal [2, 4, 8, 32], pair[0][1].shape
          assert_equal 6, pair[1].offset
        end
      when "bailing_moe_linear"
        assert_equal [false, false, true, true], model.layers.map(&:is_global)
        assert_equal [2, 4, 4, 4], cache.first[0].shape
        assert_equal [6, 6], cache.last(2).map(&:offset)
      end
    end
  end

  def test_afm7_fused_quantization_and_adapter_round_trip
    mx = MLX::Core
    afm = MlxLm::Models::Afm7
    x = mx.arange(0, 64, 1, mx.float32).reshape(2, 32) / 64
    projection = afm::FusedLinear.new(32, [32, 16, 16])
    packed = projection.to_quantized(group_size: 32, bits: 4)
    assert_equal [32, 16, 16], packed.output_dims
    assert_equal [[2, 32], [2, 16], [2, 16]], packed.call(x).map(&:shape)
    [projection, packed].each do |linear|
      adapter = linear.to_lora(r: 4, scale: 2.0)
      adapter.lora_b = adapter.lora_b.map { |w| w + 0.01 }
      projected = adapter.call(x)
      fused = adapter.fuse(dequantize: true)
      assert_instance_of afm::FusedLinear, fused
      fused.call(x).zip(projected).each do |actual, reference|
        assert_operator (actual - reference).abs.max.item, :<, 1e-5
      end
      assert_instance_of linear.class, adapter.fuse
    end
    clipped = afm.fake_8bit_quant(mx.array([-100.0, 0.7, 100.0]), mx.array(0.5))
    assert_equal [-64.0, 0.5, 63.5], clipped.to_a
  end

  def test_falcon_projection_multipliers_and_checkpoint_idempotence
    mx = MLX::Core
    model = build_model("falcon_h1")
    prefix = "model.layers.0.mamba"
    weights = {
      "#{prefix}.conv1d.weight" => mx.ones([160, 1, 3]),
      "#{prefix}.in_proj.weight" => mx.ones([196, 16]),
      "#{prefix}.out_proj.weight" => mx.ones([16, 32]),
      "model.embed_tokens.weight" => mx.ones([32, 16]),
      "lm_head.weight" => mx.ones([32, 16]),
    }
    converted = model.sanitize(weights)
    assert_same converted, model.sanitize(converted)
    assert_equal [160, 3, 1], converted.fetch("#{prefix}.conv1d.weight").shape
    scales = converted.fetch("#{prefix}.in_proj.weight")
    [0, 32, 64, 128, 192].zip(model.args.ssm_multipliers).each do |row, multiplier|
      assert_in_delta multiplier * model.args.ssm_in_multiplier, scales[row, 0].item, 1e-6
    end
    assert_in_delta model.args.ssm_out_multiplier, converted.fetch("#{prefix}.out_proj.weight")[0, 0].item, 1e-6
    assert_in_delta model.args.embedding_multiplier, converted.fetch("model.embed_tokens.weight")[0, 0].item, 1e-6
    assert_in_delta model.args.lm_head_multiplier, converted.fetch("lm_head.weight")[0, 0].item, 1e-6
  end

  private

  def build_model(name)
    cfg = CONFIGS.fetch(name)
    klass, args_class = MlxLm::Models.get_classes(cfg)
    model = klass.new(args_class.from_dict(cfg))
    model.eval
    model
  end
end

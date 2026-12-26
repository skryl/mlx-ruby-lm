# frozen_string_literal: true

require_relative "../model_parity_helpers"

class AttentionUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/attention_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_tied_heads_and_alternate_mixer_parameters
    configs = {
      "mistral3" => CONFIGS.fetch("mistral3").merge("text_config" => CONFIGS.fetch("ministral3")),
      "apertus" => CONFIGS.fetch("apertus").merge("tie_word_embeddings" => false),
      "internlm3" => CONFIGS.fetch("internlm3").merge(
        "rope_scaling" => {"rope_type" => "dynamic", "factor" => 2.0},
        "max_position_embeddings" => 4, "tie_word_embeddings" => true
      ),
      "mamba" => CONFIGS.fetch("mamba").merge(
        "use_bcdt_rms" => false, "time_step_rank" => "auto", "tie_word_embeddings" => true
      ),
      "rwkv7" => CONFIGS.fetch("rwkv7").merge("tie_word_embeddings" => true),
      "step3p5" => CONFIGS.fetch("step3p5").merge("use_head_wise_attn_gate" => false, "swiglu_limits" => nil),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_mistral_and_qwen_nested_language_weights_and_input_embeddings
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[mistral3 qwen2_vl].each do |name|
      model = build_model(name)
      weights = {
        "model.language_model.embed_tokens.weight" => mx.ones([32, 16]),
        "model.vision_tower.conv.weight" => mx.zeros([4, 4]),
        "vision_tower.encoder.weight" => mx.zeros([4, 4]),
        "lm_head.weight" => mx.ones([32, 16]),
      }
      expected = %w[language_model.model.embed_tokens.weight language_model.lm_head.weight]
      assert_equal expected, model.sanitize(weights).keys
      embeddings = model.language_model.model.embed_tokens.call(tokens)
      injected = model.call(mx.zeros_like(tokens), input_embeddings: embeddings)
      assert_operator (model.call(tokens) - injected).abs.max.item, :<, 1e-5
    end
    assert_instance_of MlxLm::Models::Mistral4::Model, build_model("mistral3").language_model
    assert_empty build_model("apertus").sanitize("lm_head.weight" => mx.zeros([32, 16]))
  end

  def test_ministral_per_batch_scaling_and_pipeline_split
    mx = MLX::Core
    scale = MlxLm::Models::Ministral3.llama4_attn_scale(2, mx.array([0, 4]), 0.5, 3)
    assert_equal [2, 1, 2, 1], scale.shape
    assert_equal 1.0, scale[0, 0, 0, 0].item
    assert_in_delta 1.0 + 0.5 * Math.log(2), scale[1, 0, 0, 0].item, 1e-5
    layer = build_model("ministral3").layers.first
    x = mx.ones([2, 2, 16])
    cache, reference = Array.new(2) do
      batch = MlxLm::BatchKVCache.new(left_padding: [0, 2])
      layer.call(mx.ones([2, 6, 16]), cache: batch)
      batch
    end
    scale = MlxLm::Models::Ministral3.llama4_attn_scale(2, cache.offset, 0.5, 3)
    expected = layer.call(x, cache: reference, attn_scale: scale)
    actual = layer.call(x, cache: cache)
    assert_operator (expected - actual).abs.max.item, :<, 1e-5

    model = build_model(
      "ministral3", "num_hidden_layers" => 3, "layer_types" => %w[full_attention sliding_attention full_attention]
    )
    model.model.pipeline(Struct.new(:size, :rank).new(2, 0), split: [1, 2])
    assert_equal 1, model.layers.size
    assert_equal 0, model.model.fa_idx
    assert_nil model.model.swa_idx
  end

  def test_recurrent_padding_and_state_updates
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[rwkv7 mamba].each do |name|
      model = build_model(name)
      model.apply { |w| w + 0.08 }
      cache = model.make_cache
      cache.each { |c| c.prepare(lengths: [3, 5]) }
      model.call(tokens[:all, 0...5], cache: cache)
      cache.each(&:finalize)
      logits = model.call(tokens[:all, -1..], cache: cache)
      [3, 5].each_with_index do |length, i|
        row = TOKENS[i]
        sequence = mx.array([row.first(length) + [row.last]], dtype: mx.int32)
        assert_operator (model.call(sequence)[0, -1] - logits[i, 0]).abs.max.item, :<, 1e-4, name
      end
    end
  end

  def test_sliding_cache_window_and_sharding
    mx = MLX::Core
    tokens = mx.arange(0, 32, 1, mx.int32).reshape(2, 16) % 23
    %w[ministral3 mimo_v2_flash step3p5].each do |name|
      model = build_model(name)
      full = model.call(tokens)
      cache = model.make_cache
      outputs = [0...7, 7...15, 15..].map { |range| model.call(tokens[:all, range], cache: cache) }
      assert_operator (mx.concatenate(outputs, 1) - full).abs.max.item, :<, 1e-4, name
      assert_equal 4, cache.grep(MlxLm::RotatingKVCache).first.max_size
      next unless model.respond_to?(:shard)

      model.shard
      assert_operator (model.call(tokens) - full).abs.max.item, :<, 1e-4, name
    end
  end

  private

  def build_model(name, overrides = {})
    config = CONFIGS.fetch(name).merge(overrides)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model_class.new(args_class.from_dict(config))
  end
end

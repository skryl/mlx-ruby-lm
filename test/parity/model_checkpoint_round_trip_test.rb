# frozen_string_literal: true

require_relative "../model_parity_helpers"
require_relative "../model_coverage"

class ModelCheckpointRoundTripTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = ModelCoverage.configs.freeze
  TOKENS = [[1, 3, 5, 7, 9, 11]].freeze

  def test_every_registered_architecture_has_a_numerical_fixture
    assert_equal MlxLm::Models::REGISTRY.keys.sort, ModelCoverage.entries.keys
    ModelCoverage.entries.each do |name, record|
      assert File.file?(File.join(ModelCoverage::ROOT, record.fetch("numerical_test"))), name
    end
  end

  # Check the public loader as well as direct load_weights. This exercises
  # sanitization, model construction from config.json and cache serialization.
  CONFIGS.keys.sort.each_slice(10) do |names|
    define_method("test_strict_reload_#{names.first.tr('-', '_')}_through_#{names.last.tr('-', '_')}") do
      names.each { |name| assert_checkpoint_round_trip(name, CONFIGS.fetch(name)) }
    end
  end

  def test_python_release_aliases_with_real_checkpoints
    aliases = MlxLm::Models::REMAPPING.except("apertus1p5_text")
    configs = aliases.to_h do |name, target|
      [name, CONFIGS.fetch(target).merge("model_type" => name)]
    end
    configs["bailing_hybrid"] = CONFIGS.fetch("bailing_moe_v3").merge(
      "model_type" => "bailing_hybrid", "architectures" => ["BailingMoeV3ForCausalLM"]
    )
    assert_reference_models(configs.keys, configs: configs)
  end

  private

  def assert_checkpoint_round_trip(name, config)
    mx = MLX::Core
    mx.random_seed(19)
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    model.eval
    if ModelCoverage::ADDITIONS.include?(name)
      model.load_weights(File.join(fixtures_dir, "main_models", "#{name}.safetensors"), strict: true)
    elsif name == "baichuan_m1"
      # Its HF import normalizes the output rows, so start from MLX-format weights.
      model.load_weights(model.sanitize(MLX::Utils.tree_flatten(model.parameters).to_h), strict: true)
    end
    tokens = mx.array(TOKENS, dtype: mx.int32)
    full = model.call(tokens)
    cache = MlxLm::Cache.make_prompt_cache(model)
    prompt = model.call(tokens[:all, 0...-1], cache: cache)
    Dir.mktmpdir do |dir|
      MlxLm::LoadUtils.save(dir, model, nil, config, keep_vision_config: true)
      restored, = MlxLm::LoadUtils.load_model(dir, strict: true)
      assert_instance_of klass, restored, name
      assert_same_logits full, restored.call(tokens), "#{name} full"
      path = File.join(dir, "prompt.safetensors")
      MlxLm::Cache.save_prompt_cache(path, cache)
      restored_cache = MlxLm::Cache.load_prompt_cache(path)
      plain_cache = MlxLm::Cache.make_prompt_cache(restored)
      assert_same_logits prompt, restored.call(tokens[:all, 0...-1], cache: plain_cache), "#{name} prefill"
      token = tokens[:all, -1..]
      assert_same_logits model.call(token, cache: cache), restored.call(token, cache: restored_cache), "#{name} decode"
    end
  rescue StandardError => e
    raise e.class, "#{name}: #{e.message}", e.backtrace
  end

  def assert_same_logits(expected, actual, message)
    mx = MLX::Core
    assert_equal expected.shape, actual.shape, message
    # Some architectures deliberately mask unused token IDs with -Inf.
    delta = mx.where(mx.equal(expected, actual), 0, expected - actual)
    assert_operator delta.abs.max.item, :<, 1e-4, message
  end
end


# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"

module MainModelParityHelpers
  include ParityTestHelpers

  # New architectures on Python main, captured separately from the 0.32.2
  # reference used by the rest of the suite. See fixtures/main_models/generate.py.
  MAIN_SHA = "bd0c171d51c5791b9640688ae23b915cf3fdf4b5"
  MAIN_FIXTURES = File.expand_path("fixtures/main_models", __dir__)

  private

  def main_model_config(name)
    JSON.parse(File.read(File.join(MAIN_FIXTURES, "#{name}.json")))
  end

  def assert_main_reference(name)
    reference = JSON.parse(File.read(File.join(MAIN_FIXTURES, "#{name}.reference.json")))
    assert_equal MAIN_SHA, reference.fetch("upstream")
    config = main_model_config(name)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model = model_class.new(args_class.from_dict(config))
    model.load_weights(File.join(MAIN_FIXTURES, "#{name}.safetensors"), strict: true)
    model.eval
    tokens = MLX::Core.array(reference.fetch("tokens"), dtype: MLX::Core.int32)
    check = lambda do |phase, logits|
      expected = reference.fetch(phase)
      assert_equal [expected.length, expected.first.length, expected.first.first.length], logits.shape
      assert_arrays_close expected, logits.to_a, atol: 1e-4, msg: "#{name} #{phase}"
    end
    check.call("full", model.call(tokens))
    Dir.mktmpdir do |dir|
      # Exercise the checkpoint sanitizer and the public strict loader too.
      MlxLm::LoadUtils.save(dir, model, nil, config, keep_vision_config: true)
      restored, = MlxLm::LoadUtils.load_model(dir, strict: true)
      cache = MlxLm::Cache.make_prompt_cache(restored)
      check.call("prefill", restored.call(tokens[:all, 0...3], cache: cache))
      path = File.join(dir, "prompt.safetensors")
      MlxLm::Cache.save_prompt_cache(path, cache)
      cache = MlxLm::Cache.load_prompt_cache(path)
      check.call("chunk", restored.call(tokens[:all, 3...-1], cache: cache))
      check.call("decode", restored.call(tokens[:all, -1..], cache: cache))
    end
    model
  end
end

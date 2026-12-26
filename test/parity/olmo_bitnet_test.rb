# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class OlmoBitnetTest < Minitest::Test
  include ParityTestHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/olmo_bitnet.json", __dir__))).freeze
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_full_vocabulary_logits
    Dir.mktmpdir do |dir|
      reference = python_eval(<<~PY)
        import json, runpy
        reference = runpy.run_path(#{File.join(fixtures_dir, "olmo_bitnet_reference.py").to_json})["reference"]
        print(json.dumps(reference(#{dir.to_json}, #{TOKENS.to_json})))
      PY

      reference.each do |name, expected|
        if name == "bitnet"
          config = CONFIGS.fetch(name)
        else
          config = CONFIGS.fetch("olmo").merge("weight_tying" => name == "olmo_tied")
          expected = [expected, expected.map { |row| row[0...-1] }, expected.map { |row| [row.last] }]
        end
        model_class, args_class = MlxLm::Models.get_classes(config)
        model = model_class.new(args_class.from_dict(config))
        model.load_weights(File.join(dir, "#{name}.safetensors"), strict: true)
        model.eval
        cache = MlxLm::Cache.make_prompt_cache(model)
        tokens = MLX::Core.array(TOKENS, dtype: MLX::Core.int32)
        full = model.call(tokens)
        prefill = model.call(tokens[:all, 0...-1], cache: cache)
        path = File.join(dir, "prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        decode = model.call(tokens[:all, -1..], cache: MlxLm::Cache.load_prompt_cache(path))
        [full, prefill, decode].zip(expected).each do |actual, target|
          assert_equal [target.length, target.first.length, target.first.first.length], actual.shape
          assert_arrays_close target, actual.to_a, atol: 1e-4, msg: name
        end
      end
    end
  end
end

# frozen_string_literal: true

require_relative "../model_parity_helpers"

class RoutingUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/routing_updates.json", __dir__))).freeze
  TOKENS = [[1, 4, 3, 2, 8], [2, 3, 9, 4, 7]].freeze

  def test_llama4_experts_round_trip_without_retransposing
    cfg = CONFIGS.fetch("llama4")
    klass, args = MlxLm::Models.get_classes(cfg)
    model = klass.new(args.from_dict(cfg)).eval
    input = MLX::Core.array(TOKENS)
    expected = model.call(input)
    Dir.mktmpdir do |dir|
      MlxLm::LoadUtils.save(dir, model, nil, cfg)
      reloaded, = MlxLm::LoadUtils.load_model(dir)
      assert_operator (reloaded.call(input) - expected).abs.max.item, :<, 1e-5
    end
  end

  def test_routed_attention_checkpoints_and_cache
    assert_reference_models(CONFIGS.keys)
  end
end

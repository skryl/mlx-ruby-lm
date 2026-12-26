# frozen_string_literal: true

require_relative "../model_parity_helpers"

class RoutingUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/routing_updates.json", __dir__))).freeze
  TOKENS = [[1, 4, 3, 2, 8], [2, 3, 9, 4, 7]].freeze

  def test_routed_attention_checkpoints_and_cache
    assert_reference_models(CONFIGS.keys)
  end
end

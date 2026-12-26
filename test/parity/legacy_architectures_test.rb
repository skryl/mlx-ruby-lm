# frozen_string_literal: true

require_relative "../model_parity_helpers"

class LegacyArchitecturesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/legacy_architectures.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  # Batch the tiny checkpoints to amortize the upstream Python import while
  # keeping each comparison small enough to run independently.
  CONFIGS.keys.each_slice(9) do |names|
    define_method("test_upstream_weights_and_logits_#{names.first}_through_#{names.last}") do
      assert_reference_models(names)
    end
  end
end

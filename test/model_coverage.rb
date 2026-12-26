# frozen_string_literal: true

require "json"

# One source of miniature configurations for the inventory and the all-model
# checkpoint tests. These are the same configurations as the numerical tests.
module ModelCoverage
  ROOT = File.expand_path("..", __dir__)
  RELEASE = "0.32.2"
  MAIN_SHA = "bd0c171d51c5791b9640688ae23b915cf3fdf4b5"
  ADDITIONS = %w[apertus1p5 flint lfm3 qwen4_exp].freeze
  RELEASE_GROUPS = %w[
    attention_updates decoder_updates expanded_architectures hybrid_updates
    latent_updates legacy_architectures legacy_updates mixture_updates
    olmo_bitnet projection_updates qwen_hybrid routing_updates sparse_transformers
    transformers_032
  ].freeze
  TEST_NAMES = {
    "prism_hadamard_qwen35" => "prism_hadamard",
    "qwen_hybrid" => "qwen_hybrid_numerical",
    "sparse_transformers" => "phi_sparse_attention",
    "transformers_032" => "native_transformers",
  }.freeze

  module_function

  def groups
    RELEASE_GROUPS.to_h do |group|
      path = "test/fixtures/#{group}.json"
      [path, JSON.parse(File.read(File.join(ROOT, path)))]
    end.merge(ADDITIONS.to_h do |name|
      path = "test/fixtures/main_models/#{name}.json"
      [path, {name => JSON.parse(File.read(File.join(ROOT, path)))}]
    end)
  end

  def entries
    records = {}
    groups.each do |path, configs|
      group = File.basename(path, ".json")
      configs.each do |name, config|
        raise "Duplicate model fixture for #{name}" if records.key?(name)
        raise "Unexpected model_type in #{path} for #{name}" unless config.fetch("model_type") == name

        test = TEST_NAMES.fetch(name) { TEST_NAMES.fetch(group, group) }
        records[name] = {
          "reference" => ADDITIONS.include?(name) ? MAIN_SHA : RELEASE,
          "fixture" => path,
          "numerical_test" => "test/parity/#{test}_test.rb",
        }
      end
    end
    records.sort.to_h
  end

  def configs
    groups.values.reduce(&:merge)
  end
end

# frozen_string_literal: true

require_relative "../test_helper"
require_relative "release_models_test"

class OnnxRegistryCoverageTest < Minitest::Test
  def test_every_registered_model_has_onnx_wrapper_test
    generated = OnnxExportTestHelper::GENERATED_CONFIGS.keys
    generated.each do |name|
      assert MlxLm::Models::REGISTRY.key?(name), "No registered model for #{name}"
      assert OnnxExportReleaseModelsTest.method_defined?("test_onnx_export_#{name}")
      assert OnnxExportReleaseModelsTest.method_defined?("test_onnx_compat_report_#{name}")
    end
    expected = (MlxLm::Models::REGISTRY.keys - generated).map do |model_type|
      "#{normalized_model_basename(model_type)}_test.rb"
    end.sort
    actual = Dir.glob(File.join(__dir__, "*_test.rb")).map { |path| File.basename(path) }

    missing = expected - actual
    assert_empty missing, "Missing ONNX wrapper tests for: #{missing.join(', ')}"
  end

  private

  def normalized_model_basename(model_type)
    model_type.downcase.gsub(/[^a-z0-9]+/, "_").gsub(/_+/, "_").gsub(/^_|_$/, "")
  end
end

# frozen_string_literal: true

require_relative "../test_helper"
require_relative "onnx_export_test"

class OnnxExportReleaseModelsTest < Minitest::Test
  include OnnxExportTestHelper

  GENERATED_CONFIGS.each_key do |name|
    define_method("test_onnx_export_#{name}") { assert_onnx_export(name) }
    define_method("test_onnx_compat_report_#{name}") { assert_onnx_compat_report(name) }
  end
end

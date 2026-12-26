# frozen_string_literal: true

require_relative "../test/onnx/model_probe"
require_relative "../test/onnx/onnx_export_test"

module OnnxRuntimeTask
  extend OnnxExportTestHelper
  module_function

  def run!(names)
    registry = MlxLm::Models::REGISTRY.keys.sort
    names = names.empty? ? registry : names.uniq
    unknown = names - registry
    raise ArgumentError, "Unknown models: #{unknown.join(', ')}" unless unknown.empty?

    python = ENV.fetch("ONNX_PYTHON", "python3")
    unless system(python, "-c", "import numpy, onnx, onnxruntime")
      raise "Install the optional ONNX Runtime dependencies in docs/model-internals.md first"
    end

    Dir.mktmpdir("mlx-lm-onnx") do |dir|
      names.each { |name| export(dir, name) }
      checker = File.expand_path("check_onnx_runtime.py", __dir__)
      raise "ONNX Runtime comparison failed" unless system(python, checker, dir, *names)
    end
  end

  def export(dir, name)
    fun, input = OnnxModelProbe.prepare(tiny_config_for(name), inference: true, seed: 101)
    expected = fun.call(input).to_a
    MLX::ONNX.export_onnx(File.join(dir, "#{name}.onnx"), fun, input)
    File.write(File.join(dir, "#{name}.json"), JSON.generate(input: input.to_a, output: expected))
  rescue StandardError, NotImplementedError => e
    raise "Export failed for #{name}: #{e.message}"
  end
end

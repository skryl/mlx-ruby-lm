# frozen_string_literal: true

require "json"
require "open3"
require "pathname"
require_relative "../test/model_coverage"

class ParityInventoryTask
  ROOT = Pathname.new(__dir__).join("..").expand_path
  DEFAULT_OUTPUT = ROOT.join("test", "reports", "python_ruby_parity_inventory_snapshot.json")

  PY_MODELS_DIR = ROOT.join("mlx-lm", "mlx_lm", "models")
  RB_MODELS_DIR = ROOT.join("lib", "mlx_lm", "models")
  RB_REGISTRY_FILE = ROOT.join("lib", "mlx_lm", "models.rb")

  PY_INFRA_FILES = %w[
    activations.py
    base.py
    bitlinear_layers.py
    cache.py
    gated_delta.py
    mla.py
    pipeline.py
    rope_utils.py
    ssm.py
    switch_layers.py
  ].freeze

  RB_INFRA_FILES = PY_INFRA_FILES.map { |name| name.sub(/\.py\z/, ".rb") }.freeze

  def self.run!(check: false, output: DEFAULT_OUTPUT)
    output_path = resolve_output(output)
    snapshot = build_snapshot

    if check
      check_snapshot(output_path, snapshot)
    else
      write_snapshot(output_path, snapshot)
      puts "wrote parity inventory snapshot: #{output_path}"
      true
    end
  end

  class << self
    private

    def resolve_output(path)
      output = path.is_a?(Pathname) ? path : Pathname.new(path.to_s)
      output.relative? ? ROOT.join(output) : output
    end

    def model_files(dir, ext)
      Dir.glob(dir.join("*.#{ext}").to_s)
         .map { |path| File.basename(path) }
         .reject { |name| name == "__init__.py" }
         .sort
    end

    def parse_registered_model_keys
      keys = []
      Dir.glob(RB_MODELS_DIR.join("*.rb").to_s).sort.each do |path|
        File.read(path).scan(/Models\.register\("([^"]+)"/) do |match|
          keys << match.first
        end
      end
      keys.uniq.sort
    end

    def parse_remappings
      content = File.read(RB_REGISTRY_FILE)
      remap_block = content[/REMAPPING\s*=\s*\{(.*?)\}\s*\.freeze/m, 1]
      return {} if remap_block.nil?

      remappings = {}
      remap_block.scan(/"([^"]+)"\s*=>\s*"([^"]+)"/) do |from, to|
        remappings[from] = to
      end
      remappings
    end

    def release_metadata
      repo = ROOT.join("mlx-lm")
      revision, status = Open3.capture2("git", "-C", repo.to_s, "rev-parse", "HEAD")
      raise "Initialize the mlx-lm submodule before checking parity" unless status.success?

      # The upstream loader is the source of truth. Obtain its literal
      # mappings without importing MLX or optional model dependencies.
      script = <<~PYTHON
        import ast, json, sys
        from pathlib import Path
        values = {}
        for node in ast.parse(Path(sys.argv[1]).read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
                if key in ("MODEL_REMAPPING", "MODEL_ARCHITECTURE_REMAPPING"):
                    values[key] = ast.literal_eval(node.value)
        print(json.dumps({
            "aliases": values["MODEL_REMAPPING"],
            "overrides": [[*key, value] for key, value in values["MODEL_ARCHITECTURE_REMAPPING"].items()],
        }))
      PYTHON
      text, status = Open3.capture2("python3", "-c", script, repo.join("mlx_lm", "utils.py").to_s)
      raise "Unable to read Python model aliases" unless status.success?

      JSON.parse(text).merge("release" => ModelCoverage::RELEASE, "revision" => revision.strip)
    end

    def main_metadata
      dir = ROOT.join("test", "fixtures", "main_models")
      upstream = JSON.parse(dir.join("inventory.json").read)
      raise "Unexpected reference commit" unless upstream.fetch("source") == ModelCoverage::MAIN_SHA

      ModelCoverage::ADDITIONS.each do |name|
        reference = JSON.parse(dir.join("#{name}.reference.json").read)
        raise "Unexpected #{name} reference commit" unless reference.fetch("upstream") == ModelCoverage::MAIN_SHA
        raise "Missing #{name} reference checkpoint" unless dir.join("#{name}.safetensors").size?
      end
      upstream
    end

    def build_snapshot
      py_all = model_files(PY_MODELS_DIR, "py")
      py_arch = py_all - PY_INFRA_FILES
      py_arch_keys = py_arch.map { |name| name.sub(/\.py\z/, "") }

      rb_all = model_files(RB_MODELS_DIR, "rb")
      rb_arch = rb_all - RB_INFRA_FILES
      rb_arch_keys = rb_arch.map { |name| name.sub(/\.rb\z/, "") }
      rb_registered = parse_registered_model_keys
      remappings = parse_remappings
      release = release_metadata
      main = main_metadata
      entries = ModelCoverage.entries
      missing_tests = rb_registered.reject do |name|
        entries.key?(name) && ROOT.join(entries.fetch(name).fetch("numerical_test")).file?
      end
      missing_aliases = release.fetch("aliases").reject { |key, target| remappings[key] == target }
      missing_architecture_files = (py_arch_keys - rb_registered).sort
      extra_registered_model_keys = (rb_registered - py_arch_keys).sort
      normalized = (rb_registered + remappings.keys).map { |key| key.downcase.tr("-", "_") }
      missing_main_names = (main.fetch("packages") + main.fetch("aliases").keys - normalized).sort

      {
        "inventory_version" => 2,
        "source_paths" => {
          "python_models_dir" => "mlx-lm/mlx_lm/models",
          "ruby_models_dir" => "lib/mlx_lm/models",
          "ruby_registry_file" => "lib/mlx_lm/models.rb"
        },
        "python" => {
          **release,
          "model_files_total" => py_all.length,
          "shared_infra_files" => PY_INFRA_FILES,
          "architecture_files_total" => py_arch.length,
          "architecture_files" => py_arch
        },
        "post_release" => {
          "revision" => main.fetch("source"),
          "inventory" => "test/fixtures/main_models/inventory.json",
          "package_count" => main.fetch("packages").length,
          "alias_count" => main.fetch("aliases").length,
          "additional_models" => ModelCoverage::ADDITIONS,
          "preserved_release_classes" => (main.fetch("aliases").keys & rb_registered).sort
        },
        "ruby" => {
          "model_files_total" => rb_all.length,
          "shared_infra_files" => RB_INFRA_FILES,
          "architecture_files_total" => rb_arch.length,
          "architecture_files" => rb_arch,
          "architecture_model_keys_total" => rb_arch_keys.length,
          "architecture_model_keys" => rb_arch_keys,
          "registered_model_keys_total" => rb_registered.length,
          "registered_model_keys" => rb_registered,
          "remappings_total" => remappings.length,
          "remappings" => remappings
        },
        "parity" => {
          "missing_architecture_file_count" => missing_architecture_files.length,
          "missing_architecture_files" => missing_architecture_files,
          "extra_registered_model_keys_count" => extra_registered_model_keys.length,
          "extra_registered_model_keys" => extra_registered_model_keys,
          "missing_release_aliases" => missing_aliases,
          "missing_main_names" => missing_main_names,
          "missing_numerical_tests" => missing_tests,
          "numerical_model_count" => entries.length,
          "registry_test" => "test/parity/model_registry_test.rb",
          "strict_reload_test" => "test/parity/model_checkpoint_round_trip_test.rb"
        },
        "numerical_coverage" => entries
      }
    end

    def write_snapshot(output, snapshot)
      output.dirname.mkpath
      output.write("#{JSON.pretty_generate(snapshot)}\n")
    end

    def check_snapshot(output, snapshot)
      unless output.exist?
        warn "snapshot file missing: #{output}"
        return false
      end

      current = JSON.parse(output.read)
      parity = snapshot.fetch("parity")
      gaps = %w[missing_architecture_files missing_release_aliases missing_main_names missing_numerical_tests]
      unless gaps.all? { |key| parity.fetch(key).empty? } &&
             parity.fetch("extra_registered_model_keys") == ModelCoverage::ADDITIONS
        warn "Model coverage gaps: #{parity.inspect}"
        return false
      end
      if current == snapshot
        puts "parity inventory snapshot is up-to-date"
        true
      else
        warn "parity inventory snapshot is stale: #{output}"
        false
      end
    end
  end
end

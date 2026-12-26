
# frozen_string_literal: true

require_relative "../test_helper"

class ModelRegistryTest < Minitest::Test
  include ParityTestHelpers

  MODELS = MlxLm::Models
  ADDITIONS = %w[apertus1p5 flint lfm3 qwen4_exp].freeze

  def test_upstream_architectures_and_loader_aliases
    reference = python_eval(<<~PY)
      import ast, json
      from pathlib import Path
      import mlx_lm.models as models
      from mlx_lm.utils import MODEL_REMAPPING, MODEL_ARCHITECTURE_REMAPPING

      # Inspect public model classes and re-exports without importing optional
      # dependencies or accidentally counting cache and layer modules as models.
      def architecture(path):
          names = set()
          for node in ast.parse(path.read_text()).body:
              if isinstance(node, ast.ClassDef):
                  names.add(node.name)
              elif isinstance(node, ast.ImportFrom):
                  names.update(item.asname or item.name for item in node.names)
          return {"Model", "ModelArgs"} <= names

      sources = Path(models.__file__).parent.glob("*.py")
      print(json.dumps({
          "models": sorted(path.stem for path in sources if architecture(path)),
          "aliases": MODEL_REMAPPING,
          "overrides": [[*key, value] for key, value in MODEL_ARCHITECTURE_REMAPPING.items()],
      }))
    PY

    assert_equal reference.fetch("models"), (MODELS::REGISTRY.keys - ADDITIONS).sort
    reference.fetch("aliases").each do |name, target|
      assert_equal MODELS::REGISTRY.fetch(target), MODELS.get_classes("model_type" => name), name
    end
    reference.fetch("overrides").each do |name, architecture, target|
      [architecture, ["Unrelated", architecture]].each do |architectures|
        assert_equal MODELS::REGISTRY.fetch(target),
                     MODELS.get_classes(model_type: name, architectures: architectures)
      end
    end
  end

  def test_normalization_keeps_the_original_checkpoint_names
    MODELS::REGISTRY.merge(MODELS::REMAPPING).each_key do |name|
      expected = MODELS.get_classes(model_type: name)
      [name.downcase.tr("-", "_"), name.upcase.tr("_", "-")].each do |variant|
        assert_equal expected, MODELS.get_classes(model_type: variant), variant
      end
    end
    assert_equal MODELS::REGISTRY.fetch("apertus"), MODELS.get_classes(model_type: "apertus1p5_text")
    assert_equal MODELS::REGISTRY.fetch("bailing_moe_v3"),
                 MODELS.get_classes(model_type: "Bailing-Hybrid", architectures: "BailingMoeV3ForCausalLM")
    %w[pixtral qwen3_5_moe qwen3_vl_moe solar_open].each do |name|
      assert_equal MODELS::REGISTRY.fetch(name), MODELS.get_classes(model_type: name)
    end
    assert_raises(ArgumentError) { MODELS.get_classes(model_type: "unknown-model") }
  end
end

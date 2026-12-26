# frozen_string_literal: true

require_relative "../model_parity_helpers"

class ProjectionUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/projection_updates.json", __dir__))).freeze
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_projection_norms_and_routed_feedforward
    assert_reference_models(CONFIGS.keys)
  end

  def test_legacy_ruby_checkpoint_names
    {
      "dbrx" => ["transformer.blocks.0.norm_attn_norm.attn.wqkv.weight",
                 "transformer.blocks.0.norm_attn_norm.attn.Wqkv.weight"],
      "plamo" => ["model.layers.0.norm.weight", "model.layers.layers.0.norm.weight"],
    }.each do |name, (old_key, key)|
      cfg = CONFIGS.fetch(name)
      klass, args = MlxLm::Models.get_classes(cfg)
      model = klass.new(args.from_dict(cfg))
      value = MLX::Core.ones([1])
      assert_same value, model.sanitize({old_key => value}).fetch(key)
      assert_same value, model.sanitize({key => value}).fetch(key)
    end
  end

  def test_dbrx_router_scores_receive_gradients
    mx = MLX::Core
    args = MlxLm::Models::Dbrx::ModelArgs.from_dict(CONFIGS.fetch("dbrx"))
    layer = MlxLm::Models::Dbrx::SparseMoeBlock.new(args)
    x = mx.arange(48, dtype: mx.float32).reshape(1, 2, 24) / 48
    loss = lambda do |weight|
      layer.router.layer.weight = weight
      mx.sum(layer.call(x))
    end
    grad = mx.grad(loss).call(layer.router.layer.weight)
    assert mx.all(mx.isfinite(grad)).item
    assert_operator mx.sum(mx.abs(grad)).item, :>, 0
  end
end

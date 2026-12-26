# frozen_string_literal: true

require "mlx_lm"

module OnnxModelProbe
  module_function

  # Compatibility reports, export tests and runtime comparisons use the same
  # miniature architectures, parameter materialization and integer inputs.
  def prepare(config, inference: false, seed: nil)
    raise "MLX native extension is unavailable" unless MLX.native_available?

    mx = MLX::Core
    mx.set_default_device(mx.cpu)
    mx.random_seed(seed) if seed
    model_class, args_class = MlxLm::Models.get_classes(config)
    model = model_class.new(args_class.from_dict(config))
    model.eval if inference
    params = MLX::Utils.tree_flatten(model.parameters).map(&:last)
    mx.eval(*params) unless params.empty?

    [->(x) { model.call(x) }, mx.array([[1, 2, 3]], dtype: mx.int32)]
  end
end

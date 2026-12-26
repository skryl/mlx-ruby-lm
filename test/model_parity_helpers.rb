# frozen_string_literal: true

require_relative "test_helper"
require "tmpdir"

module ModelParityHelpers
  include ParityTestHelpers

  private

  # A strict checkpoint load tests the name and shape of every parameter.
  # Perturb zero-initialized router weights and norm gains to exercise routing
  # and residual mixing even on the small synthetic models.
  def assert_reference_models(names, configs: self.class::CONFIGS, tokens: self.class::TOKENS)
    Dir.mktmpdir do |dir|
      expected = python_eval(<<~PYTHON)
        import inspect, json, os
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.utils import _get_classes

        configs = json.loads(#{JSON.generate(configs.slice(*names)).to_json})
        tokens = mx.array(#{tokens.to_json}, dtype=mx.int32)
        out = {}
        for name, cfg in configs.items():
            mx.random.seed(19)
            model_class, args_class = _get_classes(cfg)
            module = inspect.getmodule(model_class)
            args = args_class.from_dict(cfg)
            # Both upstream Metal kernels divide the state width by 32.
            # Catch incomplete SIMD groups in the fixtures even on CPU.
            if hasattr(module, "ssm_update") and getattr(args, "mamba_enabled", True):
                width = getattr(args, "ssm_state_size", None) or args.mamba_d_state
            elif hasattr(module, "wkv7_kernel"):
                width = args.head_dim
            else:
                width = None
            if width is not None and (width < 32 or width % 32):
                raise ValueError(f"{name} needs a multiple of 32 for Metal parity, got {width}")
            model = model_class(args)
            weights = [(k, v + mx.random.uniform(-0.04, 0.04, v.shape).astype(v.dtype))
                       for k, v in tree_flatten(model.parameters())]
            model.load_weights(weights)
            model.eval()
            model.save_weights(os.path.join(#{dir.to_json}, name + ".safetensors"))
            cache = make_prompt_cache(model)
            out[name] = {
                "model_type": getattr(model, "model_type", None),
                "cache": [type(c).__name__ for c in cache],
                "features": [attr for attr in ("args", "layers", "sanitize", "make_cache", "shard",
                                                "quant_predicate", "cast_predicate", "pipeline")
                             if hasattr(model, attr)],
            }
            out[name]["logits"] = [
                model(tokens).tolist(),
                model(tokens[:, :-1], cache=cache).tolist(),
                model(tokens[:, -1:], cache=cache).tolist(),
            ]
        print(json.dumps(out))
      PYTHON

      tokens = MLX::Core.array(tokens, dtype: MLX::Core.int32)
      names.each do |name|
        config = configs.fetch(name)
        model_class, args_class = MlxLm::Models.get_classes(config)
        model = model_class.new(args_class.from_dict(config))
        model.load_weights(File.join(dir, "#{name}.safetensors"), strict: true)
        model.eval
        cache = MlxLm::Cache.make_prompt_cache(model)
        result = expected.fetch(name)
        result.fetch("features").each { |feature| assert_respond_to model, feature.to_sym, name }
        assert_equal result["model_type"], model.model_type, name if result["model_type"]
        assert_equal result.fetch("cache"), cache.map { |c| c.class.name.split("::").last }, name
        full = model.call(tokens)
        prefill = model.call(tokens[:all, 0...-1], cache: cache)
        path = File.join(dir, "#{name}.prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        restored = MlxLm::Cache.load_prompt_cache(path)
        decode = model.call(tokens[:all, -1..], cache: cache)
        resumed = model.call(tokens[:all, -1..], cache: restored)
        assert_operator (decode - resumed).abs.max.item, :<, 1e-5, "#{name} restored cache"
        outputs = [full, prefill, decode]
        outputs.zip(result.fetch("logits"), %w[full prefill decode]).each do |actual, reference, phase|
          assert_equal [reference.length, reference.first.length, reference.first.first.length], actual.shape, name
          assert_arrays_close(reference, actual.to_a, atol: 1e-4, msg: "#{name} #{phase}")
        end
      end
    end
  end
end

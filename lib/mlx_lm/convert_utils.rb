# frozen_string_literal: true

module MlxLm
  module ConvertUtils
    DTYPE_MAP = %i[float16 bfloat16 float32 float64 int8 uint8 int16 uint16 int32 uint32 int64 uint64]
      .to_h { |type| [type.to_s, type] }.freeze

    QUANT_RECIPES = %w[mixed_2_6 mixed_3_4 mixed_3_6 mixed_4_6].freeze
    MODEL_CONVERSION_DTYPES = %w[float16 bfloat16 float32].freeze

    module_function

    # Use more bits at the ends of the network and every third block
    # in the middle, following mlx-lm's mixed affine recipes.
    def mixed_quant_predicate_builder(recipe, model, group_size: 64)
      raise ArgumentError, "Unknown quantization recipe #{recipe}" unless QUANT_RECIPES.include?(recipe)

      low, high = recipe.split("_").drop(1).map(&:to_i)
      path = model.named_modules.map(&:first).find { |key| key.include?("down_proj") }
      position = path&.split(".")&.index { |key| key.match?(/\A\d+\z/) }
      raise ArgumentError, "Mixed quantization requires numbered blocks with down_proj" unless position

      count = model.layers.size
      lambda do |name, _|
        index = name.split(".")[position].to_i
        keep = index < count / 8 || index >= 7 * count / 8 || (index - count / 8) % 3 == 2
        high_precision = name.include?("lm_head") || (keep && name.match?(/v(?:_[ab])?_proj|down_proj/))
        {bits: high_precision ? high : low, group_size: group_size, mode: "affine"}
      end
    end

    def convert(hf_path, mlx_path: "mlx_model", quantize: false, dequantize: false, dtype: nil,
                q_group_size: nil, q_bits: nil, q_mode: "affine", quant_predicate: nil, **load_options)
      raise ArgumentError, "Output path already exists: #{mlx_path}" if File.exist?(mlx_path)
      raise ArgumentError, "Quantization and dequantization are mutually exclusive" if quantize && dequantize
      if dtype && !MODEL_CONVERSION_DTYPES.include?(dtype.to_s)
        raise ArgumentError, "Unsupported conversion dtype #{dtype}"
      end
      if quant_predicate.is_a?(String) && q_mode != "affine"
        raise ArgumentError, "Mixed recipes require affine quantization"
      end

      model, tokenizer, config = LoadUtils.load(hf_path, **load_options, lazy: true, return_config: true)
      Tuner.fuse_adapters(model, dequantize: dequantize) if load_options[:adapter_path]
      if dequantize
        config = config.except("quantization", "quantization_config", "quantize_activations")
        if config["text_config"].is_a?(Hash)
          config["text_config"] = config["text_config"].except("quantization", "quantization_config")
        end
        model = Quantize.dequantize_model(model)
      end

      dtype ||= config["torch_dtype"] || config.dig("text_config", "dtype")
      if MODEL_CONVERSION_DTYPES.include?(dtype.to_s)
        cast = model.cast_predicate if model.respond_to?(:cast_predicate)
        parameters = MLX::Utils.tree_map_with_path(lambda do |path, value|
          if (!cast || cast.call(path)) && MLX::Core.issubdtype(value.dtype, MLX::Core.floating)
            convert_dtype(value, dtype)
          else
            value
          end
        end, model.parameters)
        model.update(parameters)
        config["torch_dtype"] = dtype.to_s
      end
      if quantize
        if quant_predicate.is_a?(String)
          quant_predicate = mixed_quant_predicate_builder(quant_predicate, model, group_size: q_group_size || 64)
        end
        model, config = Quantize.quantize_model(
          model, config, group_size: q_group_size, bits: q_bits, mode: q_mode, quant_predicate: quant_predicate
        )
      end
      LoadUtils.save(mlx_path, model, tokenizer, config)
    end

    def convert_dtype(array, target_dtype)
      return array.astype(target_dtype) if target_dtype.is_a?(MLX::Core::Dtype)

      name = DTYPE_MAP.fetch(target_dtype.to_s) { raise ArgumentError, "Unknown dtype: #{target_dtype}" }
      array.astype(MLX::Core.public_send(name))
    end

    def count_parameters(model)
      Quantize.total_parameters(model)
    end

    def model_size_bytes(model)
      MLX::Utils.tree_flatten(model.parameters).sum { |_, value| value.nbytes }
    end
  end
end

# frozen_string_literal: true

module MlxLm
  module Quantize
    DEFAULTS = {"affine" => [64, 4], "mxfp4" => [32, 4], "mxfp8" => [32, 8], "nvfp4" => [16, 4]}.freeze
    module_function

    def params(mode: "affine", group_size: nil, bits: nil)
      group, width = DEFAULTS.fetch(mode.to_s) { raise ArgumentError, "Unsupported quantization mode #{mode}" }
      {"group_size" => group_size || group, "bits" => bits || width, "mode" => mode.to_s}
    end

    # With no configuration, retain the original Ruby API returning just the
    # quantization settings. Passing a config returns [model, updated_config].
    def quantize_model(model, config = nil, group_size: nil, bits: nil, mode: "affine", weights: nil,
                       quant_predicate: nil, global_scale: false, quantize_input: false)
      defaults = params(mode: mode, group_size: group_size, bits: bits)
      updated = (config || {}).transform_keys(&:to_s)
      fine_grained = updated.key?("quantization")
      settings = (updated["quantization"] || defaults).dup
      quant_predicate ||= model.quant_predicate if model.respond_to?(:quant_predicate) && !weights

      predicate = lambda do |path, layer|
        next false unless layer.respond_to?(:to_quantized)

        if weights
          next false unless weights.key?("#{path}.scales")

          options = settings[path]
          if options.nil? && weights["#{path}.weight"]&.dtype == MLX::Core.uint32
            options = infer_quant_config(path, layer, weights)
          end
          next false if options == false
          options = defaults unless options.is_a?(Hash)
        else
          next false unless (layer.weight.shape.last % defaults["group_size"]).zero?

          decision = quant_predicate ? quant_predicate.call(path, layer) : true
          next false unless decision

          options = decision.is_a?(Hash) ? decision : defaults
        end

        options = options.transform_keys(&:to_s)
        if layer.is_a?(Models::SwitchLayers::SwitchLinear) && (global_scale || weights&.key?("#{path}.global_scale"))
          options["global_scale"] = true
        end
        if quantize_input && layer.is_a?(MLX::NN::Linear)
          raise ArgumentError, "Activation quantization requires bias-free linear layers" if layer["bias"]
          options["quantize_input"] = true
        end
        settings[path] = options if fine_grained || options != defaults
        options
      end
      MLX::NN.quantize(model, **defaults.transform_keys(&:to_sym), class_predicate: predicate)
      return settings unless config

      updated["quantization"] = updated["quantization_config"] = settings
      updated["quantize_activations"] = true if quantize_input
      [model, updated]
    end

    # The top-level default can be wrong for mixed-precision checkpoints.
    # Only affine quantization stores floating-point scales.
    def infer_quant_config(path, layer, weights)
      scales = weights.fetch("#{path}.scales")
      width = layer.weight.shape.last
      group_size = width / scales.shape.last
      bits = weights.fetch("#{path}.weight").shape.last * 32 / width
      mode = if scales.dtype != MLX::Core.uint8
        "affine"
      else
        DEFAULTS.except("affine").key([group_size, bits]) ||
          raise(ArgumentError, "Unsupported packed format for #{path} with #{bits} bits per group of #{group_size}")
      end
      params(mode: mode, group_size: group_size, bits: bits)
    end

    def dequantize_model(model)
      replacements = {}
      model.named_modules.each do |name, layer|
        dense = case layer
        when MLX::NN::QuantizedLinear, MLX::NN::QQLinear
          linear_from_quantized(layer)
        when MLX::NN::QuantizedEmbedding
          embedding_from_quantized(layer)
        when Models::SwitchLayers::QuantizedSwitchLinear
          weight = dequantized_weight(layer)
          result = Models::SwitchLayers::SwitchLinear.new(*weight.shape.reverse, bias: !!layer["bias"])
          result.bias = layer.bias if layer["bias"]
          result.weight = weight
          result
        when Models::MLA::QuantizedMultiLinear
          weight = dequantized_weight(layer)
          result = Models::MLA::MultiLinear.new(*weight.shape.reverse)
          result.weight = weight
          result
        end
        next unless dense
        return dense if name.empty?

        replacements[name] = dense
      end
      model.update_modules(MLX::Utils.tree_unflatten(replacements)) unless replacements.empty?
      model
    end

    def dequantized_weight(layer)
      return layer.weight unless layer["scales"]

      mx = MLX::Core
      options = {group_size: layer.group_size, bits: layer.bits, mode: layer.mode}
      if (global = layer["global_scale"])
        experts = Array.new(layer.weight.shape.first) do |i|
          mx.dequantize(layer.weight[i], layer.scales[i], nil, **options, global_scale: global[i])
        end
        mx.stack(experts)
      elsif (scale = layer["output_scale"])
        # A static FP8 scale multiplies the output of each row, in addition
        # to the MXFP8 group scales stored with the packed weight.
        weight = mx.dequantize(layer.weight, layer.scales, nil, **options, dtype: mx.float32)
        weight * (scale.ndim == 1 ? mx.expand_dims(scale, -1) : scale)
      else
        mx.dequantize(layer.weight, layer.scales, layer["biases"], **options)
      end
    end

    def linear_from_quantized(layer)
      weight = dequantized_weight(layer)
      result = MLX::NN::Linear.new(*weight.shape.reverse, bias: !!layer["bias"])
      result.weight = weight
      result.bias = layer.bias if layer["bias"]
      result
    end

    def embedding_from_quantized(layer)
      weight = dequantized_weight(layer)
      result = MLX::NN::Embedding.new(*weight.shape)
      result.weight = weight
      result
    end

    def total_parameters(model)
      # Count the logical unpacked parameters once and exclude quantization
      # metadata from the denominator. Byte totals still include all metadata.
      packed = {}
      model.named_modules.each do |path, layer|
        next unless layer.respond_to?(:bits) && layer["weight"] && layer["scales"]

        prefix = path.empty? ? "" : "#{path}."
        packed["#{prefix}weight"] = layer.weight.size * 32 / layer.bits
        %w[scales biases signs global_scale output_scale].each { |suffix| packed[prefix + suffix] = 0 }
      end
      MLX::Utils.tree_flatten(model.parameters).sum { |name, tensor| packed.fetch(name, tensor.size) }
    end

    def bits_per_weight(model)
      count = total_parameters(model)
      count.zero? ? 0.0 : ConvertUtils.model_size_bytes(model) * 8.0 / count
    end

    def compressed_tensors_quantization(config)
      case config["format"]
      when "nvfp4-pack-quantized" then params(mode: "nvfp4")
      when "mxfp4-pack-quantized" then params(mode: "mxfp4")
      when "pack-quantized" then params(group_size: 32)
      else raise ArgumentError, "Unsupported compressed-tensors format #{config['format'].inspect}"
      end
    end

    def unpack_awq_weights(packed)
      mx = MLX::Core
      shifts = mx.array([0, 4, 1, 5, 2, 6, 3, 7], dtype: mx.uint32) * 4
      output = mx.right_shift(mx.expand_dims(packed.astype(mx.uint32), -1), shifts)
      mx.bitwise_and(output, 15).reshape(packed.shape.first, -1)
    end

    def transform_awq_weights(weights, config)
      raise ArgumentError, "AutoAWQ/GPTQ requires 4-bit weights" unless config.fetch("bits", 4) == 4
      raise ArgumentError, "Non-contiguous group indices are unsupported" if weights.keys.any? { |k| k.end_with?(".g_idx") }

      mx = MLX::Core
      output = weights.reject { |name, _| name.end_with?(".qweight", ".qzeros", ".scales") }
      dtype = nil
      weights.each do |key, packed|
        next unless key.end_with?(".qweight")

        prefix = key.delete_suffix(".qweight")
        unpacked = unpack_awq_weights(packed).T
        rows, width = unpacked.shape
        shifts = mx.arange(8, dtype: mx.uint32) * 4
        values = unpacked.reshape(rows, width / 8, 8).astype(mx.uint32)
        output["#{prefix}.weight"] = mx.sum(mx.left_shift(values, shifts), -1).astype(mx.uint32)
        scales = mx.contiguous(weights.fetch("#{prefix}.scales").T)
        zeros = weights["#{prefix}.qzeros"]
        zero_points = zeros ? unpack_awq_weights(zeros).T.astype(mx.float32) : 8.0
        output["#{prefix}.scales"] = scales
        output["#{prefix}.biases"] = (scales * -zero_points).astype(scales.dtype)
        dtype = scales.dtype
      end
      if dtype
        output.transform_values! { |v| mx.issubdtype(v.dtype, mx.floating) ? v.astype(dtype) : v }
      end
      [output, params(group_size: config.fetch("group_size", 128))]
    end
  end
end

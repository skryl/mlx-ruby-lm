# frozen_string_literal: true

module MlxLm
  module ConvertUtils
    DTYPE_MAP = %i[float16 bfloat16 float32 float64 int8 uint8 int16 uint16 int32 uint32 int64 uint64]
      .to_h { |type| [type.to_s, type] }.freeze

    module_function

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

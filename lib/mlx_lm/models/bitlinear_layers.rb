module MlxLm
  module Models
    class BitLinear < MLX::NN::Module
      attr_reader :in_features, :out_features, :invert_weight_scales

      def initialize(
        in_features,
        out_features,
        bias: true,
        invert_weight_scales: false
      )
        super()
        mx = MLX::Core

        @in_features = in_features
        @out_features = out_features
        @invert_weight_scales = invert_weight_scales

        packed_out_features = (out_features + 3) / 4
        self.weight = mx.zeros([packed_out_features, in_features], mx.uint8)
        self.weight_scale = mx.array([1.0], dtype: mx.float32)
        self.bias = mx.zeros([out_features], mx.float32) if bias
      end

      def call(x)
        y = execute_matmul_kernel(x, weight)
        state.key?("bias") ? MLX::Core.add(y, bias) : y
      end

      def execute_matmul_kernel(x, packed_weights)
        shape = x.shape
        input_dims = shape[-1]
        unless input_dims == @in_features
          raise ArgumentError, "Expected input features #{@in_features}, got #{input_dims}"
        end

        scale = weight_scale
        if metal_inference?(x, packed_weights, scale)
          rows = (@out_features + 3) / 4
          shape[-1] = @out_features
          return BitLinear.metal_kernel.call(
            inputs: [x, packed_weights, scale], output_shapes: [shape], output_dtypes: [x.dtype],
            grid: [32, (x.size / @in_features) * rows, 1], threadgroup: [32, 1, 1],
            template: [["T", x.dtype], ["InDim", @in_features], ["OutDim", @out_features],
                       ["PackedRows", rows], ["InvertScale", invert_weight_scales]]
          ).first
        end

        ternary_weight = unpack_packed_weights(packed_weights, x.dtype)
        out = MLX::Core.matmul(x, ternary_weight.T)

        scale = scale.astype(x.dtype)
        scale = MLX::Core.divide(1.0, scale) if invert_weight_scales
        MLX::Core.multiply(out, scale)
      end

      # One SIMD group computes four output bands from a single packed row.
      # Each lane reads one column at a time, including a partial final tile.
      def self.metal_kernel
        @metal_kernel ||= MLX::Core::Fast.metal_kernel(
          name: "bitlinear_packed", input_names: %w[X W Scale], output_names: %w[Y],
          source: <<~METAL
            uint lane = thread_position_in_grid.x;
            uint token = thread_position_in_grid.y / PackedRows;
            uint row = thread_position_in_grid.y % PackedRows;
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = lane; i < InDim; i += 32) {
              float value = float(X[size_t(token) * InDim + i]);
              uint bits = uint(W[size_t(row) * InDim + i]);
              for (uint band = 0; band < 4; ++band) {
                sums[band] += value * (float(bits & 3u) - 1.0f);
                bits >>= 2;
              }
            }
            float scale = InvertScale ? 1.0f / float(Scale[0]) : float(Scale[0]);
            for (uint band = 0; band < 4; ++band) {
              float value = simd_sum(sums[band]);
              uint column = row + band * PackedRows;
              if (lane == 0 && column < OutDim) {
                Y[size_t(token) * OutDim + column] = T(value * scale);
              }
            }
          METAL
        )
      end

      private

      # Keep MLX's differentiable graph for training, transforms and export.
      def metal_inference?(x, packed, scale)
        mx = MLX::Core
        !training && mx.metal_is_available && mx.default_device.type == :gpu &&
          x.respond_to?(:tracer?) && !x.tracer? && !packed.tracer? && !scale.tracer? &&
          x.size.positive? && @out_features.positive? &&
          packed.dtype == mx.uint8 && packed.shape == [(@out_features + 3) / 4, @in_features] &&
          scale.size == 1 && scale.ndim <= 1 && scale.dtype == x.dtype &&
          [mx.float32, mx.float16, mx.bfloat16].include?(x.dtype)
      end

      def unpack_packed_weights(packed_weights, dtype)
        mx = MLX::Core

        # Broadcast one shift per output band. Flatten only the band and
        # packed row dimensions so each original input column stays aligned.
        shifts = mx.arange(0, 8, 2, mx.uint8).reshape(4, 1, 1)
        bands = mx.bitwise_and(mx.right_shift(packed_weights, shifts), 3)
        expanded = bands.reshape(-1, @in_features)
        expanded = expanded[0...@out_features] if expanded.shape[0] != @out_features
        expanded.astype(dtype) - 1.0
      end
    end

    module_function

    def bitnet_quantize(model, quantization_config = {})
      modules_to_not_convert = Array(bitlinear_config_value(quantization_config, "modules_to_not_convert", []))
                               .map(&:to_s)
      invert_weight_scales = bitlinear_config_value(quantization_config, "linear_class", "").to_s != "autobitlinear"

      replacements = []
      leaves = model.leaf_modules
      flat = MLX::Utils.tree_flatten(leaves, is_leaf: lambda { |node| node.is_a?(MLX::NN::Module) })

      flat.each do |path, layer|
        path_s = path.to_s
        next if modules_to_not_convert.include?(path_s)
        next unless layer.is_a?(MLX::NN::Linear)

        out_features, in_features = layer.weight.shape
        replacements << [
          path_s,
          BitLinear.new(
            in_features,
            out_features,
            bias: layer.state.key?("bias"),
            invert_weight_scales: invert_weight_scales
          ),
        ]
      end

      model.update_modules(MLX::Utils.tree_unflatten(replacements)) unless replacements.empty?
      model
    end

    def bitlinear_config_value(config, key, default = nil)
      return default if config.nil?
      return config[key] if config.key?(key)

      config.fetch(key.to_sym, default)
    end
    private_class_method :bitlinear_config_value
  end
end

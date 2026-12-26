# frozen_string_literal: true

require_relative "qwen3_5"

module MlxLm
  module Models
    module PrismHadamardQwen35
      NAMESPACES = {1 => "mlx-lm-text", 2 => "mlx-vlm-qwen3_5"}.freeze
      QUANTIZATION = {"bits" => 2, "group_size" => 128, "mode" => "affine"}.freeze
      BLOCKS = [0, 512, 1024, 2048, 4096, 8192].freeze

      class ModelArgs < Qwen35::ModelArgs
        field :model_type, default: "prism_hadamard_qwen35"
        field :schema_version, default: 2
        field :tensor_namespace, default: ""
        field :gdn_activation_layout, default: "grouped"
        field :quantization, default: {}
        field :modules, default: []

        def initialize(**kwargs)
          super
          unless NAMESPACES.key?(@schema_version) && NAMESPACES[@schema_version] == @tensor_namespace
            raise ArgumentError, "Unsupported Hadamard schema #{@schema_version} and namespace #{@tensor_namespace.inspect}"
          end
          raise ArgumentError, "Hadamard packs require grouped GDN activations" unless @gdn_activation_layout == "grouped"
          raise ArgumentError, "Expected 2-bit affine weights in groups of 128" unless @quantization == QUANTIZATION
          raise ArgumentError, "Missing packed module manifest" if @modules.empty?
        end
      end

      def self.hadamard_rotate(x, block, signs, inverse: false)
        mx = MLX::Core
        shape, dtype = x.shape, x.dtype
        x = x.astype(mx.float32)
        x = x * signs unless inverse
        x = mx.hadamard_transform(x.reshape(-1, block), scale: 1.0 / Math.sqrt(block)).reshape(shape)
        x = x * signs if inverse
        x.astype(dtype)
      end

      class HadamardQuantizedLinear < MLX::NN::Module
        attr_reader :block, :group_size, :bits

        def initialize(input_dims, output_dims, block)
          super()
          unless (input_dims % 128).zero?
            raise ArgumentError, "Packed input width must be divisible by 128"
          end
          unless BLOCKS.include?(block) && (block.zero? || (input_dims % block).zero?)
            raise ArgumentError, "Invalid Hadamard block #{block} for width #{input_dims}"
          end
          mx = MLX::Core
          @block, @group_size, @bits = block, 128, 2
          self.weight = mx.zeros([output_dims, input_dims / 16], dtype: mx.uint32)
          self.scales = mx.zeros([output_dims, input_dims / @group_size], dtype: mx.float16)
          self.biases = mx.zeros_like(scales)
          self.signs = mx.ones([input_dims], dtype: mx.float32) unless block.zero?
          freeze
        end

        def call(x)
          x = PrismHadamardQwen35.hadamard_rotate(x, @block, signs) unless @block.zero?
          MLX::Core.quantized_matmul(x, weight, scales, biases, transpose: true, group_size: @group_size, bits: @bits)
        end
        alias as_linear call
      end

      class HadamardQuantizedEmbedding < HadamardQuantizedLinear
        def call(indices)
          mx = MLX::Core
          rows = indices.reshape(-1)
          table = [weight, scales, biases].map { |x| mx.take(x, rows, 0) }
          output = mx.dequantize(*table, group_size: @group_size, bits: @bits)
          output = output.reshape(*indices.shape, -1).astype(mx.float16)
          return output if @block.zero?

          PrismHadamardQwen35.hadamard_rotate(output, @block, signs, inverse: true)
        end
      end

      class Model < Qwen35::Model
        def initialize(args)
          super
          modules = language_model.named_modules.to_h
          replacements = {}
          args.modules.each do |record|
            path = record.fetch("path")
            raise ArgumentError, "Duplicate packed module #{path}" if replacements.key?(path)

            original = modules[path]
            embedding = original.is_a?(MLX::NN::Embedding)
            unless embedding || original.is_a?(MLX::NN::Linear)
              raise ArgumentError, "Unknown or unsupported packed module #{path}"
            end
            raise ArgumentError, "Packed module kind mismatch at #{path}" unless embedding == record["embedding"]
            raise ArgumentError, "Expected float16 activations at #{path}" unless record["dtype"] == "float16"
            raise ArgumentError, "Unsupported packed bias at #{path}" if original["bias"]

            rows, width = original.weight.shape
            klass = embedding ? HadamardQuantizedEmbedding : HadamardQuantizedLinear
            replacements[path] = klass.new(width, rows, record.fetch("block"))
          end
          language_model.update_modules(MLX::Utils.tree_unflatten(replacements))
        end

        def sanitize(weights)
          weights = super
          mx = MLX::Core
          corrupt = @args.modules.filter_map do |record|
            next if record["block"].zero?

            key = "language_model.#{record['path']}.signs"
            signs = weights.fetch(key) { raise ArgumentError, "Missing Hadamard sign vector #{key}" }
            mx.any(mx.not_equal(mx.abs(signs), 1.0))
          end
          if !corrupt.empty? && mx.any(mx.stack(corrupt)).item
            raise ArgumentError, "Hadamard signs must contain only -1 and +1"
          end
          weights
        end
      end

      Models.register("prism_hadamard_qwen35", Model, ModelArgs)
    end
  end
end

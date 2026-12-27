# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # When reading an ordinary checkpoint, store adjacent output rows
      # together. The public weights remain separate contiguous tensors.
      # Only one-token Metal inference can consume the combined rows.
      class ProjectionRows
        MX = MLX::Core
        # Bound the staging allocation for large or unusually wide blocks.
        MAX_BYTES = 32 << 20
        private_constant :MX, :MAX_BYTES

        class << self
          def prepare(model, weights)
            return unless MX.respond_to?(:capture_guard) && MX.respond_to?(:compile_key) && weights.is_a?(Hash)
            # The GPU trace predicate accepts floating activations only.
            # Affine checkpoints also contain uint32 packed weights.
            activation = weights.each_value.find { |w| w.is_a?(MX::Array) && MX.issubdtype(w.dtype, MX.floating) }
            return unless activation && GPUTraceCache.key(activation)
            return unless defined?(Inference) && Inference.builtin?(model.class) && model.is_a?(MLX::NN::Module)

            backbone = model.state["model"]
            return unless backbone.is_a?(MLX::NN::Module)

            blocks = backbone.state["layers"]
            return unless blocks.is_a?(Array) && blocks.all? { |block| block.is_a?(LayerReaders::DenseBlock) }
            return unless weights.values.uniq(&:object_id).length == weights.length

            blocks.each_with_index do |block, index|
              prepare_block(block, weights, "model.layers.#{index}")
            end
          end

          def find(*layers)
            owner = layers.first.weight
            rows = owner.instance_variable_get(:@_projection_rows)
            return unless rows.is_a?(self)
            return rows if rows.current?(layers)

            owner.remove_instance_variable(:@_projection_rows) unless owner.frozen?
            nil
          end

          private

          def prepare_block(block, weights, prefix)
            attention = block.state["self_attn"]
            mlp = block.state["mlp"]
            return unless attention.is_a?(MLX::NN::Module) && mlp.is_a?(MLX::NN::Module)

            layers = attention.state.values_at("q_proj", "k_proj", "v_proj") +
                     mlp.state.values_at("gate_proj", "up_proj")
            klass = layers.first.class
            fields = if klass == MLX::NN::QuantizedLinear
              return unless layers.all? { |layer| layer.instance_of?(klass) && layer.mode == "affine" }

              %w[weight scales biases]
            elsif klass == MLX::NN::Linear
              return unless layers.all? { |layer| layer.instance_of?(klass) }

              %w[weight]
            else
              return
            end

            names = %w[self_attn.q_proj self_attn.k_proj self_attn.v_proj mlp.gate_proj mlp.up_proj]
            tensors = layers.zip(names).map do |layer, name|
              return if layer.state.key?("bias") || layer.state.key?("global_scale") || layer.training

              fields.map do |field|
                tensor = layer.state[field]
                return unless tensor && tensor.equal?(weights["#{prefix}.#{name}.#{field}"])
                return unless MX.compile_key(tensor) && !tensor.frozen? && tensor.ndim == 2
                # Metal uses a dot product for one output and splits the
                # GEMV reduction for narrow outputs. Joining rows would
                # change the order of floating-point additions.
                if klass == MLX::NN::Linear
                  n, k = tensor.shape
                  return if n == 1 || (k > 64 && k >= 16 * n)
                end

                tensor
              end
            end
            return unless tensors.transpose.all? do |column|
              column.all? { |t| t.dtype == column.first.dtype && t.shape_at(1) == column.first.shape_at(1) }
            end
            return unless tensors.last.first.shape == tensors[-2].first.shape
            return if tensors.flatten.sum(&:nbytes) > MAX_BYTES

            new(fields, tensors.take(3))
            new(fields, tensors.last(2))
          end
        end

        attr_reader :params, :slices

        def initialize(fields, tensors)
          @fields = fields
          @slices = tensors.flatten
          @params = tensors.transpose.map do |column|
            joined = MX.concatenate(column, 0)
            first = column.first.shape_at(0)
            cuts = column.size == 2 ? [first] : [first, first + column[1].shape_at(0)]
            # Full-slice assignment replaces the handle, so no Ruby wrapper
            # retains an extra copy of the original file-backed allocation.
            column.zip(MX.split(joined, cuts, 0)) { |source, view| source[:ellipsis] = view }
            joined
          end
          # Keep ownership with the first slice, outside the module tree.
          # Replacing all weights or discarding a model releases the group.
          @guard = MX.capture_guard(@slices)
          @slices.first.instance_variable_set(:@_projection_rows, self) if @guard
        end

        def current?(layers)
          return false unless @guard.unchanged? && @slices.size == layers.size * @fields.size

          layers.each_with_index.all? do |layer, i|
            next false if layer.training || layer.state.key?("bias") || layer.state.key?("global_scale")

            @fields.each_with_index.all? do |field, j|
              layer.respond_to?(field) && layer.public_send(field).equal?(@slices[i * @fields.size + j])
            end
          end
        end
      end
    end
  end
end

require_relative "activations"
require_relative "shared/layer_readers"

module MlxLm
  module Models
    module SwitchLayers
      # Gather-sort helper: reorder tokens so same-expert tokens are contiguous.
      # Returns [sorted_x, sorted_indices, inv_order].
      def self.gather_sort(x, indices)
        mx = MLX::Core
        m = indices.shape[-1]
        flat_indices = mx.flatten(indices)
        order = mx.argsort(flat_indices)
        inv_order = mx.argsort(order)
        token_ids = mx.floor_divide(order, m)
        sorted_x = mx.take(mx.flatten(x, 0, -3), token_ids, 0)
        sorted_indices = mx.take(flat_indices, order)
        [sorted_x, sorted_indices, inv_order]
      end

      # Scatter-unsort helper: restore original token order after sorted computation.
      def self.scatter_unsort(x, inv_order, shape = nil)
        mx = MLX::Core
        x = mx.take(x, inv_order, 0)
        x = mx.unflatten(x, 0, shape) if shape
        x
      end

      # Keep routing, the projection order and the threshold identical in
      # eager and compiled execution, including sorted long prompts.
      def self.route(x, indices)
        mx = MLX::Core
        x = mx.expand_dims(x, [-2, -3])
        indices = mx.stop_gradient(indices)
        if indices.size >= 64
          x, sorted, order = gather_sort(x, indices)
          output = scatter_unsort(yield(x, sorted, true), order, indices.shape)
        else
          output = yield(x, indices, false)
        end
        mx.squeeze(output, -2)
      end

      # SwitchLinear: batched expert linear layer using gather_mm.
      # Stacks all expert weights into a single [num_experts, output_dims, input_dims] tensor
      # and dispatches via mx.gather_mm.
      class SwitchLinear < MLX::NN::Module
        def initialize(input_dims, output_dims, num_experts, bias: false)
          super()
          mx = MLX::Core
          scale = Math.sqrt(1.0 / input_dims)
          self.weight = mx.random_uniform(
            [num_experts, output_dims, input_dims],
            scale * -1.0, scale, mx.float32
          )
          self.bias = mx.zeros([num_experts, output_dims]) if bias
        end

        def call(x, indices, sorted_indices: false)
          mx = MLX::Core
          x = mx.gather_mm(
            x,
            mx.swapaxes(weight, -1, -2),
            nil,
            indices,
            sorted_indices
          )
          if respond_to?(:bias)
            x = x + mx.expand_dims(mx.take(bias, indices, 0), -2)
          end
          x
        end

        def to_quantized(group_size: nil, bits: nil, mode: "affine", quantize_input: false, global_scale: false)
          raise ArgumentError, "Quantized input is not supported." if quantize_input

          QuantizedSwitchLinear.from_switch_linear(self, group_size, bits, mode: mode, global_scale: global_scale)
        end
      end

      # Quantized version of SwitchLinear using gather_qmm.
      class QuantizedSwitchLinear < MLX::NN::Module
        attr_reader :group_size, :bits, :mode

        def initialize(input_dims, output_dims, num_experts, bias: false, group_size: nil, bits: nil, mode: "affine", global_scale: false, weight: nil)
          super()

          @group_size, @bits = MLX::NN.__send__(:defaults_for_mode, mode, group_size, bits)
          @mode = mode

          mx = MLX::Core
          scale = Math.sqrt(1.0 / input_dims)
          weight ||= mx.random_uniform([num_experts, output_dims, input_dims], -scale, scale, mx.float32)
          if global_scale
            raise ArgumentError, "A global scale requires nvfp4 mode" unless mode == "nvfp4"

            self.global_scale = mx.max(mx.abs(weight), [-2, -1]).astype(mx.float32)
            experts = num_experts.times.map do |i|
              mx.quantize(weight[i], @group_size, @bits, mode: mode, global_scale: self.global_scale[i])
            end
            self.weight, self.scales = experts.transpose.map { |values| mx.stack(values) }
          else
            self.weight, self.scales, self.biases = mx.quantize(weight, @group_size, @bits, mode)
          end
          self.bias = mx.zeros([num_experts, output_dims]) if bias

          freeze
        end

        def call(x, indices, sorted_indices: false)
          mx = MLX::Core
          global = self["global_scale"]
          # MLX 0.33 supports per-expert scales in gather_qmm only on GPU.
          # On CPU undo the NVFP4 encoding scale (max E4M3 * max E2M1) after accumulation.
          rescale = global && mx.default_device.type == :cpu
          dtype = x.dtype
          x = mx.gather_qmm(
            rescale ? x.astype(mx.float32) : x, weight, scales, self["biases"],
            rhs_indices: indices, transpose: true, group_size: @group_size, bits: @bits,
            mode: @mode, sorted_indices: sorted_indices, global_scale: rescale ? nil : global
          )
          if rescale
            scale = mx.take(global, indices, 0) / (448.0 * 6.0)
            x = (x * mx.expand_dims(scale, [-1, -2])).astype(dtype)
          end
          if respond_to?(:bias)
            x = x + mx.expand_dims(mx.take(bias, indices, 0), -2)
          end
          x
        end

        def self.from_switch_linear(linear_layer, group_size = nil, bits = nil, mode: "affine", global_scale: false)
          num_experts, output_dims, input_dims = linear_layer.weight.shape
          out = new(
            input_dims,
            output_dims,
            num_experts,
            bias: false,
            group_size: group_size,
            bits: bits,
            mode: mode,
            global_scale: global_scale,
            weight: linear_layer.weight
          )
          out.bias = linear_layer.bias if linear_layer.state.key?("bias")
          out
        end
      end

      class SwiGLU < MLX::NN::Module
        def call(x, gate)
          Activations.swiglu(gate, x)
        end
      end

      # Gather and partition operations depend on token counts. Keep a
      # separate decode trace and only the latest prompt shape for each
      # routing configuration. No unbounded cache of variable prompt lengths.
      class RoutingTraces
        def initialize(trace)
          @trace = trace
        end

        def compiled(routes)
          shape = routes.shape
          return @decode ||= MLX::Core.native_compile(@trace) if routes.size == shape.last

          if shape != @shape
            @prefill = MLX::Core.native_compile(@trace)
            @shape = shape
          end
          @prefill
        end
      end

      # Trace the standard routed SwiGLU once across compatible layers.
      # No modules or parameters are retained. Quantized metadata is supplied
      # alongside the three live weights on every call.
      class CompiledGLU
        TRACES = Shared::GPUTraceCache.new
        private_constant :TRACES

        class << self
          def call(x, indices, activation, gate, up, down)
            generation = Shared::GPUTraceCache.key(x)
            return unless generation && standard?(activation, SwiGLU)
            return unless Shared::GPUTraceCache.original_call?(SwiGLU)

            if gate.instance_of?(QuantizedSwitchLinear)
              return unless Shared::GPUTraceCache.original_call?(QuantizedSwitchLinear)
              group = gate.group_size
              bits = gate.bits
              return unless affine?(gate, group, bits) && affine?(up, group, bits) && affine?(down, group, bits)
            else
              return unless Shared::GPUTraceCache.original_call?(SwitchLinear)
              return unless dense?(gate) && dense?(up) && dense?(down)
            end

            graph = TRACES.fetch(generation, [group, bits]) { new(group, bits) }
            graph.call(x, indices, gate, up, down)
          end

          private

          def standard?(layer, klass)
            layer.instance_of?(klass) && layer.method(:call).owner == klass
          end

          def dense?(layer)
            standard?(layer, SwitchLinear) && !layer.respond_to?(:bias)
          end

          def affine?(layer, group, bits)
            standard?(layer, QuantizedSwitchLinear) && layer.mode == "affine" &&
              layer.group_size == group && layer.bits == bits && !layer.respond_to?(:bias) &&
              layer["biases"] && !layer["global_scale"]
          end
        end

        def initialize(group, bits)
          @group = group
          @bits = bits
          @traces = RoutingTraces.new(method(:trace))
        end

        def call(x, indices, gate, up, down)
          graph = @traces.compiled(indices)
          return graph.call(x, indices, gate.weight, up.weight, down.weight) unless @group

          graph.call(x, indices, gate.weight, gate.scales, gate["biases"],
                     up.weight, up.scales, up["biases"], down.weight, down.scales, down["biases"])
        end

        private

        def trace(x, indices, *params)
          gate, up, down = params.each_slice(@group ? 3 : 1).to_a
          SwitchLayers.route(x, indices) do |input, idx, sorted|
            activated = MLX::NN.silu(linear(input, idx, sorted, *gate))
            linear(activated * linear(input, idx, sorted, *up), idx, sorted, *down)
          end
        end

        def linear(x, indices, sorted, weight, scales = nil, biases = nil)
          mx = MLX::Core
          return mx.gather_mm(x, weight.swapaxes(-1, -2), nil, indices, sorted) unless @group

          mx.gather_qmm(x, weight, scales, biases, rhs_indices: indices, transpose: true,
                        group_size: @group, bits: @bits, mode: "affine", sorted_indices: sorted)
        end
      end
      private_constant :CompiledGLU

      # SwitchGLU: batched expert MLP with SwiGLU activation using SwitchLinear.
      # Replaces per-token expert routing loops with gather_mm for ONNX traceability.
      class SwitchGLU < MLX::NN::Module
        include Shared::LayerReaders::GatedMLP

        def initialize(input_dims, hidden_dims, num_experts, activation: nil, bias: false)
          super()
          self.activation = activation || SwiGLU.new
          self.gate_proj = SwitchLinear.new(input_dims, hidden_dims, num_experts, bias: bias)
          self.up_proj = SwitchLinear.new(input_dims, hidden_dims, num_experts, bias: bias)
          self.down_proj = SwitchLinear.new(hidden_dims, input_dims, num_experts, bias: bias)
        end

        def call(x, indices)
          up, gate, act, down = up_proj, gate_proj, activation, down_proj
          output = CompiledGLU.call(x, indices, act, gate, up, down)
          return output if output

          SwitchLayers.route(x, indices) do |input, idx, sorted|
            a = up.call(input, idx, sorted_indices: sorted)
            b = gate.call(input, idx, sorted_indices: sorted)
            down.call(act.call(a, b), idx, sorted_indices: sorted)
          end
        end
      end

      # Batched expert MLP with configurable activation.
      class SwitchMLP < MLX::NN::Module
        def initialize(input_dims, hidden_dims, num_experts, activation: nil, bias: false)
          super()
          self.fc1 = SwitchLinear.new(input_dims, hidden_dims, num_experts, bias: bias)
          self.fc2 = SwitchLinear.new(hidden_dims, input_dims, num_experts, bias: bias)
          self.activation = activation || MLX::NN::GELU.new("precise")
        end

        def call(x, indices)
          SwitchLayers.route(x, indices) do |input, idx, sorted|
            hidden = fc1.call(input, idx, sorted_indices: sorted)
            fc2.call(activation.call(hidden), idx, sorted_indices: sorted)
          end
        end
      end
    end
  end
end

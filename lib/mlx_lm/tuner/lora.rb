# frozen_string_literal: true

module MlxLm
  module Tuner
    module Adapter
      attr_accessor :scale

      def self.dimensions(layer)
        dims = layer.weight.shape.dup
        dims[-1] = dims.last * 32 / layer.bits if layer["scales"]
        dims
      end

      private

      def initialize_adapter(a_shape, b_shape, width, dropout, scale)
        raise ArgumentError, "Adapter rank must be positive" unless a_shape.all?(&:positive?)

        @scale = scale
        self.dropout = MLX::NN::Dropout.new(dropout)
        bound = 1.0 / Math.sqrt(width)
        self.lora_a = MLX::Core.random_uniform(a_shape, -bound, bound, MLX::Core.float32)
        self.lora_b = MLX::Core.zeros(b_shape)
      end

      def fused_layer(base, dense, dequantize)
        dense.bias = base.bias if base["bias"]
        return dense if dequantize || !base["scales"]

        options = {group_size: base.group_size, bits: base.bits, mode: base.mode}
        options[:global_scale] = true if base["global_scale"]
        dense.to_quantized(**options)
      end
    end

    class LoRALinear < MLX::NN::Module
      include Adapter

      def self.from_base(linear, **options)
        out, width = Adapter.dimensions(linear)
        new(width, out, linear: linear, **options)
      end

      def initialize(input_dims, output_dims, r: 8, dropout: 0.0, scale: 20.0, bias: false, linear: nil)
        super()
        self.linear = linear || MLX::NN::Linear.new(input_dims, output_dims, bias: bias)
        initialize_adapter([input_dims, r], [r, output_dims], input_dims, dropout, scale)
      end

      def call(x)
        linear.call(x) + delta(x)
      end

      def fuse(dequantize: false)
        weight = adapted_weight(Quantize.dequantized_weight(linear))
        dense = MLX::NN::Linear.new(*weight.shape.reverse, bias: false)
        dense.weight = weight
        fused_layer(linear, dense, dequantize)
      end

      private

      def delta(x)
        mx = MLX::Core
        (mx.matmul(mx.matmul(dropout.call(x), lora_a), lora_b) * scale).astype(x.dtype)
      end

      def adapted_weight(weight)
        weight + MLX::Core.matmul(lora_b.T * scale, lora_a.T).astype(weight.dtype)
      end
    end

    class LoRASwitchLinear < MLX::NN::Module
      include Adapter

      attr_reader :num_experts

      def self.from_base(linear, **options)
        experts, out, width = Adapter.dimensions(linear)
        new(width, out, experts, linear: linear, **options)
      end

      def initialize(input_dims, output_dims, num_experts, r: 8, dropout: 0.0, scale: 20.0, bias: false, linear: nil)
        super()
        @num_experts = num_experts
        self.linear = linear || Models::SwitchLayers::SwitchLinear.new(input_dims, output_dims, num_experts, bias: bias)
        initialize_adapter([num_experts, r, input_dims], [num_experts, output_dims, r], input_dims, dropout, scale)
      end

      # A separate low-rank update belongs to each expert. Use the same
      # routing and sorting information for both products and the base layer.
      def call(x, indices, sorted_indices: false)
        mx = MLX::Core
        y = linear.call(x, indices, sorted_indices: sorted_indices)
        z = mx.gather_mm(dropout.call(x), mx.swapaxes(lora_a, -1, -2), nil, indices, sorted_indices)
        z = mx.gather_mm(z, mx.swapaxes(lora_b, -1, -2), nil, indices, sorted_indices)
        y + (scale * z).astype(x.dtype)
      end

      def fuse(dequantize: false)
        weight = Quantize.dequantized_weight(linear)
        dense = Models::SwitchLayers::SwitchLinear.new(*weight.shape.reverse)
        dense.weight = weight + MLX::Core.matmul(lora_b * scale, lora_a).astype(weight.dtype)
        fused_layer(linear, dense, dequantize)
      end
    end

    class LoRAEmbedding < MLX::NN::Module
      include Adapter

      def self.from_base(embedding, **options)
        new(*Adapter.dimensions(embedding), embedding: embedding, **options)
      end

      def initialize(num_embeddings, dims, r: 8, dropout: 0.0, scale: 20.0, embedding: nil)
        super()
        self.embedding = embedding || MLX::NN::Embedding.new(num_embeddings, dims)
        initialize_adapter([num_embeddings, r], [r, dims], num_embeddings, dropout, scale)
      end

      def call(x)
        y = embedding.call(x)
        y + dropout.call(delta(x)).astype(y.dtype)
      end

      def as_linear(x)
        mx = MLX::Core
        z = mx.matmul(mx.matmul(dropout.call(x), lora_b.T), lora_a.T)
        embedding.as_linear(x) + (z * scale).astype(x.dtype)
      end

      def fuse(dequantize: false)
        weight = adapted_weight(Quantize.dequantized_weight(embedding))
        dense = MLX::NN::Embedding.new(*weight.shape)
        dense.weight = weight
        fused_layer(embedding, dense, dequantize)
      end

      private

      def delta(x)
        mx = MLX::Core
        mx.matmul(mx.take(lora_a, x, 0), lora_b) * scale
      end

      def adapted_weight(weight)
        weight + MLX::Core.matmul(lora_a * scale, lora_b).astype(weight.dtype)
      end
    end

    module_function

    DEFAULT_LORA_KEYS = %w[self_attn.q_proj self_attn.k_proj self_attn.v_proj].freeze

    def apply_lora_layers(model, num_layers: nil, config: {}, use_dora: false)
      params = config.transform_keys(&:to_s)
      if params.key?("alpha") && !params.key?("scale")
        raise ArgumentError, "LoRA uses scale. Set scale explicitly for an adapter with alpha."
      end

      options = {r: params.fetch("rank", 8), scale: params.fetch("scale", 20.0), dropout: params.fetch("dropout", 0.0)}
      keys = params["keys"]&.map(&:to_s)
      # Without keys, adapt every eligible projection within the selected
      # transformer blocks. An explicit path may also target a tied embedding
      # or an output head outside those blocks.
      layers = model.layers
      selected = num_layers && num_layers.positive? ? layers.last(num_layers) : layers
      groups = selected.map { |layer| [layer, false] }
      groups << [model, true] if keys
      groups.each do |root, absolute|
        replacements = {}
        root.named_modules.each do |name, layer|
          next if name.empty?
          next if keys && !keys.any? { |key| key == name || (!absolute && name.end_with?(".#{key}")) }

          adapter = case layer
          when MLX::NN::Linear, MLX::NN::QuantizedLinear
            use_dora ? DoRALinear : LoRALinear
          when MLX::NN::Embedding, MLX::NN::QuantizedEmbedding
            use_dora ? DoRAEmbedding : LoRAEmbedding
          when Models::SwitchLayers::SwitchLinear, Models::SwitchLayers::QuantizedSwitchLinear
            raise ArgumentError, "DoRA does not support routed experts" if use_dora

            LoRASwitchLinear
          end
          if !use_dora && layer.respond_to?(:to_lora)
            replacements[name] = layer.to_lora(**options)
          elsif adapter
            replacements[name] = adapter.from_base(layer, **options)
          end
        end
        root.update_modules(MLX::Utils.tree_unflatten(replacements)) unless replacements.empty?
      end
      model
    end

    def linear_to_lora_layers(model, num_layers, config, use_dora: false)
      apply_lora_layers(model, num_layers: num_layers, config: config, use_dora: use_dora)
    end

    def load_adapters(model, path) = LoadUtils.load_adapters(model, path)

    def remove_lora_layers(model)
      replace_adapters(model) { |layer| layer["linear"] || layer["embedding"] }
    end

    def fuse_adapters(model, dequantize: false)
      replace_adapters(model) { |layer| layer.fuse(dequantize: dequantize) }
    end

    def replace_adapters(model)
      replacements = {}
      model.named_modules.each do |name, layer|
        next unless layer.is_a?(Adapter)
        return yield(layer) if name.empty?

        replacements[name] = yield(layer)
      end
      model.update_modules(MLX::Utils.tree_unflatten(replacements)) unless replacements.empty?
      model
    end
    private_class_method :replace_adapters
  end
end

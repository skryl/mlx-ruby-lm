# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "rope_utils"
require_relative "../tuner/lora"

module MlxLm
  module Models
    module Afm7
      class ModelArgs < BaseModelArgs
        field :model_type, default: "afm7"
        field :vocab_size
        field :hidden_dim
        field :num_layers
        field :num_kv_reuse_layers
        field :num_heads
        field :num_kv_heads
        field :hidden_dim_scale_factor, default: 3.25
        field :rope_theta, default: 50_000
        field :rms_norm_eps, default: 1e-5

        def self.from_dict(params)
          new(**params.transform_keys(&:to_sym))
        end

        def initialize(**kwargs)
          super
          @hidden_dim ||= kwargs[:hidden_size]
          @num_layers ||= kwargs[:num_hidden_layers]
          @num_heads ||= kwargs[:num_attention_heads]
          @num_kv_heads ||= kwargs[:num_key_value_heads] || @num_heads
          @num_kv_reuse_layers ||= 0
          if kwargs[:intermediate_size] && !kwargs.key?(:hidden_dim_scale_factor)
            @hidden_dim_scale_factor = kwargs[:intermediate_size].to_f / @hidden_dim
          end
        end

        alias hidden_size hidden_dim
        alias num_hidden_layers num_layers
        alias num_attention_heads num_heads
        alias num_key_value_heads num_kv_heads

        def head_dim = @hidden_dim / @num_heads
        def intermediate_size = (@hidden_dim * @hidden_dim_scale_factor).to_i
        def num_dense_layers = @num_layers - @num_kv_reuse_layers
      end

      class FusedLoRALinear < MLX::NN::Module
        include Tuner::Adapter

        def initialize(input_dims, output_dims, r: 8, dropout: 0.0, scale: 20.0, linear: nil)
          super()
          raise ArgumentError, "Adapter rank must be positive" unless r.positive?

          @scale = scale
          self.linear = linear || FusedLinear.new(input_dims, output_dims)
          self.dropout = MLX::NN::Dropout.new(dropout)
          bound = 1.0 / Math.sqrt(input_dims)
          self.lora_a = output_dims.map { MLX::Core.uniform([input_dims, r], -bound, bound) }
          self.lora_b = output_dims.map { |width| MLX::Core.zeros([r, width]) }
        end

        def call(x)
          mx = MLX::Core
          out = linear.call(x)
          dropped = dropout.call(x)
          out.zip(lora_a, lora_b).map do |value, a, b|
            value + (mx.matmul(mx.matmul(dropped, a), b) * @scale).astype(x.dtype)
          end
        end

        def fuse(dequantize: false)
          mx = MLX::Core
          weight = linear.weight
          if linear.is_a?(FusedQuantizedLinear)
            weight = mx.dequantize(weight, linear.scales, linear.biases, linear.group_size, linear.bits, linear.mode)
          end
          updates = lora_a.zip(lora_b).map { |a, b| mx.matmul(b.T * @scale, a.T).astype(weight.dtype) }
          fused = FusedLinear.new(linear.input_dims, linear.output_dims)
          fused.weight = weight + mx.concatenate(updates, 0)
          fused_layer(linear, fused, dequantize)
        end
      end

      module FusedOutputs
        attr_reader :input_dims, :output_dims, :indices

        def call(x)
          MLX::Core.split(super, @indices, -1)
        end

        def to_lora(r: 8, dropout: 0.0, scale: 20.0)
          FusedLoRALinear.new(@input_dims, @output_dims, r: r, dropout: dropout, scale: scale, linear: self)
        end

        private

        def configure_outputs(input_dims, output_dims)
          @input_dims = input_dims
          @output_dims = output_dims.dup
          total = 0
          @indices = output_dims[0...-1].map { |width| total += width }
        end
      end

      class FusedQuantizedLinear < MLX::NN::QuantizedLinear
        include FusedOutputs

        def initialize(input_dims, output_dims, group_size: nil, bits: nil, mode: "affine")
          super(input_dims, output_dims.sum, bias: false, group_size: group_size, bits: bits, mode: mode)
          configure_outputs(input_dims, output_dims)
        end
      end

      class FusedLinear < MLX::NN::Linear
        include FusedOutputs

        def initialize(input_dims, output_dims)
          super(input_dims, output_dims.sum, bias: false)
          configure_outputs(input_dims, output_dims)
        end

        def to_quantized(group_size: nil, bits: nil, mode: "affine", quantize_input: false)
          raise ArgumentError, "AFM7 fused QKV uses weight-only quantization" if quantize_input

          layer = FusedQuantizedLinear.new(@input_dims, @output_dims, group_size: group_size, bits: bits, mode: mode)
          layer.weight, layer.scales, layer.biases = MLX::Core.quantize(weight, layer.group_size, layer.bits, mode)
          layer
        end
      end

      def self.fake_8bit_quant(x, scale)
        mx = MLX::Core
        rounded = mx.round(x.astype(mx.float32) / scale)
        (mx.clip(rounded, -128, 127) * scale).astype(x.dtype)
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_dim
          @n_heads = args.num_heads
          @n_kv_heads = args.num_kv_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          kv = @n_kv_heads * @head_dim
          self.qkv_proj = FusedLinear.new(dim, [@n_heads * @head_dim, kv, kv])
          self.out_proj = MLX::NN::Linear.new(dim, dim, bias: false)
          self.rope = Models.initialize_rope(@head_dim, args.rope_theta, true)
          self.q_norm = MLX::NN::RMSNorm.new(@head_dim)
          self.k_norm = MLX::NN::RMSNorm.new(@head_dim)
          self.quant_key_scale = MLX::Core.array(1.0)
          self.quant_value_scale = MLX::Core.array(1.0)
        end

        def call(x, mask: nil, cache: nil)
          batch, length, = x.shape
          q, k, v = qkv_proj.call(x)
          q = q.reshape(batch, length, @n_heads, @head_dim).swapaxes(1, 2)
          k = k.reshape(batch, length, @n_kv_heads, @head_dim).swapaxes(1, 2)
          v = v.reshape(batch, length, @n_kv_heads, @head_dim).swapaxes(1, 2)
          offset = cache&.offset || 0
          q = q_norm.call(rope.call(q, offset: offset))
          k = k_norm.call(rope.call(k, offset: offset))
          k = Afm7.fake_8bit_quant(k, quant_key_scale)
          v = Afm7.fake_8bit_quant(v, quant_value_scale)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          out_proj.call(out.swapaxes(1, 2).reshape(batch, length, -1))
        end
      end

      class KVReuseAttention < MLX::NN::Module
        def initialize(args)
          super()
          @n_heads, @head_dim = args.num_heads, args.head_dim
          @scale = @head_dim**-0.5
          self.q_proj = MLX::NN::Linear.new(args.hidden_dim, args.hidden_dim, bias: false)
          self.out_proj = MLX::NN::Linear.new(args.hidden_dim, args.hidden_dim, bias: false)
          self.rope = Models.initialize_rope(@head_dim, args.rope_theta, true)
          self.q_norm = MLX::NN::RMSNorm.new(@head_dim)
        end

        def call(x, keys, values, mask: nil, offset: nil, cache: nil)
          batch, length, = x.shape
          offset ||= keys.shape[2] - length
          q = q_proj.call(x).reshape(batch, length, @n_heads, @head_dim).swapaxes(1, 2)
          q = q_norm.call(rope.call(q, offset: offset))
          out = Models.scaled_dot_product_attention(q, keys, values, cache: cache, scale: @scale, mask: mask)
          out_proj.call(out.swapaxes(1, 2).reshape(batch, length, -1))
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_dim, args.intermediate_size)
        end
      end

      class TransformerBlock < Shared::PreNormBlock
        def initialize(args)
          super(args, Attention.new(args), MLP.new(args))
        end
      end

      class KVReuseTransformerBlock < Shared::PreNormBlock
        def initialize(args)
          super(args, KVReuseAttention.new(args), MLP.new(args))
        end

        def call(x, keys, values, **options)
          h = x + self_attn.call(input_layernorm.call(x), keys, values, **options)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class AFMModel < MLX::NN::Module
        def initialize(args)
          super()
          raise ArgumentError, "AFM7 requires at least one layer with its own KV" unless args.num_dense_layers.positive?

          self.embedding = MLX::NN::Embedding.new(args.vocab_size, args.hidden_dim)
          self.layers = Array.new(args.num_dense_layers) { TransformerBlock.new(args) }
          self.kv_reuse_layers = Array.new(args.num_kv_reuse_layers) { KVReuseTransformerBlock.new(args) }
          self.output_norm = MLX::NN::RMSNorm.new(args.hidden_dim, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embedding.call(inputs)
          unless cache
            cache = Array.new(layers.length)
            cache[-1] = ConcatenateKVCache.new
          end
          mask = Models.create_attention_mask(h, cache.first)
          offset = cache.last.offset
          layers.each_with_index { |layer, i| h = layer.call(h, mask: mask, cache: cache[i]) }
          # A KV cache can have spare capacity beyond the prompt length.
          keys, values = cache.last.keys_and_values
          kv_reuse_layers.each do |layer|
            h = layer.call(h, keys, values, mask: mask, offset: offset, cache: cache.last)
          end
          output_norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = AFMModel.new(args)
        end

        def call(inputs, cache: nil)
          model.embedding.as_linear(model.call(inputs, cache: cache))
        end

        def sanitize(weights)
          weights.reject { |key, _| key.end_with?("rotary_emb.inv_freq") }
        end

        def make_cache = Array.new(model.layers.length) { KVCache.new }
        def layers = model.layers + model.kv_reuse_layers
      end

      Models.register("afm7", Model, ModelArgs)
    end
  end
end

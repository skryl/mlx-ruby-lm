# frozen_string_literal: true

require_relative "base"
require_relative "cache"
require_relative "shared/distributed"
require_relative "rope_utils"
require_relative "shared/projections"

module MlxLm
  module Models
    module Ministral3
      # E4M3 checkpoint bytes are MXFP8 values with unit group scales. Keep
      # them packed, then apply the original per-tensor or per-row output scale.
      class Fp8Linear < MLX::NN::QuantizedLinear
        def initialize(input_dims, output_dims, per_row:)
          super(input_dims, output_dims, bias: false, group_size: 32, bits: 8, mode: "mxfp8")
          self.output_scale = MLX::Core.ones(per_row ? [output_dims] : [])
          freeze
        end

        def call(x)
          x = MLX::NN.sum_gradients(@group).call(x) if @group && @shard_outputs
          y = super(x)
          y = MLX::Core.all_sum(y, group: @group) if @group && !@shard_outputs
          (y * output_scale).astype(y.dtype)
        end

        def shard(direction, group)
          @group = group
          @shard_outputs = direction == "all-to-sharded"
          axes = lambda do |path, value|
            if path.end_with?("output_scale")
              [0, 1] if @shard_outputs && value.ndim == 1
            else
              [@shard_outputs ? 0 : 1, 1]
            end
          end
          MLX::NN.shard_inplace(self, axes, group: group)
        end
      end

      def self.shard_linear(linear, direction, group)
        return linear.shard(direction, group) if linear.is_a?(Fp8Linear)

        MLX::NN.shard_linear(linear, direction, group: group)
      end

      def self.llama4_attn_scale(size, offset, beta, max_position_embeddings)
        mx = MLX::Core
        positions = Models.position_ids(size, offset)
        scale = 1.0 + beta.to_f * mx.log(1.0 + mx.floor(positions / max_position_embeddings.to_f))
        scale.ndim == 2 ? scale.reshape(-1, 1, size, 1) : scale.reshape(size, 1)
      end

      class ModelArgs < BaseModelArgs
        field :model_type, default: "ministral3"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :rms_norm_eps
        field :vocab_size
        field :head_dim, default: nil
        field :max_position_embeddings, default: nil
        field :num_key_value_heads, default: nil
        field :rope_parameters, default: nil
        field :tie_word_embeddings, default: true
        field :layer_types, default: nil
        field :sliding_window, default: nil

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
          @rope_parameters = _stringify_keys(@rope_parameters || {})
          @rope_parameters["rope_theta"] = 10_000.0 unless @rope_parameters.key?("rope_theta")
          @layer_types ||= Array.new(@num_hidden_layers) { "full_attention" }
        end

        def rope_parameter(key, default = nil)
          return default unless @rope_parameters.is_a?(Hash)
          return @rope_parameters[key.to_s] if @rope_parameters.key?(key.to_s)
          return @rope_parameters[key.to_sym] if @rope_parameters.key?(key.to_sym)

          default
        end

        private

        def _stringify_keys(hash)
          hash.each_with_object({}) do |(key, value), out|
            out[key.to_s] = value
          end
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()

          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**(-0.5)
          @scaling_beta = args.rope_parameter("llama_4_scaling_beta", 0.0)
          @original_max_position_embeddings = args.rope_parameter(
            "original_max_position_embeddings", args.max_position_embeddings
          )

          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: false)

          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            args.rope_parameter("rope_theta", 10_000.0),
            false,
            args.rope_parameters,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def shard(group)
          self.q_proj = Ministral3.shard_linear(q_proj, "all-to-sharded", group)
          self.k_proj = Ministral3.shard_linear(k_proj, "all-to-sharded", group)
          self.v_proj = Ministral3.shard_linear(v_proj, "all-to-sharded", group)
          self.o_proj = Ministral3.shard_linear(o_proj, "sharded-to-all", group)
          @n_heads /= group.size
          @n_kv_heads /= group.size
        end

        def call(x, attn_scale: nil, mask: nil, cache: nil)
          b, l, = x.shape
          offset = cache&.offset || 0
          attn_scale ||= Ministral3.llama4_attn_scale(
            l, offset, @scaling_beta, @original_max_position_embeddings || l
          ).astype(x.dtype)

          queries = q_proj.call(x).reshape([b, l, @n_heads, @head_dim]).transpose([0, 2, 1, 3])
          keys = k_proj.call(x).reshape([b, l, @n_kv_heads, @head_dim]).transpose([0, 2, 1, 3])
          values = v_proj.call(x).reshape([b, l, @n_kv_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          queries = queries * attn_scale
          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @n_heads * @head_dim])
          o_proj.call(output)
        end
      end

      class MLP < MLX::NN::Module
        include Shared::LayerReaders::GatedMLP

        def initialize(args)
          super()

          dim = args.hidden_size
          hidden_dim = args.intermediate_size
          self.gate_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: false)
          self.down_proj = MLX::NN::Linear.new(hidden_dim, dim, bias: false)
          self.up_proj = MLX::NN::Linear.new(dim, hidden_dim, bias: false)
        end

        def call(x)
          Shared::Projections.gated_mlp(x, gate_proj, up_proj, down_proj)
        end

        def shard(group)
          self.gate_proj = Ministral3.shard_linear(gate_proj, "all-to-sharded", group)
          self.up_proj = Ministral3.shard_linear(up_proj, "all-to-sharded", group)
          self.down_proj = Ministral3.shard_linear(down_proj, "sharded-to-all", group)
        end
      end

      class TransformerBlock < MLX::NN::Module
        attr_reader :use_sliding

        def initialize(args, use_sliding: false)
          super()
          @use_sliding = use_sliding
          self.self_attn = Attention.new(args)
          self.mlp = MLP.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, attn_scale: nil, mask: nil, cache: nil)
          r = self_attn.call(input_layernorm.call(x), attn_scale: attn_scale, mask: mask, cache: cache)
          h = x + r
          r = mlp.call(post_attention_layernorm.call(h))
          h + r
        end
      end

      class LanguageModel < MLX::NN::Module
        include Shared::Pipeline

        attr_reader :sliding_window, :fa_idx, :swa_idx

        def initialize(args)
          super()
          @args = args
          @sliding_window = args.sliding_window
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = args.layer_types.map do |layer_type|
            TransformerBlock.new(args, use_sliding: layer_type == "sliding_attention")
          end
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          update_attention_indices
        end

        def pipeline(group, split: nil)
          super
          update_attention_indices
          self
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          offset = cache&.first&.offset || 0
          fa_mask = Models.create_attention_mask(h, cache&.[](@fa_idx)) if @fa_idx
          if @swa_idx
            swa_mask = Models.create_attention_mask(h, cache&.[](@swa_idx), window_size: @sliding_window)
          end

          beta = @args.rope_parameter("llama_4_scaling_beta", 0.0)
          max_pos = @args.rope_parameter("original_max_position_embeddings", @args.max_position_embeddings)
          attn_scale = Ministral3.llama4_attn_scale(h.shape[1], offset, beta, max_pos || h.shape[1]).astype(h.dtype)
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, idx|
            mask = layer.use_sliding ? swa_mask : fa_mask
            h = layer.call(h, attn_scale: attn_scale, mask: mask, cache: cache&.[](idx))
          end
          norm.call(send_hidden(h, cache&.last))
        end

        private

        def update_attention_indices
          @fa_idx = pipeline_layers.index { |layer| !layer.use_sliding }
          @swa_idx = pipeline_layers.index(&:use_sliding)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = LanguageModel.new(args)
          unless args.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          if @args.tie_word_embeddings
            model.embed_tokens.as_linear(out)
          else
            logits = lm_head.call(out)
            @sharding_group ? Models.gather_last_axis(logits, @sharding_group) : logits
          end
        end

        def sanitize(weights)
          mx = MLX::Core
          result = {}
          weights.each do |key, value|
            next if key.include?("activation_scale") || key.end_with?("rotary_emb.inv_freq", "rope.inv_freq")
            next if @args.tie_word_embeddings && key.start_with?("lm_head.")

            result[key.sub(/\.weight_scale_inv\z/, ".output_scale")] = value
          end
          split_fused_projections!(result)
          replacements = {}
          named_modules.each do |path, layer|
            next unless layer.is_a?(MLX::NN::Linear)
            next unless (scale = result["#{path}.output_scale"])

            key = "#{path}.weight"
            weight = result.fetch(key)
            if weight.dtype == mx.uint8
              result[key] = weight.view(mx.uint32)
              result["#{path}.scales"] = mx.full([weight.shape[0], weight.shape[1] / 32], 127, mx.uint8)
            elsif weight.dtype != mx.uint32
              # Older, already decoded floating point checkpoints.
              result.delete("#{path}.output_scale")
              result[key] = weight * (scale.ndim == 1 ? mx.expand_dims(scale, -1) : scale)
              next
            end
            replacements[path] = Fp8Linear.new(*layer.weight.shape.reverse, per_row: scale.ndim == 1)
          end
          update_modules(MLX::Utils.tree_unflatten(replacements)) unless replacements.empty?
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          unless @args.tie_word_embeddings
            raise ArgumentError, "Group size must divide vocab_size" unless (@args.vocab_size % group.size).zero?

            self.lm_head = Ministral3.shard_linear(lm_head, "all-to-sharded", group)
            @sharding_group = group
          end
          layers.each do |layer|
            layer.self_attn.shard(group)
            layer.mlp.shard(group)
          end
          self
        end

        def layers
          model.pipeline_layers
        end

        def make_cache
          max_size = @args.sliding_window || @args.max_position_embeddings || 1
          layers.map do |layer|
            if layer.use_sliding
              MlxLm::RotatingKVCache.new(max_size: max_size)
            else
              MlxLm::KVCache.new
            end
          end
        end

        private

        # Current MLX conversions can fuse projections. Preserve the original
        # Ruby parameter names for mixed-bit recipes and adapters.
        def split_fused_projections!(weights)
          q = @args.num_attention_heads * @args.head_dim
          kv = @args.num_key_value_heads * @args.head_dim
          weights.keys.each do |key|
            case key
            when /\.self_attn\.qkv_proj\./
              parts, split = %w[q_proj k_proj v_proj], [q, q + kv]
            when /\.mlp\.gate_up_proj\./
              parts, split = %w[gate_proj up_proj], 2
            else
              next
            end
            value = weights.delete(key)
            chunks = value.ndim.zero? ? Array.new(parts.size, value) : MLX::Core.split(value, split, 0)
            parts.zip(chunks).each do |part, chunk|
              weights[key.sub(/(?:qkv|gate_up)_proj/, part)] = chunk
            end
          end
        end
      end

      Models.register("ministral3", Model, ModelArgs)
    end
  end
end

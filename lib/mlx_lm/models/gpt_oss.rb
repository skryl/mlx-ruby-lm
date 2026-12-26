# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "activations"
require_relative "rope_utils"
require_relative "switch_layers"

module MlxLm
  module Models
    module GptOss
      class ModelArgs < BaseModelArgs
        field :model_type, default: "gpt_oss"
        field :num_hidden_layers, default: 36
        field :num_local_experts, default: 128
        field :num_experts_per_tok, default: 4
        field :vocab_size, default: 201_088
        field :rms_norm_eps, default: 1e-5
        field :hidden_size, default: 2880
        field :intermediate_size, default: 2880
        field :head_dim, default: 64
        field :num_attention_heads, default: 64
        field :num_key_value_heads, default: 8
        field :sliding_window, default: 128
        field :rope_theta, default: 150_000
        field :rope_scaling, default: nil
        field :layer_types, default: nil

        def initialize(**kwargs)
          super
          @layer_types ||= Array.new(@num_hidden_layers) do |i|
            i.even? ? "sliding_attention" : "full_attention"
          end
        end
      end

      SwiGLU = Activations::SwigluOAI

      def self.mlx_topk(values, k, axis = -1)
        mx = MLX::Core
        partition = mx.argpartition(values, -k, axis)
        indices = if axis == -1
          partition[:ellipsis, -k..]
        else
          width = values.shape[axis]
          mx.take(partition, mx.arange(width - k, width), axis)
        end
        indices = mx.stop_gradient(indices)
        [mx.take_along_axis(values, indices, axis), indices]
      end

      class AttentionBlock < MLX::NN::Module
        attr_reader :num_attention_heads, :num_key_value_heads

        def initialize(config)
          super()
          @head_dim = config.head_dim
          @num_attention_heads = config.num_attention_heads
          @num_key_value_heads = config.num_key_value_heads
          @sm_scale = 1.0 / Math.sqrt(@head_dim)
          self.sinks = MLX::Core.zeros([@num_attention_heads])

          self.q_proj = MLX::NN::Linear.new(
            config.hidden_size,
            @num_attention_heads * @head_dim,
            bias: true
          )
          self.k_proj = MLX::NN::Linear.new(
            config.hidden_size,
            @num_key_value_heads * @head_dim,
            bias: true
          )
          self.v_proj = MLX::NN::Linear.new(
            config.hidden_size,
            @num_key_value_heads * @head_dim,
            bias: true
          )
          self.o_proj = MLX::NN::Linear.new(
            @num_attention_heads * @head_dim,
            config.hidden_size,
            bias: true
          )

          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            config.rope_theta,
            false,
            config.rope_scaling
          )
        end

        def call(x, mask:, cache: nil)
          b, l, = x.shape

          q = q_proj.call(x).reshape([b, l, @num_attention_heads, @head_dim]).transpose([0, 2, 1, 3])
          k = k_proj.call(x).reshape([b, l, @num_key_value_heads, @head_dim]).transpose([0, 2, 1, 3])
          v = v_proj.call(x).reshape([b, l, @num_key_value_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            q = rope.call(q, offset: cache.offset)
            k = rope.call(k, offset: cache.offset)
            k, v = cache.update_and_fetch(k, v)
          else
            q = rope.call(q)
            k = rope.call(k)
          end

          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @sm_scale, mask: mask, sinks: sinks)
          out = out.transpose([0, 2, 1, 3]).reshape([b, l, @num_attention_heads * @head_dim])
          o_proj.call(out)
        end

        def shard(group)
          unless (@num_attention_heads % group.size).zero? && (@num_key_value_heads % group.size).zero?
            raise ArgumentError, "attention and KV heads must be divisible by the group size"
          end
          %i[q_proj k_proj v_proj].each do |key|
            self[key] = MLX::NN.shard_linear(self[key], "all-to-sharded", group: group)
          end
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @num_attention_heads /= group.size
          @num_key_value_heads /= group.size
          start = group.rank * @num_attention_heads
          self.sinks = sinks[start...(start + @num_attention_heads)]
        end
      end

      class MLPBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(config)
          super()
          @num_local_experts = config.num_local_experts
          @num_experts_per_tok = config.num_experts_per_tok

          self.experts = SwitchLayers::SwitchGLU.new(
            config.hidden_size,
            config.intermediate_size,
            @num_local_experts,
            activation: Activations::SwigluOAI.new,
            bias: true
          )
          self.router = MLX::NN::Linear.new(
            config.hidden_size,
            @num_local_experts,
            bias: true
          )
        end

        def call(x)
          mx = MLX::Core

          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          k = [@num_experts_per_tok, @num_local_experts].min
          logits, indices = GptOss.mlx_topk(router.call(x), k)
          scores = mx.softmax(logits, axis: -1, precise: true)
          out = (experts.call(x, indices) * mx.expand_dims(scores, -1)).sum(-2)
          @sharding_group ? mx.all_sum(out, group: @sharding_group) : out
        end
      end

      class TransformerBlock < Shared::PreNormBlock
        def initialize(config)
          super(config, AttentionBlock.new(config), MLPBlock.new(config))
        end
      end

      class GptOssMoeModel < Shared::MixedDecoder
        def initialize(args)
          super(args) { TransformerBlock.new(args) }
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = GptOssMoeModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          lm_head.call(model.call(inputs, cache: cache, input_embeddings: input_embeddings))
        end

        def sanitize(weights)
          return weights if weights.keys.any? { |key| key.include?("gate_proj.weight") }

          result = {}
          weights.each do |key, value|
            if key.include?("gate_up_proj") && !key.include?("bias")
              normalized_key, normalized_value = _normalize_moe_weight_param(key, value)
              split_axis = normalized_value.shape.length - 2
              result[normalized_key.sub("gate_up_proj", "gate_proj")] = _take_every_other(
                normalized_value,
                start: 0,
                axis: split_axis
              )
              result[normalized_key.sub("gate_up_proj", "up_proj")] = _take_every_other(
                normalized_value,
                start: 1,
                axis: split_axis
              )
            elsif key.include?("down_proj") && !key.include?("bias")
              normalized_key, normalized_value = _normalize_moe_weight_param(key, value)
              result[normalized_key] = normalized_value
            elsif key.include?("gate_up_proj_bias")
              split_axis = value.shape.length - 1
              result[key.sub("gate_up_proj_bias", "gate_proj.bias")] = _take_every_other(
                value,
                start: 0,
                axis: split_axis
              )
              result[key.sub("gate_up_proj_bias", "up_proj.bias")] = _take_every_other(
                value,
                start: 1,
                axis: split_axis
              )
            elsif key.include?("down_proj_bias")
              result[key.sub("down_proj_bias", "down_proj.bias")] = value
            else
              result[key] = value
            end
          end

          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            experts = layer.mlp.experts
            Shared.shard_mlp(experts, group, in_place: true)
            # The output bias is applied locally before the all-reduce.
            experts.down_proj.bias = experts.down_proj.bias / group.size
            layer.mlp.sharding_group = group
          end
          self
        end

        def quant_predicate
          ->(path, _) { path.end_with?("router") ? {group_size: 64, bits: 8} : true }
        end

        def layers
          model.layers
        end

        def make_cache
          model.layer_types.map do |layer_type|
            if layer_type == "full_attention"
              MlxLm::KVCache.new
            else
              MlxLm::RotatingKVCache.new(max_size: @args.sliding_window)
            end
          end
        end

        private

        def _normalize_moe_weight_param(key, value)
          mx = MLX::Core
          normalized_key = key
          normalized_value = value

          if key.include?("_blocks")
            normalized_value = mx.flatten(value.view(mx.uint32), -2, -1)
            normalized_key = normalized_key.sub("_blocks", ".weight")
          end
          if key.include?("_scales")
            normalized_key = normalized_key.sub("_scales", ".scales")
          end

          [normalized_key, normalized_value]
        end

        def _take_every_other(value, start:, axis:)
          mx = MLX::Core
          indices = (start...value.shape[axis]).step(2).to_a
          take_ids = mx.array(indices, dtype: mx.int32)
          mx.take(value, take_ids, axis)
        end
      end

      Models.register("gpt_oss", Model, ModelArgs)
    end
  end
end

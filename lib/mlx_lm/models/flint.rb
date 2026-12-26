# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "shared/distributed"
require_relative "../kernels"

module MlxLm
  module Models
    module Flint
      class ModelArgs < BaseModelArgs
        field :model_type
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :num_experts
        field :num_experts_per_tok
        field :moe_intermediate_size
        field :shared_expert_intermediate_size
        field :mlp_only_layers
        field :layer_types
        field :sliding_window
        field :rms_norm_eps
        field :vocab_size
        field :rope_theta, default: 10_000.0
        field :rope_parameters, default: nil
        field :tie_word_embeddings, default: false

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters&.fetch("rope_theta", nil) || @rope_theta
          raise ArgumentError, "Expected a layer type for every layer" unless @layer_types.length == @num_hidden_layers
        end
      end

      MLP = Shared::GatedMLP

      class Attention < Shared::QKNormAttention
        def initialize(args, layer_idx)
          super(args)
          self.softmax_offset = MLX::Core.zeros([@n_heads])
          # Only the sliding layers have positional embeddings.
          if args.layer_types[layer_idx] == "sliding_attention"
            self.rope = MLX::NN::RoPE.new(@head_dim, traditional: false, base: args.rope_theta)
          end
        end

        def shard(group)
          unless (@n_heads % group.size).zero? && (@n_kv_heads % group.size).zero?
            raise ArgumentError, "Attention and KV heads must be divisible by the group size"
          end
          %i[q_proj k_proj v_proj].each do |projection|
            self[projection] = MLX::NN.shard_linear(self[projection], "all-to-sharded", group: group)
          end
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @n_heads /= group.size
          @n_kv_heads /= group.size
          start = @n_heads * group.rank
          self.softmax_offset = softmax_offset[start...(start + @n_heads)]
        end

        private

        def attend(q, k, v, mask, cache)
          Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask, sinks: softmax_offset)
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          dim = args.hidden_size
          @top_k = args.num_experts_per_tok
          self.gate = MLX::NN::Linear.new(dim, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(dim, args.moe_intermediate_size, args.num_experts)
          self.shared_expert = MLP.new(dim, args.shared_expert_intermediate_size)
          @zero_bias = MLX::Core.zeros([args.num_experts])
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          logits = gate.call(x.astype(mx.float32))
          indices, scores = if !training && mx.metal_is_available && mx.default_device.type == :gpu
            Kernels.expert_routing(logits, @zero_bias, top_k: @top_k, multiplier: 1.0, score_eps: 0.0, route_scale: 1.0)
          else
            Shared::Experts.select(mx.sigmoid(logits), @top_k, normalize: true, epsilon: 0.0)
          end
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(scores, -1)).sum(-2).astype(y.dtype) + shared_expert.call(x)
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end
      end

      class DecoderLayer < Shared::PreNormBlock
        attr_reader :use_sliding

        def initialize(args, layer_idx)
          @use_sliding = args.layer_types[layer_idx] == "sliding_attention"
          mlp = if args.mlp_only_layers.include?(layer_idx)
            MLP.new(args.hidden_size, args.intermediate_size)
          else
            SparseMoeBlock.new(args)
          end
          super(args, Attention.new(args, layer_idx), mlp)
        end
      end

      class FlintModel < Shared::MixedDecoder
        def initialize(args)
          super(args) { |i| DecoderLayer.new(args, i) }
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          raise ArgumentError, "Expected one cache per layer" if cache && cache.length != layers.length

          super
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, FlintModel.new(args))
        end

        def sanitize(weights)
          result = weights.dup
          result.delete("lm_head.weight") if args.tie_word_embeddings
          # flint-int4 stores packed words as bytes, including 8-bit embeddings.
          result.each do |key, tensor|
            if tensor.dtype == MLX::Core.uint8 && key.end_with?(".weight") &&
               result.key?("#{key.delete_suffix('.weight')}.scales")
              result[key] = tensor.view(MLX::Core.uint32)
            end
          end
          args.num_hidden_layers.times do |i|
            next if args.mlp_only_layers.include?(i)

            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", args.num_experts)
          end
          result
        end

        def quant_predicate
          ->(path, _) { !path.end_with?("mlp.gate") }
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.mlp
            if mlp.is_a?(SparseMoeBlock)
              mlp.sharding_group = group
              Shared.shard_mlp(mlp.switch_mlp, group, in_place: true)
              Shared.shard_mlp(mlp.shared_expert, group, in_place: true)
            else
              Shared.shard_mlp(mlp, group)
            end
          end
          self
        end
      end

      Models.register("flint", Model, ModelArgs)
    end
  end
end

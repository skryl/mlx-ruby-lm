# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "rope_utils"

module MlxLm
  module Models
    module Mellum
      class ModelArgs < BaseModelArgs
        field :model_type, default: "mellum"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :num_experts
        field :num_experts_per_tok
        field :moe_intermediate_size
        field :rms_norm_eps
        field :vocab_size
        field :num_key_value_heads
        field :head_dim
        field :tie_word_embeddings
        field :max_position_embeddings
        field :norm_topk_prob
        field :sliding_window
        field :layer_types
        field :rope_parameters, default: {}.freeze
      end

      class Attention < Shared::QKNormAttention
        def initialize(args, layer_idx)
          super(args)
          params = args.rope_parameters.fetch(args.layer_types[layer_idx])
          type = params.fetch("rope_type", "default")
          scaling = params.merge("type" => type) unless %w[default linear].include?(type)
          self.rope = Models.initialize_rope(
            args.head_dim, params.fetch("rope_theta"), false, scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end
      end

      class MellumSparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          @normalize = args.norm_topk_prob
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
          )
        end

        def call(x)
          mx = MLX::Core
          gates = mx.softmax(gate.call(x), axis: -1, precise: true)
          indices = mx.stop_gradient(mx.argpartition(gates, -@top_k, -1)[:ellipsis, -@top_k..])
          scores = mx.take_along_axis(gates, indices, -1)
          scores = scores / scores.sum(axis: -1, keepdims: true) if @normalize
          (switch_mlp.call(x, indices) * mx.expand_dims(scores, -1)).sum(-2)
        end
      end

      class MellumDecoderLayer < Shared::PreNormBlock
        def initialize(args, layer_idx)
          super(args, Attention.new(args, layer_idx), MellumSparseMoeBlock.new(args))
        end
      end

      class MellumModel < Shared::MixedDecoder
        def initialize(args)
          super(args) { |i| MellumDecoderLayer.new(args, i) }
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, MellumModel.new(args))
        end

        def sanitize(weights)
          result = weights.dup
          result.delete("lm_head.weight") if args.tie_word_embeddings
          args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", args.num_experts)
          end
          result
        end

        def quant_predicate
          ->(path, _) { path.end_with?("mlp.gate") ? {group_size: 64, bits: 8} : true }
        end
      end

      Models.register("mellum", Model, ModelArgs)
    end
  end
end

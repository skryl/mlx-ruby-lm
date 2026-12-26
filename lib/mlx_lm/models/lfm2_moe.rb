# frozen_string_literal: true

require_relative "lfm2"
require_relative "shared/experts"

module MlxLm
  module Models
    module Lfm2Moe
      class ModelArgs < BaseModelArgs
        field :model_type, default: "lfm2_moe"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :moe_intermediate_size
        field :num_hidden_layers
        field :num_experts
        field :num_experts_per_tok
        field :norm_topk_prob
        field :num_attention_heads
        field :num_key_value_heads, default: nil
        field :max_position_embeddings
        field :use_expert_bias
        field :num_dense_layers
        field :norm_eps
        field :conv_bias
        field :conv_L_cache
        field :rope_theta, default: 1_000_000.0
        field :routed_scaling_factor, default: 1.0
        field :rope_parameters, default: nil
        field :full_attn_idxs, default: nil
        field :layer_types, default: nil

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters.fetch("rope_theta", @rope_theta) if @rope_parameters
          @num_key_value_heads ||= @num_attention_heads
          @full_attn_idxs ||= Array(@layer_types).each_index.select { |i| @layer_types[i] == "full_attention" }
        end
      end

      Attention = Lfm2::Attention
      ShortConv = Lfm2::ShortConv

      class MLP < Shared::GatedMLP
        def initialize(config, intermediate_size: nil)
          super(config.hidden_size, intermediate_size || config.intermediate_size)
        end
      end

      class Lfm2MoeSparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok.clamp(1, args.num_experts)
          @norm_topk_prob = args.norm_topk_prob
          @routed_scaling_factor = args.routed_scaling_factor
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(args.hidden_size, args.moe_intermediate_size, args.num_experts)
          self.expert_bias = MLX::Core.zeros([args.num_experts]) if args.use_expert_bias
        end

        def call(x)
          mx = MLX::Core
          # The bias changes membership only. Gather the unadjusted sigmoid
          # scores before optional normalization and the final routing scale.
          weights = mx.sigmoid(gate.call(x))
          selection = self[:expert_bias] ? weights.astype(mx.float32) + expert_bias : weights
          indices = mx.stop_gradient(mx.argpartition(selection, -@top_k, -1)[:ellipsis, -@top_k..])
          scores = mx.take_along_axis(weights, indices, -1)
          scores = scores / (scores.sum(axis: -1, keepdims: true) + 1e-6) if @norm_topk_prob
          scores = (scores * @routed_scaling_factor).astype(x.dtype)
          (switch_mlp.call(x, indices) * mx.expand_dims(scores, -1)).sum(-2)
        end
      end
      SparseMoeBlock = Lfm2MoeSparseMoeBlock

      class Lfm2DecoderLayer < Lfm2::Lfm2DecoderLayer
        private

        def build_mlp(args, layer_idx)
          layer_idx < args.num_dense_layers ? MLP.new(args) : Lfm2MoeSparseMoeBlock.new(args)
        end
      end
      DecoderLayer = Lfm2DecoderLayer

      class Lfm2Model < Lfm2::Lfm2Model
        def initialize(args)
          super(args, layer_class: Lfm2DecoderLayer)
        end
      end
      Lfm2MoeModel = Lfm2Model

      class Model < Lfm2::Model
        PROJECTIONS = {
          "w1.weight" => "gate_proj.weight",
          "w2.weight" => "down_proj.weight",
          "w3.weight" => "up_proj.weight",
        }.freeze

        def initialize(args)
          super(args, decoder: Lfm2Model)
        end

        def sanitize(weights)
          result = super.transform_keys { |key| key.sub(/w[123]\.weight\z/, PROJECTIONS) }
          args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.feed_forward", args.num_experts)
          end
          result
        end

        def quant_predicate
          ->(path, _) { path.end_with?("feed_forward.gate") ? {group_size: 64, bits: 8} : true }
        end

        def cast_predicate
          ->(key) { !key.include?("expert_bias") }
        end
      end

      Models.register("lfm2_moe", Model, ModelArgs)
    end
  end
end

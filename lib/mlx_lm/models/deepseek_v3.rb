# frozen_string_literal: true

require_relative "deepseek_v2"
require_relative "shared/fp8"
require_relative "shared/latent_attention"

module MlxLm
  module Models
    module DeepseekV3
      class ModelArgs < DeepseekV2::ModelArgs
        field :model_type, default: "deepseek_v3"
        field :topk_method, default: "noaux_tc"
        field :scoring_func, default: "sigmoid"
        field :norm_topk_prob, default: true
        field :n_group, default: 1
        field :topk_group, default: 1
        field :num_experts_per_tok, default: 1
      end

      class DeepseekV3Attention < Shared::LatentAttention
        def initialize(args)
          super(args, eps: 1e-6, bias: args.attention_bias, scaling: args.rope_scaling, traditional: true)
        end
      end

      DeepseekV3MLP = DeepseekV2::DeepseekV2MLP

      def self.group_expert_select(gates, bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob,
                                   epsilon: 0.0)
        mx = MLX::Core
        scores = mx.sigmoid(gates.astype(mx.float32))
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: bias, n_group: n_group, topk_group: topk_group, mask_value: 0.0,
          normalize: top_k > 1 && norm_topk_prob, epsilon: epsilon
        )
        [indices, weights * routed_scaling_factor]
      end

      class MoEGate < MLX::NN::Module
        def initialize(args, epsilon: 0.0)
          super()
          raise ArgumentError, "Unsupported topk method #{args.topk_method}" unless args.topk_method == "noaux_tc"

          @args = args
          @epsilon = epsilon
          self.weight = MLX::Core.zeros([args.n_routed_experts, args.hidden_size])
          self.e_score_correction_bias = MLX::Core.zeros([args.n_routed_experts])
        end

        def call(x)
          DeepseekV3.group_expert_select(
            MLX::Core.matmul(x, weight.T), e_score_correction_bias, @args.num_experts_per_tok,
            @args.n_group, @args.topk_group, @args.routed_scaling_factor, @args.norm_topk_prob, epsilon: @epsilon
          )
        end
      end

      class DeepseekV3MoE < DeepseekV2::DeepseekV2MoE
        def initialize(args)
          super(args, gate: MoEGate.new(args))
        end
      end

      class DeepseekV3DecoderLayer < DeepseekV2::DeepseekV2DecoderLayer
        def initialize(args, layer_idx)
          super(args, layer_idx, attention: DeepseekV3Attention, moe: DeepseekV3MoE)
        end
      end

      class DeepseekV3Model < DeepseekV2::DeepseekV2Model
        def initialize(args, layer_class: DeepseekV3DecoderLayer)
          super(args, layer_class: layer_class, array_mask: true)
        end
      end

      class Model < DeepseekV2::Model
        def initialize(args, decoder: DeepseekV3Model)
          super(args, decoder: decoder)
        end

        def sanitize(weights)
          converted = {}
          weights.each do |key, value|
            next if key.start_with?("model.layers.61.") || key.include?("rotary_emb.inv_freq")
            next if key.end_with?("weight_packed", "weight_scale")

            if key.end_with?("weight_shape")
              prefix = key.delete_suffix("weight_shape")
              scales = weights.fetch("#{prefix}weight_scale")
              converted["#{prefix}weight"] = weights.fetch("#{prefix}weight_packed").view(MLX::Core.uint32)
              converted["#{prefix}scales"] = scales
              converted["#{prefix}biases"] = scales * -8
            else
              converted[key] = value
            end
          end
          result = super(Shared.dequantize_fp8_weights(converted))
          args.num_hidden_layers.times do |i|
            Shared::LatentAttention.absorb_weights!(result, "model.layers.#{i}.self_attn", args)
          end
          result
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") }
        end
      end

      Models.register("deepseek_v3", Model, ModelArgs)
    end

    DeepSeekV3 = DeepseekV3 unless const_defined?(:DeepSeekV3)
  end
end

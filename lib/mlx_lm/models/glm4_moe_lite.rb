# frozen_string_literal: true

require_relative "deepseek_v3"

module MlxLm
  module Models
    module Glm4MoeLite
      class ModelArgs < BaseModelArgs
        field :model_type, default: "glm4_moe_lite"
        field :vocab_size, default: 154_880
        field :hidden_size, default: 2048
        field :intermediate_size, default: 10_240
        field :moe_intermediate_size, default: 1536
        field :num_hidden_layers, default: 47
        field :num_attention_heads, default: 20
        field :num_key_value_heads, default: 20
        field :n_shared_experts, default: 1
        field :n_routed_experts, default: 64
        field :routed_scaling_factor, default: 1.8
        field :kv_lora_rank, default: 512
        field :q_lora_rank, default: 768
        field :qk_rope_head_dim, default: 64
        field :qk_nope_head_dim, default: 192
        field :v_head_dim, default: 256
        field :topk_method, default: "noaux_tc"
        field :scoring_func, default: "sigmoid"
        field :norm_topk_prob, default: true
        field :n_group, default: 1
        field :topk_group, default: 1
        field :num_experts_per_tok, default: 4
        field :moe_layer_freq, default: 1
        field :first_k_dense_replace, default: 1
        field :max_position_embeddings, default: 202_752
        field :rms_norm_eps, default: 1e-5
        field :rope_theta, default: 1_000_000.0
        field :rope_scaling, default: nil
        field :attention_bias, default: false
        field :attention_dropout, default: 0.0
        field :partial_rotary_factor, default: 1.0
        field :tie_word_embeddings, default: false
        field :num_nextn_predict_layers, default: 1
        field :quantization, default: nil

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
        end
      end

      class Glm4MoeLiteAttention < Shared::LatentAttention
        def initialize(args)
          super(args, eps: args.rms_norm_eps, bias: args.attention_bias, scaling: args.rope_scaling, traditional: true)
        end
      end

      Glm4MoeLiteMLP = DeepseekV3::DeepseekV3MLP

      def self.group_expert_select(*args)
        DeepseekV3.group_expert_select(*args, epsilon: 1e-20)
      end

      class MoEGate < DeepseekV3::MoEGate
        def initialize(args)
          super(args, epsilon: 1e-20)
        end
      end

      class Glm4MoeLiteMoE < DeepseekV2::DeepseekV2MoE
        def initialize(args)
          super(args, gate: MoEGate.new(args))
        end
      end

      class Glm4MoeLiteDecoderLayer < DeepseekV2::DeepseekV2DecoderLayer
        def initialize(args, layer_idx)
          super(args, layer_idx, attention: Glm4MoeLiteAttention, moe: Glm4MoeLiteMoE)
        end
      end

      class Glm4MoeLiteModel < DeepseekV3::DeepseekV3Model
        def initialize(args)
          super(args, layer_class: Glm4MoeLiteDecoderLayer)
        end
      end

      class Model < DeepseekV3::Model
        def initialize(args)
          super(args, decoder: Glm4MoeLiteModel)
        end

        def sanitize(weights)
          filtered = weights.reject do |key, _|
            match = key.match(/\Amodel\.layers\.(\d+)\./)
            match && match[1].to_i >= args.num_hidden_layers
          end
          super(filtered)
        end
      end

      Models.register("glm4_moe_lite", Model, ModelArgs)
    end
  end
end

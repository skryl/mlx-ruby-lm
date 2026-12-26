# frozen_string_literal: true

require_relative "glm4_moe"

module MlxLm
  module Models
    module SolarOpen
      class ModelArgs < BaseModelArgs
        field :model_type, default: "solar_open"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :moe_intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :n_shared_experts
        field :n_routed_experts
        field :routed_scaling_factor
        field :num_experts_per_tok
        field :first_k_dense_replace
        field :norm_topk_prob
        field :max_position_embeddings
        field :rms_norm_eps
        field :rope_theta
        field :tie_word_embeddings
        field :partial_rotary_factor
        field :rope_scaling, default: nil
        field :attention_bias, default: false
        field :use_qk_norm, default: false
        field :n_group, default: 1
        field :topk_group, default: 1
        field :scoring_func, default: "sigmoid"
        field :topk_method, default: "noaux_tc"
      end

      # Solar Open uses GLM-4 routing and partial rotary attention.
      Model = Glm4Moe::Model

      Models.register("solar_open", Model, ModelArgs)
    end
  end
end

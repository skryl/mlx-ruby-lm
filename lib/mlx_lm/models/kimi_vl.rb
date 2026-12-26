# frozen_string_literal: true

require_relative "kimi_k25"

module MlxLm
  module Models
    module KimiVL
      TextArgs = DeepseekV3::ModelArgs
      LanguageModel = DeepseekV3::Model

      class ModelArgs < KimiK25::ModelArgs
        field :model_type, default: "kimi_vl"

        def self.from_dict(params)
          super({"model_type" => "kimi_vl"}.merge(params.transform_keys(&:to_s)))
        end
      end

      class Model < KimiK25::Model
        private

        def _multimodal_key?(key)
          key.include?("vision_tower") || key.include?("multi_modal_projector") || key.include?("rotary_emb")
        end
      end

      Models.register("kimi_vl", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "deepseek_v3"

module MlxLm
  module Models
    module KimiK25
      TextConfig = DeepseekV3::ModelArgs
      LanguageModel = DeepseekV3::Model

      class ModelArgs < BaseModelArgs
        field :model_type, default: "kimi_k25"
        field :text_config, default: nil

        def self.from_dict(params)
          has_text_config = params.key?("text_config") || params.key?(:text_config)
          return super if has_text_config

          model_type = params["model_type"] || params[:model_type] || "kimi_k25"
          new(model_type: model_type, text_config: params)
        end

        def initialize(**kwargs)
          super
          @text_config = TextConfig.from_dict(@text_config) if @text_config.is_a?(Hash)
        end
      end

      class Model < MLX::NN::Module
        MULTIMODAL_PREFIXES = %w[
          vision_tower
          vision_model
          multi_modal_projector
          mm_projector
        ].freeze

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.language_model = LanguageModel.new(args.text_config)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          language_model.call(inputs, cache: cache, input_embeddings: input_embeddings)
        end

        def sanitize(weights)
          language_weights = {}
          flat_weights = weights.is_a?(Hash) ? weights : weights.to_h

          flat_weights.each do |key, value|
            next if _multimodal_key?(key)

            normalized_key = key.start_with?("language_model.") ? key.delete_prefix("language_model.") : key
            language_weights[normalized_key] = value
          end

          language_model.sanitize(language_weights).transform_keys { |key| "language_model.#{key}" }
        end

        def shard(group = nil)
          language_model.shard(group)
          self
        end

        def model
          language_model.model
        end

        def layers
          language_model.layers
        end

        def cast_predicate
          language_model.cast_predicate
        end

        private

        def _multimodal_key?(key)
          MULTIMODAL_PREFIXES.any? { |prefix| key == prefix || key.start_with?("#{prefix}.") }
        end
      end

      Models.register("kimi_k25", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "llama"
require_relative "ministral3"
require_relative "mistral4"

module MlxLm
  module Models
    module Mistral3
      class ModelArgs < BaseModelArgs
        field :model_type, default: "mistral3"
        field :text_config, default: nil

        def initialize(**kwargs)
          super
          @text_config = (@text_config || {}).dup
          @text_config["tie_word_embeddings"] = false unless @text_config.key?("tie_word_embeddings")
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type

          config = args.text_config
          namespace = case config["model_type"]
          when "ministral3" then Ministral3
          when "mistral4" then Mistral4
          else Llama
          end
          self.language_model = namespace::Model.new(namespace::ModelArgs.from_dict(config))
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          language_model.call(inputs, cache: cache, input_embeddings: input_embeddings)
        end

        def sanitize(weights)
          language_weights = {}
          weights.each do |key, value|
            next if key.include?("vision_tower") || key.include?("multi_modal_projector")

            name = if key.start_with?("model.language_model.")
              "model." + key.delete_prefix("model.language_model.")
            else
              key.delete_prefix("language_model.")
            end
            language_weights[name] = value
          end
          language_model.sanitize(language_weights).transform_keys { |key| "language_model.#{key}" }
        end

        def layers
          language_model.layers
        end
      end

      Models.register("mistral3", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "activations"
require_relative "qwen3"

module MlxLm
  module Models
    module Qwen3VL
      class ModelArgs < BaseModelArgs
        field :model_type, default: "qwen3_vl"
        field :text_config, default: nil

        def self.from_dict(params)
          return super if params.key?("text_config") || params.key?(:text_config)

          super(params.merge("text_config" => params))
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args, text_module: Qwen3)
          super()
          @args = args
          self.model_type = args.model_type
          self.language_model = text_module::Model.new(text_module::ModelArgs.from_dict(args.text_config))
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          language_model.call(inputs, cache: cache, input_embeddings: input_embeddings)
        end

        def sanitize(weights)
          # Hugging Face stores both towers under model.* in recent releases.
          # Earlier checkpoints either use language_model.* or bare text keys.
          weights.each_with_object({}) do |(key, value), result|
            next if key.start_with?("visual.", "vision_tower.", "model.visual.", "model.vision_tower.")

            key = key.sub(/\Amodel\.language_model\./, "model.")
            key = "language_model.#{key}" unless key.start_with?("language_model.")
            result[key] = value
          end
        end

        def layers
          language_model.layers
        end
      end

      Models.register("qwen3_vl", Model, ModelArgs)
    end
  end
end

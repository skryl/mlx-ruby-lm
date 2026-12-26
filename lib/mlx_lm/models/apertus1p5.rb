# frozen_string_literal: true

require_relative "apertus"

module MlxLm
  module Models
    module Apertus1p5
      class ModelArgs < BaseModelArgs
        field :model_type
        field :text_config
        field :tie_word_embeddings, default: false
        attr_reader :text

        def initialize(**kwargs)
          super
          # A nested value takes priority over the checkpoint-wide default.
          config = {"model_type" => @model_type, "tie_word_embeddings" => @tie_word_embeddings}
          @text = Apertus::ModelArgs.from_dict(config.merge(@text_config))
        end
      end

      # Preserve the model.language_model hierarchy for strict weight loading.
      class Apertus1p5Model < MLX::NN::Module
        def initialize(args)
          super()
          self.language_model = Apertus::ApertusModel.new(args.text)
        end
      end

      class Model < Apertus::Model
        def initialize(args)
          super(args, text: args.text, decoder: Apertus1p5Model.new(args))
        end

        def sanitize(weights)
          super(weights.reject { |key, _| key.start_with?("model.vision_tokenizer.", "model.audio_tokenizer.") })
        end

        private

        def language_model
          model.language_model
        end
      end

      Models.register("apertus1p5", Model, ModelArgs)
    end
  end
end

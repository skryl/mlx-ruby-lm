# frozen_string_literal: true

require_relative "gemma4_text"

module MlxLm
  module Models
    module Gemma4
      class ModelArgs < BaseModelArgs
        field :model_type, default: "gemma4"
        field :text_config, default: nil
        field :vocab_size, default: 262_144

        def initialize(**kwargs)
          super
          @text_config = {"num_attention_heads" => 8, "num_key_value_heads" => 1}
            .merge((@text_config || {}).transform_keys(&:to_s)).merge("vocab_size" => @vocab_size)
        end
      end

      class Model < MLX::NN::Module
        MEDIA_PREFIXES = %w[vision_tower multi_modal_projector audio_tower embed_audio embed_vision vision_embedder].freeze
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.language_model = Gemma4Text::Model.new(Gemma4Text::ModelArgs.from_dict(args.text_config))
        end

        def call(inputs = nil, **options)
          language_model.call(inputs, **options)
        end

        def sanitize(weights)
          text = weights.each_with_object({}) do |(key, value), result|
            name = key.delete_prefix("model.")
            next if name.start_with?(*MEDIA_PREFIXES)

            name = name.sub(/\Alanguage_model\./, "language_model.model.") if key.start_with?("model.")
            result[name] = value
          end
          language_model.sanitize(text)
        end

        def layers = language_model.layers
        def quant_predicate = language_model.quant_predicate
        def make_cache = language_model.make_cache
      end

      Models.register("gemma4", Model, ModelArgs)
    end
  end
end

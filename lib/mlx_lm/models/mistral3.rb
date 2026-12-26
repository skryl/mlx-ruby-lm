# frozen_string_literal: true

require_relative "llama"
require_relative "ministral3"
require_relative "mistral4"

module MlxLm
  module Models
    module Mistral3
      class ModelArgs < BaseModelArgs
        # Transformers omits default values when saving Mistral text configs.
        MISTRAL_DEFAULTS = {
          "vocab_size" => 32_000, "hidden_size" => 4096, "intermediate_size" => 14_336,
          "num_hidden_layers" => 32, "num_attention_heads" => 32, "num_key_value_heads" => 8,
          "max_position_embeddings" => 131_072, "rms_norm_eps" => 1e-6
        }.freeze

        field :model_type, default: "mistral3"
        field :text_config, default: nil
        field :tie_word_embeddings, default: false

        def initialize(**kwargs)
          super
          @text_config = {"tie_word_embeddings" => @tie_word_embeddings}.merge(@text_config || {})
          return unless @text_config["model_type"] == "mistral"

          # Small 0.32.2 configs can specify fewer than eight query heads
          # and omit KV heads for ordinary multi-head attention.
          heads = @text_config["num_attention_heads"]
          if heads && !(heads % MISTRAL_DEFAULTS.fetch("num_key_value_heads")).zero?
            @text_config["num_key_value_heads"] ||= heads
          end
          @text_config = MISTRAL_DEFAULTS.merge(@text_config)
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

        def model = language_model.model

        def shard(group = nil)
          language_model.shard(group)
          self
        end
      end

      Models.register("mistral3", Model, ModelArgs)
    end
  end
end

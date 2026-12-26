require_relative "deepseek_v32"

module MlxLm
  module Models
    module GlmMoeDsa
      class ModelArgs < DeepseekV32::ModelArgs
        field :model_type, default: "glm_moe_dsa"
        field :rope_parameters, default: nil
        field :indexer_rope_interleave, default: true
        field :indexer_types, default: nil
        field :index_topk_pattern, default: nil
        field :index_topk_freq, default: 1
        field :index_skip_topk_offset, default: 2

        def initialize(**kwargs)
          super
          @indexer_types ||= indexer_pattern
          return unless @rope_parameters.respond_to?(:[])

          @rope_scaling = @rope_parameters
          rope_theta = @rope_parameters["rope_theta"] || @rope_parameters[:rope_theta]
          @rope_theta = rope_theta unless rope_theta.nil?
        end

        def shared_indexer?(layer_idx) = @indexer_types[layer_idx] == "shared"

        private

        def indexer_pattern
          if @index_topk_pattern.is_a?(String)
            types = {"F" => "full", "S" => "shared"}
            return @index_topk_pattern.chars.map { |c| types.fetch(c) }
          end
          return @index_topk_pattern if @index_topk_pattern

          frequency = [@index_topk_freq, 1].max
          Array.new(@num_hidden_layers) do |i|
            ([i - @index_skip_topk_offset + 1, 0].max % frequency).zero? ? "full" : "shared"
          end
        end
      end

      class Model < DeepseekV32::Model
      end

      Models.register("glm_moe_dsa", Model, ModelArgs)
    end
  end
end

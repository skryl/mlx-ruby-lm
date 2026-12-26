# frozen_string_literal: true

require_relative "qwen3_5"

module MlxLm
  module Models
    module Qwen35Moe
      class ModelArgs < Qwen35::ModelArgs
        field :model_type, default: "qwen3_5_moe"
      end

      class Model < Qwen35::Model
        def sanitize(weights)
          remapped = remap_language_model_weights(weights)
          language_model.args.num_hidden_layers.times do |i|
            prefix = "language_model.model.layers.#{i}.mlp"
            gate_up = take_expert(remapped, "#{prefix}.experts.gate_up_proj")
            next unless gate_up

            down_proj = take_expert(remapped, "#{prefix}.experts.down_proj")
            raise KeyError, "missing #{prefix}.experts.down_proj" unless down_proj

            gate_proj, up_proj = MLX::Core.split(gate_up, 2, -2)
            remapped["#{prefix}.switch_mlp.gate_proj.weight"] = gate_proj
            remapped["#{prefix}.switch_mlp.up_proj.weight"] = up_proj
            remapped["#{prefix}.switch_mlp.down_proj.weight"] = down_proj
          end
          language_model.sanitize(remapped)
        end

        private

        def take_expert(weights, key)
          weights.delete(key) || weights.delete("#{key}.weight")
        end
      end

      Models.register("qwen3_5_moe", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "qwen3_vl"
require_relative "qwen3_moe"

module MlxLm
  module Models
    module Qwen3VLMoe
      class ModelArgs < Qwen3VL::ModelArgs
        field :model_type, default: "qwen3_vl_moe"
      end

      class Model < Qwen3VL::Model
        def initialize(args)
          super(args, text_module: Qwen3Moe)
        end

        def sanitize(weights)
          result = super.select { |key, _| key.start_with?("language_model.model.", "language_model.lm_head.") }
          language_model.args.num_hidden_layers.times do |i|
            prefix = "language_model.model.layers.#{i}.mlp"
            gate_up = take_expert(result, "#{prefix}.experts.gate_up_proj")
            next unless gate_up

            down = take_expert(result, "#{prefix}.experts.down_proj")
            raise KeyError, "missing #{prefix}.experts.down_proj" unless down

            gate, up = MLX::Core.split(gate_up, 2, -1)
            result["#{prefix}.switch_mlp.gate_proj.weight"] = gate.swapaxes(-2, -1)
            result["#{prefix}.switch_mlp.up_proj.weight"] = up.swapaxes(-2, -1)
            result["#{prefix}.switch_mlp.down_proj.weight"] = down.swapaxes(-2, -1)
          end
          result
        end

        def quant_predicate
          language_model.quant_predicate
        end

        private

        def take_expert(weights, key)
          weights.delete(key) || weights.delete("#{key}.weight")
        end
      end

      Models.register("qwen3_vl_moe", Model, ModelArgs)
    end
  end
end

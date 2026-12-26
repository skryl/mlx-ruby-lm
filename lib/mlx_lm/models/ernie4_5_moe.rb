# frozen_string_literal: true

require_relative "activations"
require_relative "rope_utils"
require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "ernie4_5"

module MlxLm
  module Models
    module Ernie45Moe
      class ModelArgs < Ernie45::ModelArgs
        field :model_type, default: "ernie4_5_moe"
        field :moe_num_experts, default: 0
        field :moe_layer_start_index, default: 0
        field :moe_intermediate_size, default: 0
        field :moe_capacity, default: []
        field :moe_k, default: 1
        field :moe_layer_interval, default: 1
        field :moe_use_aux_free, default: false
        field :moe_num_shared_experts, default: 0
        field :moe_layer_end_index, default: nil
        field :moe_gate_act, default: "softmax"

        def initialize(**kwargs)
          super
          @moe_capacity = Array(@moe_capacity).dup
        end
      end

      class MoeMLP < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.moe_k
          @gate_act = args.moe_gate_act
          unless %w[softmax sigmoid].include?(@gate_act)
            raise ArgumentError, "Unsupported ERNIE routing activation #{@gate_act.inspect}"
          end

          size = args.moe_intermediate_size.to_i.positive? ? args.moe_intermediate_size : args.intermediate_size
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.moe_num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, size, args.moe_num_experts, bias: args.use_bias
          )
          if args.moe_num_shared_experts.positive?
            self.shared_experts = Ernie45::MLP.new(
              args.hidden_size, size * args.moe_num_shared_experts, use_bias: args.use_bias
            )
          end
        end

        def call(x)
          mx = MLX::Core
          bias = self[:e_score_correction_bias]
          logits = bias ? gate.call(x.astype(mx.float32)) : gate.call(x).astype(mx.float32)
          scores = @gate_act == "sigmoid" ? mx.sigmoid(logits) : mx.softmax(logits, axis: -1)
          indices, weights = Shared::Experts.select(scores, @top_k, bias: bias)
          weights = weights / mx.maximum(weights.sum(axis: -1, keepdims: true), 1e-12)
          routed = switch_mlp.call(x, indices)
          out = (routed * mx.expand_dims(weights, -1)).sum(-2).astype(routed.dtype)
          self[:shared_experts] ? out + shared_experts.call(x) : out
        end
      end

      class DecoderLayer < Shared::PreNormBlock
        def initialize(args, index)
          first = Array(args.moe_layer_start_index).min || 0
          last = Array(args.moe_layer_end_index).max || args.num_hidden_layers - 1
          routed = args.moe_num_experts.positive? && index.between?(first, last) &&
                   ((index + 1) % args.moe_layer_interval).zero?
          mlp = if routed
            MoeMLP.new(args)
          else
            Ernie45::MLP.new(args.hidden_size, args.intermediate_size, use_bias: args.use_bias)
          end
          super(args, Ernie45::Attention.new(args), mlp)
        end
      end

      class Ernie45Model < Shared::MixedDecoder
        def initialize(args)
          types = Array.new(args.num_hidden_layers, "full_attention")
          super(args, layer_types: types) { |index| DecoderLayer.new(args, index) }
        end
      end

      class Model < Shared::CausalLM
        REMOVE_PATTERNS = [
          "mtp_block.",
          "mtp_linear_proj.",
          "mtp_hidden_norm.",
          "mtp_emb_norm.",
        ].freeze

        EXPERT_PROJ_NAMES = %w[gate_proj down_proj up_proj].freeze

        def initialize(args)
          super(args, Ernie45Model.new(args))
        end

        def sanitize(weights)
          result = weights.reject do |key, _|
            REMOVE_PATTERNS.any? { |pattern| key.include?(pattern) } ||
              key.match?(/\Amodel\.layers\.\d+\.e_score_correction_bias\z/)
          end

          count = args.moe_num_experts.to_i
          return result unless count.positive?

          args.num_hidden_layers.times do |index|
            prefix = "model.layers.#{index}.mlp"
            # The original MLX-LM checkpoints have no correction parameter.
            # Materialize it only when provided by a routed layer's checkpoint.
            name = "#{prefix}.e_score_correction_bias"
            bias = result.delete("#{prefix}.moe_statics.e_score_correction_bias") || result[name]
            if bias && layers[index].mlp.is_a?(MoeMLP)
              layers[index].mlp.e_score_correction_bias = MLX::Core.zeros([count])
              result[name] = bias.ndim == 2 ? MLX::Core.squeeze(bias, 0) : bias
            end
            EXPERT_PROJ_NAMES.each do |projection|
              %w[weight bias scales biases].each do |suffix|
                leaf = "#{projection}.#{suffix}"
                next unless result.key?("#{prefix}.experts.0.#{leaf}")

                keys = Array.new(count) { |i| "#{prefix}.experts.#{i}.#{leaf}" }
                next unless keys.all? { |key| result.key?(key) }

                result["#{prefix}.switch_mlp.#{leaf}"] = MLX::Core.stack(keys.map { |key| result.delete(key) })
              end
            end
          end
          result
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") && !key.end_with?("mlp.gate.weight") }
        end
      end

      Models.register("ernie4_5_moe", Model, ModelArgs)
    end
  end
end

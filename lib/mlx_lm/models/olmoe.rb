# frozen_string_literal: true

require_relative "olmo2"
require_relative "shared/experts"

module MlxLm
  module Models
    module OLMoE
      class ModelArgs < OLMo2::ModelArgs
        field :model_type, default: "olmoe"
        field :num_experts
        field :num_experts_per_tok
        field :norm_topk_prob, default: false
      end

      class OlmoeSparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          @normalize = args.norm_topk_prob
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.intermediate_size, args.num_experts, bias: args.mlp_bias
          )
        end

        def call(x)
          hidden = x.reshape(-1, x.shape.last)
          weights = MLX::Core.softmax(gate.call(hidden), axis: -1, precise: true)
          indices, scores = Shared::Experts.select(weights, @top_k, normalize: @normalize, epsilon: 0.0)
          experts = switch_mlp.call(hidden, indices)
          (experts * MLX::Core.expand_dims(scores, -1)).sum(axis: -2).reshape(x.shape)
        end
      end

      class TransformerBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.self_attn = OLMo2::Attention.new(args)
          self.mlp = OlmoeSparseMoeBlock.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class Model < OLMo2::Model
        def initialize(args)
          super(args, block_class: TransformerBlock)
        end

        def sanitize(weights)
          result = super(weights)
          rewrite_expert_weights(result)
        end

        private

        def rewrite_expert_weights(weights)
          return weights unless weights.key?("model.layers.0.mlp.experts.0.up_proj.weight")

          mx = MLX::Core

          layers.length.times do |layer_idx|
            prefix = "model.layers.#{layer_idx}.mlp"
            %w[up_proj down_proj gate_proj].each do |projection|
              %w[weight scales biases].each do |param|
                first_key = "#{prefix}.experts.0.#{projection}.#{param}"
                next unless weights.key?(first_key)

                expert_count = @args.num_experts || infer_expert_count(weights, prefix, projection, param)
                next unless expert_count && expert_count.positive?

                expert_keys = (0...expert_count).map do |expert_idx|
                  "#{prefix}.experts.#{expert_idx}.#{projection}.#{param}"
                end
                next unless expert_keys.all? { |key| weights.key?(key) }

                weights["#{prefix}.switch_mlp.#{projection}.#{param}"] = mx.stack(expert_keys.map { |key| weights.delete(key) })
              end
            end
          end

          weights
        end

        def infer_expert_count(weights, prefix, projection, param)
          pattern = /\A#{Regexp.escape(prefix)}\.experts\.(\d+)\.#{projection}\.#{param}\z/
          indices = weights.keys.filter_map do |key|
            match = pattern.match(key)
            match[1].to_i if match
          end
          return 0 if indices.empty?

          indices.max + 1
        end
      end

      Models.register("olmoe", Model, ModelArgs)
    end
  end
end

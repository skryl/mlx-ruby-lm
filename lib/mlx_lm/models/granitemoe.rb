# frozen_string_literal: true

require_relative "granite"
require_relative "switch_layers"

module MlxLm
  module Models
    module GraniteMoe
      class ModelArgs < Granite::ModelArgs
        field :model_type, default: "granitemoe"
        field :num_local_experts
        field :num_experts_per_tok
      end

      GraniteMoeAttention = Granite::Attention

      class GraniteMoeTopKGating < MLX::NN::Module
        def initialize(input_size, num_experts, top_k)
          super()
          @top_k = top_k
          self.layer = MLX::NN::Linear.new(input_size, num_experts, bias: false)
        end

        def call(x)
          mx = MLX::Core
          logits = layer.call(x)
          ids = mx.stop_gradient(mx.argpartition(logits, -@top_k, -1)[:ellipsis, -@top_k..])
          selected = mx.take_along_axis(logits, ids, -1)
          [ids, mx.softmax(selected.astype(mx.float32), -1)]
        end
      end

      class GraniteMoeMoE < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.intermediate_size, args.num_local_experts
          )
          self.router = GraniteMoeTopKGating.new(args.hidden_size, args.num_local_experts, args.num_experts_per_tok)
        end

        def call(x)
          token_ids, gates = router.call(x)
          experts = switch_mlp.call(x, token_ids)
          (experts * MLX::Core.expand_dims(gates, -1)).sum(-2).astype(experts.dtype)
        end
      end

      class GraniteMoeDecoderLayer < Granite::TransformerBlock
        def initialize(args)
          super(args, feed_forward: GraniteMoeMoE, name: :block_sparse_moe)
        end
      end

      class GraniteMoEModel < Granite::GraniteModel
        def initialize(args)
          super(args, layer_class: GraniteMoeDecoderLayer)
        end
      end

      class Model < Granite::Model
        def initialize(args)
          super(args, decoder: GraniteMoEModel)
        end

        def quant_predicate
          dense = super
          lambda do |path, module_obj|
            next({group_size: 64, bits: 8}) if path.end_with?("block_sparse_moe.router.layer")

            dense.call(path, module_obj)
          end
        end

        def sanitize(weights)
          result = weights.dup
          rewrite_legacy_moe_weights(result)
          result.delete("lm_head.weight") if @args.tie_word_embeddings
          result
        end

        private

        def rewrite_legacy_moe_weights(weights)
          mx = MLX::Core

          layers.length.times do |layer_idx|
            prefix = "model.layers.#{layer_idx}.block_sparse_moe"
            input_key = _first_existing_key(
              weights,
              ["#{prefix}.input_linear.weight", "#{prefix}.input_linear"]
            )
            output_key = _first_existing_key(
              weights,
              ["#{prefix}.output_linear.weight", "#{prefix}.output_linear"]
            )
            next unless input_key && output_key

            input_linear = weights.delete(input_key)
            output_linear = weights.delete(output_key)
            mid = input_linear.shape[1] / 2
            gate_proj, up_proj = mx.split(input_linear, [mid], 1)

            weights["#{prefix}.switch_mlp.gate_proj.weight"] = gate_proj
            weights["#{prefix}.switch_mlp.up_proj.weight"] = up_proj
            weights["#{prefix}.switch_mlp.down_proj.weight"] = output_linear
          end

          weights
        end

        def _first_existing_key(weights, candidates)
          candidates.find { |key| weights.key?(key) }
        end
      end

      Models.register("granitemoe", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "rope_utils"

module MlxLm
  module Models
    module Laguna
      class ModelArgs < BaseModelArgs
        field :model_type, default: "laguna"
        field :vocab_size, default: 100_352
        field :hidden_size, default: 2048
        field :intermediate_size, default: 8192
        field :num_hidden_layers, default: 40
        field :num_attention_heads, default: 48
        field :num_key_value_heads, default: 8
        field :head_dim, default: 128
        field :max_position_embeddings, default: 262_144
        field :rms_norm_eps, default: 1e-6
        field :attention_bias, default: false
        field :qkv_bias, default: false
        field :gating, default: true
        field :tie_word_embeddings, default: false
        field :sliding_window, default: 512
        field :partial_rotary_factor, default: nil
        field :rope_parameters, default: nil
        field :layer_types, default: nil
        field :num_attention_heads_per_layer, default: nil
        field :mlp_layer_types, default: nil
        field :num_experts, default: 256
        field :num_experts_per_tok, default: 8
        field :moe_intermediate_size, default: 512
        field :shared_expert_intermediate_size, default: 512
        field :moe_routed_scaling_factor, default: 1.0
        field :moe_router_logit_softcapping, default: 0.0
        field :moe_router_score_func, default: "sigmoid"

        def initialize(**kwargs)
          super
          @layer_types ||= Array.new(@num_hidden_layers, "full_attention")
          @mlp_layer_types ||= Array.new(@num_hidden_layers) { |i| i.zero? ? "dense" : "sparse" }
          @num_attention_heads_per_layer ||= Array.new(@num_hidden_layers, @num_attention_heads)
        end
      end

      def self.layer_rope(args, type)
        params = args.rope_parameters&.[](type) || {}
        base = params.fetch("rope_theta", 10_000.0)
        fraction = params.fetch("partial_rotary_factor", args.partial_rotary_factor || 1.0)
        Models.initialize_rope(
          (args.head_dim * fraction).to_i, base, false, params.except("rope_theta"),
          max_position_embeddings: args.max_position_embeddings
        )
      end

      class Attention < Shared::QKNormAttention
        attr_reader :use_sliding

        def initialize(args, layer_idx)
          super(args, heads: args.num_attention_heads_per_layer[layer_idx],
                qkv_bias: args.qkv_bias, output_bias: args.attention_bias)
          type = args.layer_types[layer_idx]
          @use_sliding = type == "sliding_attention"
          self.rope = Laguna.layer_rope(args, type)
          self.g_proj = MLX::NN::Linear.new(args.hidden_size, n_heads, bias: false) if args.gating
        end

        private

        def gate_output(x, output)
          return output unless self[:g_proj]

          mx = MLX::Core
          gate = MLX::NN.softplus(g_proj.call(x).astype(mx.float32)).astype(output.dtype)
          output * mx.expand_dims(gate, -1)
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(dim, hidden_dim)
          super(dim, hidden_dim, bias: false)
        end
      end

      class MoEGate < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          @softcap = args.moe_router_logit_softcapping
          @score_func = args.moe_router_score_func
          self.proj = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.e_score_correction_bias = MLX::Core.zeros([args.num_experts])
        end

        def call(x)
          mx = MLX::Core
          logits = proj.call(x).astype(mx.float32)
          logits = Activations.softcap(logits, @softcap) if @softcap.positive?
          scores = case @score_func
          when "sigmoid" then mx.sigmoid(logits)
          when "sqrtsoftplus" then mx.sqrt(MLX::NN.softplus(logits))
          else raise ArgumentError, "Unknown moe_router_score_func #{@score_func.inspect}"
          end
          Shared::Experts.select(scores, @top_k, bias: e_score_correction_bias, normalize: true, epsilon: 0.0)
        end
      end

      class MoE < MLX::NN::Module
        def initialize(args)
          super()
          @scale = args.moe_routed_scaling_factor
          self.gate = MoEGate.new(args)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
          )
          self.shared_expert = MLP.new(args.hidden_size, args.shared_expert_intermediate_size)
        end

        def call(x)
          indices, weights = gate.call(x)
          routed = switch_mlp.call(x, indices) * MLX::Core.expand_dims(weights, -1)
          routed.sum(-2).astype(x.dtype) * @scale + shared_expert.call(x)
        end
      end

      class TransformerBlock < Shared::PreNormBlock
        def initialize(args, layer_idx)
          mlp = if args.mlp_layer_types[layer_idx] == "sparse"
            MoE.new(args)
          else
            MLP.new(args.hidden_size, args.intermediate_size)
          end
          super(args, Attention.new(args, layer_idx), mlp)
        end

        def use_sliding
          self_attn.use_sliding
        end
      end

      class LagunaModel < Shared::MixedDecoder
        def initialize(args)
          super(args) { |i| TransformerBlock.new(args, i) }
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, LagunaModel.new(args))
        end

        def quant_predicate
          ->(path, _) { path.end_with?("mlp.gate.proj") ? {group_size: 64, bits: 8} : true }
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") }
        end

        def sanitize(weights)
          result = weights.transform_keys { |k| k.delete_prefix("language_model.") }
          result.delete("lm_head.weight") if args.tie_word_embeddings
          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}.mlp"
            weight = result.delete("#{prefix}.gate.weight")
            result["#{prefix}.gate.proj.weight"] = weight if weight
            bias = result.delete("#{prefix}.experts.e_score_correction_bias")
            result["#{prefix}.gate.e_score_correction_bias"] = bias if bias
            Shared::Experts.stack!(result, prefix, args.num_experts)
          end
          result
        end
      end

      Models.register("laguna", Model, ModelArgs)
    end
  end
end

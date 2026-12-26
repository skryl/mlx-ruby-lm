
# frozen_string_literal: true

require_relative "lfm2"
require_relative "shared/decoder"

module MlxLm
  module Models
    module Lfm3
      class ModelArgs < BaseModelArgs
        field :model_type, default: "lfm3"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :max_position_embeddings
        field :norm_eps
        field :conv_bias
        field :conv_L_cache
        field :layer_types
        field :rope_parameters
        field :head_dim, default: nil
        field :sliding_window, default: nil
        field :use_sandwich_norm, default: true
        field :tie_word_embeddings, default: true

        alias rms_norm_eps norm_eps

        def initialize(**kwargs)
          super
          @head_dim ||= @hidden_size / @num_attention_heads
          # LFM3 uses full-head frequencies even when only some dimensions rotate.
          @rope_parameters.each_value do |rope|
            if rope.fetch("partial_rotary_factor", 1.0) < 1.0 && rope.fetch("rope_type", "default") == "default"
              rope["rope_type"] = "proportional"
            end
          end
        end
      end

      class Attention < Shared::QKNormAttention
        def initialize(args, layer_type)
          super(args)
          self.gate_proj = MLX::NN::Linear.new(args.hidden_size, n_heads, bias: false)
          rope_args = args.rope_parameters.fetch(layer_type)
          self.rope = Models.initialize_rope(
            head_dim, rope_args.fetch("rope_theta"), false, rope_args,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        private

        def gate_output(x, output)
          output * MLX::Core.expand_dims(MLX::Core.sigmoid(gate_proj.call(x)), -1)
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :layer_type

        def initialize(args, layer_idx)
          super()
          @layer_type = args.layer_types.fetch(layer_idx)
          if @layer_type == "conv"
            self.conv = Lfm2::ShortConv.new(args, layer_idx)
          else
            self.self_attn = Attention.new(args, @layer_type)
          end
          self.feed_forward = Lfm2::MLP.new(args.hidden_size, args.intermediate_size, nil, false, nil)
          self.operator_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
          self.ffn_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
          if args.use_sandwich_norm
            self.post_operator_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
            self.post_ffn_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.norm_eps)
          end
        end

        def call(x, mask: nil, cache: nil)
          mixer = @layer_type == "conv" ? conv : self_attn
          r = mixer.call(operator_norm.call(x), mask: mask, cache: cache)
          h = x + (self[:post_operator_norm] ? post_operator_norm.call(r) : r)
          r = feed_forward.call(ffn_norm.call(h))
          h + (self[:post_ffn_norm] ? post_ffn_norm.call(r) : r)
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          decoder = Shared::MixedDecoder.new(args, norm_name: :embedding_norm) { |i| DecoderLayer.new(args, i) }
          super(args, decoder)
        end

        def sanitize(weights)
          weights.each_with_object({}) do |(name, value), output|
            name = name.delete_prefix("language_model.").sub(".self_attn.g_proj.", ".self_attn.gate_proj.")
            next if @args.tie_word_embeddings && name.start_with?("lm_head.")

            if name.end_with?("conv.weight") && value.ndim == 3 && value.shape[-1] > value.shape[1]
              value = value.transpose(0, 2, 1)
            end
            output[name] = value
          end
        end
      end

      Models.register("lfm3", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"
require_relative "shared/mamba2"
require_relative "rope_utils"

module MlxLm
  module Models
    module FalconH1
      class ModelArgs < BaseModelArgs
        field :attention_bias, default: false
        field :attention_in_multiplier, default: 1.0
        field :attention_out_multiplier, default: 0.9375
        field :embedding_multiplier, default: 5.656854249492381
        field :head_dim, default: 64
        field :hidden_size, default: 1024
        field :initializer_range, default: 0.02
        field :intermediate_size, default: 2048
        field :key_multiplier, default: 0.390625
        field :lm_head_multiplier, default: 0.0390625
        field :mamba_chunk_size, default: 128
        field :mamba_conv_bias, default: true
        field :mamba_d_conv, default: 4
        field :mamba_d_head, default: 64
        field :mamba_d_ssm, default: 1536
        field :mamba_d_state, default: 128
        field :mamba_expand, default: 2
        field :mamba_n_groups, default: 1
        field :mamba_n_heads, default: 24
        field :mamba_norm_before_gate, default: false
        field :mamba_proj_bias, default: false
        field :mamba_rms_norm, default: false
        field :mamba_use_mlp, default: true
        field :max_position_embeddings, default: 131_072
        field :mlp_bias, default: false
        field :mlp_expansion_factor, default: 8
        field :mlp_multipliers, default: [0.8838834764831844, 0.5859375].freeze
        field :model_type, default: "falcon_h1"
        field :num_attention_heads, default: 8
        field :num_hidden_layers, default: 36
        field :num_key_value_heads, default: 2
        field :projectors_bias, default: false
        field :rms_norm_eps, default: 1e-5
        field :rope_traditional, default: false
        field :rope_scaling, default: nil
        field :rope_theta, default: 100_000_000_000.0
        field :ssm_in_multiplier, default: 1.25
        field :ssm_multipliers, default: [
          0.3535533905932738, 0.25, 0.3535533905932738, 0.5, 0.3535533905932738,
        ].freeze
        field :ssm_out_multiplier, default: 0.23570226039551587
        field :vocab_size, default: 32_784
        field :tie_word_embeddings, default: true

        def time_step_limit = [0.0, Float::INFINITY]
      end

      class FalconH1RMSNormGated < MLX::NN::Module
        def initialize(hidden_size, eps: 1e-6, n_groups: 1, norm_before_gate: true)
          super()
          @eps = eps
          @n_groups = n_groups
          @norm_before_gate = norm_before_gate
          self.weight = MLX::Core.ones([hidden_size])
        end

        def call(x, gate = nil)
          x = Activations.swiglu(gate, x) if gate && !@norm_before_gate
          x = MLX::Core.rms_norm(x, weight, @eps)
          gate && @norm_before_gate ? Activations.swiglu(gate, x) : x
        end
      end

      class GatedSiLU < MLX::NN::Module
        def call(x, gate)
          Activations.swiglu(gate, x)
        end
      end

      def self.compute_mup_vector(args)
        mx = MLX::Core
        size = args.mamba_d_ssm
        groups = args.mamba_n_groups * args.mamba_d_state
        sizes = [size, size, groups, groups, args.mamba_n_heads]
        sections = sizes.zip(args.ssm_multipliers).map do |width, factor|
          mx.broadcast_to(mx.array(factor), [width])
        end
        mx.concatenate(sections)
      end

      class FalconH1Attention < Shared::QKNormAttention
        def initialize(args)
          super(args, qkv_bias: args.attention_bias, output_bias: args.attention_bias, norm: nil)
          self.rope = Models.initialize_rope(
            @head_dim, args.rope_theta, args.rope_traditional, args.rope_scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        private

        def normalize_qk(q, k)
          [q, k]
        end
      end

      class FalconH1Mixer < Shared::Mamba2Mixer
        def initialize(args)
          unless args.mamba_d_ssm == args.mamba_n_heads * args.mamba_d_head
            raise ArgumentError, "mamba_d_ssm must equal mamba_n_heads * mamba_d_head"
          end

          super(
            args, heads: args.mamba_n_heads, head_dim: args.mamba_d_head, groups: args.mamba_n_groups,
            state_dim: args.mamba_d_state, kernel: args.mamba_d_conv, conv_bias: args.mamba_conv_bias,
            out_bias: args.projectors_bias
          ) do |width|
            if args.mamba_rms_norm
              FalconH1RMSNormGated.new(
                width, eps: args.rms_norm_eps, n_groups: args.mamba_n_groups,
                norm_before_gate: args.mamba_norm_before_gate
              )
            else
              GatedSiLU.new
            end
          end
        end
      end

      class FalconH1MLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size, bias: args.mlp_bias)
        end
      end

      class FalconH1DecoderLayer < MLX::NN::Module
        def initialize(args)
          super()
          self.feed_forward = FalconH1MLP.new(args)
          self.mamba = FalconH1Mixer.new(args)
          self.self_attn = FalconH1Attention.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.pre_ff_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(h, cache: nil, attn_mask: nil, mamba_mask: nil)
          normalized = input_layernorm.call(h)
          state = mamba.call(normalized, cache: cache&.[](0), mask: mamba_mask)
          attention = self_attn.call(normalized, cache: cache&.[](1), mask: attn_mask)
          h = h + state + attention
          h + feed_forward.call(pre_ff_layernorm.call(h))
        end
      end

      class FalconH1Model < MLX::NN::Module
        attr_reader :mup_vector

        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          @mup_vector = FalconH1.compute_mup_vector(args)
          self.layers = Array.new(args.num_hidden_layers) { FalconH1DecoderLayer.new(args) }
          self.final_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          mamba_mask = Models.create_ssm_mask(h, cache&.first&.[](0))
          attn_mask = Models.create_attention_mask(h, cache&.first&.[](1))
          layers.each_with_index do |layer, i|
            h = layer.call(h, cache: cache&.[](i), attn_mask: attn_mask, mamba_mask: mamba_mask)
          end
          final_layernorm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = FalconH1Model.new(args)
          unless args.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil)
          h = model.call(inputs, cache: cache)
          return lm_head.call(h) unless args.tie_word_embeddings

          model.embed_tokens.as_linear(h) * (args.lm_head_multiplier.to_f / args.embedding_multiplier)
        end

        def sanitize(weights)
          # Original checkpoints store convolution weights as [out, 1, kernel].
          # MLX checkpoints already include the width multipliers.
          conv = weights["model.layers.0.mamba.conv1d.weight"]
          return weights unless conv && conv.shape[-1] > conv.shape[1]

          weights.to_h do |name, param|
            value = case name
            when /embed_tokens\.weight\z/ then param * args.embedding_multiplier
            when /lm_head\.weight\z/ then param * args.lm_head_multiplier
            when /[qk]_proj\.weight\z/ then param * args.attention_in_multiplier
            when /key_proj\.weight\z/ then param * (args.attention_in_multiplier * args.key_multiplier)
            when /o_proj\.weight\z/ then param * args.attention_out_multiplier
            when /out_proj\.weight\z/ then param * args.ssm_out_multiplier
            when /gate_proj\.weight\z/ then param * args.mlp_multipliers[0]
            when /down_proj\.weight\z/ then param * args.mlp_multipliers[1]
            when /in_proj\.weight\z/
              multipliers = MLX::Core.expand_dims(model.mup_vector.astype(param.dtype), -1)
              param * (multipliers * args.ssm_in_multiplier)
            when /conv1d\.weight/ then param.swapaxes(1, 2)
            else param
            end
            [name, value]
          end
        end

        def make_cache
          Array.new(args.num_hidden_layers) { CacheList.new(ArraysCache.new(2), KVCache.new) }
        end

        def layers = model.layers
      end

      Models.register("falcon_h1", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "mamba"
require_relative "shared/decoder"
require_relative "shared/experts"

module MlxLm
  module Models
    module Jamba
      class ModelArgs < BaseModelArgs
        field :model_type, default: "jamba"
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :attn_layer_offset
        field :attn_layer_period
        field :expert_layer_offset
        field :expert_layer_period
        field :mamba_d_conv
        field :mamba_d_state
        field :mamba_expand
        field :num_experts
        field :num_experts_per_tok
        field :rms_norm_eps
        field :max_position_embeddings
        field :vocab_size
        field :mamba_dt_rank, default: "auto"
        field :mamba_proj_bias, default: false
        field :mamba_conv_bias, default: true
        field :layers_block_type, default: nil
        field :tie_word_embeddings, default: true

        def initialize(**kwargs)
          super
          @mamba_dt_rank = (@hidden_size + 15) / 16 if @mamba_dt_rank == "auto"
          @num_key_value_heads ||= @num_attention_heads
          @attn_layer_offset ||= 1
          @attn_layer_period ||= 2
          @expert_layer_offset ||= 1
          @expert_layer_period ||= 2
          @mamba_d_conv ||= 4
          @mamba_d_state ||= 16
          @mamba_expand ||= 2
          @num_experts ||= 1
          @num_experts_per_tok ||= 1
          @layers_block_type ||= Array.new(@num_hidden_layers) do |index|
            index % @attn_layer_period == @attn_layer_offset ? "attention" : "mamba"
          end
        end

        def head_dim = @hidden_size / @num_attention_heads
      end

      class JambaMLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size)
        end
      end

      class JambaAttention < Shared::QKNormAttention
        def initialize(args)
          super(args, norm: nil)
        end

        private

        def normalize_qk(q, k)
          [q, k]
        end
      end

      # Jamba adds learned normalizations to the Mamba time step and both
      # state projections before the selective scan.
      class JambaMambaMixer < Mamba::MambaBlock
        def initialize(args)
          super(Mamba::ModelArgs.new(
            hidden_size: args.hidden_size, intermediate_size: args.hidden_size * args.mamba_expand,
            state_size: args.mamba_d_state, conv_kernel: args.mamba_d_conv, time_step_rank: args.mamba_dt_rank,
            use_bias: args.mamba_proj_bias, use_conv_bias: args.mamba_conv_bias
          ))
          self.dt_layernorm = MLX::NN::RMSNorm.new(@time_step_rank, eps: args.rms_norm_eps)
          self.b_layernorm = MLX::NN::RMSNorm.new(@ssm_state_size, eps: args.rms_norm_eps)
          self.c_layernorm = MLX::NN::RMSNorm.new(@ssm_state_size, eps: args.rms_norm_eps)
        end

        def ssm_step(x, a, state = nil)
          mx = MLX::Core
          delta, b, c = mx.split(x_proj.call(x), [@time_step_rank, @time_step_rank + @ssm_state_size], -1)
          delta = MLX::NN.softplus(dt_proj.call(dt_layernorm.call(delta)))
          b = b_layernorm.call(b)
          c = c_layernorm.call(c)
          update = mx.expand_dims(delta * x, -1) * mx.expand_dims(b, -2)
          update = state * mx.exp(mx.expand_dims(delta, -1) * a) + update if state
          y = mx.squeeze(mx.matmul(update, mx.expand_dims(c, -1)), -1) + self.D * x
          [y, update]
        end
      end

      class JambaSparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          self.router = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(args.hidden_size, args.intermediate_size, args.num_experts)
        end

        def call(x)
          mx = MLX::Core
          indices, logits = Shared::Experts.select(router.call(x), @top_k)
          weights = mx.softmax(logits, axis: -1, precise: true)
          (switch_mlp.call(x, indices) * mx.expand_dims(weights, -1)).sum(-2)
        end
      end

      class JambaDecoderLayer < MLX::NN::Module
        attr_reader :is_attn

        def initialize(args, type, index)
          super()
          @is_attn = type == "attention"
          if @is_attn
            self.self_attn = JambaAttention.new(args)
          else
            self.mamba = JambaMambaMixer.new(args)
          end
          routed = args.num_experts > 1 && (index + args.expert_layer_offset) % args.expert_layer_period == 0
          self.feed_forward = routed ? JambaSparseMoeBlock.new(args) : JambaMLP.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.pre_ff_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          normalized = input_layernorm.call(x)
          mixed = if @is_attn
            self_attn.call(normalized, mask: mask, cache: cache)
          else
            mamba.call(normalized, cache, mask: mask)
          end
          h = x + mixed
          h + feed_forward.call(pre_ff_layernorm.call(h))
        end
      end

      class JambaModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = args.layers_block_type.each_with_index.map { |type, i| JambaDecoderLayer.new(args, type, i) }
          self.final_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          @attn_idx = args.layers_block_type.index("attention")
          @ssm_idx = args.layers_block_type.index("mamba")
        end

        def embedding_layer = embed_tokens

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          attn_mask = Models.create_attention_mask(h, cache&.[](@attn_idx)) if @attn_idx
          ssm_mask = Models.create_ssm_mask(h, cache&.[](@ssm_idx)) if @ssm_idx
          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: layer.is_attn ? attn_mask : ssm_mask, cache: cache&.[](i))
          end
          final_layernorm.call(h)
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, JambaModel.new(args))
        end

        def sanitize(weights)
          result = weights.to_h do |key, value|
            value = value.swapaxes(1, 2) if key.end_with?("conv1d.weight") && value.shape[-1] != 1
            [key, value]
          end
          result.delete("lm_head.weight") if args.tie_word_embeddings
          args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(
              result, "model.layers.#{i}.feed_forward", args.num_experts, suffixes: %w[weight bias scales biases]
            )
          end
          result
        end

        def make_cache
          layers.map { |layer| layer.is_attn ? KVCache.new : ArraysCache.new(2) }
        end

        def quant_predicate
          ->(path, _) { path.end_with?("router") ? {group_size: 64, bits: 8} : true }
        end
      end

      Models.register("jamba", Model, ModelArgs)
    end
  end
end

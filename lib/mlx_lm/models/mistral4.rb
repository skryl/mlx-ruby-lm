# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "shared/latent_attention"
require_relative "ministral3"

module MlxLm
  module Models
    module Mistral4
      class ModelArgs < BaseModelArgs
        field :model_type, default: "mistral4"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :moe_intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :n_shared_experts
        field :n_routed_experts
        field :routed_scaling_factor
        field :kv_lora_rank
        field :q_lora_rank
        field :norm_topk_prob
        field :max_position_embeddings
        field :rms_norm_eps
        field :topk_group
        field :num_experts_per_tok
        field :first_k_dense_replace
        field :n_group
        field :qk_rope_head_dim
        field :qk_nope_head_dim
        field :v_head_dim
        field :head_dim, default: nil
        field :qk_head_dim, default: nil
        field :rope_theta, default: 10000.0
        field :tie_word_embeddings, default: false
        field :rope_interleave, default: nil
        field :attention_bias, default: false
        field :rope_scaling, default: nil
        field :rope_parameters, default: nil

        def initialize(**kwargs)
          super
          @qk_head_dim ||= @qk_nope_head_dim + @qk_rope_head_dim
          @head_dim ||= @qk_nope_head_dim + @qk_rope_head_dim
          if @rope_parameters
            @rope_theta = @rope_parameters.fetch("rope_theta", 100_000.0)
            @rope_scaling = @rope_parameters
          end
        end
      end

      class Mistral4Attention < Shared::LatentAttention
        def initialize(args)
          super(args, eps: 1e-6, bias: args.attention_bias, scaling: args.rope_parameters,
                traditional: args.rope_interleave.nil? ? true : args.rope_interleave)
        end

        def call(x, attn_scale, mask: nil, cache: nil)
          super(x, attn_scale: attn_scale, mask: mask, cache: cache)
        end

        private

        # Concatenate both halves during prefill. Only decode needs to form
        # the positional bias explicitly in the compressed latent space.
        def attend(q, q_pe, latent, k_pe, cache, mask)
          return super if q.shape[2] == 1

          mx = MLX::Core
          k = embed_q.call(latent, transpose: false)
          v = unembed_out.call(latent)
          k_pe = mx.broadcast_to(k_pe, [q.shape[0], num_heads, k_pe.shape[2], @rope_dim])
          Models.scaled_dot_product_attention(
            mx.concatenate([q, q_pe], -1), mx.concatenate([k, k_pe], -1), v,
            cache: cache, scale: @scale, mask: mask
          )
        end
      end

      def self.mistral4_expert_select(gates, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob)
        mx = MLX::Core
        scores = mx.softmax(gates.astype(mx.float32), -1)
        indices, weights = Shared::Experts.select(
          scores, top_k, n_group: n_group, topk_group: topk_group, mask_value: 0.0, normalize: norm_topk_prob
        )
        [indices, weights * routed_scaling_factor]
      end

      class Mistral4MoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          @args = args
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts
          )
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.n_routed_experts, bias: false)
          if args.n_shared_experts
            self.shared_experts = Shared::GatedMLP.new(
              args.hidden_size, args.moe_intermediate_size * args.n_shared_experts
            )
          end
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          indices, scores = Mistral4.mistral4_expert_select(
            gate.call(x), @args.num_experts_per_tok, @args.n_group, @args.topk_group,
            @args.routed_scaling_factor, @args.norm_topk_prob
          )
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(scores, -1)).sum(-2).astype(y.dtype)
          y = y + shared_experts.call(x) if self[:shared_experts]
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end
      end

      class Mistral4DecoderLayer < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          self.self_attn = Mistral4Attention.new(args)
          self.mlp = if args.n_routed_experts && layer_idx >= args.first_k_dense_replace
            Mistral4MoE.new(args)
          else
            Shared::GatedMLP.new(args.hidden_size, args.intermediate_size)
          end
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, attn_scale, mask: nil, cache: nil)
          h = x + self_attn.call(input_layernorm.call(x), attn_scale, mask: mask, cache: cache)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class Mistral4Model < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args)
          super()
          @args = args
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| Mistral4DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first)
          offset = cache&.first&.offset || 0
          scale = attention_scale(h.shape[1], offset).astype(h.dtype)
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, index|
            h = layer.call(h, scale, mask: mask, cache: cache&.[](index))
          end
          norm.call(send_hidden(h, cache&.last))
        end

        private

        def attention_scale(length, offset)
          mx = MLX::Core
          params = @args.rope_parameters || {}
          beta = params.fetch("llama_4_scaling_beta", 0.0)
          context = params.fetch("original_max_position_embeddings", @args.max_position_embeddings)
          unless offset.is_a?(MLX::Core::Array) && offset.ndim.positive?
            return Ministral3.llama4_attn_scale(length, offset, beta, context)
          end

          positions = mx.expand_dims(offset, -1) + mx.arange(length)
          (mx.log(mx.floor(positions / context.to_f) + 1.0) * beta + 1.0).reshape(-1, 1, length, 1)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Mistral4Model.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          args.tie_word_embeddings ? model.embed_tokens.as_linear(h) : lm_head.call(h)
        end

        def layers
          model.pipeline_layers
        end

        def sanitize(weights)
          mx = MLX::Core
          result = {}
          weights.each do |key, value|
            next if key.end_with?("activation_scale", "weight_scale", "weight_packed")
            next if key.include?("rotary_emb.inv_freq")

            if key.end_with?("weight_shape")
              prefix = key.delete_suffix("weight_shape")
              scales = weights.fetch("#{prefix}weight_scale")
              result["#{prefix}weight"] = weights.fetch("#{prefix}weight_packed").view(mx.uint32)
              result["#{prefix}scales"] = scales
              result["#{prefix}biases"] = scales * -8
            elsif key.end_with?("_scale_inv")
              name = key.delete_suffix("_scale_inv")
              result[name] = dequantize_fp8(weights.fetch(name), value)
            else
              result[key] ||= value
            end
          end

          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}"
            mlp = "#{prefix}.mlp"
            fused = result.delete("#{mlp}.experts.gate_up_proj")
            if fused
              gate, up = mx.split(fused, 2, 1)
              result["#{mlp}.switch_mlp.gate_proj.weight"] = gate
              result["#{mlp}.switch_mlp.up_proj.weight"] = up
            end
            down = result.delete("#{mlp}.experts.down_proj")
            result["#{mlp}.switch_mlp.down_proj.weight"] = down if down
            Shared::Experts.stack!(result, mlp, args.n_routed_experts)
            Shared::LatentAttention.absorb_weights!(result, "#{prefix}.self_attn", args)
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.mlp
            if mlp.is_a?(Mistral4MoE)
              mlp.sharding_group = group
              Shared.shard_mlp(mlp.shared_experts, group, in_place: true) if mlp[:shared_experts]
              Shared.shard_mlp(mlp.switch_mlp, group, in_place: true)
            else
              Shared.shard_mlp(mlp, group)
            end
          end
          self
        end

        private

        def dequantize_fp8(weight, scale)
          mx = MLX::Core
          weight = mx.from_fp8(weight, dtype: mx.bfloat16)
          if scale.ndim <= weight.ndim && scale.shape.reverse.zip(weight.shape.reverse).all? { |s, w| s == 1 || s == w }
            return (weight * scale).astype(mx.bfloat16)
          end

          # The original block-scaled format uses 128 x 128 tiles.
          rows, cols = weight.shape
          block = 128
          weight = mx.pad(weight, [[0, -rows % block], [0, -cols % block]])
          height, width = weight.shape
          tiled = weight.reshape(height / block, block, width / block, block)
          scaled = tiled * mx.expand_dims(scale, [1, 3])
          scaled.reshape(height, width)[0...rows, 0...cols].astype(mx.bfloat16)
        end
      end

      Models.register("mistral4", Model, ModelArgs)
    end
  end
end

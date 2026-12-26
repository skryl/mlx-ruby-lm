# frozen_string_literal: true

require_relative "bailing_hybrid"

module MlxLm
  module Models
    module BailingMoeLinear
      class ModelArgs < BaseModelArgs
        field :model_type, default: "bailing_moe_linear"
        field :hidden_size
        field :intermediate_size
        field :max_position_embeddings
        field :moe_intermediate_size
        field :num_experts
        field :num_shared_experts
        field :norm_topk_prob
        field :num_attention_heads
        field :num_experts_per_tok
        field :num_hidden_layers
        field :num_key_value_heads
        field :rms_norm_eps
        field :rope_theta
        field :vocab_size
        field :first_k_dense_replace
        field :layer_group_size
        field :group_norm_size
        field :rope_scaling, default: nil
        field :rope_traditional, default: false
        field :use_bias, default: false
        field :use_qkv_bias, default: false
        field :norm_head, default: false
        field :norm_softmax, default: false
        field :use_qk_norm, default: false
        field :tie_word_embeddings, default: false
        field :partial_rotary_factor, default: 1.0
        field :moe_router_enable_expert_bias, default: false
        field :moe_router_enable_routed_scaling, default: true
        field :routed_scaling_factor, default: 1.0
        field :score_function, default: "softmax"
        field :n_group, default: 1
        field :topk_group, default: 4
        field :use_rmsnorm, default: true
        field :moe_shared_expert_intermediate_size, default: nil
        field :moe_router_enable_shared_expert, default: true
        field :head_dim, default: nil

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @layer_group_size ||= 1
          @group_norm_size ||= 1
          @num_shared_experts ||= 0
        end
      end

      GroupRMSNorm = BailingHybrid::GroupRMSNorm
      MLP = BailingHybrid::MLP

      # The two Bailing hybrids use the same gated linear recurrence. Its
      # chunked form preserves the per-sequence state across padded batches.
      def self.recurrent_gla(q, k, v, g, scale, h = nil, mask: nil)
        BailingHybrid.recurrent_gla(q, k, v, g, scale: scale, h: h, mask: mask)
      end

      class Attention < MLX::NN::Module
        def initialize(args, kv_heads: args.num_key_value_heads, head_dim: args.head_dim)
          super()
          @heads = args.num_attention_heads
          @kv_heads = kv_heads
          @head_dim = head_dim || args.hidden_size / @heads
          @scale = @head_dim**-0.5
          self.query_key_value = MLX::NN::Linear.new(
            args.hidden_size, (@heads + 2 * @kv_heads) * @head_dim, bias: args.use_qkv_bias
          )
          self.dense = MLX::NN::Linear.new(@heads * @head_dim, args.hidden_size, bias: args.use_bias)
          if args.use_qk_norm
            self.query_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
            self.key_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          end
          self.rope = Models.initialize_rope(
            (@head_dim * args.partial_rotary_factor).to_i, args.rope_theta, args.rope_traditional,
            args.rope_scaling, max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          batch, length, = x.shape
          q, k, v = project(x, cache&.offset || 0)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          dense.call(out.swapaxes(1, 2).reshape(batch, length, -1))
        end

        private

        def project(x, offset)
          batch, length, = x.shape
          qkv = query_key_value.call(x).reshape(batch, length, @heads + 2 * @kv_heads, @head_dim)
          q, k, v = MLX::Core.split(qkv, [@heads, @heads + @kv_heads], 2).map { |t| t.swapaxes(1, 2) }
          if self[:query_layernorm]
            q = query_layernorm.call(q)
            k = key_layernorm.call(k)
          end
          [rope.call(q, offset: offset), rope.call(k, offset: offset), v]
        end
      end

      class LinearAttention < Attention
        def initialize(args, layer_idx)
          # Linear layers have one KV head per query head and always
          # partition the hidden dimension evenly across those heads.
          super(args, kv_heads: args.num_attention_heads, head_dim: args.hidden_size / args.num_attention_heads)
          width = @heads * @head_dim
          self.g_proj = MLX::NN::Linear.new(args.hidden_size, width, bias: false)
          self.g_norm = GroupRMSNorm.new(width, eps: args.rms_norm_eps, groups: args.group_norm_size)
          @slope = slopes(layer_idx, args.num_hidden_layers)
        end

        def call(x, mask: nil, cache: nil, offset: 0)
          batch, length, = x.shape
          q, k, v = project(x, offset)
          output, state = BailingMoeLinear.recurrent_gla(q, k, v, @slope, @scale, cache&.[](0), mask: mask)
          if cache
            cache[0] = state
            cache.advance(length)
          end
          output = output.swapaxes(1, 2).reshape(batch, length, -1)
          dense.call(g_norm.call(output) * MLX::Core.sigmoid(g_proj.call(x)))
        end

        private

        def slopes(layer_idx, depth)
          powers = ->(count) { Array.new(count) { |i| 2.0**(-8.0 * (i + 1) / count) } }
          n = 1 << (@heads.bit_length - 1)
          rates = powers.call(n)
          rates += powers.call(2 * n).each_slice(2).map(&:first).first(@heads - n) if n < @heads
          factor = 1.0 - [0, layer_idx - 1].max.to_f / [1, depth - 1].max + 1e-5
          MLX::Core.array(rates, dtype: MLX::Core.float32) * -factor
        end
      end

      def self.group_expert_select(gates, bias, top_k, n_group, topk_group, scaling, normalize, score_function)
        mx = MLX::Core
        logits = gates.astype(mx.float32)
        scores = score_function == "sigmoid" ? mx.sigmoid(logits) : mx.softmax(logits, axis: -1)
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: bias, n_group: n_group, topk_group: topk_group,
          mask_value: 0.0, normalize: top_k > 1 && normalize, epsilon: 0.0
        )
        [indices, (weights * scaling).astype(gates.dtype)]
      end

      class Gate < BailingHybrid::Gate
        def call(x)
          BailingMoeLinear.group_expert_select(
            gate_proj.call(x), self[:expert_bias], @args.num_experts_per_tok, @args.n_group, @args.topk_group,
            @args.routed_scaling_factor, @args.norm_topk_prob, @args.score_function
          )
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts, bias: args.use_bias
          )
          self.gate = Gate.new(args)
          if args.num_shared_experts.positive? && args.moe_router_enable_shared_expert
            dim = args.moe_shared_expert_intermediate_size || args.moe_intermediate_size
            self.shared_experts = MLP.new(args, intermediate_size: dim * args.num_shared_experts)
          end
        end

        def call(x)
          indices, weights = gate.call(x)
          output = (switch_mlp.call(x, indices) * MLX::Core.expand_dims(weights, -1)).sum(-2)
          self[:shared_experts] ? output + shared_experts.call(x) : output
        end
      end

      class DecoderLayer < Shared::PreNormBlock
        attr_reader :is_global

        def initialize(args, index)
          @is_global = !Shared::Bailing.linear_layer?(args, index)
          attn = @is_global ? Attention.new(args) : LinearAttention.new(args, index)
          routed = args.num_experts && index >= args.first_k_dense_replace
          super(args, attn, routed ? SparseMoeBlock.new(args) : MLP.new(args), attention_name: :attention)
        end

        def call(x, mask: nil, cache: nil, offset: 0)
          return super(x, mask: mask, cache: cache) if @is_global

          h = x + attention.call(input_layernorm.call(x), mask: mask, cache: cache, offset: offset)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class LanguageModel < MLX::NN::Module
        def initialize(args)
          super()
          self.word_embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          @attn_idx = layers.index(&:is_global)
          @gla_idx = layers.index { |layer| !layer.is_global }
        end

        def embedding_layer = word_embeddings

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || word_embeddings.call(inputs)
          attn_cache = cache&.[](@attn_idx)
          offset = attn_cache&.offset || 0
          attn_mask = Models.create_attention_mask(h, attn_cache)
          gla_mask = Models.create_ssm_mask(h, cache&.[](@gla_idx)) if @gla_idx
          layers.each_with_index do |layer, i|
            mask = layer.is_global ? attn_mask : gla_mask
            h = layer.call(h, mask: mask, cache: cache&.[](i), offset: offset)
          end
          norm.call(h)
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, LanguageModel.new(args))
        end

        def sanitize(weights)
          mx = MLX::Core
          result = weights.dup
          result.delete("lm_head.weight") if args.tie_word_embeddings
          if args.norm_head && (weight = result["lm_head.weight"])
            norm = mx.sqrt(weight.astype(mx.float32).square.sum(axis: 0, keepdims: true)) + 1e-7
            result["lm_head.weight"] = (weight / norm).astype(weight.dtype)
          end
          (args.first_k_dense_replace...args.num_hidden_layers).each do |i|
            prefix = "model.layers.#{i}.mlp"
            Shared::Experts.stack!(result, prefix, args.num_experts)
            %w[weight bias].each do |suffix|
              value = result.delete("#{prefix}.gate.#{suffix}")
              result["#{prefix}.gate.gate_proj.#{suffix}"] = value if value
            end
          end
          result
        end

        def quant_predicate
          ->(path, _) { path.end_with?("mlp.gate.gate_proj") ? {group_size: 64, bits: 8} : true }
        end

        def cast_predicate
          ->(path) { !path.include?("expert_bias") }
        end

        def make_cache
          layers.map { |layer| layer.is_global ? KVCache.new : ArraysCache.new(1) }
        end
      end

      Models.register("bailing_moe_linear", Model, ModelArgs)
    end
  end
end

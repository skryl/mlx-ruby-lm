# frozen_string_literal: true

require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "shared/fp8"

module MlxLm
  module Models
    module Minimax
      class ModelArgs < BaseModelArgs
        field :model_type, default: "minimax"
        field :hidden_size
        field :intermediate_size
        field :num_attention_heads
        field :num_key_value_heads
        field :max_position_embeddings
        field :num_experts_per_tok
        field :num_local_experts
        field :shared_intermediate_size
        field :num_hidden_layers
        field :rms_norm_eps
        field :rope_theta
        field :rotary_dim
        field :vocab_size
        field :tie_word_embeddings, default: false
        field :scoring_func, default: "sigmoid"
        field :head_dim, default: nil
        field :use_qk_norm, default: true

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
          @rotary_dim ||= @head_dim
        end
      end

      def self.sharded_rms_norm(group)
        lambda do |x, weight, eps|
          mx = MLX::Core
          upcast = x.astype(mx.float32)
          total = mx.all_sum(mx.square(upcast).sum(axis: -1, keepdims: true), group: group)
          norm = mx.rsqrt(total / (x.shape.last * group.size) + eps)
          (upcast * norm * weight).astype(x.dtype)
        end
      end

      class ShardedRMSNorm < MLX::NN::Module
        def initialize(dims, eps: 1e-5, group: nil)
          super()
          @group = group || MLX::Core.init
          @eps = eps
          self.weight = MLX::Core.ones([dims / @group.size])
        end

        def call(x)
          Minimax.sharded_rms_norm(@group).call(x, weight, @eps)
        end

        def self.from_rms_norm(norm, group: nil)
          mx = MLX::Core
          group ||= mx.init
          sharded = new(norm.weight.shape.first, eps: norm.eps, group: group)
          sharded.weight = mx.contiguous(mx.split(norm.weight, group.size, -1).fetch(group.rank))
          sharded
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          @num_attention_heads = args.num_attention_heads
          @num_key_value_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**(-0.5)
          @use_qk_norm = args.use_qk_norm

          self.q_proj = MLX::NN::Linear.new(dim, @num_attention_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @num_key_value_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @num_key_value_heads * @head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@num_attention_heads * @head_dim, dim, bias: false)

          if @use_qk_norm
            self.q_norm = MLX::NN::RMSNorm.new(@head_dim * @num_attention_heads, eps: args.rms_norm_eps)
            self.k_norm = MLX::NN::RMSNorm.new(@head_dim * @num_key_value_heads, eps: args.rms_norm_eps)
          end

          self.rope = MLX::NN::RoPE.new(args.rotary_dim, traditional: false, base: args.rope_theta)
        end

        def shard(group)
          self.q_proj = MLX::NN.shard_linear(q_proj, "all-to-sharded", group: group)
          self.k_proj = MLX::NN.shard_linear(k_proj, "all-to-sharded", group: group)
          self.v_proj = MLX::NN.shard_linear(v_proj, "all-to-sharded", group: group)
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          if @use_qk_norm
            self.q_norm = ShardedRMSNorm.from_rms_norm(q_norm, group: group)
            self.k_norm = ShardedRMSNorm.from_rms_norm(k_norm, group: group)
          end
          @num_attention_heads /= group.size
          @num_key_value_heads /= group.size
        end

        def call(x, mask: nil, cache: nil)
          b, l, _d = x.shape

          queries = q_proj.call(x)
          keys = k_proj.call(x)
          values = v_proj.call(x)

          if @use_qk_norm
            queries = q_norm.call(queries)
            keys = k_norm.call(keys)
          end

          queries = queries.reshape([b, l, @num_attention_heads, @head_dim]).transpose([0, 2, 1, 3])
          keys = keys.reshape([b, l, @num_key_value_heads, @head_dim]).transpose([0, 2, 1, 3])
          values = values.reshape([b, l, @num_key_value_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @num_attention_heads * @head_dim])
          o_proj.call(output)
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          mx = MLX::Core
          @num_experts_per_tok = args.num_experts_per_tok
          @num_local_experts = args.num_local_experts

          self.gate = MLX::NN::Linear.new(args.hidden_size, @num_local_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(args.hidden_size, args.intermediate_size, @num_local_experts)
          self.e_score_correction_bias = mx.zeros([@num_local_experts])
        end

        def call(x)
          mx = MLX::Core

          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          gates = mx.sigmoid(gate.call(x.astype(mx.float32)))
          indices, scores = Shared::Experts.select(gates, @num_experts_per_tok,
                                                   bias: e_score_correction_bias, normalize: true)
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(scores.astype(x.dtype), -1)).sum(axis: -2)
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end
      end

      class DecoderLayer < MLX::NN::Module
        def initialize(args)
          super()
          self.self_attn = Attention.new(args)
          self.block_sparse_moe = SparseMoeBlock.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h + block_sparse_moe.call(post_attention_layernorm.call(h))
        end
      end

      class MiniMaxModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { DecoderLayer.new(args) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, mask: nil, cache: nil)
          h = embed_tokens.call(inputs)
          layer_cache = cache || [nil] * layers.length
          local_mask = mask || Models.create_attention_mask(h, layer_cache.first)

          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: local_mask, cache: layer_cache[i])
          end

          norm.call(h)
        end
      end

      MiniMaxAttention = Attention
      MiniMaxSparseMoeBlock = SparseMoeBlock
      MiniMaxDecoderLayer = DecoderLayer

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = MiniMaxModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, mask: nil, cache: nil)
          out = model.call(inputs, mask: mask, cache: cache)
          if @args.tie_word_embeddings
            model.embed_tokens.as_linear(out)
          else
            lm_head.call(out)
          end
        end

        def sanitize(weights)
          result = Shared.dequantize_fp8_weights(weights)
          mapping = { "w1" => "gate_proj", "w2" => "down_proj", "w3" => "up_proj" }
          @args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.block_sparse_moe",
                                   @args.num_local_experts, projections: mapping)
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.block_sparse_moe
            mlp.sharding_group = group
            Shared.shard_mlp(mlp.switch_mlp, group, in_place: true)
          end
          self
        end

        def layers
          model.layers
        end

        def cast_predicate
          lambda { |key| !key.include?("e_score_correction_bias") }
        end

        def quant_predicate
          lambda do |path, _|
            if path.end_with?("block_sparse_moe.gate")
              { group_size: 64, bits: 8 }
            else
              true
            end
          end
        end
      end

      Models.register("minimax", Model, ModelArgs)
    end
  end
end

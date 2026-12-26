# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "shared/distributed"
require_relative "activations"
require_relative "qwen3"

module MlxLm
  module Models
    module Qwen3Moe
      class ModelArgs < Qwen3::ModelArgs
        field :model_type, default: "qwen3_moe"
        field :num_experts, default: 128
        field :num_experts_per_tok, default: 8
        field :decoder_sparse_step, default: 1
        field :mlp_only_layers, default: []
        field :moe_intermediate_size, default: 1408
        field :norm_topk_prob, default: false

        def initialize(**kwargs)
          super
          @mlp_only_layers ||= []
        end
      end

      class Attention < Shared::QKNormAttention
        def initialize(args, _layer_idx)
          super(args)
          self.rope = MLX::NN::RoPE.new(args.head_dim, traditional: false, base: args.rope_theta)
        end

        def shard(group)
          unless (@n_heads % group.size).zero? && (@n_kv_heads % group.size).zero?
            raise ArgumentError, "attention and KV heads must be divisible by the group size"
          end
          %i[q_proj k_proj v_proj].each do |key|
            self[key] = MLX::NN.shard_linear(self[key], "all-to-sharded", group: group)
          end
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @n_heads /= group.size
          @n_kv_heads /= group.size
        end
      end

      MLP = Qwen3::MLP

      class Qwen3MoeSparseMoeBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok.clamp(1, args.num_experts)
          @norm_topk_prob = args.norm_topk_prob
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(args.hidden_size, args.moe_intermediate_size, args.num_experts)
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          gates = mx.softmax(gate.call(x), axis: -1, precise: true)
          indices = mx.stop_gradient(mx.argpartition(gates, -@top_k, -1)[:ellipsis, -@top_k..])
          scores = mx.take_along_axis(gates, indices, -1)
          scores = scores / scores.sum(axis: -1, keepdims: true) if @norm_topk_prob
          y = switch_mlp.call(x, indices)
          y = (y * mx.expand_dims(scores, -1)).sum(-2).astype(y.dtype)
          @sharding_group ? mx.all_sum(y, group: @sharding_group) : y
        end
      end
      SparseMoeBlock = Qwen3MoeSparseMoeBlock

      class Qwen3MoeDecoderLayer < Shared::PreNormBlock
        def initialize(args, layer_idx)
          sparse_step = [args.decoder_sparse_step, 1].max
          sparse = args.num_experts.positive? && !args.mlp_only_layers.include?(layer_idx) &&
            ((layer_idx + 1) % sparse_step).zero?
          mlp = sparse ? Qwen3MoeSparseMoeBlock.new(args) : MLP.new(args.hidden_size, args.intermediate_size)
          super(args, Attention.new(args, layer_idx), mlp)
        end
      end
      DecoderLayer = Qwen3MoeDecoderLayer

      class Qwen3MoeModel < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| Qwen3MoeDecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first)
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: cache&.[](i))
          end
          norm.call(send_hidden(h, cache&.last))
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Qwen3MoeModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          args.tie_word_embeddings ? model.embed_tokens.as_linear(out) : lm_head.call(out)
        end

        def sanitize(weights)
          result = weights.dup
          result.delete("lm_head.weight") if args.tie_word_embeddings
          # A dense prefix or a pipeline partition can omit layer zero.
          layers = result.keys.filter_map { |key| key[/\Amodel\.layers\.(\d+)\.mlp\.experts\.0\.up_proj\.weight\z/, 1] }
          layers.each do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", args.num_experts)
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            if layer.mlp.is_a?(Qwen3MoeSparseMoeBlock)
              layer.mlp.sharding_group = group
              Shared.shard_mlp(layer.mlp.switch_mlp, group, in_place: true)
            else
              Shared.shard_mlp(layer.mlp, group)
            end
          end
          self
        end

        def quant_predicate
          ->(path, _) { path.end_with?("mlp.gate") ? {group_size: 64, bits: 8} : true }
        end

        def layers
          model.pipeline_layers
        end
      end

      Models.register("qwen3_moe", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "rope_utils"
require_relative "shared/experts"
require_relative "shared/projections"

module MlxLm
  module Models
    module Dots1
      class ModelArgs < BaseModelArgs
        field :model_type, default: "dots1"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :rms_norm_eps
        field :vocab_size
        field :max_position_embeddings, default: nil
        field :num_key_value_heads
        field :first_k_dense_replace
        field :moe_intermediate_size
        field :n_routed_experts
        field :n_shared_experts
        field :norm_topk_prob
        field :num_experts_per_tok
        field :rope_theta
        field :routed_scaling_factor
        field :head_dim, default: nil
        field :scoring_func, default: "noaux_tc"
        field :n_group, default: 1
        field :topk_group, default: 1
        field :attention_bias, default: false
        field :mlp_bias, default: false
        field :rope_scaling, default: nil
        field :tie_word_embeddings, default: false

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
          @n_group ||= 1
          @topk_group ||= 1
        end
      end

      class Dots1Attention < MLX::NN::Module
        def initialize(args)
          super()

          dim = args.hidden_size
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**(-0.5)

          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @head_dim, dim, bias: false)

          self.q_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.k_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.rope = MlxLm::Models.initialize_rope(
            @head_dim,
            args.rope_theta,
            false,
            args.rope_scaling,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, _d = x.shape

          queries = q_proj.call(x)
          keys = k_proj.call(x)
          values = v_proj.call(x)

          queries = q_norm.call(queries.reshape([b, l, @n_heads, @head_dim])).transpose([0, 2, 1, 3])
          keys = k_norm.call(keys.reshape([b, l, @n_kv_heads, @head_dim])).transpose([0, 2, 1, 3])
          values = values.reshape([b, l, @n_kv_heads, @head_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: @scale, mask: mask)
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @n_heads * @head_dim])
          o_proj.call(output)
        end
      end

      def self.group_expert_select(gates, bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob)
        mx = MLX::Core
        scores = mx.sigmoid(gates.astype(mx.float32))
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: bias, n_group: n_group, topk_group: topk_group,
          mask_value: 0.0, normalize: top_k > 1 && norm_topk_prob, epsilon: 0.0
        )
        [indices, weights * routed_scaling_factor]
      end

      class Dots1TopkRouter < MLX::NN::Module
        def initialize(args)
          super()
          mx = MLX::Core
          @top_k = args.num_experts_per_tok
          @norm_topk_prob = args.norm_topk_prob
          @n_routed_experts = args.n_routed_experts
          @routed_scaling_factor = args.routed_scaling_factor
          @n_group = args.n_group
          @topk_group = args.topk_group
          self.weight = mx.zeros([@n_routed_experts, args.hidden_size]).astype(mx.float32)
          self.e_score_correction_bias = mx.zeros([@n_routed_experts]).astype(mx.float32)
        end

        def call(x)
          Dots1.group_expert_select(
            MLX::Core.matmul(x, weight.T), e_score_correction_bias, @top_k,
            @n_group, @topk_group, @routed_scaling_factor, @norm_topk_prob
          )
        end
      end

      class Dots1MLP < MLX::NN::Module
        include Shared::LayerReaders::GatedMLP

        def initialize(args, hidden_size: nil, intermediate_size: nil)
          super()
          @hidden_size = hidden_size || args.hidden_size
          @intermediate_size = intermediate_size || args.intermediate_size

          self.gate_proj = MLX::NN::Linear.new(@hidden_size, @intermediate_size, bias: args.mlp_bias)
          self.up_proj = MLX::NN::Linear.new(@hidden_size, @intermediate_size, bias: args.mlp_bias)
          self.down_proj = MLX::NN::Linear.new(@intermediate_size, @hidden_size, bias: args.mlp_bias)
        end

        def call(x)
          Shared::Projections.gated_mlp(x, gate_proj, up_proj, down_proj)
        end
      end

      class Dots1MoE < MLX::NN::Module
        def initialize(args)
          super()
          @n_shared_experts = args.n_shared_experts
          self.experts = SwitchLayers::SwitchGLU.new(
            args.hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts
          )
          self.gate = Dots1TopkRouter.new(args)

          if @n_shared_experts && @n_shared_experts > 0
            self.shared_experts = Dots1MLP.new(
              args,
              intermediate_size: args.moe_intermediate_size * @n_shared_experts
            )
          end
        end

        def call(x)
          mx = MLX::Core
          inds, scores = gate.call(x)
          y = experts.call(x, inds)
          y = mx.sum(y * mx.expand_dims(scores, -1), -2).astype(y.dtype)

          y = y + shared_experts.call(x) if @n_shared_experts && @n_shared_experts > 0
          y
        end
      end

      class Dots1DecoderLayer < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          self.self_attn = Dots1Attention.new(args)
          if layer_idx >= args.first_k_dense_replace
            self.mlp = Dots1MoE.new(args)
          else
            self.mlp = Dots1MLP.new(args)
          end
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          r = self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + r
          r = mlp.call(post_attention_layernorm.call(h))
          h + r
        end
      end

      class Dots1Model < MLX::NN::Module
        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |layer_idx| Dots1DecoderLayer.new(args, layer_idx) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          layer_cache = cache || [nil] * layers.length
          mask = Models.create_attention_mask(h, layer_cache.first)

          layers.each_with_index do |layer, layer_idx|
            h = layer.call(h, mask: mask, cache: layer_cache[layer_idx])
          end

          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Dots1Model.new(args)
          unless args.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil)
          out = model.call(inputs, cache: cache)
          if @args.tie_word_embeddings
            model.embed_tokens.as_linear(out)
          else
            lm_head.call(out)
          end
        end

        def sanitize(weights)
          result = weights.dup
          result.delete("lm_head.weight") if @args.tie_word_embeddings

          (@args.first_k_dense_replace...@args.num_hidden_layers).each do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", @args.n_routed_experts, target: "experts")
          end
          result.reject { |k, _| k.include?("rotary_emb.inv_freq") }
        end

        def layers
          model.layers
        end
      end

      Models.register("dots1", Model, ModelArgs)
    end
  end
end

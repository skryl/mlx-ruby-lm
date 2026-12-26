# frozen_string_literal: true

require_relative "shared/bailing"
require_relative "shared/causal_conv"
require_relative "gated_delta"

module MlxLm
  module Models
    module BailingMoeV3
      class ModelArgs < BaseModelArgs
        field :model_type, default: "bailing_hybrid"
        field :vocab_size, default: 157_184
        field :hidden_size, default: 1536
        field :intermediate_size, default: 4608
        field :moe_intermediate_size, default: 512
        field :moe_shared_expert_intermediate_size, default: 512
        field :num_hidden_layers, default: 24
        field :num_attention_heads, default: 16
        field :num_experts, default: 128
        field :num_experts_per_tok, default: 8
        field :num_shared_experts, default: 1
        field :first_k_dense_replace, default: 1
        field :n_group, default: 8
        field :topk_group, default: 4
        field :routed_scaling_factor, default: 2.5
        field :layer_group_size, default: 4
        field :head_dim, default: 128
        field :q_lora_rank, default: 256
        field :kv_lora_rank, default: 512
        field :qk_nope_head_dim, default: 128
        field :qk_rope_head_dim, default: 64
        field :v_head_dim, default: 128
        field :short_conv_kernel_size, default: 4
        field :kda_lower_bound, default: -5.0
        field :kda_safe_gate, default: true
        field :no_kda_lora, default: true
        field :rms_norm_eps, default: 1e-6
        field :rope_theta, default: 6000000.0
        field :rope_scaling, default: nil
        field :max_position_embeddings, default: 131_072
        field :rope_interleave, default: true
        field :tie_word_embeddings, default: false
      end

      class BailingMLP < Shared::GatedMLP
        def initialize(args, intermediate_size)
          super(args.hidden_size, intermediate_size)
        end
      end

      class BailingGate < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.weight = MLX::Core.zeros([args.num_experts, args.hidden_size])
          self.expert_bias = MLX::Core.zeros([args.num_experts])
        end

        def call(x)
          mx = MLX::Core
          logits = mx.matmul(x.astype(mx.float32), weight.astype(mx.float32).T)
          indices, scores = Shared::Experts.select(
            mx.sigmoid(logits), @args.num_experts_per_tok, bias: expert_bias,
            n_group: @args.n_group, topk_group: @args.topk_group, normalize: true
          )
          [indices, scores * @args.routed_scaling_factor]
        end
      end

      class BailingSparseMoE < MLX::NN::Module
        def initialize(args)
          super()
          self.gate = BailingGate.new(args)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
          )
          shared_size = args.moe_shared_expert_intermediate_size * args.num_shared_experts
          self.shared_experts = BailingMLP.new(args, shared_size)
        end

        def call(x)
          indices, scores = gate.call(x)
          routed = switch_mlp.call(x, indices) * MLX::Core.expand_dims(scores, -1)
          routed.sum(-2).astype(x.dtype) + shared_experts.call(x)
        end
      end

      class BailingMLA < Shared::LatentAttention
        def initialize(args)
          raise ArgumentError, "Bailing V3 requires rope_interleave=true" unless args.rope_interleave

          super(args, eps: args.rms_norm_eps, output: :dense, scaling: args.rope_scaling, traditional: true)
          self.g_proj = MLX::NN::Linear.new(args.hidden_size, num_heads, bias: false)
        end

        private

        def gate_output(x, output)
          mx = MLX::Core
          gate = mx.sigmoid(g_proj.call(x).astype(mx.float32)).astype(output.dtype)
          output * mx.expand_dims(gate, -1)
        end
      end

      class BailingKDA < MLX::NN::Module
        def initialize(args)
          super()
          raise ArgumentError, "Bailing V3 requires no_kda_lora=true" unless args.no_kda_lora
          raise ArgumentError, "Bailing V3 requires kda_safe_gate=true" unless args.kda_safe_gate

          @heads = args.num_attention_heads
          @head_dim = args.head_dim
          @lower_bound = args.kda_lower_bound
          dim = args.hidden_size
          size = @heads * @head_dim
          self.q_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.q_conv1d = Shared.depthwise_conv(size, args.short_conv_kernel_size)
          self.k_conv1d = Shared.depthwise_conv(size, args.short_conv_kernel_size)
          self.v_conv1d = Shared.depthwise_conv(size, args.short_conv_kernel_size)
          self.A_log = MLX::Core.zeros([@heads])
          self.f_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.dt_bias = MLX::Core.zeros([size])
          self.b_proj = MLX::NN::Linear.new(dim, @heads, bias: false)
          self.g_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.o_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.o_proj = MLX::NN::Linear.new(size, dim, bias: false)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          b, length, = x.shape
          shape = [b, length, @heads, @head_dim]
          q = MLX::NN.silu(Shared.causal_conv(q_proj.call(x), q_conv1d, cache, 0, mask: mask)).reshape(shape)
          k = MLX::NN.silu(Shared.causal_conv(k_proj.call(x), k_conv1d, cache, 1, mask: mask)).reshape(shape)
          v = MLX::NN.silu(Shared.causal_conv(v_proj.call(x), v_conv1d, cache, 2, mask: mask)).reshape(shape)
          q, k = GatedDelta.normalize_qk(q, k, inv_scale: @head_dim**-0.5, eps: 1e-6)
          output, state = GatedDelta.gated_delta_update(
            q, k, v, f_proj.call(x).reshape(shape), b_proj.call(x).astype(mx.float32),
            self.A_log.reshape(@heads, 1), dt_bias.reshape(@heads, @head_dim),
            cache&.[](3), mask, use_kernel: !training, lower_bound: @lower_bound
          )
          if cache
            cache[3] = state
            cache.advance(length)
          end
          output = o_norm.call(output)
          gate = mx.sigmoid(g_proj.call(x).reshape(shape).astype(mx.float32)).astype(output.dtype)
          o_proj.call((output * gate).reshape(b, length, -1))
        end
      end

      class BailingDecoderLayer < Shared::PreNormBlock
        attr_reader :is_linear

        def initialize(args, index)
          @is_linear = Shared::Bailing.linear_layer?(args, index)
          attention = @is_linear ? BailingKDA.new(args) : BailingMLA.new(args)
          mlp = if index >= args.first_k_dense_replace
            BailingSparseMoE.new(args)
          else
            BailingMLP.new(args, args.intermediate_size)
          end
          super(args, attention, mlp, attention_name: :attention)
        end
      end

      class BailingModel < Shared::MixedDecoder
        def initialize(args)
          types = Array.new(args.num_hidden_layers) do |i|
            Shared::Bailing.linear_layer?(args, i) ? "linear_attention" : "full_attention"
          end
          super(args, embedding: :word_embeddings, layer_types: types, array_mask: true) do |i|
            BailingDecoderLayer.new(args, i)
          end
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, BailingModel.new(args))
        end

        def quant_predicate
          lambda do |path, _|
            next false if %w[model.word_embeddings lm_head].include?(path)
            next false if path.end_with?(
              "attention.q_a_proj", "attention.q_b_proj", "attention.kv_a_proj_with_mqa",
              "attention.embed_q", "attention.unembed_out", "attention.b_proj"
            )
            if path.end_with?("attention.q_proj", "attention.g_proj")
              next layers.fetch(path.split(".")[2].to_i).is_linear
            end
            true
          end
        end

        def sanitize(weights)
          result = Shared::Bailing.sanitize(weights, args)
          result.each do |key, value|
            result[key] = value.moveaxis(2, 1) if key.include?("_conv1d.weight") && value.shape[-1] != 1
          end
          result
        end
      end

      Models.register("bailing_moe_v3", Model, ModelArgs)
    end
  end
end

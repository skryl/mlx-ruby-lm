# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "shared/latent_attention"
require_relative "shared/causal_conv"
require_relative "gated_delta"

module MlxLm
  module Models
    module KimiLinear
      class ModelArgs < BaseModelArgs
        field :model_type, default: "kimi_linear"
        field :vocab_size
        field :hidden_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :intermediate_size
        field :head_dim
        field :rope_theta
        field :rms_norm_eps
        field :linear_attn_config
        field :model_max_length
        field :num_experts
        field :moe_intermediate_size
        field :kv_lora_rank
        field :rope_scaling, default: nil
        field :tie_word_embeddings, default: false
        field :qk_nope_head_dim, default: nil
        field :qk_rope_head_dim, default: nil
        field :v_head_dim, default: nil
        field :mla_use_nope, default: false
        field :num_experts_per_token, default: 1
        field :num_shared_experts, default: 0
        field :moe_router_activation_func, default: "sigmoid"
        field :moe_renormalize, default: true
        field :routed_scaling_factor, default: 1.0
        field :first_k_dense_replace, default: 0
        field :moe_layer_freq, default: 1
        field :use_grouped_topk, default: true
        field :num_expert_group, default: 1
        field :topk_group, default: 1

        ALIASES = {
          hidden_dim: :hidden_size, ffn_hidden_size: :intermediate_size,
          num_layers: :num_hidden_layers, num_heads: :num_attention_heads,
          num_kv_heads: :num_key_value_heads, num_local_experts: :num_experts,
          n_routed_experts: :num_experts, n_shared_experts: :num_shared_experts,
          top_k: :num_experts_per_token, num_experts_per_tok: :num_experts_per_token,
          score_func: :moe_router_activation_func, score_function: :moe_router_activation_func,
          n_group: :num_expert_group, norm_topk_prob: :moe_renormalize,
          max_position_embeddings: :model_max_length,
        }.freeze

        def self.from_dict(params)
          new(**params.transform_keys(&:to_sym))
        end

        def initialize(**kwargs)
          ALIASES.each do |source, target|
            kwargs[target] = kwargs[source] if kwargs.key?(source) && !kwargs.key?(target)
          end
          super(**kwargs)
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads
          @qk_nope_head_dim ||= @head_dim
          @qk_rope_head_dim ||= 0
          @v_head_dim ||= @head_dim
          @kv_lora_rank ||= @head_dim
          @linear_attn_config ||= {"kda_layers" => []}
          @num_experts ||= 0
          @moe_intermediate_size ||= @intermediate_size
          @rms_norm_eps ||= 1e-5
        end

        def q_lora_rank = nil

        def layer_types
          kda = @linear_attn_config.fetch("kda_layers")
          Array.new(@num_hidden_layers) { |i| kda.include?(i + 1) ? "linear_attention" : "full_attention" }
        end
      end

      class KimiMLP < Shared::GatedMLP
        def initialize(args, intermediate_size: args.intermediate_size)
          super(args.hidden_size, intermediate_size)
        end
      end

      class KimiSparseMoE < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(args.hidden_size, args.moe_intermediate_size, args.num_experts)
          self.e_score_correction_bias = MLX::Core.zeros([args.num_experts], MLX::Core.float32)
          if args.num_shared_experts.positive?
            size = args.moe_intermediate_size * args.num_shared_experts
            self.shared_experts = KimiMLP.new(args, intermediate_size: size)
          end
        end

        def call(x)
          mx = MLX::Core
          logits = gate.call(x)
          scores = case @args.moe_router_activation_func
          when "sigmoid" then mx.sigmoid(logits)
          when "softmax" then mx.softmax(logits, axis: -1, precise: true)
          else raise ArgumentError, "Unsupported MoE router activation #{@args.moe_router_activation_func.inspect}"
          end
          k = @args.num_experts_per_token
          indices, weights = Shared::Experts.select(
            scores, k, bias: e_score_correction_bias.astype(scores.dtype),
            n_group: @args.num_expert_group, topk_group: @args.topk_group,
            normalize: k > 1 && @args.moe_renormalize, mask_value: 0.0
          )
          routed = switch_mlp.call(x, indices)
          out = (routed * mx.expand_dims(weights * @args.routed_scaling_factor, -1)).sum(-2)
          self[:shared_experts] ? out + shared_experts.call(x) : out
        end
      end

      class KimiMLAAttention < Shared::LatentAttention
        def initialize(args)
          super(args, eps: args.rms_norm_eps)
        end
      end

      class ShortConv1d < MLX::NN::Module
        def initialize(channels, kernel_size)
          super()
          self.conv = Shared.depthwise_conv(channels, kernel_size)
        end

        def call(x, cache:, slot:, mask:)
          MLX::NN.silu(Shared.causal_conv(x, conv, cache, slot, mask: mask))
        end
      end

      class KimiDeltaAttention < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          @layer_idx = layer_idx
          cfg = args.linear_attn_config
          @num_heads = cfg.fetch("num_heads")
          @head_dim = cfg.fetch("head_dim")
          kernel = cfg.fetch("short_conv_kernel_size", 4)
          width = @num_heads * @head_dim
          dim = args.hidden_size
          self.q_proj = MLX::NN::Linear.new(dim, width, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, width, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, width, bias: false)
          self.q_conv = ShortConv1d.new(width, kernel)
          self.k_conv = ShortConv1d.new(width, kernel)
          self.v_conv = ShortConv1d.new(width, kernel)
          self.f_a_proj = MLX::NN::Linear.new(dim, @head_dim, bias: false)
          self.f_b_proj = MLX::NN::Linear.new(@head_dim, width, bias: false)
          self.b_proj = MLX::NN::Linear.new(dim, @num_heads, bias: false)
          self.g_a_proj = MLX::NN::Linear.new(dim, @head_dim, bias: false)
          self.g_b_proj = MLX::NN::Linear.new(@head_dim, width, bias: false)
          self.A_log = MLX::Core.log(MLX::Core.uniform([1, 1, @num_heads, 1], 1.0, 16.0))
          self.dt_bias = MLX::Core.zeros([width])
          self.o_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.o_proj = MLX::NN::Linear.new(width, dim, bias: false)
        end

        def call(x, mask: nil, cache: nil)
          batch, length, = x.shape
          shape = [batch, length, @num_heads, @head_dim]
          q = q_conv.call(q_proj.call(x), cache: cache, slot: 0, mask: mask).reshape(shape)
          k = k_conv.call(k_proj.call(x), cache: cache, slot: 1, mask: mask).reshape(shape)
          v = v_conv.call(v_proj.call(x), cache: cache, slot: 2, mask: mask).reshape(shape)
          q, k = GatedDelta.normalize_qk(q, k, inv_scale: @head_dim**-0.5, eps: 1e-6)
          decay = f_b_proj.call(f_a_proj.call(x)).reshape(shape)
          out, state = GatedDelta.gated_delta_update(
            q, k, v, decay, b_proj.call(x), self.A_log.reshape(@num_heads, 1),
            dt_bias.reshape(@num_heads, @head_dim), cache&.[](3), mask, use_kernel: !training
          )
          if cache
            cache[3] = state
            cache.advance(length)
          end
          gate = g_b_proj.call(g_a_proj.call(x)).reshape(shape)
          out = o_norm.call(out) * MLX::Core.sigmoid(gate)
          o_proj.call(out.reshape(batch, length, -1))
        end
      end

      class KimiDecoderLayer < Shared::PreNormBlock
        attr_reader :is_linear

        def initialize(args, index)
          @is_linear = args.linear_attn_config.fetch("kda_layers").include?(index + 1)
          attention = @is_linear ? KimiDeltaAttention.new(args, index) : KimiMLAAttention.new(args)
          moe = args.num_experts.positive? && index >= args.first_k_dense_replace && index % args.moe_layer_freq == 0
          super(args, attention, moe ? KimiSparseMoE.new(args) : KimiMLP.new(args))
        end
      end

      class KimiLinearModel < Shared::MixedDecoder
        def initialize(args)
          super(args, array_mask: true) { |i| KimiDecoderLayer.new(args, i) }
        end
      end

      class Model < Shared::CausalLM
        EXPERT_NAMES = {"w1" => "gate_proj", "w2" => "down_proj", "w3" => "up_proj"}.freeze

        def initialize(args)
          super(args, KimiLinearModel.new(args))
        end

        def sanitize(weights)
          weights = weights.to_h.reject { |key, _| key.start_with?("model.mtp") }
          weights.delete("lm_head.weight") if args.tie_word_embeddings
          layers.each_with_index do |layer, i|
            prefix = "model.layers.#{i}"
            convert_experts!(weights, prefix) if layer.mlp.is_a?(KimiSparseMoE)
            attn = "#{prefix}.self_attn"
            if layer.is_linear
              %w[q k v].each do |name|
                w = weights.delete("#{attn}.#{name}_conv1d.weight")
                next unless w

                weights["#{attn}.#{name}_conv.conv.weight"] = w.ndim == 3 ? w.swapaxes(1, 2) : w
              end
              key = "#{attn}.dt_bias"
              weights[key] = weights[key].reshape(-1) if weights[key]&.ndim.to_i > 1
            end
            Shared::LatentAttention.absorb_weights!(weights, attn, args)
          end
          weights
        end

        def cast_predicate
          ->(path) { !path.include?("e_score_correction_bias") && !path.end_with?("A_log", "dt_bias") }
        end

        def quant_predicate
          ->(path, _) { path.end_with?("mlp.gate") ? {"group_size" => 64, "bits" => 8} : true }
        end

        private

        def convert_experts!(weights, prefix)
          mlp = "#{prefix}.mlp"
          source = "#{prefix}.block_sparse_moe"
          weights.keys.grep(/\A#{Regexp.escape(source)}\./).each do |key|
            dest = key.sub(source, mlp).sub(".gate.e_score_correction_bias", ".e_score_correction_bias")
            weights[dest] = weights.delete(key)
          end
          {"router.weight" => "gate.weight", "router.bias" => "e_score_correction_bias"}.each do |old, name|
            value = weights.delete("#{mlp}.#{old}")
            weights["#{mlp}.#{name}"] = value if value
          end
          Shared::Experts.stack!(weights, mlp, args.num_experts, projections: EXPERT_NAMES)
          Shared::Experts.stack!(weights, mlp, args.num_experts)
        end
      end

      Models.register("kimi_linear", Model, ModelArgs)
    end
  end
end

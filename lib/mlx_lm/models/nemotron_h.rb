# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "shared/mamba2"

module MlxLm
  module Models
    module NemotronH
      class ModelArgs < BaseModelArgs
        field :model_type, default: "nemotron_h"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :max_position_embeddings
        field :num_attention_heads
        field :num_key_value_heads
        field :attention_bias
        field :mamba_num_heads
        field :mamba_head_dim
        field :mamba_proj_bias
        field :ssm_state_size
        field :conv_kernel
        field :n_groups
        field :mlp_bias
        field :layer_norm_epsilon
        field :use_bias
        field :use_conv_bias
        field :hybrid_override_pattern, default: nil
        field :layers_block_type, default: nil
        field :layer_types, default: nil
        field :num_hidden_layers, default: nil
        field :head_dim, default: nil
        field :moe_intermediate_size, default: nil
        field :moe_shared_expert_intermediate_size, default: nil
        field :moe_latent_size, default: nil
        field :n_group, default: nil
        field :n_routed_experts, default: nil
        field :n_shared_experts, default: nil
        field :topk_group, default: nil
        field :num_experts_per_tok, default: nil
        field :norm_topk_prob, default: nil
        field :routed_scaling_factor, default: nil
        field :time_step_limit, default: nil
        field :time_step_min, default: nil
        field :time_step_max, default: nil

        BLOCK_TYPES = {
          "full_attention" => "*", "linear_attention" => "M", "moe" => "E", "mlp" => "-",
          "attention" => "*", "mamba" => "M", "conv" => "M",
        }.freeze

        def initialize(**kwargs)
          super
          @time_step_limit ||= [0.0, Float::INFINITY]
          @num_attention_heads ||= @mamba_num_heads
          @num_key_value_heads ||= @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads if @hidden_size && @num_attention_heads
          @conv_kernel ||= 4
          @n_groups ||= 1
          @ssm_state_size ||= 128
          @layer_norm_epsilon ||= 1e-5
          @n_group ||= 1
          @topk_group ||= @n_group
          @routed_scaling_factor ||= 1.0

          block_types = @layers_block_type || @layer_types
          @hybrid_override_pattern ||= block_types&.map do |type|
            BLOCK_TYPES.fetch(type) { raise ArgumentError, "Unsupported layers_block_type #{type.inspect}" }
          end
          unless @hybrid_override_pattern
            raise ArgumentError, "Expected layers_block_type, layer_types or hybrid_override_pattern"
          end

          @hybrid_override_pattern = @hybrid_override_pattern.chars if @hybrid_override_pattern.is_a?(String)
          @num_hidden_layers = @hybrid_override_pattern.length
        end
      end

      class MambaRMSNormGated < MLX::NN::Module
        def initialize(hidden_size, eps:, group_size:)
          super()
          @eps = eps
          @group_size = group_size
          self.weight = MLX::Core.ones([hidden_size])
        end

        def call(x, gate = nil)
          mx = MLX::Core
          x = Activations.swiglu(gate, x) if gate
          grouped = mx.unflatten(x, -1, [-1, @group_size])
          weight * mx.rms_norm(grouped, nil, @eps).reshape(x.shape)
        end
      end

      class NemotronHMamba2Mixer < Shared::Mamba2Mixer
        def initialize(args)
          super(args, heads: args.mamba_num_heads, head_dim: args.mamba_head_dim,
                groups: args.n_groups, state_dim: args.ssm_state_size,
                kernel: args.conv_kernel, conv_bias: args.use_conv_bias) do |dim|
            MambaRMSNormGated.new(dim, eps: args.layer_norm_epsilon, group_size: dim / args.n_groups)
          end
        end
      end

      class NemotronHAttention < Shared::QKNormAttention
        def initialize(args)
          super(args, qkv_bias: args.attention_bias, output_bias: args.attention_bias, norm: nil)
        end

        private

        def normalize_qk(q, k)
          [q, k]
        end
      end

      class NemotronHMLP < MLX::NN::Module
        def initialize(args, intermediate_size: nil)
          super()
          dim = intermediate_size || args.intermediate_size
          self.up_proj = MLX::NN::Linear.new(args.hidden_size, dim, bias: args.mlp_bias)
          self.down_proj = MLX::NN::Linear.new(dim, args.hidden_size, bias: args.mlp_bias)
        end

        def call(x)
          down_proj.call(MLX::NN.relu2(up_proj.call(x)))
        end
      end

      def self.group_expert_select(gates, bias, top_k, n_group, topk_group, routed_scaling_factor, norm_topk_prob)
        mx = MLX::Core
        scores = mx.sigmoid(gates.astype(mx.float32))
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: bias, n_group: n_group, topk_group: topk_group,
          mask_value: 0.0, normalize: top_k > 1 && norm_topk_prob
        )
        [indices, weights * routed_scaling_factor]
      end

      class MoEGate < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.weight = MLX::Core.zeros([args.n_routed_experts, args.hidden_size])
          self.e_score_correction_bias = MLX::Core.zeros([args.n_routed_experts])
        end

        def call(x)
          NemotronH.group_expert_select(
            MLX::Core.matmul(x, weight.T), e_score_correction_bias, @args.num_experts_per_tok,
            @args.n_group, @args.topk_group, @args.routed_scaling_factor, @args.norm_topk_prob
          )
        end
      end

      class NemotronHMoE < MLX::NN::Module
        def initialize(args)
          super()
          latent = args.moe_latent_size
          self.switch_mlp = SwitchLayers::SwitchMLP.new(
            latent || args.hidden_size, args.moe_intermediate_size, args.n_routed_experts,
            activation: MLX::NN::ReLU2.new
          )
          self.gate = MoEGate.new(args)
          if args.n_shared_experts
            self.shared_experts = NemotronHMLP.new(args, intermediate_size: args.moe_shared_expert_intermediate_size)
          end
          if latent
            self.fc1_latent_proj = MLX::NN::Linear.new(args.hidden_size, latent, bias: args.mlp_bias)
            self.fc2_latent_proj = MLX::NN::Linear.new(latent, args.hidden_size, bias: args.mlp_bias)
          end
        end

        def call(x)
          indices, scores = gate.call(x)
          latent = self[:fc1_latent_proj] ? fc1_latent_proj.call(x) : x
          y = switch_mlp.call(latent, indices)
          y = (y * MLX::Core.expand_dims(scores, -1)).sum(axis: -2).astype(y.dtype)
          y = fc2_latent_proj.call(y) if self[:fc2_latent_proj]
          self[:shared_experts] ? y + shared_experts.call(x) : y
        end
      end

      class NemotronHBlock < MLX::NN::Module
        attr_reader :block_type

        def initialize(args, block_type)
          super()
          @block_type = block_type
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.layer_norm_epsilon)
          self.mixer = case block_type
          when "M" then NemotronHMamba2Mixer.new(args)
          when "*" then NemotronHAttention.new(args)
          when "-" then NemotronHMLP.new(args)
          when "E" then NemotronHMoE.new(args)
          else raise ArgumentError, "Unsupported block type #{block_type.inspect}"
          end
        end

        def cacheable?
          @block_type == "M" || @block_type == "*"
        end

        def call(x, mask: nil, cache: nil)
          h = norm.call(x)
          x + (cacheable? ? mixer.call(h, mask: mask, cache: cache) : mixer.call(h))
        end
      end

      class NemotronHModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = args.hybrid_override_pattern.map { |type| NemotronHBlock.new(args, type) }
          self.norm_f = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.layer_norm_epsilon)
          cached = layers.select(&:cacheable?).map(&:block_type)
          @fa_idx = cached.index("*")
          @ssm_idx = cached.index("M")
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embeddings.call(inputs)
          attention_mask = Models.create_attention_mask(h, cache&.[](@fa_idx)) if @fa_idx
          ssm_mask = Models.create_ssm_mask(h, cache&.[](@ssm_idx)) if @ssm_idx
          index = 0
          layers.each do |layer|
            if layer.cacheable?
              mask = layer.block_type == "*" ? attention_mask : ssm_mask
              h = layer.call(h, mask: mask, cache: cache&.[](index))
              index += 1
            else
              h = layer.call(h)
            end
          end
          norm_f.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.backbone = NemotronHModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          lm_head.call(backbone.call(inputs, cache: cache, input_embeddings: input_embeddings))
        end

        def layers
          backbone.layers
        end

        def make_cache
          layers.filter_map do |layer|
            case layer.block_type
            when "M" then ArraysCache.new(2)
            when "*" then KVCache.new
            end
          end
        end

        def sanitize(weights)
          result = {}
          weights.each do |key, value|
            next if key.start_with?("mtp.")

            value = value.moveaxis(2, 1) if key.end_with?("conv1d.weight") && value.shape[-1] != 1
            result[key] = value
          end

          args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(
              result, "backbone.layers.#{i}.mixer", args.n_routed_experts,
              projections: { "down_proj" => "fc2", "up_proj" => "fc1" }, suffixes: %w[weight bias scales biases]
            )
          end
          result
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") && !key.include?("A_log") }
        end
      end

      Models.register("nemotron_h", Model, ModelArgs)
    end
  end
end

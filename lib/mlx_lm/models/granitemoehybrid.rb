# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/causal_conv"
require_relative "activations"
require_relative "rope_utils"
require_relative "ssm"
require_relative "switch_layers"

module MlxLm
  module Models
    module GraniteMoeHybrid
      class ModelArgs < BaseModelArgs
        field :model_type, default: "granitemoehybrid"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :num_hidden_layers
        field :max_position_embeddings
        field :num_attention_heads
        field :num_key_value_heads
        field :attention_bias, default: false
        field :embedding_multiplier, default: 1.0
        field :attention_multiplier, default: 1.0
        field :logits_scaling, default: 1.0
        field :residual_multiplier, default: 1.0
        field :layer_types, default: nil
        field :rms_norm_eps, default: 1e-5
        field :num_local_experts, default: nil
        field :num_experts_per_tok, default: nil
        field :shared_intermediate_size, default: nil
        field :mamba_n_heads, default: nil
        field :mamba_d_head, default: nil
        field :mamba_proj_bias, default: false
        field :mamba_d_state, default: 128
        field :mamba_d_conv, default: 4
        field :mamba_n_groups, default: 1
        field :mamba_conv_bias, default: false
        field :mlp_bias, default: false
        field :position_embedding_type, default: "rope"
        field :tie_word_embeddings, default: true
        field :time_step_limit, default: [0.001, 100.0]
        field :rope_theta, default: 10_000.0
        field :rope_parameters, default: nil

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters.fetch("rope_theta", @rope_theta) if @rope_parameters
          @num_hidden_layers ||= Array(@layer_types).length
          @num_attention_heads ||= @mamba_n_heads
          @num_key_value_heads ||= @num_attention_heads
          @layer_types ||= Array.new(@num_hidden_layers) { |i| i.even? ? "mamba" : "attention" }
          if @layer_types.include?("mamba")
            @mamba_n_heads ||= @num_attention_heads
            @mamba_d_head ||= head_dim
          end
        end

        def head_dim
          @hidden_size / @num_attention_heads
        end

        def use_moe
          @num_local_experts.to_i.positive?
        end
      end

      class GraniteMoeHybridRMSNormGated < MLX::NN::RMSNorm
        def call(x, gate = nil)
          super(gate ? Activations.swiglu(gate, x) : x)
        end
      end

      class GraniteMoeHybridMamba2Mixer < MLX::NN::Module
        def initialize(args)
          super()
          mx = MLX::Core
          @num_heads = args.mamba_n_heads
          @head_dim = args.mamba_d_head
          @groups = args.mamba_n_groups
          @state_dim = args.mamba_d_state
          @intermediate = @num_heads * @head_dim
          @conv_dim = @intermediate + 2 * @groups * @state_dim
          @time_step_limit = args.time_step_limit
          self.conv1d = Shared.depthwise_conv(@conv_dim, args.mamba_d_conv, bias: args.mamba_conv_bias)
          self.in_proj = MLX::NN::Linear.new(
            args.hidden_size, @intermediate + @conv_dim + @num_heads, bias: args.mamba_proj_bias
          )
          self.dt_bias = mx.ones([@num_heads])
          self.A_log = mx.log(mx.arange(1, @num_heads + 1, 1, mx.float32))
          self.D = mx.ones([@num_heads])
          self.norm = GraniteMoeHybridRMSNormGated.new(@intermediate, eps: args.rms_norm_eps)
          self.out_proj = MLX::NN::Linear.new(@intermediate, args.hidden_size, bias: args.mamba_proj_bias)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          gate, projected, dt = mx.split(in_proj.call(x), [@intermediate, @intermediate + @conv_dim], -1)
          conv = MLX::NN.silu(Shared.causal_conv(projected, conv1d, cache, 0, mask: mask))
          h, b, c = mx.split(conv, [@intermediate, @intermediate + @groups * @state_dim], -1)
          h = h.reshape(batch, length, @num_heads, @head_dim)
          b = b.reshape(batch, length, @groups, @state_dim)
          c = c.reshape(batch, length, @groups, @state_dim)
          y, state = SSM.ssm_update(
            h, self.A_log, b, c, self.D.astype(h.dtype), dt, dt_bias, state: cache&.[](1),
            time_step_limit: @time_step_limit, mask: mask, lengths: cache&.lengths
          )
          if cache
            cache[1] = state
            cache.advance(length)
          end
          out_proj.call(norm.call(y.reshape(batch, length, @intermediate), gate))
        end
      end

      class GraniteMoeHybridAttention < Shared::QKNormAttention
        def initialize(args)
          super(args, qkv_bias: args.attention_bias, output_bias: args.attention_bias, norm: nil)
          @scale = args.attention_multiplier
          unless args.position_embedding_type == "nope"
            self.rope = Models.initialize_rope(
              args.head_dim, args.rope_theta, false, max_position_embeddings: args.max_position_embeddings
            )
          end
        end

        private

        def normalize_qk(q, k)
          [q, k]
        end
      end

      class GraniteMoeHybridTopKGating < MLX::NN::Module
        def initialize(input_size, num_experts, top_k)
          super()
          @top_k = top_k
          self.layer = MLX::NN::Linear.new(input_size, num_experts, bias: false)
        end

        def call(x)
          mx = MLX::Core
          logits = layer.call(x)
          indices = mx.stop_gradient(mx.argpartition(logits, -@top_k, -1)[:ellipsis, -@top_k..])
          gates = mx.softmax(mx.take_along_axis(logits, indices, -1), axis: -1, precise: true)
          [indices, gates]
        end
      end

      class GraniteMoeHybridMoE < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.intermediate_size, args.num_local_experts
          )
          self.router = GraniteMoeHybridTopKGating.new(args.hidden_size, args.num_local_experts, args.num_experts_per_tok)
        end

        def call(x)
          indices, gates = router.call(x)
          (switch_mlp.call(x, indices) * MLX::Core.expand_dims(gates, -1)).sum(-2)
        end
      end

      class GraniteMoeHybridSharedMLP < MLX::NN::Module
        def initialize(args)
          super()
          self.input_linear = MLX::NN::Linear.new(args.hidden_size, 2 * args.shared_intermediate_size, bias: false)
          self.output_linear = MLX::NN::Linear.new(args.shared_intermediate_size, args.hidden_size, bias: false)
        end

        def call(x)
          gate, up = MLX::Core.split(input_linear.call(x), 2, -1)
          output_linear.call(Activations.swiglu(gate, up))
        end
      end

      class GraniteMoeHybridMLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size, bias: args.mlp_bias)
        end
      end

      class GraniteMoeHybridLayer < MLX::NN::Module
        attr_reader :layer_type

        def initialize(args, layer_type)
          super()
          @layer_type = layer_type
          @multiplier = args.residual_multiplier
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          case layer_type
          when "mamba" then self.mamba = GraniteMoeHybridMamba2Mixer.new(args)
          when "attention" then self.self_attn = GraniteMoeHybridAttention.new(args)
          else raise ArgumentError, "Unknown layer type #{layer_type.inspect}"
          end
          if args.use_moe
            self.shared_mlp = GraniteMoeHybridSharedMLP.new(args)
            self.block_sparse_moe = GraniteMoeHybridMoE.new(args)
          else
            self.mlp = GraniteMoeHybridMLP.new(args)
          end
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          mixer = @layer_type == "attention" ? self_attn : mamba
          h = x + mixer.call(input_layernorm.call(x), mask: mask, cache: cache) * @multiplier
          normed = post_attention_layernorm.call(h)
          out = self[:mlp] ? mlp.call(normed) : block_sparse_moe.call(normed) + shared_mlp.call(normed)
          h + out * @multiplier
        end
      end

      class GraniteMoeHybridModel < Shared::MixedDecoder
        def initialize(args)
          types = args.layer_types.map { |type| type == "mamba" ? "linear_attention" : "full_attention" }
          super(args, layer_types: types) { |i| GraniteMoeHybridLayer.new(args, args.layer_types.fetch(i)) }
        end

        def embed(inputs)
          super * args.embedding_multiplier
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, GraniteMoeHybridModel.new(args))
        end

        def call(inputs, cache: nil)
          super / args.logits_scaling
        end

        def make_cache
          layers.map { |layer| layer.layer_type == "mamba" ? ArraysCache.new(2) : KVCache.new }
        end

        def sanitize(weights)
          result = weights.to_h do |key, value|
            value = value.swapaxes(1, 2) if key.include?("conv1d.weight") && value.shape[-1] != 1
            [key, value]
          end
          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}"
            if args.use_moe
              source = "#{prefix}.block_sparse_moe"
              target = "#{source}.switch_mlp"
            else
              source = "#{prefix}.shared_mlp"
              target = "#{prefix}.mlp"
            end
            next unless result.key?("#{source}.input_linear.weight") && result.key?("#{source}.output_linear.weight")

            fused = result.delete("#{source}.input_linear.weight")
            gate, up = MLX::Core.split(fused, 2, args.use_moe ? 1 : 0)
            result["#{target}.gate_proj.weight"] = gate
            result["#{target}.up_proj.weight"] = up
            result["#{target}.down_proj.weight"] = result.delete("#{source}.output_linear.weight")
          end
          result.delete("lm_head.weight") if args.tie_word_embeddings
          result
        end

        def quant_predicate
          lambda do |path, _|
            args.use_moe && path.end_with?("router.layer") ? {group_size: 64, bits: 8} : true
          end
        end
      end

      Models.register("granitemoehybrid", Model, ModelArgs)
    end
  end
end

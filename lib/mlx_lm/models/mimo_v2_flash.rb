# frozen_string_literal: true

require_relative "cache"
require_relative "rope_utils"
require_relative "shared/experts"
require_relative "shared/fp8"
require_relative "shared/projections"

module MlxLm
  module Models
    module MimoV2Flash
      class ModelArgs < BaseModelArgs
        field :model_type, default: "mimo_v2_flash"
        field :num_experts_per_tok, default: 1
        field :hybrid_layer_pattern, default: nil
        field :moe_layer_freq, default: nil
        field :add_swa_attention_sink_bias, default: false
        field :add_full_attention_sink_bias, default: false
        field :sliding_window_size, default: 4096
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :moe_intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads, default: nil
        field :n_shared_experts, default: nil
        field :n_routed_experts, default: nil
        field :routed_scaling_factor, default: nil
        field :topk_method, default: "noaux_tc"
        field :scoring_func, default: "sigmoid"
        field :norm_topk_prob, default: false
        field :n_group, default: 1
        field :topk_group, default: 1
        field :max_position_embeddings, default: 32768
        field :layernorm_epsilon, default: 1e-6
        field :rope_theta, default: 10_000.0
        field :swa_rope_theta, default: nil
        field :swa_num_attention_heads, default: nil
        field :swa_num_key_value_heads, default: nil
        field :head_dim, default: nil
        field :v_head_dim, default: nil
        field :swa_head_dim, default: nil
        field :swa_v_head_dim, default: nil
        field :partial_rotary_factor, default: 1.0
        field :attention_value_scale, default: nil

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @num_attention_heads
          @swa_num_attention_heads ||= @num_attention_heads
          @swa_num_key_value_heads ||= @num_key_value_heads

          @head_dim ||= @hidden_size / @num_attention_heads
          @v_head_dim ||= @head_dim
          @swa_head_dim ||= @head_dim
          @swa_v_head_dim ||= @swa_head_dim
          @swa_rope_theta ||= @rope_theta

          @n_routed_experts ||= 1
          @routed_scaling_factor = 1.0 if @routed_scaling_factor.nil?
          @hybrid_layer_pattern ||= Array.new(@num_hidden_layers, 0)
          @moe_layer_freq ||= Array.new(@num_hidden_layers, 0)
          @topk_group ||= @n_group
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args, is_sliding_window)
          super()

          dim = args.hidden_size
          @is_sliding_window = is_sliding_window
          if @is_sliding_window
            @n_heads = args.swa_num_attention_heads
            @n_kv_heads = args.swa_num_key_value_heads
            @has_sinks = args.add_swa_attention_sink_bias
            @head_dim = args.swa_head_dim
            @v_head_dim = args.swa_v_head_dim
            rope_theta = args.swa_rope_theta
          else
            @n_heads = args.num_attention_heads
            @n_kv_heads = args.num_key_value_heads
            @has_sinks = args.add_full_attention_sink_bias
            @head_dim = args.head_dim
            @v_head_dim = args.v_head_dim
            rope_theta = args.rope_theta
          end

          @scale = @head_dim**(-0.5)
          @value_scale = args.attention_value_scale

          self.q_proj = MLX::NN::Linear.new(dim, @n_heads * @head_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @head_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(dim, @n_kv_heads * @v_head_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @v_head_dim, dim, bias: false)
          self.attention_sink_bias = if @has_sinks
            MLX::Core.ones([@n_heads])
          else
            nil
          end

          rotary_dim = [(@head_dim * args.partial_rotary_factor.to_f).to_i, 1].max
          self.rope = MLX::NN::RoPE.new(
            rotary_dim,
            traditional: false,
            base: rope_theta
          )
        end

        def call(x, mask: nil, cache: nil)
          b, l, _d = x.shape

          queries = q_proj.call(x)
          keys = k_proj.call(x)
          values = v_proj.call(x)

          queries = queries.reshape([b, l, @n_heads, @head_dim]).transpose([0, 2, 1, 3])
          keys = keys.reshape([b, l, @n_kv_heads, @head_dim]).transpose([0, 2, 1, 3])
          values = values.reshape([b, l, @n_kv_heads, @v_head_dim]).transpose([0, 2, 1, 3])

          values = values * @value_scale if @value_scale

          if cache
            queries = rope.call(queries, offset: cache.offset)
            keys = rope.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rope.call(queries)
            keys = rope.call(keys)
          end

          output = Models.scaled_dot_product_attention(
            queries, keys, values, cache: cache, scale: @scale, mask: mask, sinks: attention_sink_bias
          )
          output = output.transpose([0, 2, 1, 3]).reshape([b, l, @n_heads * @v_head_dim])
          o_proj.call(output)
        end
      end

      class MLP < MLX::NN::Module
        include Shared::LayerReaders::GatedMLP

        def initialize(config, hidden_size: nil, intermediate_size: nil)
          super()
          @hidden_size = hidden_size || config.hidden_size
          @intermediate_size = intermediate_size || config.intermediate_size

          self.gate_proj = MLX::NN::Linear.new(@hidden_size, @intermediate_size, bias: false)
          self.up_proj = MLX::NN::Linear.new(@hidden_size, @intermediate_size, bias: false)
          self.down_proj = MLX::NN::Linear.new(@intermediate_size, @hidden_size, bias: false)
        end

        def call(x)
          Shared::Projections.gated_mlp(x, gate_proj, up_proj, down_proj)
        end
      end

      module_function

      def group_expert_select(
        gates,
        e_score_correction_bias,
        top_k,
        n_group,
        topk_group,
        routed_scaling_factor,
        norm_topk_prob
      )
        mx = MLX::Core

        scores = mx.sigmoid(gates.astype(mx.float32))
        indices, weights = Shared::Experts.select(
          scores, top_k, bias: e_score_correction_bias, n_group: n_group, topk_group: topk_group,
          mask_value: 0.0, normalize: top_k > 1 && norm_topk_prob
        )
        [indices, weights * routed_scaling_factor]
      end

      class MoEGate < MLX::NN::Module
        def initialize(config)
          super()
          @top_k = config.num_experts_per_tok
          @norm_topk_prob = config.norm_topk_prob
          @n_routed_experts = config.n_routed_experts
          @routed_scaling_factor = config.routed_scaling_factor || 1.0
          @n_group = config.n_group
          @topk_group = config.topk_group

          raise ArgumentError, "Unsupported topk method: #{config.topk_method}" unless config.topk_method == "noaux_tc"

          mx = MLX::Core
          self.weight = mx.zeros([@n_routed_experts, config.hidden_size])
          self.e_score_correction_bias = mx.zeros([@n_routed_experts])
        end

        def call(x)
          mx = MLX::Core
          gates = mx.matmul(x, mx.transpose(weight))
          MimoV2Flash.group_expert_select(
            gates,
            e_score_correction_bias,
            @top_k,
            @n_group,
            @topk_group,
            @routed_scaling_factor,
            @norm_topk_prob
          )
        end
      end

      class MoE < MLX::NN::Module
        def initialize(config)
          super()
          @config = config

          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            config.hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts
          )

          self.gate = MoEGate.new(config)
          if config.n_shared_experts
            shared_intermediate = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = MLP.new(config, intermediate_size: shared_intermediate)
          end
        end

        def call(x)
          mx = MLX::Core
          inds, scores = gate.call(x)
          y = switch_mlp.call(x, inds)
          y = mx.sum(y * mx.expand_dims(scores, -1), -2).astype(y.dtype)
          y = y + shared_experts.call(x) if @config.n_shared_experts
          y
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :is_sliding_window

        def initialize(config, is_moe, is_sliding_window)
          super()
          @is_sliding_window = is_sliding_window

          self.self_attn = Attention.new(config, is_sliding_window)
          self.mlp = is_moe ? MoE.new(config) : MLP.new(config)
          self.input_layernorm = MLX::NN::RMSNorm.new(
            config.hidden_size,
            eps: config.layernorm_epsilon
          )
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(
            config.hidden_size,
            eps: config.layernorm_epsilon
          )
        end

        def call(x, mask: nil, cache: nil)
          r = self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + r
          r = mlp.call(post_attention_layernorm.call(h))
          h + r
        end
      end

      class LanguageModel < MLX::NN::Module
        def initialize(config)
          super()
          @hybrid_layer_pattern = config.hybrid_layer_pattern
          @sliding_window_size = config.sliding_window_size

          self.embed_tokens = MLX::NN::Embedding.new(config.vocab_size, config.hidden_size)
          self.layers = Array.new(config.num_hidden_layers) do |idx|
            DecoderLayer.new(
              config,
              config.moe_layer_freq[idx] == 1,
              config.hybrid_layer_pattern[idx] == 1
            )
          end
          self.norm = MLX::NN::RMSNorm.new(config.hidden_size, eps: config.layernorm_epsilon)
          self.swa_idx = @hybrid_layer_pattern.index(1) || 0
          self.ga_idx = @hybrid_layer_pattern.index(0) || 0
        end

        def call(x, cache: nil)
          h = embed_tokens.call(x)
          layer_cache = cache || [nil] * layers.length

          full_mask = Models.create_attention_mask(h, layer_cache[ga_idx])
          swa_mask = Models.create_attention_mask(
            h,
            layer_cache[swa_idx],
            window_size: @sliding_window_size
          )

          layers.each_with_index do |layer, i|
            mask = layer.is_sliding_window ? swa_mask : full_mask
            h = layer.call(h, mask: mask, cache: layer_cache[i])
          end

          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        def initialize(config)
          super()
          @args = config
          self.model_type = config.model_type
          self.model = LanguageModel.new(config)
          self.lm_head = MLX::NN::Linear.new(config.hidden_size, config.vocab_size, bias: false)
        end

        def call(inputs, cache: nil)
          out = model.call(inputs, cache: cache)
          lm_head.call(out)
        end

        def sanitize(weights)
          result = Shared.dequantize_fp8_weights(weights)
          @args.num_hidden_layers.times do |i|
            Shared::Experts.stack!(result, "model.layers.#{i}.mlp", @args.n_routed_experts)
          end
          result.reject { |key, _| key.start_with?("model.mtp") }
        end

        def layers
          model.layers
        end

        def cast_predicate
          lambda { |k| !k.include?("e_score_correction_bias") }
        end

        def make_cache
          layers.map do |layer|
            if layer.is_sliding_window
              MlxLm::RotatingKVCache.new(max_size: @args.sliding_window_size)
            else
              MlxLm::KVCache.new
            end
          end
        end
      end

      Models.register("mimo_v2_flash", Model, ModelArgs)
    end
  end
end

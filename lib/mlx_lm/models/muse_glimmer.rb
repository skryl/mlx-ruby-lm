# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"

module MlxLm
  module Models
    # Text tower of Muse Glimmer. Global layers omit positional embeddings.
    module MuseGlimmer
      class ModelArgs < BaseModelArgs
        field :model_type, default: "muse_glimmer"
        field :hidden_size, default: 6656
        field :num_hidden_layers, default: 52
        field :intermediate_size, default: 19_968
        field :num_attention_heads, default: 32
        field :num_key_value_heads, default: 2
        field :head_dim, default: 128
        field :vocab_size, default: 202_048
        field :rms_norm_eps, default: 1e-5
        field :post_norm_eps, default: 1e-8
        field :sliding_window, default: 2048
        field :qk_scale_factor, default: 3.87
        field :hidden_activation, default: "silu"
        field :max_position_embeddings, default: 131_072
        field :rope_theta, default: 500000.0
        field :rope_parameters, default: nil
        field :layer_types, default: nil
        field :layer_rope_theta, default: nil
        field :tie_word_embeddings, default: false
        field :final_logit_softcapping, default: 20.0
        field :output_multiplier, default: 0.19611613513818404

        def self.from_dict(params)
          super(params.merge(params["text_config"] || {}))
        end

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters.fetch("rope_theta", @rope_theta) if @rope_parameters
          @layer_types ||= Array.new(@num_hidden_layers) { |i| i % 4 == 3 ? "full_attention" : "sliding_attention" }
          @layer_rope_theta ||= @layer_types.map { |type| type == "full_attention" ? 0 : @rope_theta }
        end
      end

      class CenteredRMSNorm < MLX::NN::Module
        def initialize(dim, eps)
          super()
          @eps = eps
          self.weight = MLX::Core.zeros([dim])
        end

        def call(x)
          MLX::Core.rms_norm(x, weight + 1.0, @eps)
        end
      end

      class Attention < Shared::QKNormAttention
        attr_reader :layer_type

        def initialize(args, layer_idx)
          super(args, norm: nil)
          @eps = args.rms_norm_eps
          @qk_scale_factor = args.qk_scale_factor
          @layer_type = args.layer_types[layer_idx]
          self.gate_proj = MLX::NN::Linear.new(args.hidden_size, n_heads * head_dim, bias: false)
          unless args.layer_rope_theta[layer_idx].to_f.zero?
            self.rope = MLX::NN::RoPE.new(head_dim, traditional: false, base: args.rope_theta)
          end
        end

        private

        def normalize_qk(q, k)
          b, l, = q.shape
          mx = MLX::Core
          [mx.rms_norm(q.reshape(b, l, n_heads, head_dim), nil, @eps) * @qk_scale_factor,
           mx.rms_norm(k.reshape(b, l, n_kv_heads, head_dim), nil, @eps)]
        end

        def gate_output(x, output)
          output * MLX::Core.sigmoid(gate_proj.call(x)).reshape(output.shape)
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args)
          super(args.hidden_size, args.intermediate_size)
        end
      end

      class DecoderLayer < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          self.self_attn = Attention.new(args, layer_idx)
          self.mlp = MLP.new(args)
          self.input_layernorm = CenteredRMSNorm.new(args.hidden_size, args.rms_norm_eps)
          self.post_attention_layernorm = CenteredRMSNorm.new(args.hidden_size, args.post_norm_eps)
          self.pre_feedforward_layernorm = CenteredRMSNorm.new(args.hidden_size, args.rms_norm_eps)
          self.post_feedforward_layernorm = CenteredRMSNorm.new(args.hidden_size, args.post_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          attention = self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          h = x + post_attention_layernorm.call(attention)
          h + post_feedforward_layernorm.call(mlp.call(pre_feedforward_layernorm.call(h)))
        end
      end

      class MuseGlimmerModel < Shared::MixedDecoder
        def initialize(args)
          super(args) { |i| DecoderLayer.new(args, i) }
        end

        def embed(inputs)
          MLX::Core.rms_norm(super, nil, args.rms_norm_eps)
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, MuseGlimmerModel.new(args))
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = super * args.output_multiplier
          cap = args.final_logit_softcapping
          Activations.softcap(out, cap)
        end

        def sanitize(weights)
          weights.each_with_object({}) do |(key, value), result|
            next if key.start_with?("vision_tower", "vision_adapter", "vision_projection")

            if key.start_with?("language_model.model.", "language_model.lm_head.")
              key = key.delete_prefix("language_model.")
            elsif key.start_with?("model.language_model.")
              key = "model." + key.delete_prefix("model.language_model.")
            end
            result[key] = value
          end
        end

        def head_dim
          args.head_dim
        end

        def n_kv_heads
          args.num_key_value_heads
        end
      end

      Models.register("muse_glimmer", Model, ModelArgs)
    end
  end
end

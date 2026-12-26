# frozen_string_literal: true

require_relative "qwen3_next"

module MlxLm
  module Models
    module Qwen35
      class TextModelArgs < BaseModelArgs
        field :model_type, default: ""
        field :hidden_size, default: 4096
        field :intermediate_size, default: 14_336
        field :num_hidden_layers, default: 32
        field :num_attention_heads, default: 32
        field :rms_norm_eps, default: 1e-6
        field :vocab_size, default: 151_936
        field :num_key_value_heads, default: 8
        field :max_position_embeddings, default: 131_072
        field :linear_num_value_heads, default: 64
        field :linear_num_key_heads, default: 16
        field :linear_key_head_dim, default: 192
        field :linear_value_head_dim, default: 128
        field :linear_conv_kernel_dim, default: 4
        field :tie_word_embeddings, default: false
        field :attention_bias, default: false
        field :head_dim, default: nil
        field :full_attention_interval, default: 4
        field :num_experts, default: 0
        field :num_experts_per_tok, default: 0
        field :decoder_sparse_step, default: 1
        field :shared_expert_intermediate_size, default: 0
        field :moe_intermediate_size, default: 0
        field :norm_topk_prob, default: true
        field :rope_parameters, default: {
          "type" => "default", "mrope_section" => [11, 11, 10],
          "rope_theta" => 100_000.0, "partial_rotary_factor" => 0.25,
        }
        field :partial_rotary_factor, default: 0.25
        field :rope_theta, default: 100_000.0
        field :rope_scaling, default: nil

        def initialize(**kwargs)
          super
          @head_dim ||= @hidden_size / @num_attention_heads
          if @num_experts.positive?
            # Earlier Ruby configs used a single hidden width for all experts.
            @moe_intermediate_size = @intermediate_size unless kwargs.key?(:moe_intermediate_size)
            @shared_expert_intermediate_size = @moe_intermediate_size unless kwargs.key?(:shared_expert_intermediate_size)
          end
          return if !@rope_parameters || @rope_parameters.empty?

          if !@rope_parameters.key?("type") && @rope_parameters.key?("rope_type")
            @rope_parameters["type"] = @rope_parameters.delete("rope_type")
          end
          @partial_rotary_factor = @rope_parameters.fetch("partial_rotary_factor", 0.25)
          @rope_theta = @rope_parameters.fetch("rope_theta", 100_000.0)
          @rope_scaling = @rope_parameters
        end
      end

      # Qwen3.5 has the same recurrence as Qwen3 Next, with QKV, Z, beta
      # and decay stored separately. QKV is already in convolution order.
      class GatedDeltaNet < Qwen3Next::Qwen3NextGatedDeltaNet
        def shard(group)
          mx = MLX::Core
          @sharding_group = group
          segments = [@key_dim, 2 * @key_dim]
          MLX::NN.shard_inplace(conv1d, ->(_path, _weight) { [0, segments] }, group: group)
          MLX::NN.shard_inplace(in_proj_qkv, "all-to-sharded", segments: segments, group: group)
          [in_proj_z, in_proj_b, in_proj_a].each do |projection|
            MLX::NN.shard_inplace(projection, "all-to-sharded", group: group)
          end
          self.dt_bias = mx.contiguous(mx.split(dt_bias, group.size, 0).fetch(group.rank))
          self.A_log = mx.contiguous(mx.split(self.A_log, group.size, 0).fetch(group.rank))
          MLX::NN.shard_inplace(out_proj, "sharded-to-all", group: group)
          @num_k_heads /= group.size
          @num_v_heads /= group.size
          @key_dim /= group.size
          @value_dim /= group.size
          @conv_dim /= group.size
          # Conv1d's group count is fixed at construction in the Ruby binding.
          local_conv = Shared.depthwise_conv(@conv_dim, @conv_kernel_size)
          local_conv.weight = conv1d.weight
          self.conv1d = local_conv
        end

        private

        def build_projections
          self.in_proj_qkv = MLX::NN::Linear.new(@hidden_size, @conv_dim, bias: false)
          self.in_proj_z = MLX::NN::Linear.new(@hidden_size, @value_dim, bias: false)
          self.in_proj_b = MLX::NN::Linear.new(@hidden_size, @num_v_heads, bias: false)
          self.in_proj_a = MLX::NN::Linear.new(@hidden_size, @num_v_heads, bias: false)
        end

        def project(inputs)
          batch, length, = inputs.shape
          z = in_proj_z.call(inputs).reshape(batch, length, @num_v_heads, @head_v_dim)
          [in_proj_qkv.call(inputs), z, in_proj_b.call(inputs), in_proj_a.call(inputs)]
        end
      end

      class DecoderLayer < Qwen3Next::Qwen3NextDecoderLayer
        def initialize(args, layer_idx)
          super(args, layer_idx, linear_class: GatedDeltaNet)
        end

        private

        def expert_layer?(args, _layer_idx)
          args.num_experts.positive?
        end
      end

      class Qwen3_5TextModel < Qwen3Next::Qwen3NextModel
        def initialize(args)
          super(args, layer_class: DecoderLayer)
        end
      end

      class TextModel < Qwen3Next::Model
        def initialize(args)
          super(args, decoder: Qwen3_5TextModel)
        end

        def sanitize(weights)
          shift = weights.any? { |key, value| key.include?("conv1d.weight") && value.shape[-1] != 1 }
          result = weights.reject { |key, _| key.include?("mtp.") }
          if args.tie_word_embeddings
            result.delete("lm_head.weight")
            result.delete("language_model.lm_head.weight")
          end
          normalize_checkpoint!(result, shift_norms: shift)
        end

        def quant_predicate
          super if args.num_experts.positive?
        end

        def cast_predicate
          ->(path) { !path.end_with?("A_log") }
        end
      end

      class ModelArgs < BaseModelArgs
        field :model_type, default: "qwen3_5"
        field :text_config, default: nil

        def self.from_dict(params)
          return super if params.key?("text_config") || params.key?(:text_config)

          super(params.merge("text_config" => params))
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args, :model_type

        def initialize(args)
          super()
          @args = args
          @model_type = args.model_type
          self.language_model = TextModel.new(TextModelArgs.from_dict(args.text_config))
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          language_model.call(inputs, cache: cache, input_embeddings: input_embeddings)
        end

        def model
          language_model.model
        end

        def sanitize(weights)
          language_model.sanitize(remap_language_model_weights(weights))
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          lm = language_model
          unless lm.args.tie_word_embeddings
            unless (lm.args.vocab_size % group.size).zero?
              raise ArgumentError, "group size #{group.size} must divide vocab_size #{lm.args.vocab_size}"
            end

            lm.lm_head = MLX::NN.shard_linear(lm.lm_head, "all-to-sharded", group: group)
            lm.sharding_group = group
          end
          layers.each do |layer|
            attention = layer.is_linear ? layer.linear_attn : layer.self_attn
            attention.shard(group)
            layer.mlp.shard(group)
          end
        end

        def layers
          language_model.layers
        end

        def make_cache
          language_model.make_cache
        end

        def quant_predicate
          language_model.quant_predicate
        end

        def cast_predicate
          language_model.cast_predicate
        end

        protected

        def remap_language_model_weights(weights)
          remapped = {}
          weights.each do |key, value|
            next if key.start_with?("vision_tower", "model.visual")

            mapped_key = if key.start_with?("model.language_model")
              key.sub("model.language_model", "language_model.model")
            elsif key.start_with?("language_model.")
              key
            else
              "language_model.#{key}"
            end
            remapped[mapped_key] = value
          end
          remapped
        end
      end

      Models.register("qwen3_5", Model, ModelArgs)
    end
  end
end

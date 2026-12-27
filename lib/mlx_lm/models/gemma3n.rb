# frozen_string_literal: true

require_relative "activations"
require_relative "shared/decoder"

module MlxLm
  module Models
    module Gemma3n
      class TextConfig < BaseModelArgs
        field :model_type, default: "gemma3n_text"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :head_dim
        field :rms_norm_eps, default: 1e-6
        field :vocab_size
        field :num_key_value_heads
        field :num_kv_shared_layers, default: 0
        field :vocab_size_per_layer_input
        field :sliding_window, default: 512
        field :max_position_embeddings, default: 32_768
        field :rope_local_base_freq, default: 10_000.0
        field :rope_theta, default: 1_000_000.0
        field :final_logit_softcapping, default: nil
        field :layer_types, default: nil
        field :activation_sparsity_pattern, default: nil
        field :hidden_size_per_layer_input
        field :altup_num_inputs, default: 4
        field :altup_coef_clip, default: nil
        field :altup_correct_scale, default: true
        field :altup_active_idx, default: 0
        field :laurel_rank, default: 64
        field :rope_scaling, default: nil

        def initialize(**kwargs)
          super
          @head_dim ||= @hidden_size / @num_attention_heads
          @num_key_value_heads ||= @num_attention_heads
          @vocab_size_per_layer_input ||= @vocab_size
          @hidden_size_per_layer_input ||= [@hidden_size / 8, 1].max
          @layer_types ||= Array.new(@num_hidden_layers) do |i|
            (i + 1) % 5 == 0 ? "full_attention" : "sliding_attention"
          end
          unless @layer_types.length == @num_hidden_layers && @num_kv_shared_layers.between?(0, @num_hidden_layers - 1)
            raise ArgumentError, "Invalid Gemma 3n layer or KV sharing configuration"
          end
        end
      end

      class ModelArgs < BaseModelArgs
        field :model_type, default: "gemma3n"
        field :text_config

        def self.from_dict(params)
          return super if params.key?("text_config") || params.key?(:text_config)

          new(model_type: params["model_type"] || params[:model_type] || "gemma3n", text_config: params)
        end
      end

      class RMSNoScale < MLX::NN::Module
        def initialize(eps: 1e-5)
          super()
          @eps = eps
        end

        def call(x)
          MLX::Core.rms_norm(x, nil, @eps)
        end
      end

      class Gemma3nLaurelBlock < MLX::NN::Module
        def initialize(config)
          super()
          self.linear_left = MLX::NN::Linear.new(config.hidden_size, config.laurel_rank, bias: false)
          self.linear_right = MLX::NN::Linear.new(config.laurel_rank, config.hidden_size, bias: false)
          self.post_laurel_norm = MLX::NN::RMSNorm.new(config.hidden_size, eps: config.rms_norm_eps)
        end

        def call(x)
          x + post_laurel_norm.call(linear_right.call(linear_left.call(x)))
        end
      end

      class Gemma3nAttention < Shared::QKNormAttention
        attr_reader :is_sliding, :is_kv_shared_layer

        def initialize(config, layer_idx, is_kv_shared_layer)
          super(config)
          @is_sliding = config.layer_types[layer_idx] == "sliding_attention"
          @is_kv_shared_layer = is_kv_shared_layer
          @scale = 1.0
          self.v_norm = RMSNoScale.new(eps: config.rms_norm_eps)
          base = @is_sliding ? config.rope_local_base_freq : config.rope_theta
          self.rope = MLX::NN::RoPE.new(@head_dim, base: base, traditional: false)
        end

        def call(x, mask: nil, cache: nil, offset: 0)
          b, length, = x.shape
          query = q_norm.call(q_proj.call(x).reshape(b, length, @n_heads, @head_dim))
          if @is_kv_shared_layer && cache
            keys, values = cache.keys_and_values
          else
            keys = k_norm.call(k_proj.call(x).reshape(b, length, @n_kv_heads, @head_dim))
            keys = rope.call(keys.swapaxes(1, 2), offset: offset)
            values = v_norm.call(v_proj.call(x).reshape(b, length, @n_kv_heads, @head_dim)).swapaxes(1, 2)
            keys, values = cache.update_and_fetch(keys, values) if cache
          end
          query = rope.call(query.swapaxes(1, 2), offset: offset)
          out = attend(query, keys, values, mask, cache)
          o_proj.call(out.swapaxes(1, 2).reshape(b, length, -1))
        end
      end

      def self.gelu_topk(inputs, std_multiplier)
        mx = MLX::Core
        mean = inputs.mean(axis: -1, keepdims: true)
        std = inputs.std(axis: -1, keepdims: true)
        cutoff = mean + std * std_multiplier.astype(std.dtype)
        MLX::NN.gelu_approx(mx.maximum(0.0, inputs - cutoff))
      end

      class MLP < Shared::GatedMLP
        def initialize(config, layer_idx = 0)
          width = config.intermediate_size
          width = width[layer_idx] if width.is_a?(Array)
          super(config.hidden_size, width, activation: :gelu_approx)
          sparsity = config.activation_sparsity_pattern&.[](layer_idx) || 0.0
          if sparsity.positive?
            mx = MLX::Core
            @std_multiplier = mx.erfinv(mx.array(2.0 * sparsity - 1.0)) * Math.sqrt(2.0)
          end
        end

        def call(x)
          return super unless @std_multiplier

          activations = Models::Gemma3n.gelu_topk(gate_proj.call(x), @std_multiplier)
          down_proj.call(activations * up_proj.call(x))
        end
      end

      class Gemma3nAltUp < MLX::NN::Module
        def initialize(config)
          super()
          @config = config
          @count = config.altup_num_inputs
          self.correct_output_scale = MLX::Core.zeros([config.hidden_size])
          self.correction_coefs = MLX::NN::Linear.new(@count, @count, bias: false)
          self.prediction_coefs = MLX::NN::Linear.new(@count, @count**2, bias: false)
          self.modality_router = MLX::NN::Linear.new(config.hidden_size, @count, bias: false)
          self.router_norm = MLX::NN::RMSNorm.new(config.hidden_size, eps: config.rms_norm_eps)
        end

        def compute_router_modalities(x)
          mx = MLX::Core
          inputs = router_norm.call(x) * (@config.hidden_size**-1.0)
          mx.tanh(modality_router.call(inputs).astype(mx.float32))
        end

        def predict(x)
          mx = MLX::Core
          modalities = compute_router_modalities(x[@config.altup_active_idx])
          coefs = coefficients(prediction_coefs, modalities)
          coefs = coefs.reshape(*modalities.shape[0...-1], @count, @count).swapaxes(2, 3)
          streams = x.astype(mx.float32)
          updates = mx.matmul(streams.transpose(1, 2, 3, 0), coefs).transpose(3, 0, 1, 2)
          (streams + updates).astype(x.dtype)
        end

        def correct(predictions, activated)
          mx = MLX::Core
          modalities = compute_router_modalities(activated)
          coefs = coefficients(correction_coefs, modalities) + 1.0
          innovation = activated - predictions[@config.altup_active_idx]
          correction = mx.expand_dims(innovation, 0) * mx.expand_dims(coefs.transpose(2, 0, 1), -1)
          (predictions + correction).astype(activated.dtype)
        end

        private

        def coefficients(projection, modalities)
          mx = MLX::Core
          weight = projection.weight.astype(mx.float32)
          clip = @config.altup_coef_clip
          weight = mx.clip(weight, -clip, clip) if clip
          mx.matmul(modalities, weight.T)
        end
      end

      class Gemma3nDecoderLayer < MLX::NN::Module
        attr_reader :is_sliding

        def initialize(config, layer_idx, is_kv_shared_layer)
          super()
          @config = config
          dim, width = config.hidden_size, config.hidden_size_per_layer_input
          self.self_attn = Gemma3nAttention.new(config, layer_idx, is_kv_shared_layer)
          @is_sliding = self_attn.is_sliding
          self.mlp = MLP.new(config, layer_idx)
          self.input_layernorm = MLX::NN::RMSNorm.new(dim, eps: config.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(dim, eps: config.rms_norm_eps)
          self.pre_feedforward_layernorm = MLX::NN::RMSNorm.new(dim, eps: config.rms_norm_eps)
          self.post_feedforward_layernorm = MLX::NN::RMSNorm.new(dim, eps: config.rms_norm_eps)
          self.altup = Gemma3nAltUp.new(config)
          self.laurel = Gemma3nLaurelBlock.new(config)
          self.per_layer_input_gate = MLX::NN::Linear.new(dim, width, bias: false)
          self.per_layer_projection = MLX::NN::Linear.new(width, dim, bias: false)
          self.post_per_layer_input_norm = MLX::NN::RMSNorm.new(dim, eps: config.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil, per_layer_input: nil, offset: 0)
          predictions = altup.predict(x)
          active = predictions[@config.altup_active_idx]
          normed = input_layernorm.call(active)
          attention = self_attn.call(normed, mask: mask, cache: cache, offset: offset)
          h = (active + post_attention_layernorm.call(attention) + laurel.call(normed)) * (2.0**-0.5)
          ffn = mlp.call(pre_feedforward_layernorm.call(h))
          corrected = altup.correct(predictions, h + post_feedforward_layernorm.call(ffn))
          return corrected if @config.altup_num_inputs == 1

          stream = corrected[@config.altup_active_idx]
          stream = stream * altup.correct_output_scale if @config.altup_correct_scale
          gate = MLX::NN.gelu_approx(per_layer_input_gate.call(stream))
          update = post_per_layer_input_norm.call(per_layer_projection.call(gate * per_layer_input))
          MLX::Core.concatenate([corrected[0...1], corrected[1..] + update], 0)
        end
      end

      class LanguageModel < MLX::NN::Module
        attr_reader :config, :first_kv_shared_layer_idx, :layer_idx_to_cache_idx

        def initialize(config)
          super()
          @config = config
          @dim = config.hidden_size
          @width = config.hidden_size_per_layer_input
          @depth = config.num_hidden_layers
          @first_kv_shared_layer_idx = @depth - config.num_kv_shared_layers
          self.embed_tokens = MLX::NN::Embedding.new(config.vocab_size, @dim)
          self.layers = Array.new(@depth) do |i|
            Gemma3nDecoderLayer.new(config, i, i >= @first_kv_shared_layer_idx)
          end
          self.embed_tokens_per_layer = MLX::NN::Embedding.new(config.vocab_size_per_layer_input, @depth * @width)
          self.per_layer_model_projection = MLX::NN::Linear.new(@dim, @depth * @width, bias: false)
          self.per_layer_projection_norm = MLX::NN::RMSNorm.new(@width, eps: config.rms_norm_eps)
          self.altup_projections = Array.new(config.altup_num_inputs - 1) { MLX::NN::Linear.new(@dim, @dim, bias: false) }
          self.altup_unembed_projections = Array.new(config.altup_num_inputs - 1) do
            MLX::NN::Linear.new(@dim, @dim, bias: false)
          end
          self.norm = MLX::NN::RMSNorm.new(@dim, eps: config.rms_norm_eps)
          @owners = config.layer_types.first(@first_kv_shared_layer_idx)
          @layer_idx_to_cache_idx = config.layer_types.each_with_index.map do |type, i|
            next i if i < @first_kv_shared_layer_idx

            @owners.rindex(type) || raise(ArgumentError, "No KV owner for #{type} at layer #{i}")
          end
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs) * Math.sqrt(@dim)
          per_layer = project_per_layer_inputs(h, get_per_layer_inputs(inputs))
          masks = @owners.uniq.to_h do |type|
            window = @config.sliding_window if type == "sliding_attention"
            [type, Models.create_attention_mask(h, cache&.[](@owners.index(type)), window_size: window)]
          end
          h = match_magnitudes(h, altup_projections.map { |projection| projection.call(h) })
          # KV owners advance during this loop. All queries in the same pass
          # use the initial offset, including those from shared layers.
          offset = cache&.first&.offset || 0
          layers.each_with_index do |layer, i|
            h = layer.call(
              h, mask: masks.fetch(@config.layer_types[i]), cache: cache&.[](@layer_idx_to_cache_idx[i]),
              per_layer_input: per_layer[:all, :all, i, :all], offset: offset
            )
          end
          others = altup_unembed_projections.each_with_index.map { |proj, i| proj.call(h[i + 1]) }
          h = match_magnitudes(h[0], others).mean(0)
          out = embed_tokens.as_linear(norm.call(h))
          cap = @config.final_logit_softcapping
          cap ? Activations.softcap(out, cap) : out
        end

        def get_per_layer_inputs(ids)
          mx = MLX::Core
          tokens = mx.where(ids < @config.vocab_size_per_layer_input, ids, mx.zeros_like(ids))
          h = embed_tokens_per_layer.call(tokens) * Math.sqrt(@width)
          h.reshape(*ids.shape, @depth, @width)
        end

        def project_per_layer_inputs(inputs_embeds, per_layer_inputs)
          projection = per_layer_model_projection.call(inputs_embeds) * (@dim**-0.5)
          projection = per_layer_projection_norm.call(projection.reshape(per_layer_inputs.shape))
          (projection + per_layer_inputs) * (2.0**-0.5)
        end

        def make_cache
          @owners.map do |type|
            case type
            when "full_attention" then KVCache.new
            when "sliding_attention" then RotatingKVCache.new(max_size: @config.sliding_window)
            else raise ArgumentError, "Unknown Gemma 3n layer type #{type.inspect}"
            end
          end
        end

        private

        def match_magnitudes(first, others)
          mx = MLX::Core
          head = mx.expand_dims(first, 0)
          return head if others.empty?

          rest = mx.stack(others, 0)
          target = mx.sqrt(first.square.mean(axis: -1, keepdims: true))
          mags = mx.sqrt(rest.square.mean(axis: -1, keepdims: true))
          rest = rest * (target / mx.maximum(mags, mx.finfo(first.dtype).min))
          mx.concatenate([head, rest], 0)
        end
      end

      class Gemma3n < MLX::NN::Module
        def initialize(args)
          super()
          self.language_model = LanguageModel.new(TextConfig.from_dict(args.text_config))
        end

        def call(inputs, **options)
          language_model.call(inputs, **options)
        end

        def make_cache = language_model.make_cache
      end

      class Model < MLX::NN::Module
        MULTIMODAL_MODEL_PREFIXES = %w[model.vision_tower model.audio_tower model.embed_audio model.embed_vision].freeze
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Gemma3n.new(args)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          model.call(inputs, cache: cache, input_embeddings: input_embeddings)
        end

        def sanitize(weights)
          weights.reject do |key, _|
            MULTIMODAL_MODEL_PREFIXES.any? { |prefix| key == prefix || key.start_with?("#{prefix}.") }
          end
        end

        def language_model = model.language_model
        def layers = language_model.layers
        def make_cache = model.make_cache
      end

      Models.register("gemma3n", Model, ModelArgs)
    end
  end
end

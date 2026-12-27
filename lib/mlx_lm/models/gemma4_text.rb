# frozen_string_literal: true

require_relative "activations"
require_relative "base"
require_relative "rope_utils"
require_relative "switch_layers"

module MlxLm
  module Models
    module Gemma4Text
      class ModelArgs < BaseModelArgs
        field :model_type, default: "gemma4_text"
        field :hidden_size, default: 1536
        field :num_hidden_layers, default: 35
        field :intermediate_size, default: 6144
        field :num_attention_heads, default: 8
        field :head_dim, default: 256
        field :global_head_dim, default: 512
        field :global_partial_rotary_factor, default: 0.25
        field :rms_norm_eps, default: 1e-6
        field :vocab_size, default: 262_144
        field :vocab_size_per_layer_input, default: 262_144
        field :num_key_value_heads, default: 1
        field :num_global_key_value_heads, default: nil
        field :num_kv_shared_layers, default: 20
        field :pad_token_id, default: 0
        field :hidden_size_per_layer_input, default: 256
        field :rope_traditional, default: false
        field :partial_rotary_factor, default: 1.0
        field :rope_parameters, default: nil
        field :sliding_window, default: 512
        field :sliding_window_pattern, default: 5
        field :max_position_embeddings, default: 131_072
        field :attention_k_eq_v, default: false
        field :final_logit_softcapping, default: 30.0
        field :use_double_wide_mlp, default: true
        field :enable_moe_block, default: false
        field :num_experts, default: nil
        field :top_k_experts, default: nil
        field :moe_intermediate_size, default: nil
        field :layer_types, default: nil
        field :tie_word_embeddings, default: true

        def initialize(**kwargs)
          super
          @rope_parameters ||= {
            "full_attention" => {
              "partial_rotary_factor" => @global_partial_rotary_factor,
              "rope_theta" => 1_000_000.0, "rope_type" => "proportional",
            },
            "sliding_attention" => {
              "partial_rotary_factor" => @partial_rotary_factor,
              "rope_theta" => 10_000.0, "rope_type" => "default",
            },
          }
          @layer_types ||= Array.new(@num_hidden_layers) do |i|
            (i + 1) % @sliding_window_pattern == 0 ? "full_attention" : "sliding_attention"
          end
          raise ArgumentError, "Expected a layer type for each layer" unless @layer_types.size == @num_hidden_layers
          unless @num_kv_shared_layers.between?(0, @num_hidden_layers - 1)
            raise ArgumentError, "Gemma 4 must have at least one layer with its own KV projections"
          end
        end

        def first_shared_layer = @num_hidden_layers - @num_kv_shared_layers
      end

      class GeGLU < MLX::NN::Module
        def call(x, gate)
          MLX::NN.gelu_approx(gate) * x
        end
      end

      class MLP < MLX::NN::Module
        def initialize(args, index)
          super()
          width = args.intermediate_size
          width *= 2 if args.use_double_wide_mlp && index >= args.first_shared_layer
          self.gate_proj = MLX::NN::Linear.new(args.hidden_size, width, bias: false)
          self.up_proj = MLX::NN::Linear.new(args.hidden_size, width, bias: false)
          self.down_proj = MLX::NN::Linear.new(width, args.hidden_size, bias: false)
        end

        def call(x)
          down_proj.call(MLX::NN.gelu_approx(gate_proj.call(x)) * up_proj.call(x))
        end
      end

      class Router < MLX::NN::Module
        def initialize(args)
          super()
          @eps, @top_k, @root_size = args.rms_norm_eps, args.top_k_experts, args.hidden_size**-0.5
          self.proj = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.scale = MLX::Core.ones([args.hidden_size])
          self.per_expert_scale = MLX::Core.ones([args.num_experts])
        end

        def call(x)
          mx = MLX::Core
          scores = proj.call(mx.rms_norm(x, scale * @root_size, @eps))
          indices = mx.stop_gradient(mx.argpartition(scores, -@top_k, -1)[:ellipsis, -@top_k..])
          weights = mx.softmax(mx.take_along_axis(scores, indices, -1), axis: -1)
          [indices, weights * mx.take(per_expert_scale, indices, 0)]
        end
      end

      class Experts < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_glu = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts, activation: GeGLU.new
          )
        end

        def call(x, indices, weights)
          MLX::Core.sum(MLX::Core.expand_dims(weights, -1) * switch_glu.call(x, indices), -2)
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args, index)
          super()
          @index, @eps, @heads = index, args.rms_norm_eps, args.num_attention_heads
          kind = args.layer_types[index]
          full = kind == "full_attention"
          @has_kv = index < args.first_shared_layer
          @same_kv = args.attention_k_eq_v && full
          @kv_heads = (@same_kv && args.num_global_key_value_heads) || args.num_key_value_heads
          @dim = (full && args.global_head_dim) || args.head_dim
          hidden = args.hidden_size
          self.q_proj = MLX::NN::Linear.new(hidden, @heads * @dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@heads * @dim, hidden, bias: false)
          self.q_norm = MLX::NN::RMSNorm.new(@dim, eps: @eps)
          if @has_kv
            self.k_proj = MLX::NN::Linear.new(hidden, @kv_heads * @dim, bias: false)
            self.v_proj = MLX::NN::Linear.new(hidden, @kv_heads * @dim, bias: false) unless @same_kv
            self.k_norm = MLX::NN::RMSNorm.new(@dim, eps: @eps)
          end
          params = args.rope_parameters.fetch(kind, {})
          self.rope = Models.initialize_rope(
            @dim, params.fetch("rope_theta", 10_000.0), args.rope_traditional, params,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil, shared_kv: nil, offset: nil)
          b, l, = x.shape
          queries = q_norm.call(q_proj.call(x).reshape(b, l, @heads, @dim))
          if shared_kv
            keys, values = shared_kv
          else
            raise ArgumentError, "Missing shared KV for layer #{@index}" unless @has_kv

            offset = cache&.offset || 0
            keys = k_proj.call(x).reshape(b, l, @kv_heads, @dim)
            values = @same_kv ? keys : v_proj.call(x).reshape(b, l, @kv_heads, @dim)
            keys = rope.call(k_norm.call(keys).swapaxes(1, 2), offset: offset)
            values = MLX::Core.rms_norm(values, nil, @eps).swapaxes(1, 2)
            keys, values = cache.update_and_fetch(keys, values) if cache
          end
          queries = rope.call(queries.swapaxes(1, 2), offset: offset)
          result = Models.scaled_dot_product_attention(queries, keys, values, cache: cache, scale: 1.0, mask: mask)
          [o_proj.call(result.swapaxes(1, 2).reshape(b, l, -1)), [keys, values], offset]
        end
      end

      class DecoderLayer < MLX::NN::Module
        def initialize(args, index)
          super()
          dim = args.hidden_size
          norm = -> { MLX::NN::RMSNorm.new(dim, eps: args.rms_norm_eps) }
          self.self_attn = Attention.new(args, index)
          self.mlp = MLP.new(args, index)
          self.input_layernorm = norm.call
          self.post_attention_layernorm = norm.call
          self.pre_feedforward_layernorm = norm.call
          self.post_feedforward_layernorm = norm.call
          if args.enable_moe_block
            self.router = Router.new(args)
            self.experts = Experts.new(args)
            self.post_feedforward_layernorm_1 = norm.call
            self.post_feedforward_layernorm_2 = norm.call
            self.pre_feedforward_layernorm_2 = norm.call
          end
          width = args.hidden_size_per_layer_input
          if width&.positive?
            self.per_layer_input_gate = MLX::NN::Linear.new(dim, width, bias: false)
            self.per_layer_projection = MLX::NN::Linear.new(width, dim, bias: false)
            self.post_per_layer_input_norm = norm.call
          end
          self.layer_scalar = MLX::Core.ones([1])
        end

        def call(x, per_layer_input: nil, **options)
          attn, kvs, offset = self_attn.call(input_layernorm.call(x), **options)
          h = x + post_attention_layernorm.call(attn)
          dense = mlp.call(pre_feedforward_layernorm.call(h))
          if self["router"]
            sparse = experts.call(pre_feedforward_layernorm_2.call(h), *router.call(h))
            dense = post_feedforward_layernorm_1.call(dense) + post_feedforward_layernorm_2.call(sparse)
          end
          h = h + post_feedforward_layernorm.call(dense)
          if per_layer_input && self["per_layer_input_gate"]
            gate = MLX::NN.gelu_approx(per_layer_input_gate.call(h)) * per_layer_input
            h = h + post_per_layer_input_norm.call(per_layer_projection.call(gate))
          end
          [h * layer_scalar, kvs, offset]
        end
      end

      class Gemma4TextModel < MLX::NN::Module
        attr_reader :previous_kvs

        def initialize(args)
          super()
          @args = args
          dim, depth = args.hidden_size, args.num_hidden_layers
          @embed_scale, @width = Math.sqrt(dim), args.hidden_size_per_layer_input
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, dim)
          self.layers = Array.new(depth) { |index| DecoderLayer.new(args, index) }
          self.norm = MLX::NN::RMSNorm.new(dim, eps: args.rms_norm_eps)
          if @width&.positive?
            self.embed_tokens_per_layer = MLX::NN::Embedding.new(args.vocab_size_per_layer_input, depth * @width)
            self.per_layer_model_projection = MLX::NN::Linear.new(dim, depth * @width, bias: false)
            self.per_layer_projection_norm = MLX::NN::RMSNorm.new(@width, eps: args.rms_norm_eps)
          end

          # Shared layers use the most recent unshared layer of the same attention type.
          sources = {}
          @previous_kvs = args.layer_types.each_with_index.map do |kind, i|
            sources[kind] = i if i < args.first_shared_layer
            sources.fetch(kind) { raise ArgumentError, "No KV source for #{kind} at layer #{i}" }
          end
        end

        def call(inputs = nil, cache: nil, input_embeddings: nil, per_layer_inputs: nil)
          input_embeddings ||= embed_tokens.call(inputs)
          h = input_embeddings * @embed_scale
          if @width&.positive?
            per_layer_inputs ||= get_per_layer_inputs(inputs, input_embeddings)
            per_layer_inputs = project_per_layer_inputs(h, per_layer_inputs)
          end

          # Capture every mask before updating the first cache of its type.
          masks = {}
          @args.layer_types.each_with_index do |kind, i|
            next if masks.key?(kind)
            window = @args.sliding_window if kind == "sliding_attention"
            masks[kind] = Models.create_attention_mask(h, cache&.[](i), window_size: window)
          end

          intermediates = Array.new(layers.length)
          layers.each_with_index do |layer, i|
            source = @previous_kvs[i]
            kvs, offset = intermediates[source]
            h, kvs, offset = layer.call(
              h, mask: masks[@args.layer_types[i]], cache: cache&.[](source), shared_kv: kvs, offset: offset,
              per_layer_input: per_layer_inputs&.[](:all, :all, i, :all)
            )
            intermediates[i] = [kvs, offset]
          end
          norm.call(h)
        end

        def get_per_layer_inputs(ids, input_embeddings = nil)
          mx = MLX::Core
          unless ids
            raise ArgumentError, "Missing token ids and embeddings" unless input_embeddings

            # Match embedding vectors by squared Euclidean distance.
            table = embed_tokens.weight
            if embed_tokens.respond_to?(:scales)
              table = mx.dequantize(table, embed_tokens.scales, embed_tokens["biases"],
                                    group_size: embed_tokens.group_size, bits: embed_tokens.bits,
                                    mode: embed_tokens.mode)
            end
            distances = mx.sum(mx.square(table), -1) + mx.sum(mx.square(input_embeddings), axis: -1, keepdims: true)
            distances = distances - embed_tokens.as_linear(input_embeddings) * 2
            ids = mx.stop_gradient(mx.argmin(distances, axis: -1))
          end
          features = embed_tokens_per_layer.call(ids) * Math.sqrt(@width)
          mx.unflatten(features, -1, [layers.length, @width])
        end

        def project_per_layer_inputs(h, inputs = nil)
          projection = per_layer_model_projection.call(h) / @embed_scale
          projection = per_layer_projection_norm.call(MLX::Core.unflatten(projection, -1, [layers.length, @width]))
          inputs ? (projection + inputs) * (2.0**-0.5) : projection
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Gemma4TextModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs = nil, **options)
          h = model.call(inputs, **options)
          out = @args.tie_word_embeddings ? model.embed_tokens.as_linear(h) : lm_head.call(h)
          cap = @args.final_logit_softcapping
          cap ? Activations.softcap(out, cap) : out
        end

        def sanitize(weights)
          weights.each_with_object({}) do |(name, value), result|
            next if name.match?(/self_attn\.rotary_emb|(?:input|output)_(?:min|max)/)

            layer = name[/layers\.(\d+)\.self_attn\.(?:k_proj|v_proj|k_norm)/, 1]
            next if layer && layer.to_i >= @args.first_shared_layer

            if name.end_with?(".experts.gate_up_proj")
              prefix = name.delete_suffix(".gate_up_proj")
              gate, up = MLX::Core.split(value, 2, -2)
              result["#{prefix}.switch_glu.gate_proj.weight"] = MLX::Core.contiguous(gate)
              result["#{prefix}.switch_glu.up_proj.weight"] = MLX::Core.contiguous(up)
            elsif name.end_with?(".experts.down_proj")
              result[name.delete_suffix(".down_proj") + ".switch_glu.down_proj.weight"] = value
            else
              result[name] = value
            end
          end
        end

        def quant_predicate
          ->(path, _) { path.end_with?("router.proj") ? {group_size: 64, bits: 8} : true }
        end

        def layers = model.layers
        def head_dim = @args.head_dim
        def n_kv_heads = @args.num_key_value_heads

        def make_cache
          @args.layer_types.first(@args.first_shared_layer).map do |kind|
            kind == "full_attention" ? KVCache.new : RotatingKVCache.new(max_size: @args.sliding_window)
          end
        end
      end

      Models.register("gemma4_text", Model, ModelArgs)
    end
  end
end

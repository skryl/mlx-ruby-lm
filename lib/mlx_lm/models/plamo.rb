require_relative "shared/projections"

module MlxLm
  module Models
    module Plamo
      class ModelArgs < BaseModelArgs
        field :model_type, default: "plamo"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :rms_norm_eps
        field :vocab_size
        field :n_shared_head, default: 8
        field :rope_theta, default: 10_000.0
        field :rope_traditional, default: false
      end

      class Attention < MLX::NN::Module
        def initialize(config)
          super()
          @config = config
          @hidden_size = config.hidden_size
          @q_num_heads = config.num_attention_heads
          @head_dim = @hidden_size / @q_num_heads
          @qk_dim = @head_dim
          @v_dim = @head_dim
          @k_num_heads = (@q_num_heads.to_f / config.n_shared_head).ceil
          @v_num_heads = @k_num_heads
          @scale = @head_dim**(-0.5)

          self.q_proj = MLX::NN::Linear.new(@hidden_size, @q_num_heads * @qk_dim, bias: false)
          self.k_proj = MLX::NN::Linear.new(@hidden_size, @k_num_heads * @qk_dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(@hidden_size, @v_num_heads * @v_dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@q_num_heads * @v_dim, @hidden_size, bias: false)
          self.rotary_emb = MLX::NN::RoPE.new(
            @head_dim,
            traditional: config.rope_traditional,
            base: config.rope_theta,
            scale: 1.0
          )
        end

        def call(hidden_states, attention_mask: nil, cache: nil)
          mx = MLX::Core
          bsz, q_len, _d = hidden_states.shape

          queries = q_proj.call(hidden_states)
          keys = k_proj.call(hidden_states)
          values = v_proj.call(hidden_states)

          queries = queries.reshape([bsz, q_len, @q_num_heads, @qk_dim]).transpose([0, 2, 1, 3])
          keys = keys.reshape([bsz, q_len, @k_num_heads, @qk_dim]).transpose([0, 2, 1, 3])
          values = values.reshape([bsz, q_len, @v_num_heads, @v_dim]).transpose([0, 2, 1, 3])

          if cache
            queries = rotary_emb.call(queries, offset: cache.offset)
            keys = rotary_emb.call(keys, offset: cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
          else
            queries = rotary_emb.call(queries)
            keys = rotary_emb.call(keys)
          end

          tile = ->(x) { mx.tile(x, [1, @config.n_shared_head, 1, 1]) }
          keys, values = [keys, values].map { |x| x.is_a?(Array) ? x.map(&tile) : tile.call(x) }
          output = Models.scaled_dot_product_attention(
            queries, keys, values, cache: cache, scale: @scale, mask: attention_mask
          )
          output = output.transpose([0, 2, 1, 3]).reshape([bsz, q_len, @q_num_heads * @v_dim])
          o_proj.call(output)
        end
      end

      class MLP < MLX::NN::Module
        include Shared::LayerReaders::GatedMLP

        def initialize(config)
          super()
          self.gate_proj = MLX::NN::Linear.new(config.hidden_size, config.intermediate_size, bias: false)
          self.up_proj = MLX::NN::Linear.new(config.hidden_size, config.intermediate_size, bias: false)
          self.down_proj = MLX::NN::Linear.new(config.intermediate_size, config.hidden_size, bias: false)
        end

        def call(x)
          Shared::Projections.gated_mlp(x, gate_proj, up_proj, down_proj)
        end
      end

      class DecoderLayer < MLX::NN::Module
        def initialize(config)
          super()
          self.self_attn = Attention.new(config)
          self.mlp = MLP.new(config)
          self.norm = MLX::NN::RMSNorm.new(config.hidden_size, eps: config.rms_norm_eps)
        end

        def call(hidden_states, attention_mask: nil, cache: nil)
          residual = hidden_states
          hidden_states = norm.call(hidden_states)

          hidden_states_sa = self_attn.call(
            hidden_states,
            attention_mask: attention_mask,
            cache: cache
          )
          hidden_states_mlp = mlp.call(hidden_states)

          residual + hidden_states_sa + hidden_states_mlp
        end
      end

      class PlamoDecoder < MLX::NN::Module
        def initialize(config)
          super()
          self.layers = Array.new(config.num_hidden_layers) { DecoderLayer.new(config) }
        end
      end

      class PlamoModel < MLX::NN::Module
        def initialize(config)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(config.vocab_size, config.hidden_size)
          self.layers = PlamoDecoder.new(config)
          self.norm = MLX::NN::RMSNorm.new(config.hidden_size, eps: config.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          layer_cache = cache || [nil] * layers.layers.length
          mask = Models.create_attention_mask(h, layer_cache[0])

          layers.layers.each_with_index do |layer, i|
            h = layer.call(h, attention_mask: mask, cache: layer_cache[i])
          end

          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = PlamoModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false)
        end

        def call(inputs, cache: nil)
          out = model.call(inputs, cache: cache)
          lm_head.call(out)
        end

        def sanitize(weights)
          cleaned = weights.reject { |k, _| k.include?("self_attn.rotary_emb.inv_freq") }
          cleaned.transform_keys { |key| key.sub(/\Amodel\.layers\.(?=\d+\.)/, "model.layers.layers.") }
        end

        def layers
          model.layers.layers
        end
      end

      Models.register("plamo", Model, ModelArgs)
    end
  end
end

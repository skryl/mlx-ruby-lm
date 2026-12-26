# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/experts"
require_relative "shared/distributed"
require_relative "shared/causal_conv"
require_relative "gated_delta"
require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module Qwen3Next
      class ModelArgs < BaseModelArgs
        field :model_type, default: "qwen3_next"
        field :hidden_size
        field :num_hidden_layers
        field :intermediate_size
        field :num_attention_heads
        field :linear_num_value_heads
        field :linear_num_key_heads
        field :linear_key_head_dim
        field :linear_value_head_dim
        field :linear_conv_kernel_dim
        field :num_experts
        field :num_experts_per_tok
        field :decoder_sparse_step, default: 1
        field :shared_expert_intermediate_size
        field :mlp_only_layers, default: []
        field :moe_intermediate_size
        field :rms_norm_eps
        field :vocab_size
        field :num_key_value_heads
        field :rope_theta
        field :partial_rotary_factor
        field :max_position_embeddings
        field :head_dim
        field :norm_topk_prob, default: false
        field :tie_word_embeddings, default: false
        field :attention_bias, default: false
        field :rope_scaling, default: nil
        field :full_attention_interval, default: 4

        def initialize(**kwargs)
          super
          @num_key_value_heads ||= @linear_num_key_heads || @num_attention_heads
          @head_dim ||= @hidden_size / @num_attention_heads if @hidden_size && @num_attention_heads
        end

        # Compatibility accessors for earlier Ruby configs.
        alias moe_shared_expert_intermediate_size shared_expert_intermediate_size
        def num_shared_experts = 1

        def first_k_dense_replace
          count = 0
          count += 1 while @mlp_only_layers.include?(count)
          count
        end
      end

      class Qwen3NextRMSNormGated < MLX::NN::RMSNorm
        def call(hidden_states, gate = nil)
          x = super(hidden_states)
          gate ? Activations.precise_swiglu(hidden_states, gate, x) : x.astype(hidden_states.dtype)
        end
      end

      class Qwen3NextAttention < MLX::NN::Module
        attr_reader :num_attention_heads, :num_key_value_heads, :head_dim

        def initialize(args)
          super()
          @num_attention_heads = args.num_attention_heads
          @num_key_value_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          dim = args.hidden_size
          heads = @num_attention_heads * @head_dim
          kv = @num_key_value_heads * @head_dim
          self.q_proj = MLX::NN::Linear.new(dim, 2 * heads, bias: args.attention_bias)
          self.k_proj = MLX::NN::Linear.new(dim, kv, bias: args.attention_bias)
          self.v_proj = MLX::NN::Linear.new(dim, kv, bias: args.attention_bias)
          self.o_proj = MLX::NN::Linear.new(heads, dim, bias: args.attention_bias)
          self.q_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.k_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.rope = Models.initialize_rope(
            (@head_dim * args.partial_rotary_factor).to_i, args.rope_theta, false,
            args.rope_scaling, max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          # The gate is interleaved with the query within each attention head.
          q, gate = mx.split(q_proj.call(x).reshape(batch, length, @num_attention_heads, -1), 2, -1)
          q = q_norm.call(q).swapaxes(1, 2)
          k = k_norm.call(k_proj.call(x).reshape(batch, length, @num_key_value_heads, @head_dim)).swapaxes(1, 2)
          v = v_proj.call(x).reshape(batch, length, @num_key_value_heads, @head_dim).swapaxes(1, 2)
          offset = cache&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          o_proj.call((out.swapaxes(1, 2) * mx.sigmoid(gate)).reshape(batch, length, -1))
        end

        def shard(group)
          self.q_proj = MLX::NN.shard_linear(q_proj, "all-to-sharded", group: group)
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          %i[k_proj v_proj].each do |name|
            if group.size > @num_key_value_heads
              # Replicate a KV head across the ranks that share it.
              repeat = lambda do |weight|
                shape = weight.shape.drop(1)
                grouped = weight.reshape(@num_key_value_heads, -1, *shape)
                MLX::Core.repeat(grouped, group.size / @num_key_value_heads, 0).reshape(-1, *shape)
              end
              self[name].update(MLX::Utils.tree_map(repeat, self[name].parameters))
            end
            self[name] = MLX::NN.shard_linear(self[name], "all-to-sharded", group: group)
          end
          @num_attention_heads /= group.size
          @num_key_value_heads = [1, @num_key_value_heads / group.size].max
        end
      end

      class Qwen3NextMLP < Shared::GatedMLP
        def shard(group)
          Shared.shard_mlp(self, group)
        end
      end

      class Qwen3NextGatedDeltaNet < MLX::NN::Module
        attr_reader :num_v_heads, :num_k_heads, :head_k_dim, :head_v_dim, :key_dim, :value_dim,
                    :conv_dim, :conv_kernel_size, :hidden_size
        attr_accessor :sharding_group

        def initialize(config)
          super()
          mx = MLX::Core
          @hidden_size = config.hidden_size
          @num_v_heads = config.linear_num_value_heads
          @num_k_heads = config.linear_num_key_heads
          @head_k_dim = config.linear_key_head_dim
          @head_v_dim = config.linear_value_head_dim
          @key_dim = @head_k_dim * @num_k_heads
          @value_dim = @head_v_dim * @num_v_heads
          unless @num_k_heads.positive? && (@num_v_heads % @num_k_heads).zero?
            raise ArgumentError, "num_v_heads (#{@num_v_heads}) must be divisible by num_k_heads (#{@num_k_heads})"
          end
          @conv_kernel_size = config.linear_conv_kernel_dim
          @conv_dim = 2 * @key_dim + @value_dim
          self.conv1d = Shared.depthwise_conv(@conv_dim, @conv_kernel_size)
          build_projections
          self.dt_bias = mx.ones([@num_v_heads])
          self.A_log = mx.log(mx.uniform([@num_v_heads], 0.0, 16.0))
          self.norm = Qwen3NextRMSNormGated.new(@head_v_dim, eps: config.rms_norm_eps)
          self.out_proj = MLX::NN::Linear.new(@value_dim, @hidden_size, bias: false)
        end

        # Qwen3 Next packs the value heads belonging to each key head between
        # adjacent Q/K pairs. Qwen3.5 instead stores four independent projections.
        def fix_query_key_value_ordering(mixed_qkvz, mixed_ba)
          mx = MLX::Core
          batch, length, = mixed_qkvz.shape
          group = @num_v_heads / @num_k_heads
          mixed_qkvz = mixed_qkvz.reshape(batch, length, @num_k_heads, -1)
          mixed_ba = mixed_ba.reshape(batch, length, @num_k_heads, -1)
          offsets = [@head_k_dim, 2 * @head_k_dim, 2 * @head_k_dim + group * @head_v_dim]
          q, k, v, z = mx.split(mixed_qkvz, offsets, -1)
          b, a = mx.split(mixed_ba, [group], -1)
          [q, k, v.reshape(batch, length, -1, @head_v_dim), z.reshape(batch, length, -1, @head_v_dim),
           b.reshape(batch, length, @num_v_heads), a.reshape(batch, length, @num_v_heads)]
        end

        def call(inputs, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = inputs.shape
          inputs = MLX::NN.sum_gradients(@sharding_group).call(inputs) if @sharding_group
          qkv, z, b, a = project(inputs)
          conv = MLX::NN.silu(Shared.causal_conv(qkv, conv1d, cache, 0, mask: mask))
          q, k, v = mx.split(conv, [@key_dim, 2 * @key_dim], -1)
          q = q.reshape(batch, length, @num_k_heads, @head_k_dim)
          k = k.reshape(batch, length, @num_k_heads, @head_k_dim)
          v = v.reshape(batch, length, @num_v_heads, @head_v_dim)
          q, k = GatedDelta.normalize_qk(q, k, inv_scale: @head_k_dim**-0.5, eps: 1e-6)
          out, state = GatedDelta.gated_delta_update(
            q, k, v, a, b, self.A_log, dt_bias, cache&.[](1), mask, use_kernel: !training
          )
          if cache
            cache[1] = state
            cache.advance(length)
          end
          out = out_proj.call(norm.call(out, z).reshape(batch, length, -1))
          @sharding_group ? mx.all_sum(out, group: @sharding_group) : out
        end

        private

        def build_projections
          self.in_proj_qkvz = MLX::NN::Linear.new(@hidden_size, @conv_dim + @value_dim, bias: false)
          self.in_proj_ba = MLX::NN::Linear.new(@hidden_size, 2 * @num_v_heads, bias: false)
        end

        def project(inputs)
          batch, length, = inputs.shape
          q, k, v, z, b, a = fix_query_key_value_ordering(in_proj_qkvz.call(inputs), in_proj_ba.call(inputs))
          qkv = MLX::Core.concatenate([q, k, v].map { |t| t.reshape(batch, length, -1) }, -1)
          [qkv, z, b, a]
        end
      end

      class Qwen3NextSparseMoeBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          @norm_topk_prob = args.norm_topk_prob
          dim = args.hidden_size
          self.gate = MLX::NN::Linear.new(dim, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(dim, args.moe_intermediate_size, args.num_experts)
          self.shared_expert = Qwen3NextMLP.new(dim, args.shared_expert_intermediate_size)
          self.shared_expert_gate = MLX::NN::Linear.new(dim, 1, bias: false)
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          gates = mx.softmax(gate.call(x), -1, precise: true)
          indices = mx.stop_gradient(mx.argpartition(gates, -@top_k, -1)[:ellipsis, -@top_k..])
          scores = mx.take_along_axis(gates, indices, -1)
          scores = scores / scores.sum(axis: -1, keepdims: true) if @norm_topk_prob
          y = (switch_mlp.call(x, indices) * mx.expand_dims(scores, -1)).sum(-2)
          out = y + mx.sigmoid(shared_expert_gate.call(x)) * shared_expert.call(x)
          @sharding_group ? mx.all_sum(out, group: @sharding_group) : out
        end

        def shard(group)
          @sharding_group = group
          Shared.shard_mlp(shared_expert, group, in_place: true)
          Shared.shard_mlp(switch_mlp, group, in_place: true)
        end
      end

      class Qwen3NextDecoderLayer < Shared::PreNormBlock
        attr_reader :is_linear

        def initialize(args, layer_idx, linear_class: Qwen3NextGatedDeltaNet)
          @is_linear = (layer_idx + 1) % args.full_attention_interval != 0
          attention = @is_linear ? linear_class.new(args) : Qwen3NextAttention.new(args)
          mlp = if expert_layer?(args, layer_idx)
            Qwen3NextSparseMoeBlock.new(args)
          else
            Qwen3NextMLP.new(args.hidden_size, args.intermediate_size)
          end
          super(args, attention, mlp, attention_name: @is_linear ? :linear_attn : :self_attn)
        end

        private

        def expert_layer?(args, layer_idx)
          args.num_experts.positive? && !args.mlp_only_layers.include?(layer_idx) &&
            ((layer_idx + 1) % args.decoder_sparse_step).zero?
        end
      end

      class Qwen3NextModel < MLX::NN::Module
        include Shared::Pipeline
        attr_reader :ssm_idx, :fa_idx

        def initialize(args, layer_class: Qwen3NextDecoderLayer)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| layer_class.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          set_cache_indices
        end

        def pipeline(group, split: nil)
          super
          set_cache_indices
          self
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          fa_mask = Models.create_attention_mask(h, cache&.[](@fa_idx)) if @fa_idx
          ssm_mask = Models.create_ssm_mask(h, cache&.[](@ssm_idx)) if @ssm_idx
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, i|
            h = layer.call(h, mask: layer.is_linear ? ssm_mask : fa_mask, cache: cache&.[](i))
          end
          norm.call(send_hidden(h, cache&.last))
        end

        private

        def set_cache_indices
          @ssm_idx = pipeline_layers.index(&:is_linear)
          @fa_idx = pipeline_layers.index { |layer| !layer.is_linear }
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args, :model_type
        attr_accessor :sharding_group

        def initialize(args, decoder: Qwen3NextModel)
          super()
          @args = args
          @model_type = args.model_type
          self.model = decoder.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          return model.embed_tokens.as_linear(out) if args.tie_word_embeddings

          logits = lm_head.call(out)
          @sharding_group ? Models.gather_last_axis(logits, @sharding_group) : logits
        end

        def layers
          model.pipeline_layers
        end

        def make_cache
          layers.map { |layer| layer.is_linear ? ArraysCache.new(2) : KVCache.new }
        end

        def sanitize(weights)
          moe_layers = weights.keys.filter_map { |key| key[/\Amodel\.layers\.(\d+)\.mlp\.experts\.0\.up_proj\.weight\z/, 1] }
          return weights if moe_layers.empty?

          result = weights.reject { |key, _| key.include?("mtp.") }
          result.delete("lm_head.weight") if args.tie_word_embeddings
          moe_layers.each do |layer|
            Shared::Experts.stack!(result, "model.layers.#{layer}.mlp", args.num_experts)
          end
          normalize_checkpoint!(result, shift_norms: true)
        end

        def quant_predicate
          lambda do |path, _|
            next({group_size: 64, bits: 8}) if path.end_with?("mlp.gate", "shared_expert_gate")

            true
          end
        end

        private

        NORM_SUFFIXES = %w[
          .input_layernorm.weight .post_attention_layernorm.weight model.norm.weight
          .q_norm.weight .k_norm.weight
        ].freeze

        def normalize_checkpoint!(weights, shift_norms:)
          weights.each do |key, value|
            if key.include?("conv1d.weight") && value.shape[-1] != 1
              weights[key] = value.swapaxes(1, 2)
            elsif shift_norms && value.ndim == 1 && key.end_with?(*NORM_SUFFIXES)
              weights[key] = value + 1.0
            end
          end
          weights
        end
      end

      Models.register("qwen3_next", Model, ModelArgs)
    end
  end
end

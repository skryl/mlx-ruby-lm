# frozen_string_literal: true

require_relative "shared/bailing"
require_relative "shared/distributed"

module MlxLm
  module Models
    module BailingHybrid
      class ModelArgs < BaseModelArgs
        field :model_type, default: "bailing_hybrid"
        field :hidden_size
        field :intermediate_size
        field :moe_intermediate_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :num_experts
        field :num_experts_per_tok
        field :num_shared_experts
        field :n_group
        field :topk_group
        field :first_k_dense_replace
        field :layer_group_size
        field :group_norm_size
        field :vocab_size
        field :rms_norm_eps
        field :rope_theta
        field :max_position_embeddings
        field :routed_scaling_factor
        field :head_dim
        field :kv_lora_rank
        field :qk_rope_head_dim
        field :qk_nope_head_dim
        field :v_head_dim
        field :q_lora_rank, default: nil
        field :moe_shared_expert_intermediate_size, default: nil
        field :rope_interleave, default: true
        field :partial_rotary_factor, default: 0.5
        field :rope_scaling, default: nil
        field :use_qkv_bias, default: false
        field :use_bias, default: false
        field :use_qk_norm, default: true
        field :score_function, default: "sigmoid"
        field :norm_topk_prob, default: true
        field :moe_router_enable_expert_bias, default: true
        field :tie_word_embeddings, default: false
        field :num_nextn_predict_layers, default: 0

        def initialize(**kwargs)
          super
          @head_dim ||= @hidden_size / @num_attention_heads
          dims = (@head_dim * @partial_rotary_factor).to_i
          unless dims.between?(1, @head_dim) && dims.even?
            raise ArgumentError, "Invalid rotary dimension #{dims} with head_dim=#{@head_dim}"
          end
        end
      end

      # h(t) = exp(g) * h(t-1) + k(t)^T v(t). Count only valid positions
      # so that neither the state nor its decay advances on padding.
      def self.recurrent_gla(q, k, v, g, scale:, h: nil, mask: nil, chunk: 128)
        mx = MLX::Core
        batch, heads, length, keys = q.shape
        values = v.shape[-1]
        dtype = q.dtype
        if length == 1
          h ||= mx.zeros([batch, heads, keys, values], mx.float32)
          decay = mx.exp(g).reshape(1, heads, 1, 1).astype(h.dtype)
          state = h * decay + mx.matmul(k.swapaxes(-1, -2), v)
          output = mx.matmul(q * scale, state).astype(dtype)
          return [output, state] unless mask

          keep = mask.reshape(batch, 1, 1, 1)
          return [mx.where(keep, output, 0), mx.where(keep, state, h)]
        end

        # Center the exponent within each chunk to keep both factors finite
        # in float32. The lower triangle gives the within-chunk contribution.
        size = [chunk, length, 128].min
        # An initial, unpadded chunk has no cross-chunk contribution.
        # Scale q and k around the midpoint just like the grouped path.
        if h.nil? && !mask && size == length
          center = 0.5 * length
          positions = mx.arange(1, length + 1, 1, mx.float32) - center
          slopes = g.reshape(1, heads, 1, 1)
          exponent = slopes * positions.reshape(1, 1, length, 1)
          q = q * (mx.exp(exponent) * scale)
          kt = (k * mx.exp(-exponent)).swapaxes(-1, -2)
          v = v.astype(mx.float32)
          out = mx.matmul(mx.tril(mx.matmul(q, kt)), v)
          return [out.astype(dtype), mx.matmul(kt, v) * mx.exp(slopes * center)]
        end

        h ||= mx.zeros([batch, heads, keys, values], mx.float32)
        count = (length + size - 1) / size
        pad = count * size - length
        valid = if mask
          mx.pad(mask.astype(mx.float32), [[0, 0], [0, pad]])
        else
          (mx.arange(count * size) < length).astype(mx.float32).reshape(1, -1)
        end
        q, k, v = [q, k, v].map do |part|
          part = mx.pad(part, [[0, 0], [0, 0], [0, pad], [0, 0]]) if pad.positive?
          part.reshape(batch, heads, count, size, -1)
        end
        v = v.astype(mx.float32)
        valid = valid.reshape(-1, 1, count, size)
        ranks = mx.cumsum(valid, axis: -1)
        total = ranks[:ellipsis, -1..]
        slopes = g.reshape(1, heads, 1, 1)
        center = 0.5 * size
        exponent = slopes * (ranks - center)
        q = q * mx.expand_dims(mx.exp(exponent) * scale * valid, -1)
        k = k * mx.expand_dims(mx.exp(-exponent) * valid, -1)
        kt = k.swapaxes(-1, -2)
        intra = mx.matmul(mx.tril(mx.matmul(q, kt)), v)
        carry = mx.matmul(kt, v)
        decay = mx.expand_dims(mx.exp(slopes * (total - center)), -1)
        state_decay = mx.expand_dims(mx.exp(slopes * total), -1)
        cross = Array.new(count) do |i|
          out = mx.matmul(q[:all, :all, i], h)
          h = state_decay[:all, :all, i] * h + carry[:all, :all, i] * decay[:all, :all, i]
          out
        end
        cross_scale = mx.exp(g * center).reshape(1, heads, 1, 1, 1)
        output = (intra + mx.stack(cross, 2) * cross_scale).astype(dtype)
        [output.reshape(batch, heads, -1, values)[:all, :all, 0...length], h]
      end

      class GroupRMSNorm < MLX::NN::Module
        def initialize(dims, eps: 1e-5, groups: 1)
          super()
          @groups = groups
          @eps = eps
          self.weight = MLX::Core.ones([dims])
        end

        def call(x)
          grouped = x.reshape(*x.shape[0...-1], @groups, -1)
          weight * MLX::Core.rms_norm(grouped, nil, @eps).reshape(x.shape)
        end
      end

      class MLP < Shared::GatedMLP
        def initialize(args, intermediate_size: nil)
          super(args.hidden_size, intermediate_size || args.intermediate_size, bias: args.use_bias)
        end
      end

      class MultiLatentAttention < Shared::LatentAttention
        def initialize(args)
          super(args, eps: args.rms_norm_eps, bias: args.use_qkv_bias, output: :dense,
                scaling: args.rope_scaling, traditional: args.rope_interleave)
        end
      end

      class LinearAttention < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          @heads = args.num_attention_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          dim = args.hidden_size
          size = @heads * @head_dim
          self.query_key_value = MLX::NN::Linear.new(dim, 3 * size, bias: args.use_qkv_bias)
          self.dense = MLX::NN::Linear.new(size, dim, bias: args.use_bias)
          self.g_proj = MLX::NN::Linear.new(dim, size, bias: false)
          self.g_norm = GroupRMSNorm.new(size, eps: args.rms_norm_eps, groups: args.group_norm_size)
          if args.use_qk_norm
            self.query_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
            self.key_layernorm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          end
          self.rope = Models.initialize_rope(
            (@head_dim * args.partial_rotary_factor).to_i, args.rope_theta, false,
            args.rope_scaling, max_position_embeddings: args.max_position_embeddings
          )
          @slope = slopes(layer_idx, args.num_hidden_layers)
        end

        def call(x, mask: nil, cache: nil, offset: 0)
          mx = MLX::Core
          batch, length, = x.shape
          fused = query_key_value.call(x).reshape(batch, length, 3 * @heads, @head_dim)
          q, k, v = mx.split(fused, 3, 2).map { |part| part.swapaxes(1, 2) }
          if self[:query_layernorm]
            q = query_layernorm.call(q)
            k = key_layernorm.call(k)
          end
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          output, state = BailingHybrid.recurrent_gla(q, k, v, @slope, scale: @scale, h: cache&.[](0), mask: mask)
          if cache
            cache[0] = state
            cache.advance(length)
          end
          output = output.swapaxes(1, 2).reshape(batch, length, -1)
          dense.call(g_norm.call(output) * mx.sigmoid(g_proj.call(x)))
        end

        private

        def slopes(layer_idx, layer_count)
          powers = ->(n) { Array.new(n) { |i| 2.0**(-8.0 * (i + 1) / n) } }
          p = 1 << (@heads.bit_length - 1)
          rates = powers.call(p)
          rates += powers.call(2 * p).each_slice(2).map(&:first).first(@heads - p) if p < @heads
          factor = 1.0 - layer_idx.to_f / [1, layer_count - 1].max + 1e-5
          MLX::Core.array(rates, dtype: MLX::Core.float32) * -factor
        end
      end

      class Gate < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.gate_proj = MLX::NN::Linear.new(args.hidden_size, args.num_experts, bias: false)
          self.expert_bias = MLX::Core.zeros([args.num_experts]) if args.moe_router_enable_expert_bias
        end

        def call(x)
          mx = MLX::Core
          logits = gate_proj.call(x)
          dtype = logits.dtype
          logits = logits.astype(mx.float32)
          scores = @args.score_function == "sigmoid" ? mx.sigmoid(logits) : mx.softmax(logits, -1)
          k = @args.num_experts_per_tok
          indices, values = Shared::Experts.select(
            scores, k, bias: self[:expert_bias], n_group: @args.n_group,
            topk_group: @args.topk_group, normalize: k > 1 && @args.norm_topk_prob
          )
          [indices, (values * @args.routed_scaling_factor).astype(dtype)]
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.num_experts, bias: args.use_bias
          )
          self.gate = Gate.new(args)
          if args.num_shared_experts.positive?
            size = args.moe_shared_expert_intermediate_size || args.moe_intermediate_size * args.num_shared_experts
            self.shared_experts = MLP.new(args, intermediate_size: size)
          end
        end

        def call(x)
          indices, scores = gate.call(x)
          output = (switch_mlp.call(x, indices) * MLX::Core.expand_dims(scores, -1)).sum(-2)
          self[:shared_experts] ? output + shared_experts.call(x) : output
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :is_global

        def initialize(args, layer_idx)
          super()
          @is_global = !Shared::Bailing.linear_layer?(args, layer_idx)
          self.attention = @is_global ? MultiLatentAttention.new(args) : LinearAttention.new(args, layer_idx)
          self.mlp = if args.num_experts && layer_idx >= args.first_k_dense_replace
            SparseMoeBlock.new(args)
          else
            MLP.new(args)
          end
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil, offset: 0)
          kwargs = @is_global ? {} : {offset: offset}
          h = x + attention.call(input_layernorm.call(x), mask: mask, cache: cache, **kwargs)
          h + mlp.call(post_attention_layernorm.call(h))
        end
      end

      class LanguageModel < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args)
          super()
          self.word_embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          @layer_group_size = args.layer_group_size
          set_mask_indices
        end

        def embedding_layer
          word_embeddings
        end

        def pipeline(group, split: nil)
          unless split
            groups, tail = layers.length.divmod(@layer_group_size)
            base, extra = groups.divmod(group.size)
            split = Array.new(group.size) { |i| (base + (i < extra ? 1 : 0)) * @layer_group_size }
            split[0] += tail
          end
          super(group, split: split)
          set_mask_indices
          raise ArgumentError, "The pipeline stage needs an MLA layer for the position offset" unless @attn_idx

          self
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || word_embeddings.call(inputs)
          attn_cache = cache&.[](@attn_idx) if @attn_idx
          attn_mask = Models.create_attention_mask(h, attn_cache, return_array: true)
          gla_mask = Models.create_ssm_mask(h, cache&.[](@gla_idx)) if @gla_idx
          offset = attn_cache&.offset || 0
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, i|
            mask = layer.is_global ? attn_mask : gla_mask
            h = layer.call(h, mask: mask, cache: cache&.[](i), offset: offset)
          end
          norm.call(send_hidden(h, cache&.last))
        end

        private

        def set_mask_indices
          @attn_idx = pipeline_layers.index(&:is_global)
          @gla_idx = pipeline_layers.index { |layer| !layer.is_global }
        end
      end

      class Model < Shared::CausalLM
        def initialize(args)
          super(args, LanguageModel.new(args))
        end

        def sanitize(weights)
          result = Shared::Bailing.sanitize(weights, args)
          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}.mlp.gate"
            value = result.delete("#{prefix}.weight")
            result["#{prefix}.gate_proj.weight"] = value if value
          end
          result
        end

        def quant_predicate
          lambda do |path, _|
            next({group_size: 64, bits: 8}) if path.end_with?("mlp.gate.gate_proj")

            !path.end_with?("attention.embed_q", "attention.unembed_out")
          end
        end

        def cast_predicate
          ->(key) { !key.include?("expert_bias") }
        end

        def layers
          model.pipeline_layers
        end

        def make_cache
          layers.map { |layer| layer.is_global ? KVCache.new : ArraysCache.new(1) }
        end
      end

      Models.register("bailing_hybrid", Model, ModelArgs)
    end
  end
end

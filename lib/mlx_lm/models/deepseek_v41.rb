# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module DeepseekV41
      class ModelArgs < BaseModelArgs
        field :model_type, default: "deepseek_v41"
        field :vocab_size, default: 129_280
        field :hidden_size, default: 5120
        field :num_hidden_layers, default: 40
        field :num_attention_heads, default: 64
        field :head_dim, default: 512
        field :q_lora_rank, default: 1280
        field :qk_rope_head_dim, default: 64
        field :o_groups, default: 8
        field :o_lora_rank, default: 1024
        field :moe_intermediate_size, default: 2304
        field :n_routed_experts, default: 384
        field :num_experts_per_tok, default: 6
        field :scoring_func, default: "sqrtsoftplus"
        field :gate_temp, default: 1.0
        field :norm_topk_prob, default: true
        field :routed_scaling_factor, default: 1.5
        field :swiglu_limit, default: 10.0
        field :rms_norm_eps, default: 1e-20
        field :sliding_window, default: 128
        field :compress_ratios, default: [].freeze
        field :kv_source_layer_ids, default: [].freeze
        field :index_source_layer_ids, default: [].freeze
        field :compress_rope_theta, default: 160000.0
        field :candidate_source_layer_id, default: -1
        field :candidate_topk_blocks, default: 2048
        field :candidate_block_size, default: 8
        field :index_n_heads, default: 32
        field :index_head_dim, default: 128
        field :index_topk, default: 512
        field :rope_theta, default: 10000.0
        field :rope_scaling, default: nil
        field :max_position_embeddings, default: 1_048_576
        field :hc_mult, default: 4
        field :hc_sinkhorn_iters, default: 20
        field :hc_eps, default: 1e-6
        field :engram_layer_ids, default: [].freeze

        def self.from_dict(params)
          if params.key?("text_config")
            params = params.fetch("text_config").merge("model_type" => params.fetch("model_type"))
          end
          super(params)
        end

        def initialize(**kwargs)
          super
          unless @engram_layer_ids.empty?
            raise ArgumentError, "Engram memory is not supported for layers #{@engram_layer_ids.inspect}"
          end
        end
      end

      # Only the trailing features are rotary. KVs have no head axis,
      # while queries and outputs have layout [batch, tokens, heads, dim].
      def self.apply_rope(x, rope, rope_dim:, offset: 0, scale: 1.0, inverse: false)
        return x if rope_dim.zero?

        mx = MLX::Core
        head, tail = mx.split(x, [x.shape[-1] - rope_dim], -1)
        tail = tail.astype(mx.float32)
        tail = tail.swapaxes(1, 2) if x.ndim == 4
        tail = rope.call(tail, offset: offset, scale: scale, inverse: inverse)
        tail = tail.swapaxes(1, 2) if x.ndim == 4
        mx.concatenate([head, tail.astype(x.dtype)], -1)
      end

      def self.fake_quant_fp8(x, block_size = 32)
        return x unless (x.shape[-1] % block_size).zero?

        mx = MLX::Core
        blocks = x.astype(mx.float32).reshape(*x.shape[0...-1], -1, block_size)
        peak = mx.maximum(blocks.abs.max(axis: -1, keepdims: true), 1e-4)
        scale = mx.power(2.0, mx.ceil(mx.log2(peak / 448.0)))
        quantized = mx.clip(blocks / scale, -448.0, 448.0)
        (mx.from_fp8(mx.to_fp8(quantized), mx.float32) * scale).reshape(x.shape).astype(x.dtype)
      end

      # E2M1 rounds halfway values to even. The inequalities alternate at
      # successive midpoints of the eight positive representable values.
      def self.round_fp4(x)
        mx = MLX::Core
        mag = mx.abs(x)
        idx = mx.zeros(mag.shape, mx.int32)
        [0.25, 1.25, 2.5, 5.0].each { |value| idx = idx + (mag > value).astype(mx.int32) }
        [0.75, 1.75, 3.5].each { |value| idx = idx + (mag >= value).astype(mx.int32) }
        lut = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype: mx.float32)
        mx.sign(x) * mx.take(lut, idx, 0)
      end

      def self.fake_quant_fp4(x, block_size:, e4m3_scale: false)
        return x unless (x.shape[-1] % block_size).zero?

        mx = MLX::Core
        blocks = x.astype(mx.float32).reshape(*x.shape[0...-1], -1, block_size)
        floor = 6.0 * 2.0**(e4m3_scale ? -9 : -126)
        peak = mx.maximum(blocks.abs.max(axis: -1, keepdims: true), floor)
        scale = if e4m3_scale
          mx.from_fp8(mx.to_fp8(peak / 6.0), mx.float32)
        else
          mx.power(2.0, mx.ceil(mx.log2(peak / 6.0)))
        end
        rounded = round_fp4(mx.clip(blocks / scale, -6.0, 6.0)) * scale
        rounded.reshape(x.shape).astype(x.dtype)
      end

      def self.sinkhorn(comb, iters:, eps:)
        comb = comb / (comb.sum(axis: -2, keepdims: true) + eps)
        (iters - 1).times do
          comb = comb / (comb.sum(axis: -1, keepdims: true) + eps)
          comb = comb / (comb.sum(axis: -2, keepdims: true) + eps)
        end
        comb
      end

      class HyperConnection < MLX::NN::Module
        def initialize(args)
          super()
          mx = MLX::Core
          @hc = args.hc_mult
          @iters = args.hc_sinkhorn_iters
          @eps = mx.array([args.hc_eps], dtype: mx.float32)
          @norm_eps = args.rms_norm_eps
          @scale_ids = mx.array([0] * @hc + [1] * @hc + [2] * (@hc**2), dtype: mx.int32)
          mix = (2 + @hc) * @hc
          self.fn = mx.zeros([mix, @hc * args.hidden_size])
          self.base = mx.zeros([mix])
          self.scale = mx.ones([3])
        end

        def call(streams)
          mx = MLX::Core
          batch, length, = streams.shape
          flat = mx.rms_norm(streams.reshape(batch, length, -1).astype(mx.float32), nil, @norm_eps)
          mix = mx.matmul(flat, fn.T) * mx.take(scale, @scale_ids, 0) + base
          pre, post, comb = mx.split(mix, [@hc, 2 * @hc], -1)
          comb = mx.softmax(comb.reshape(batch, length, @hc, @hc), -1) + @eps
          [mx.sigmoid(pre) + @eps, mx.sigmoid(post) * 2.0, DeepseekV41.sinkhorn(comb, iters: @iters, eps: @eps)]
        end
      end

      def self.collapse(streams, mix)
        mx = MLX::Core
        (mx.expand_dims(mix, -1) * streams.astype(mx.float32)).sum(2).astype(streams.dtype)
      end

      def self.expand(x, residual, post, comb)
        mx = MLX::Core
        mixed = (mx.expand_dims(comb, -1) * mx.expand_dims(residual, -2)).sum(2)
        (mx.expand_dims(post, -1) * mx.expand_dims(x, -2) + mixed).astype(residual.dtype)
      end

      def self.append(cached, value)
        cached ? MLX::Core.concatenate([cached, value], 1) : value
      end

      # Recent tokens, completed compression groups and the unfinished
      # group are separate. A trim cannot reconstruct an evicted window.
      class LayerCache < BaseCache
        attr_reader :window_size, :offset
        attr_accessor :window, :compress_kv, :index_k, :pending_kv, :pending_gate

        def initialize(window_size)
          @window_size = window_size
          @offset = 0
        end

        def update_window(kv)
          combined = DeepseekV41.append(@window, kv)
          @window = combined[:all, -@window_size..]
          @offset += kv.shape[1]
          combined
        end

        def state
          [@window, @compress_kv, @index_k, @pending_kv, @pending_gate, MLX::Core.array(@offset), @window_size]
        end

        def state=(values)
          @window, @compress_kv, @index_k, @pending_kv, @pending_gate, offset, @window_size = values
          @offset = offset.to_i
        end

        def size
          @offset
        end

        def empty
          @offset.zero?
        end

        def nbytes
          [@window, @compress_kv, @index_k, @pending_kv, @pending_gate].compact.sum(&:nbytes)
        end
      end

      class Compressor < MLX::NN::Module
        def initialize(args, layer_id)
          super()
          @ratio = args.compress_ratios.fetch(layer_id).to_i
          self.kv_proj = MLX::NN::Linear.new(args.hidden_size, args.head_dim, bias: false)
          self.gate_proj = MLX::NN::Linear.new(args.hidden_size, args.head_dim, bias: false) if @ratio > 1
          self.kv_norm = MLX::NN::RMSNorm.new(args.head_dim, eps: args.rms_norm_eps)
        end

        def call(x, start_pos, cache)
          return [kv_norm.call(kv_proj.call(x)), start_pos] if @ratio == 1

          mx = MLX::Core
          h = x.astype(mx.float32)
          pending = cache.pending_kv&.shape&.[](1) || 0
          kv = DeepseekV41.append(cache.pending_kv, kv_proj.call(h))
          gates = DeepseekV41.append(cache.pending_gate, gate_proj.call(h))
          full = kv.shape[1] - kv.shape[1] % @ratio
          cache.pending_kv = kv[:all, full..]
          cache.pending_gate = gates[:all, full..]
          first = (start_pos - pending) / @ratio
          return [nil, first] if full.zero?

          shape = [kv.shape[0], -1, @ratio, kv.shape[-1]]
          kv = kv[:all, 0...full].reshape(shape)
          gates = gates[:all, 0...full].reshape(shape)
          pooled = (kv * mx.softmax(gates, 2)).sum(2)
          [kv_norm.call(pooled.astype(x.dtype)), first]
        end
      end

      def self.window_indices(previous:, length:, window:)
        mx = MLX::Core
        width = [window, previous + length].min
        last = mx.expand_dims(mx.arange(length) + previous, -1)
        start = mx.maximum(last - window + 1, 0)
        indices = start + mx.arange(width)
        mx.where(indices > last, -1, indices)
      end

      def self.gather_rows(values, indices)
        mx = MLX::Core
        batch, length, dim = values.shape
        base = (mx.arange(0, batch, 1, mx.int32) * length).reshape(batch, 1, 1)
        ids = mx.maximum(indices, 0) + base
        mx.take(values.reshape(batch * length, dim), ids, 0)
      end

      def self.sparse_attention(q, kvs, indices, sinks:, scale:)
        mx = MLX::Core
        batch, length, heads, dim = q.shape
        rows = kvs.zip(indices).map { |kv, ids| gather_rows(kv, ids) }
        # Each query has its own row selection, so fold length into batch.
        keys = mx.concatenate(rows, 2).reshape(batch * length, 1, -1, dim).astype(mx.float32)
        valid = mx.concatenate(indices, -1) >= 0
        output = mx.scaled_dot_product_attention(
          q.reshape(batch * length, heads, 1, dim).astype(mx.float32), keys, keys,
          scale: scale, mask: valid.reshape(batch * length, 1, 1, -1), sinks: sinks.astype(mx.float32)
        )
        output.reshape(batch, length, heads, dim).astype(q.dtype)
      end

      class Indexer < MLX::NN::Module
        attr_reader :is_candidate_source

        def initialize(args, layer_id)
          super()
          @ratio = args.compress_ratios.fetch(layer_id).to_i
          @is_candidate_source = layer_id == args.candidate_source_layer_id
          @candidate_topk_blocks = args.candidate_topk_blocks
          @candidate_block_size = args.candidate_block_size
          @num_heads = args.index_n_heads
          @head_dim = args.index_head_dim
          @index_topk = args.index_topk
          @rope_dim = args.qk_rope_head_dim
          self.q_b_proj = MLX::NN::Linear.new(args.q_lora_rank, @num_heads * @head_dim, bias: false)
          self.weights_proj = MLX::NN::Linear.new(args.hidden_size, @num_heads, bias: false)
          if args.kv_source_layer_ids.include?(layer_id)
            self.k_proj = MLX::NN::Linear.new(args.head_dim, @head_dim, bias: false)
            self.k_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          end
        end

        def call(x, q_residual, index_k:, candidates:, rope:, start_pos:)
          mx = MLX::Core
          batch, length, = x.shape
          unless index_k && index_k.shape[1].positive?
            return [mx.zeros([batch, length, 0], mx.int32), candidates]
          end

          q = q_b_proj.call(q_residual).reshape(batch, length, @num_heads, @head_dim)
          q = DeepseekV41.apply_rope(q, rope, rope_dim: @rope_dim, offset: start_pos)
          q = DeepseekV41.fake_quant_fp4(q, block_size: 32)
          keys = mx.expand_dims(index_k.astype(mx.float32), 1)
          weights = weights_proj.call(x).astype(mx.float32) * (@num_heads**-0.5)
          scores = mx.matmul(q.astype(mx.float32), keys.swapaxes(-1, -2))
          scores = mx.maximum(scores, 0.0) * (@head_dim**-0.5)
          scores = (scores * mx.expand_dims(weights, -1)).sum(2)
          lengths = mx.floor_divide(mx.arange(length) + start_pos + 1, @ratio).reshape(length, 1)
          visible = mx.arange(index_k.shape[1]) < lengths
          scores = mx.where(visible, scores, -Float::INFINITY)
          if @is_candidate_source && @candidate_topk_blocks.positive?
            candidates = candidate_mask(scores, lengths)
          elsif candidates
            scores = mx.where(candidates, scores, -Float::INFINITY)
          end
          k = [@index_topk, index_k.shape[1]].min
          chosen = mx.argpartition(-scores, k - 1, -1)[:ellipsis, 0...k].astype(mx.int32)
          [mx.where(chosen < lengths, chosen, -1), candidates]
        end

        private

        def candidate_mask(scores, lengths)
          mx = MLX::Core
          batch, length, entries = scores.shape
          block = @candidate_block_size
          pad = -entries % block
          padded = mx.pad(scores, [[0, 0], [0, 0], [0, pad]], constant_values: -Float::INFINITY)
          maxima = padded.reshape(batch, length, -1, block).max(-1)
          # The newest block may still be incomplete. Keep it even when its
          # current maximum is lower than the maxima of the complete blocks.
          last = mx.where(lengths > 0, mx.floor_divide(lengths - 1, block), -1)
          count = maxima.shape[-1]
          maxima = mx.where(mx.equal(mx.arange(count), last), Float::INFINITY, maxima)
          k = [@candidate_topk_blocks, count].min
          chosen = mx.argpartition(-maxima, k - 1, -1)[:ellipsis, 0...k]
          reachable = mx.take_along_axis(maxima, chosen, -1) > -Float::INFINITY
          selected = mx.put_along_axis(mx.zeros(maxima.shape, mx.bool_), chosen, reachable, -1)
          mx.repeat(selected, block, -1)[:ellipsis, 0...entries]
        end
      end

      class Attention < MLX::NN::Module
        attr_reader :num_heads, :o_groups

        def initialize(args, layer_id)
          super()
          @num_heads = args.num_attention_heads
          @head_dim = args.head_dim
          @rope_dim = args.qk_rope_head_dim
          @o_groups = args.o_groups
          @ratio = args.compress_ratios.fetch(layer_id, 0).to_i
          @is_kv_source = args.kv_source_layer_ids.include?(layer_id)
          @is_index_source = args.index_source_layer_ids.include?(layer_id)
          self.q_a_proj = MLX::NN::Linear.new(args.hidden_size, args.q_lora_rank, bias: false)
          self.q_a_norm = MLX::NN::RMSNorm.new(args.q_lora_rank, eps: args.rms_norm_eps)
          self.q_b_proj = MLX::NN::Linear.new(args.q_lora_rank, @num_heads * @head_dim, bias: false)
          self.kv_proj = MLX::NN::Linear.new(args.hidden_size, @head_dim, bias: false)
          self.kv_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.o_a_proj = SwitchLayers::SwitchLinear.new(
            @num_heads * @head_dim / @o_groups, args.o_lora_rank, @o_groups, bias: false
          )
          self.o_b_proj = MLX::NN::Linear.new(@o_groups * args.o_lora_rank, args.hidden_size, bias: false)
          self.sinks = MLX::Core.zeros([@num_heads])
          @group_ids = MLX::Core.arange(@o_groups).reshape(1, @o_groups)
          self.compressor = Compressor.new(args, layer_id) if @is_kv_source
          self.indexer = Indexer.new(args, layer_id) if @is_index_source
          if @ratio.positive?
            scaling = args.rope_scaling || {}
            self.rope = YarnRoPE.new(
              @rope_dim, traditional: true, base: args.compress_rope_theta,
              scaling_factor: scaling.fetch("factor", 1.0).to_f,
              original_max_position_embeddings: scaling.fetch("original_max_position_embeddings", args.max_position_embeddings),
              beta_fast: scaling.fetch("beta_fast", 32), beta_slow: scaling.fetch("beta_slow", 1),
              mscale: 0.0, mscale_all_dim: 0.0
            )
          else
            self.rope = YarnRoPE.new(@rope_dim, traditional: true, base: args.rope_theta)
          end
        end

        def call(x, start_pos:, window_idx:, cache:, shared:)
          batch, length, = x.shape
          q_residual = q_a_norm.call(q_a_proj.call(x))
          q = q_b_proj.call(q_residual).reshape(batch, length, @num_heads, @head_dim)
          q = DeepseekV41.apply_rope(q, rope, rope_dim: @rope_dim, offset: start_pos)
          kv = kv_norm.call(kv_proj.call(x))
          kv = DeepseekV41.apply_rope(kv, rope, rope_dim: @rope_dim, offset: start_pos)
          kvs = [cache.update_window(DeepseekV41.fake_quant_fp8(kv))]
          indices = [window_idx]
          if @ratio.positive?
            compress(x, start_pos, cache, shared) if @is_kv_source
            if @is_index_source
              topk, candidates = indexer.call(
                x, q_residual, index_k: shared[:index_k], candidates: shared[:candidates],
                rope: rope, start_pos: start_pos
              )
              shared[:topk_idx] = topk
              shared[:candidates] = candidates if indexer.is_candidate_source
            end
            if shared[:compress_kv] && shared[:topk_idx] && shared[:topk_idx].shape[-1].positive?
              kvs << shared[:compress_kv]
              indices << shared[:topk_idx]
            end
          end
          out = DeepseekV41.sparse_attention(q, kvs, indices, sinks: sinks, scale: @head_dim**-0.5)
          out = DeepseekV41.apply_rope(out, rope, rope_dim: @rope_dim, offset: start_pos, inverse: true)
          out = o_a_proj.call(out.reshape(batch * length, @o_groups, 1, -1), @group_ids)
          o_b_proj.call(out.reshape(batch, length, -1))
        end

        def shard(group)
          self.q_b_proj = MLX::NN.shard_linear(q_b_proj, "all-to-sharded", group: group)
          MLX::NN.shard_inplace(o_a_proj, ->(_path, _weight) { 0 }, group: group)
          self.o_b_proj = MLX::NN.shard_linear(o_b_proj, "sharded-to-all", group: group)
          @num_heads /= group.size
          @o_groups /= group.size
          @group_ids = MLX::Core.arange(@o_groups).reshape(1, @o_groups)
          self.sinks = sinks[(group.rank * @num_heads)...((group.rank + 1) * @num_heads)]
        end

        private

        def compress(x, start_pos, cache, shared)
          latent, first = compressor.call(x, start_pos, cache)
          if latent
            kv = DeepseekV41.apply_rope(latent, rope, rope_dim: @rope_dim, offset: first, scale: @ratio)
            kv = DeepseekV41.fake_quant_fp4(kv, block_size: 16, e4m3_scale: true)
            cache.compress_kv = DeepseekV41.append(cache.compress_kv, kv)
            if @is_index_source
              k = indexer.k_norm.call(indexer.k_proj.call(latent))
              k = DeepseekV41.apply_rope(k, rope, rope_dim: @rope_dim, offset: first, scale: @ratio)
              cache.index_k = DeepseekV41.append(cache.index_k, DeepseekV41.fake_quant_fp4(k, block_size: 32))
            end
          end
          shared[:compress_kv] = cache.compress_kv
          shared[:index_k] = cache.index_k if @is_index_source
        end
      end

      class DeepseekV41SwiGLU < MLX::NN::Module
        def initialize(limit)
          super()
          @limit = limit
        end

        def call(up, gate)
          mx = MLX::Core
          dtype = up.dtype
          up = up.astype(mx.float32)
          gate = gate.astype(mx.float32)
          if @limit.positive?
            gate = mx.minimum(gate, @limit)
            up = mx.clip(up, -@limit, @limit)
          end
          Activations.swiglu(gate, up).astype(dtype)
        end
      end

      class SharedMLP < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          intermediate = args.moe_intermediate_size
          self.gate_proj = MLX::NN::Linear.new(dim, intermediate, bias: false)
          self.up_proj = MLX::NN::Linear.new(dim, intermediate, bias: false)
          self.down_proj = MLX::NN::Linear.new(intermediate, dim, bias: false)
          self.activation = DeepseekV41SwiGLU.new(args.swiglu_limit)
        end

        def call(x)
          down_proj.call(activation.call(up_proj.call(x), gate_proj.call(x)).astype(x.dtype))
        end
      end

      class Router < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.weight = MLX::Core.zeros([args.n_routed_experts, args.hidden_size])
          self.e_score_correction_bias = MLX::Core.zeros([args.n_routed_experts])
        end

        def call(x)
          mx = MLX::Core
          logits = mx.matmul(x.astype(mx.float32), weight.astype(mx.float32).T) / @args.gate_temp
          scores = case @args.scoring_func
          when "sigmoid" then mx.sigmoid(logits)
          when "softmax" then mx.softmax(logits, -1)
          else mx.sqrt(MLX::NN.softplus(logits))
          end
          k = @args.num_experts_per_tok
          indices, weights = Shared::Experts.select(
            scores, k, bias: e_score_correction_bias, normalize: @args.norm_topk_prob && k > 1
          )
          [indices, weights * @args.routed_scaling_factor]
        end
      end

      class Experts < MLX::NN::Module
        def initialize(args)
          super()
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts,
            activation: DeepseekV41SwiGLU.new(args.swiglu_limit)
          )
        end

        def call(x, indices, weights)
          mx = MLX::Core
          routed = switch_mlp.call(x, indices)
          (routed.astype(mx.float32) * mx.expand_dims(weights.astype(mx.float32), -1)).sum(1)
        end
      end

      class MoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          self.gate = Router.new(args)
          self.experts = Experts.new(args)
          self.shared_experts = SharedMLP.new(args)
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          flat = x.reshape(-1, x.shape[-1])
          indices, weights = gate.call(flat)
          out = experts.call(flat, indices, weights) + shared_experts.call(flat).astype(mx.float32)
          out = mx.all_sum(out, group: @sharding_group) if @sharding_group
          out.reshape(x.shape).astype(x.dtype)
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :layer_idx

        def initialize(args, layer_id)
          super()
          @layer_idx = layer_id
          self.self_attn = Attention.new(args, layer_id)
          self.mlp = MoE.new(args)
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.attn_hc = HyperConnection.new(args)
          self.ffn_hc = HyperConnection.new(args)
        end

        def call(streams, pre_mix, start_pos:, window_idx:, cache:, shared:)
          attn_pre, attn_post, attn_comb = attn_hc.call(streams)
          h = input_layernorm.call(DeepseekV41.collapse(streams, pre_mix))
          h = self_attn.call(h, start_pos: start_pos, window_idx: window_idx, cache: cache, shared: shared)
          streams = DeepseekV41.expand(h, streams, attn_post, attn_comb)

          ffn_pre, ffn_post, ffn_comb = ffn_hc.call(streams)
          h = mlp.call(post_attention_layernorm.call(DeepseekV41.collapse(streams, attn_pre)))
          streams = DeepseekV41.expand(h, streams, ffn_post, ffn_comb)
          [streams, ffn_pre]
        end
      end

      # Determine which compressed keys and selections cross a pipeline
      # boundary. Only send newly completed entries, as each rank caches them.
      module PipelineState
        CACHE_FIELDS = %i[compress_kv index_k].freeze
        ALIGN = 8

        module_function

        def shared_reads(args, layer)
          ratios = args.compress_ratios
          return {} unless ratios[layer].to_i.positive?

          kv = args.kv_source_layer_ids
          index = args.index_source_layer_ids
          reads = {compress_kv: layer.downto(0).find { |i| kv.include?(i) && ratios[i].to_i.positive? }}
          if index.include?(layer)
            reads[:index_k] = layer.downto(0).find { |i| kv.include?(i) && index.include?(i) }
            source = args.candidate_source_layer_id
            if source >= 0 && source < layer && args.candidate_topk_blocks.positive?
              reads[:candidates] = source
            end
          else
            reads[:topk_idx] = layer.downto(0).find { |i| index.include?(i) }
          end
          reads.compact
        end

        def crossing(args, boundary)
          crossing = {}
          (boundary...args.num_hidden_layers).each do |layer|
            shared_reads(args, layer).each do |key, source|
              crossing[key] = source if source < boundary
            end
          end
          crossing
        end

        def entries(args, source, position)
          source ? position / args.compress_ratios.fetch(source) : 0
        end

        def index_keys(args, layer, position)
          entries(args, shared_reads(args, layer)[:index_k], position)
        end

        def layout(args, crossing, batch, length, start_pos, dtype)
          mx = MLX::Core
          finish = start_pos + length
          parts = [
            [:streams, [batch, length, args.hc_mult, args.hidden_size], dtype],
            [:pre_mix, [batch, length, args.hc_mult], mx.float32],
          ]
          crossing.each do |key, source|
            case key
            when *CACHE_FIELDS
              count = entries(args, source, finish) - entries(args, source, start_pos)
              dim = key == :compress_kv ? args.head_dim : args.index_head_dim
              parts << [key, [batch, count, dim], dtype]
            when :candidates
              block = args.candidate_block_size
              blocks = (index_keys(args, source, finish) + block - 1) / block
              parts << [key, [batch, length, blocks], mx.bool_]
            else
              topk = [args.index_topk, index_keys(args, source, finish)].min
              parts << [key, [batch, length, topk], mx.int32]
            end
          end
          parts
        end

        def nbytes(shape, dtype)
          bytes = shape.reduce(:*) * dtype.size
          (bytes + ALIGN - 1) / ALIGN * ALIGN
        end

        def pack(parts)
          mx = MLX::Core
          data = parts.map do |part|
            flat = part.view(mx.uint8).reshape(-1)
            pad = nbytes(part.shape, part.dtype) - flat.size
            pad.zero? ? flat : mx.pad(flat, [[0, pad]])
          end
          mx.concatenate(data, 0)
        end

        def unpack(packed, layout)
          start = 0
          layout.to_h do |key, shape, dtype|
            bytes = shape.reduce(:*) * dtype.size
            data = packed[start...(start + bytes)]
            start += nbytes(shape, dtype)
            [key, data.reshape(*shape[0...-1], shape[-1] * dtype.size).view(dtype)]
          end
        end
      end

      class TextModel < MLX::NN::Module
        include PipelineMixin
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def pipeline(group, split: nil)
          super
          @shared_in = PipelineState.crossing(args, start_idx)
          @shared_out = PipelineState.crossing(args, end_idx)
          self
        end

        def make_cache
          pipeline_layers.map { LayerCache.new(args.sliding_window) }
        end

        def call(inputs, cache: nil)
          mx = MLX::Core
          h = embed_tokens.call(inputs)
          batch, length, = h.shape
          stage = pipeline_layers
          cache ||= make_cache
          raise ArgumentError, "expected one cache per layer" unless cache.length == stage.length

          start_pos = cache.first.offset
          previous = cache.first.window&.shape&.[](1) || 0
          window_idx = DeepseekV41.window_indices(previous: previous, length: length, window: args.sliding_window)
          window_idx = mx.broadcast_to(window_idx, [batch, *window_idx.shape])

          streams = mx.broadcast_to(mx.expand_dims(h, 2), [batch, length, args.hc_mult, args.hidden_size])
          pre_mix = mx.zeros([batch, length, args.hc_mult], mx.float32)
          pre_mix[:ellipsis, 0] = 1.0
          shared = {}
          if pipeline_rank < pipeline_size - 1
            streams, pre_mix = receive_state(streams, start_pos, cache.first, shared)
          end
          stage.zip(cache) do |layer, layer_cache|
            streams, pre_mix = layer.call(
              streams, pre_mix, start_pos: start_pos, window_idx: window_idx, cache: layer_cache, shared: shared
            )
          end
          if pipeline_rank.positive?
            sent = send_state(streams, pre_mix, start_pos, shared)
            streams, pre_mix = mx.depends([streams, pre_mix], sent)
            cache.last.window = mx.depends(cache.last.window, sent)
          end
          out = DeepseekV41.collapse(streams, pre_mix)
          out = mx.all_gather(out)[0...batch] if pipeline_size > 1
          norm.call(out)
        end

        private

        def receive_state(like, start_pos, cache, shared)
          mx = MLX::Core
          batch, length, = like.shape
          layout = PipelineState.layout(args, @shared_in, batch, length, start_pos, like.dtype)
          size = layout.sum { |_, shape, dtype| PipelineState.nbytes(shape, dtype) }
          packed = mx.recv([size], mx.uint8, pipeline_rank + 1)
          parts = PipelineState.unpack(packed, layout)
          streams = parts.delete(:streams)
          pre_mix = parts.delete(:pre_mix)
          parts.each do |key, part|
            case key
            when *PipelineState::CACHE_FIELDS
              # The first layer keeps the previous stage's completed groups.
              array = cache.public_send(key)
              if part.shape[1].positive?
                array = DeepseekV41.append(array, part)
                cache.public_send("#{key}=", array)
              end
              shared[key] = array
            when :candidates
              count = PipelineState.index_keys(args, @shared_in[key], start_pos + length)
              shared[key] = mx.repeat(part, args.candidate_block_size, -1)[:ellipsis, 0...count] if count.positive?
            else
              shared[key] = part
            end
          end
          [streams, pre_mix]
        end

        def send_state(streams, pre_mix, start_pos, shared)
          mx = MLX::Core
          batch, length, = streams.shape
          layout = PipelineState.layout(args, @shared_out, batch, length, start_pos, streams.dtype)
          state = shared.merge(streams: streams, pre_mix: pre_mix)
          parts = layout.map do |key, shape, dtype|
            part = state[key]
            if part.nil?
              part = mx.zeros(shape, dtype)
            elsif PipelineState::CACHE_FIELDS.include?(key)
              part = part[:all, (part.shape[1] - shape[1])..]
            elsif key == :candidates
              part = part[:ellipsis, (0..).step(args.candidate_block_size)]
            end
            unless part.shape == shape && part.dtype == dtype
              raise ArgumentError, "pipeline expected #{key} as #{dtype} #{shape}, got #{part.dtype} #{part.shape}"
            end
            part
          end
          mx.send(PipelineState.pack(parts), pipeline_rank - 1)
        end
      end

      DROP_PREFIXES = %w[vision. aligner. image_ mtp.].freeze
      EXPERT_KEY = /\Alayers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)\z/
      EXPERT_PROJECTIONS = {"w1" => "gate_proj", "w2" => "down_proj", "w3" => "up_proj"}.freeze
      CHECKPOINT_KEYS = {
        ".attn." => ".self_attn.", ".ffn." => ".mlp.",
        ".attn_norm." => ".input_layernorm.", ".ffn_norm." => ".post_attention_layernorm.",
        ".hc_attn_" => ".attn_hc.", ".hc_ffn_" => ".ffn_hc.", ".attn_sink" => ".sinks",
        ".wq_a." => ".q_a_proj.", ".wq_b." => ".q_b_proj.", ".wkv." => ".kv_proj.",
        ".wgate." => ".gate_proj.", ".wo_a." => ".o_a_proj.", ".wo_b." => ".o_b_proj.",
        ".q_norm." => ".q_a_norm.", ".compressor.norm." => ".compressor.kv_norm.",
        ".indexer.wk." => ".indexer.k_proj.", ".gate.bias" => ".gate.e_score_correction_bias",
        ".shared_experts.w1." => ".shared_experts.gate_proj.",
        ".shared_experts.w2." => ".shared_experts.down_proj.",
        ".shared_experts.w3." => ".shared_experts.up_proj.",
      }.freeze

      def self.rename(key)
        return "lm_head.weight" if key == "head.weight"
        return "model.embed_tokens.weight" if key == "embed.weight"

        name = "model.#{key}"
        CHECKPOINT_KEYS.each { |old, new_name| name.gsub!(old, new_name) }
        name
      end

      # Convert power-of-two scales to UE8M0 and tile FP8 scales down rows.
      def self.repack(weight, scale)
        mx = MLX::Core
        scale = (mx.log2(scale.astype(mx.float32)) + 127).astype(mx.uint8) unless scale.dtype == mx.uint8
        if scale.shape[-2] != weight.shape[-2]
          scale = mx.repeat(scale, 32, -2)[:ellipsis, 0...weight.shape[-2], :all]
        end
        [weight.view(mx.uint32), scale]
      end

      class Model < MLX::NN::Module
        attr_reader :args, :model_type

        def initialize(config)
          super()
          @args = config
          @model_type = config.model_type
          self.model = TextModel.new(config)
          self.lm_head = MLX::NN::Linear.new(config.hidden_size, config.vocab_size, bias: false)
        end

        def call(inputs, cache: nil)
          lm_head.call(model.call(inputs, cache: cache))
        end

        def layers
          model.pipeline_layers
        end

        def make_cache
          model.make_cache
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          unless (args.num_attention_heads % group.size).zero? && (args.o_groups % group.size).zero?
            raise ArgumentError, "tensor parallelism must divide the attention heads and output groups"
          end

          layers.each do |layer|
            layer.self_attn.shard(group)
            layer.mlp.sharding_group = group
            Shared.shard_mlp(layer.mlp.experts.switch_mlp, group, in_place: true)
            Shared.shard_mlp(layer.mlp.shared_experts, group, in_place: true)
          end
        end

        def sanitize(weights)
          return weights if weights.any? { |key, _| key.start_with?("model.") }

          clean = {}
          experts = {}
          weights.each do |key, value|
            next if key.start_with?(*DROP_PREFIXES) || key.include?(".engram.") || key.end_with?(".gate.bias_vl")

            if (match = EXPERT_KEY.match(key))
              layer, index, proj, kind = match.captures
              rows = (experts[[layer.to_i, proj]] ||= {})
              (rows[index.to_i] ||= {})[kind] = value
              next
            end
            next if key.end_with?(".scale") && weights.key?("#{key.delete_suffix('.scale')}.weight")

            name = DeepseekV41.rename(key)
            scale = weights["#{key.delete_suffix('.weight')}.scale"] if key.end_with?(".weight")
            value, scale = DeepseekV41.repack(value, scale) if scale
            if name.end_with?(".o_a_proj.weight")
              # The first output projection is block diagonal.
              value = value.reshape(args.o_groups, -1, value.shape[-1])
              scale = scale.reshape(args.o_groups, -1, scale.shape[-1]) if scale
            end
            clean[name] = value
            clean["#{name.delete_suffix('weight')}scales"] = scale if scale
          end
          experts.each do |(layer, proj), rows|
            unless rows.size == args.n_routed_experts
              raise ArgumentError, "layer #{layer} has #{rows.size} #{proj} experts, expected #{args.n_routed_experts}"
            end

            parts = rows.sort.map(&:last)
            name = "model.layers.#{layer}.mlp.experts.switch_mlp.#{EXPERT_PROJECTIONS.fetch(proj)}"
            value = MLX::Core.stack(parts.map { |part| part.fetch("weight") })
            if parts.first.key?("scale")
              scales = MLX::Core.stack(parts.map { |part| part.fetch("scale") })
              value, scales = DeepseekV41.repack(value, scales)
              clean["#{name}.scales"] = scales
            end
            clean["#{name}.weight"] = value
          end
          clean
        end

        def cast_predicate
          keep = %w[attn_hc. ffn_hc. sinks e_score_correction_bias compressor.]
          ->(path) { keep.none? { |part| path.include?(part) } }
        end
      end

      Models.register("deepseek_v41", Model, ModelArgs)
    end
  end
end

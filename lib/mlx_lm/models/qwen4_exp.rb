
# frozen_string_literal: true

require_relative "qwen3_5"
require_relative "shared/experts"

module MlxLm
  module Models
    # Qwen3.8-Flash-Next, exposed as qwen4_exp by MLX-LM.
    module Qwen4Exp
      class TextArgs < BaseModelArgs
        field :hidden_size
        field :num_hidden_layers
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :vocab_size
        field :rms_norm_eps
        field :rope_parameters
        field :eos_token_id
        field :num_experts
        field :num_experts_per_tok
        field :moe_intermediate_size
        field :shared_expert_intermediate_size
        field :linear_num_key_heads
        field :linear_num_value_heads
        field :linear_key_head_dim
        field :linear_value_head_dim
        field :linear_conv_kernel_dim
        field :hc_count
        field :hc_lowrank
        field :indexer_n_heads
        field :indexer_kv_heads
        field :indexer_head_dim
        field :indexer_budget
        field :indexer_compress_ratio
        field :ngram_size
        field :heads_per_ngram
        field :ngram_vocab_size_base
        field :ple_embed_dim
        field :ple_layer_ids
        field :ple_conv_kernel_size, default: 4
        field :seed, default: 1234
        field :layer_types, default: []
        field :full_attention_interval, default: 4
        field :output_gate_type, default: nil
        field :hidden_act, default: "silu"
        field :tie_word_embeddings, default: false
        field :sparse_attention, default: true
        field :sparse_prefill_min_context, default: 32_768
        field :sparse_prefill_fused, default: true

        attr_reader :rope_theta, :partial_rotary_factor

        def initialize(**kwargs)
          super
          @rope_theta = @rope_parameters.fetch("rope_theta").to_f
          @partial_rotary_factor = @rope_parameters.fetch("partial_rotary_factor", 1.0).to_f
          @output_gate_type ||= @hidden_act
          if @layer_types.empty?
            @layer_types = Array.new(@num_hidden_layers) do |i|
              ((i + 1) % @full_attention_interval).zero? ? "full_attention" : "linear_attention"
            end
          end
        end
      end

      class ModelArgs < BaseModelArgs
        field :model_type, default: "qwen4_exp"
        field :text_config
        attr_reader :text

        def initialize(**kwargs)
          super
          @text = TextArgs.from_dict(@text_config)
        end
      end

      class GroupedRMSNorm < MLX::NN::RMSNorm
        def initialize(args)
          @dim = args.hidden_size
          super(args.hc_count * @dim, eps: args.rms_norm_eps)
        end

        def call(x)
          normalized = MLX::Core.rms_norm(x.reshape(-1, @dim), nil, @eps)
          normalized.reshape(x.shape) * weight
        end
      end

      class SigmoidNorm < MLX::NN::RMSNorm
        def call(x, gate)
          mx = MLX::Core
          (super(x) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        end
      end

      class GatedDeltaNet < Qwen35::GatedDeltaNet
        def initialize(args)
          super
          self.A_log = MLX::Core.zeros([@num_v_heads])
          self.norm = SigmoidNorm.new(@head_v_dim, eps: args.rms_norm_eps) if args.output_gate_type == "sigmoid"
        end
      end

      # One compressed key per block. Each query selects complete blocks and
      # also attends to the visible part of its current, unfinished block.
      class QSAIndexer < MLX::NN::Module
        def initialize(args)
          super()
          @heads = args.indexer_n_heads
          @dim = args.indexer_head_dim
          @budget = args.indexer_budget
          @ratio = args.indexer_compress_ratio
          @top_k = @budget / @ratio
          raise ArgumentError, "QSA requires one key head" unless args.indexer_kv_heads == 1
          raise ArgumentError, "QSA budget must cover at least one block" if @top_k.zero?

          self.index_qk_proj = MLX::NN::Linear.new(args.hidden_size, (@heads + 1) * @dim, bias: false)
          self.q_layernorm = MLX::NN::RMSNorm.new(@dim, eps: args.rms_norm_eps)
          self.k_layernorm = MLX::NN::RMSNorm.new(@dim, eps: args.rms_norm_eps)
          rotary_dim = (args.head_dim * args.partial_rotary_factor).to_i
          self.rope = MLX::NN::RoPE.new(rotary_dim, base: args.rope_theta)
          self.block_rope = MLX::NN::RoPE.new(rotary_dim, base: args.rope_theta, scale: @ratio)
        end

        def call(x, cache = nil)
          mx = MLX::Core
          batch, length, = x.shape
          q, keys = mx.split(index_qk_proj.call(x), [@heads * @dim], -1)
          offset = cache&.offset || 0
          padding = cache.left_padding if cache.respond_to?(:left_padding)
          keys = update_cache(keys, cache, padding) if cache
          total = keys.shape[1]
          return if total <= @budget

          blocks = total / @ratio
          block_keys = if cache
            # The last row of a block stores its pooled key. In a padded
            # batch each row of the batch starts at a different token.
            ends = mx.arange(@ratio - 1, blocks * @ratio, @ratio)
            if padding
              ends = mx.minimum(ends + mx.expand_dims(padding, -1), total - 1)
              mx.take_along_axis(cache.values[:all, 0], mx.expand_dims(ends, -1), 1)
            else
              mx.take(cache.values[:all, 0], ends, 1)
            end
          else
            rows = keys[:all, 0...(blocks * @ratio), :all].reshape(batch, blocks, @ratio, @dim)
            pooled = rows.astype(mx.float32).mean(2).astype(keys.dtype)
            block_rope.call(k_layernorm.call(pooled))
          end

          q = q_layernorm.call(q.reshape(batch, length, @heads, @dim)).swapaxes(1, 2)
          q = rope.call(q, offset: offset).astype(mx.float32)
          positions = Models.position_ids(length, offset)
          complete = mx.floor_divide(mx.maximum(positions + 1, 0), @ratio)
          complete = mx.broadcast_to(complete, [batch, length])
          selected, scores = select_blocks(q, block_keys, complete)
          selected = mx.concatenate([selected, mx.expand_dims(complete, -1)], -1)
          ids = (mx.expand_dims(selected, -1) * @ratio + mx.arange(@ratio)).reshape(batch, length, -1)
          ids = ids + padding.reshape(-1, 1, 1) if padding
          picked = mx.concatenate([scores > -Float::INFINITY, mx.ones([batch, length, 1], mx.bool_)], -1)
          causal = ids <= mx.expand_dims(mx.arange(total - length, total), -1)
          valid = mx.logical_and(mx.repeat(picked, @ratio, -1), causal)
          [mx.minimum(ids, total - 1), mx.stop_gradient(valid)]
        end

        private

        def update_cache(raw, cache, padding)
          mx = MLX::Core
          batch, length, = raw.shape
          raw = mx.expand_dims(raw, 1)
          keys = cache.update_and_fetch(raw, raw).first[:all, 0]
          total = keys.shape[1]
          start = total - length - (@ratio - 1)
          rows = keys[:all, [start, 0].max.., :all]
          rows = mx.pad(rows, [[0, 0], [-start, 0], [0, 0]]) if start.negative?
          windows = mx.as_strided(rows, [batch, length, @ratio, @dim], [rows.shape[1] * @dim, @dim, @dim, 1])
          pooled = windows.astype(mx.float32).mean(2).astype(keys.dtype)
          offset = padding ? mx.subtract(start, padding) : start
          block_keys = rope.call(k_layernorm.call(pooled), offset: offset)
          cache.values[:ellipsis, (total - length)...total, :all] = mx.expand_dims(block_keys, 1)
          keys
        end

        # Bound the prefill score matrix by carrying the best k candidates
        # from each group of keys into the next group.
        def select_blocks(q, keys, complete)
          mx = MLX::Core
          blocks = keys.shape[1]
          count = [blocks, @top_k].min
          step = q.shape[2] <= 16 ? blocks : [4096, count].max
          best = ids = nil
          (0...blocks).step(step) do |start|
            finish = [start + step, blocks].min
            chunk = keys[:all, start...finish, :all].astype(mx.float32)
            chunk = mx.depends(chunk, best) if best
            scores = mx.matmul(q, mx.expand_dims(chunk.swapaxes(-1, -2), 1))
            scores = mx.maximum(scores, 0).sum(1) / Math.sqrt(@dim)
            columns = mx.arange(start, finish)
            scores = mx.where(columns < mx.expand_dims(complete, -1), scores, -Float::INFINITY)
            columns = mx.broadcast_to(columns, scores.shape)
            if best
              scores = mx.concatenate([best, scores], -1)
              columns = mx.concatenate([ids, columns], -1)
            end
            top = mx.stop_gradient(mx.argpartition(-scores, count - 1, -1)[:ellipsis, 0...count])
            best = mx.take_along_axis(scores, top, -1)
            ids = mx.take_along_axis(columns, top, -1)
          end
          [ids, best]
        end
      end

      class Attention < MLX::NN::Module
        def initialize(args)
          super()
          @heads = args.num_attention_heads
          @kv_heads = args.num_key_value_heads
          @dim = args.head_dim
          @scale = @dim**-0.5
          @sparse = args.sparse_attention
          @min_context = args.sparse_prefill_min_context
          d = args.hidden_size
          self.q_proj = MLX::NN::Linear.new(d, @heads * @dim * 2, bias: false)
          self.k_proj = MLX::NN::Linear.new(d, @kv_heads * @dim, bias: false)
          self.v_proj = MLX::NN::Linear.new(d, @kv_heads * @dim, bias: false)
          self.o_proj = MLX::NN::Linear.new(@heads * @dim, d, bias: false)
          self.q_norm = MLX::NN::RMSNorm.new(@dim, eps: args.rms_norm_eps)
          self.k_norm = MLX::NN::RMSNorm.new(@dim, eps: args.rms_norm_eps)
          self.rope = MLX::NN::RoPE.new((@dim * args.partial_rotary_factor).to_i, base: args.rope_theta)
          self.indexer = QSAIndexer.new(args)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          kv = cache&.[](0)
          idx = cache&.[](1)
          q, gate = mx.split(q_proj.call(x).reshape(batch, length, @heads, -1), 2, -1)
          q = q_norm.call(q).swapaxes(1, 2)
          k = k_norm.call(k_proj.call(x).reshape(batch, length, @kv_heads, @dim)).swapaxes(1, 2)
          v = v_proj.call(x).reshape(batch, length, @kv_heads, @dim).swapaxes(1, 2)
          offset = kv&.offset || 0
          q = rope.call(q, offset: offset)
          k = rope.call(k, offset: offset)
          k, v = kv.update_and_fetch(k, v) if kv
          selection = indexer.call(x, idx)
          quantized = kv.respond_to?(:bits)
          total = (quantized ? k.first : k).shape[2]
          # Sparse prefill uses the same gather + SDPA path as Python on
          # devices without the optional fused indexed-attention kernel.
          sparse = selection && @sparse && !training && !quantized &&
            (length == 1 || (batch == 1 && total >= @min_context))
          output = if sparse
            sparse_attention(q, kv ? kv.keys : k, kv ? kv.values : v, *selection)
          else
            if selection
              ids, valid = selection
              # Drop invalid positions into an extra column, then remove it.
              ids = mx.where(valid, ids, total)
              keep = mx.zeros([batch, length, total + 1], mx.bool_)
              keep = mx.put_along_axis(keep, ids, mx.array(true), -1)
              mask = mx.expand_dims(keep[:ellipsis, 0...total], 1)
            elsif idx && !quantized
              k = mx.depends(k, [idx.keys, idx.values])
            end
            Models.scaled_dot_product_attention(q, k, v, cache: kv, scale: @scale, mask: mask)
          end
          o_proj.call((output.swapaxes(1, 2) * mx.sigmoid(gate)).reshape(batch, length, -1))
        end

        private

        def sparse_attention(q, keys, values, ids, valid)
          mx = MLX::Core
          batch, _, length, = q.shape
          if length == 1
            # Gather only the rows selected for each batch entry and KV head.
            slots = keys.shape[2]
            rows = mx.arange(0, batch * @kv_heads * slots, slots).reshape(batch, -1, 1) + ids
            k = mx.take(keys.reshape(-1, @dim), rows, 0)
            v = mx.take(values.reshape(-1, @dim), rows, 0)
            return Models.scaled_dot_product_attention(q, k, v, scale: @scale, mask: mx.expand_dims(valid, 1))
          end

          # One sequence, with queries as the batch dimension of each SDPA.
          group = @heads / @kv_heads
          chunks = []
          (0...length).step(128) do |start|
            part = start...[start + 128, length].min
            rows = ids[0, part]
            rows = mx.depends(rows, chunks.last) unless chunks.empty?
            mask = valid[0, part].reshape(rows.shape[0], 1, 1, -1)
            outputs = Array.new(@kv_heads) do |g|
              k = mx.expand_dims(mx.take(keys[0, g], rows, 0), 1)
              v = mx.expand_dims(mx.take(values[0, g], rows, 0), 1)
              queries = q[0, (g * group)...((g + 1) * group), part, :all].swapaxes(0, 1)
              Models.scaled_dot_product_attention(mx.expand_dims(queries, 1), k, v, scale: @scale, mask: mask)
            end
            chunks << mx.concatenate(outputs, 2)[:all, 0]
          end
          mx.expand_dims(mx.concatenate(chunks, 0).swapaxes(0, 1), 0)
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        def initialize(args)
          super()
          @top_k = args.num_experts_per_tok
          dim = args.hidden_size
          self.gate = MLX::NN::Linear.new(dim, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(dim, args.moe_intermediate_size, args.num_experts)
          self.shared_expert = Shared::GatedMLP.new(dim, args.shared_expert_intermediate_size)
          self.shared_expert_gate = MLX::NN::Linear.new(dim, 1, bias: false)
        end

        def call(x)
          mx = MLX::Core
          indices, scores = Shared::Experts.select(gate.call(x.astype(mx.float32)), @top_k)
          weights = mx.softmax(scores, axis: -1)
          routed = (switch_mlp.call(x, indices) * mx.expand_dims(weights, -1)).sum(-2)
          routed.astype(x.dtype) + mx.sigmoid(shared_expert_gate.call(x)) * shared_expert.call(x)
        end
      end

      def self.keep_last(x, n, lengths)
        mx = MLX::Core
        return mx.contiguous(x[:all, -n..]) unless lengths

        positions = mx.expand_dims(mx.clip(lengths, 0, x.shape[1] - n), 1) + mx.arange(n)
        positions = mx.expand_dims(positions, -1) if x.ndim == 3
        mx.take_along_axis(x, positions, 1)
      end

      class NGramEmbedding < MLX::NN::Module
        attr_reader :head_vocab_sizes, :eos_token_id

        MASK64 = (1 << 64) - 1
        GAMMA = 0x9e3779b97f4a7c15

        def initialize(args, ple_layer_index)
          super()
          mx = MLX::Core
          @n = args.ngram_size
          @heads = args.heads_per_ngram
          @eos_token_id = Array(args.eos_token_id).first
          count = (@n - 1) * @heads
          # The prime table sizes continue where the previous PLE layer ended.
          p = args.ngram_vocab_size_base - 1
          (ple_layer_index * count).times { p = next_prime(p) }
          @head_vocab_sizes = Array.new(count) { p = next_prime(p) }
          self.ngram_embedding = @head_vocab_sizes.map { |size| MLX::NN::Embedding.new(size, args.ple_embed_dim / count) }
          seed = args.seed + 10_007 * ple_layer_index
          half = [1, ((1 << 63) - 1) / args.vocab_size / 2].max
          mults = Array.new(@n) { |i| 2 * (splitmix64(seed + GAMMA * (i + 1)) % half) + 1 }
          @multipliers = mx.array(mults, dtype: mx.int64)
          @sizes = mx.array(@head_vocab_sizes, dtype: mx.int64)
        end

        def constant(name)
          case name
          when "layer_multipliers" then @multipliers
          when "ngram_heads_vocab_sizes" then @sizes
          when "ngram_heads_offsets" then MLX::Core.cumsum(@sizes, 0) - @sizes
          end
        end

        def call(ids, cache = nil)
          mx = MLX::Core
          batch, length = ids.shape
          # Store the suffix XORed with EOS. Zero-filled cache rows then
          # represent an empty prompt when sequences are batched together.
          previous = cache&.[](3)
          previous = previous ? previous ^ @eos_token_id : mx.full([batch, @n - 1], @eos_token_id, ids.dtype)
          history = mx.concatenate([previous, ids], 1)
          cache[3] = Qwen4Exp.keep_last(history, @n - 1, cache.lengths) ^ @eos_token_id if cache
          history = history.astype(mx.int64)
          mixed = history[:all, (@n - 1)..] * @multipliers[0]
          earlier = nil
          tables = []
          (1...@n).each do |s|
            start = @n - 1 - s
            older = history[:all, start...(start + length)]
            # An EOS boundary hides all still older tokens from this n-gram.
            earlier = earlier ? mx.where(mx.equal(earlier, @eos_token_id), @eos_token_id, older) : older
            mixed = mx.bitwise_xor(mixed, earlier * @multipliers[s])
            first = (s - 1) * @heads
            rows = mx.expand_dims(mixed, -1) % @sizes[first...(first + @heads)]
            @heads.times { |h| tables << ngram_embedding[first + h].call(rows[:ellipsis, h]) }
          end
          mx.concatenate(tables, -1)
        end

        private

        def next_prime(n)
          loop do
            n += 1
            return n if n == 2
            next if n < 2 || n.even?
            return n unless (3..Integer.sqrt(n)).step(2).any? { |d| (n % d).zero? }
          end
        end

        def splitmix64(x)
          x = (x + GAMMA) & MASK64
          x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
          x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK64
          (x ^ (x >> 31)) & MASK64
        end
      end

      # Per-layer embedding (PLE) gates an n-gram value into every residual
      # stream and convolves it with a dilation equal to the n-gram width.
      class PLELayer < MLX::NN::Module
        def initialize(args, index)
          super()
          @d = args.hidden_size
          @hc = args.hc_count
          dim = @d * @hc
          self.ple_embedding = NGramEmbedding.new(args, index)
          self.key_proj = MLX::NN::Linear.new(args.ple_embed_dim, dim, bias: false)
          self.value_proj = MLX::NN::Linear.new(args.ple_embed_dim, @d, bias: false)
          self.norm_key = GroupedRMSNorm.new(args)
          self.norm_query = GroupedRMSNorm.new(args)
          self.norm_conv = GroupedRMSNorm.new(args)
          kernel = args.ple_conv_kernel_size
          @keep = (kernel - 1) * args.ngram_size
          self.conv1d = MLX::NN::Conv1d.new(dim, dim, kernel, groups: dim, dilation: args.ngram_size, bias: false)
        end

        def call(hidden, ids, cache: nil, mask: nil)
          mx = MLX::Core
          batch, length, dim = hidden.shape
          ids = mx.where(mask, ids, ple_embedding.eos_token_id) if mask
          emb = ple_embedding.call(ids, cache)
          key = norm_key.call(key_proj.call(emb)).reshape(batch, length, @hc, @d)
          query = norm_query.call(hidden).reshape(batch, length, @hc, @d)
          gate = (key * query).sum(axis: -1, keepdims: true) / Math.sqrt(@d)
          gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
          gated = (mx.sigmoid(gate) * mx.expand_dims(value_proj.call(emb), 2)).reshape(batch, length, dim)
          gated = mx.where(mx.expand_dims(mask, -1), gated, 0) if mask
          x = norm_conv.call(gated)
          prev = cache&.[](2) || mx.zeros([batch, @keep, dim], x.dtype)
          full = mx.concatenate([prev, x], 1)
          cache[2] = Qwen4Exp.keep_last(full, @keep, cache.lengths) if cache && @keep.positive?
          gated + MLX::NN.silu(conv1d.call(full))
        end
      end

      class GatedResidual < MLX::NN::Module
        def initialize(args, combine: true)
          super()
          @hc = args.hc_count
          @dim = args.hidden_size
          @rank = args.hc_lowrank
          @combine = combine
          width = @hc * @dim
          self.hc_norm = GroupedRMSNorm.new(args)
          self.input_mix_weight_down = MLX::NN::Linear.new(width, @rank + (combine ? @hc : 0), bias: false)
          self.input_mix_weight_up = MLX::NN::Linear.new(@rank, width, bias: false)
        end

        def call(hyper)
          mx = MLX::Core
          batch, length, = hyper.shape
          normed = hc_norm.call(hyper)
          down = input_mix_weight_down.call(normed)
          w = MLX::NN.silu(down[:ellipsis, 0...@rank] / @hc)
          w = mx.sigmoid(input_mix_weight_up.call(w))
          mixed = (w * normed).reshape(batch, length, @hc, @dim).mean(-2)
          return mixed unless @combine

          [mixed, mx.sigmoid(down[:ellipsis, @rank..] / @hc) * 2]
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :layer_type

        def initialize(args, index)
          super()
          @layer_type = args.layer_types.fetch(index)
          if @layer_type == "linear_attention"
            self.linear_attn = GatedDeltaNet.new(args)
          else
            self.self_attn = Attention.new(args)
          end
          self.mlp = SparseMoeBlock.new(args)
          ple_index = args.ple_layer_ids.index(index + 1)
          self.ple = PLELayer.new(args, ple_index) if ple_index
          self.attn_hyper_connection = GatedResidual.new(args)
          self.mlp_hyper_connection = GatedResidual.new(args)
        end

        def call(h, ids:, mask:, conv_mask:, cache:)
          h = h + ple.call(h, ids, cache: cache, mask: conv_mask) if self[:ple]
          x, gates = attn_hyper_connection.call(h)
          x = if @layer_type == "linear_attention"
            linear_attn.call(x, mask: conv_mask, cache: cache)
          else
            self_attn.call(x, mask: mask, cache: cache)
          end
          h = inject(h, x, gates)
          x, gates = mlp_hyper_connection.call(h)
          inject(h, mlp.call(x), gates)
        end

        private

        def inject(h, x, gates)
          mx = MLX::Core
          h + (mx.expand_dims(x, -2) * mx.expand_dims(gates, -1)).reshape(h.shape)
        end
      end

      class Qwen4ExpModel < MLX::NN::Module
        def initialize(args)
          super()
          @hc = args.hc_count
          @first_attention = args.layer_types.index("full_attention")
          @first_linear = args.layer_types.index("linear_attention")
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DecoderLayer.new(args, i) }
          self.hyper_connection_mixer = GatedResidual.new(args, combine: false)
        end

        def call(ids, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(ids)
          mask = Models.create_attention_mask(h, cache&.[](@first_attention)&.[](0)) if @first_attention
          conv_mask = Models.create_ssm_mask(h, cache&.[](@first_linear)) if @first_linear
          h = MLX::Core.tile(h, [1, 1, @hc])
          layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, conv_mask: conv_mask, cache: cache&.[](i), ids: ids)
          end
          hyper_connection_mixer.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args, :model_type

        FOLD_ONE = %w[
          q_layernorm.weight k_layernorm.weight q_norm.weight k_norm.weight hc_norm.weight
          norm_key.weight norm_query.weight norm_conv.weight
        ].freeze
        CONSTANTS = %w[layer_multipliers ngram_heads_vocab_sizes ngram_heads_offsets].freeze

        def initialize(args)
          super()
          @args = args
          @model_type = args.model_type
          self.model = Qwen4ExpModel.new(args.text)
          unless args.text.tie_word_embeddings
            self.lm_head = MLX::NN::Linear.new(args.text.hidden_size, args.text.vocab_size, bias: false)
          end
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          out = model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          @args.text.tie_word_embeddings ? model.embed_tokens.as_linear(out) : lm_head.call(out)
        end

        def layers = model.layers

        def quant_predicate
          ->(path, _module) { !path.end_with?("mlp.gate") }
        end

        def make_cache
          layers.map do |layer|
            if layer.layer_type == "full_attention"
              CacheList.new(KVCache.new, KVCache.new)
            else
              ArraysCache.new(layer[:ple] ? 4 : 2)
            end
          end
        end

        def sanitize(weights)
          mx = MLX::Core
          fold = weights.keys.any? do |key|
            key.start_with?("model.language_model.") ||
              (key.start_with?("language_model.") && key.include?(".ngram_embedding.shards."))
          end
          out = {}
          weights.each do |key, value|
            next if key.start_with?("mtp.", "model.mtp.", "model.visual.", "visual.", "vision_tower.")

            key = key.delete_prefix("language_model.").sub(/\Amodel\.language_model\./, "model.")
            if key.include?(".ple_embedding.") && CONSTANTS.include?(key.split(".").last)
              table = ngram_table(key)
              expected = table.constant(key.split(".").last)
              unless mx.array_equal(expected, value.astype(expected.dtype))
                raise ArgumentError, "#{key} does not match the configured n-gram seed and hash parameters"
              end
              next
            end
            key = key.sub(/\.ngram_embedding\.shard_(\d+)\./, '.ngram_embedding.shards.\1.')
            if key.end_with?("mlp.experts.gate_up_proj")
              prefix = key.delete_suffix("experts.gate_up_proj")
              gate, up = mx.split(value, 2, -2)
              out[prefix + "switch_mlp.gate_proj.weight"] = gate
              out[prefix + "switch_mlp.up_proj.weight"] = up
              next
            elsif key.end_with?("mlp.experts.down_proj")
              key = key.delete_suffix("experts.down_proj") + "switch_mlp.down_proj.weight"
            elsif key.end_with?("conv1d.weight") && value.ndim == 3 && value.shape[1] == 1
              value = value.transpose(0, 2, 1)
            end
            value = value + 1.0 if fold && key.end_with?(*FOLD_ONE)
            out[key] = value
          end
          merge_injections!(out)
          split_ngram_tables!(out)
          out
        end

        private

        def ngram_table(key)
          index = key[/\.layers\.(\d+)\./, 1]
          layers.fetch(Integer(index)).ple.ple_embedding
        end

        def merge_injections!(out)
          out.keys.grep(/block_inject_weight\.weight\z/).each do |key|
            prefix = key.delete_suffix("block_inject_weight.weight")
            %w[weight scales biases].each do |suffix|
              down = "#{prefix}input_mix_weight_down.#{suffix}"
              inject = "#{prefix}block_inject_weight.#{suffix}"
              next unless out.key?(down) && out.key?(inject)

              out[down] = MLX::Core.concatenate([out[down], out.delete(inject)], -2)
            end
          end
        end

        # HF shards have uniform row counts. The independent embedding tables
        # use prime sizes and may span two or more consecutive shards.
        def split_ngram_tables!(out)
          out.keys.grep(/ngram_embedding\.shards\.0\.weight\z/).each do |key|
            prefix = key.delete_suffix("shards.0.weight")
            count = out.keys.count { |k| k.start_with?("#{prefix}shards.") && k.end_with?(".weight") }
            sizes = ngram_table(key).head_vocab_sizes
            %w[weight scales biases].each do |suffix|
              next unless out.key?("#{prefix}shards.0.#{suffix}")

              shards = Array.new(count) { |i| out.delete("#{prefix}shards.#{i}.#{suffix}") }
              rows = shards.first.shape.first
              start = 0
              sizes.each_with_index do |size, head|
                finish = start + size
                pieces = (start / rows..(finish - 1) / rows).map do |i|
                  lo = [start - i * rows, 0].max
                  hi = [finish - i * rows, rows].min
                  shards.fetch(i)[lo...hi]
                end
                out["#{prefix}#{head}.#{suffix}"] = MLX::Core.concatenate(pieces, 0)
                start = finish
              end
            end
          end
        end
      end

      Models.register("qwen4_exp", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "switch_layers"
require_relative "activations"
require_relative "../kernels"

module MlxLm
  module Models
    module MuseSpark
      TOKENIZER_DEFAULTS = {
        "chat_template_type" => "muse_spark",
        "tool_parser_type" => "muse_spark",
        "eos_token_ids" => [200_001, 200_008],
      }.freeze

      class TextArgs < BaseModelArgs
        field :hidden_size
        field :num_attention_heads
        field :num_key_value_heads
        field :head_dim
        field :num_hidden_layers
        field :vocab_size
        field :rms_norm_eps
        field :post_norm_eps
        field :rope_parameters
        field :layer_rope_theta
        field :layer_types
        field :sliding_window
        field :final_logit_softcapping
        field :output_multiplier
        field :num_local_experts
        field :num_experts_per_tok
        field :moe_hidden_size
        field :moe_intermediate_size
        field :qk_scale_factor, default: 5.4730064863875
        field :routed_scaling_factor, default: 1.0
        field :num_shared_experts, default: 0
        field :mlp_layer_types, default: nil
        attr_reader :rope_theta

        def initialize(**kwargs)
          super
          if @num_shared_experts.to_i.positive? || @mlp_layer_types&.any? { |type| type != "sparse" }
            raise NotImplementedError, "Dense feed-forward layers are not supported by Muse Spark"
          end
          @rope_theta = @rope_parameters.fetch("rope_theta")
        end
      end

      class VisionArgs < BaseModelArgs
        field :hidden_size, default: 1536
        field :intermediate_size, default: 8960
        field :num_hidden_layers, default: 50
        field :num_attention_heads, default: 16
        field :num_channels, default: 3
        field :patch_size, default: 14
        field :patch_temporal, default: 2
        field :merge_size, default: 2
        field :pos_emb_height, default: 32
        field :pos_emb_width, default: 32
        field :layer_norm_eps, default: 1e-5
        field :rope_parameters, default: {}.freeze
        field :layer_types, default: nil
        field :use_ij_pos_encoding, default: false
        attr_reader :head_dim, :grid_size

        def initialize(**kwargs)
          super
          unless @pos_emb_height == @pos_emb_width
            raise NotImplementedError, "Muse Spark requires a square position table"
          end

          @head_dim = @hidden_size / @num_attention_heads
          @grid_size = @pos_emb_height
          @layer_types ||= Array.new(@num_hidden_layers) do |i|
            i % 4 == 3 || i == @num_hidden_layers - 1 ? "full_attention" : "window_attention"
          end
        end
      end

      class ModelArgs < BaseModelArgs
        field :model_type, default: "muse_spark"
        field :text_config
        field :vision_config, default: nil
        field :image_token_id, default: 200_092
        field :out_hidden_size, default: nil
        field :projector_hidden_size, default: nil
        attr_reader :text, :vision

        def initialize(**kwargs)
          super
          @text = TextArgs.from_dict(@text_config)
          if @vision_config && !@vision_config.empty?
            @vision = VisionArgs.from_dict(@vision_config)
            @out_hidden_size ||= @vision.hidden_size * @vision.merge_size**2
            @projector_hidden_size ||= @out_hidden_size
          end
        end
      end

      class InputScaleRMSNorm < MLX::NN::Module
        attr_reader :eps

        def initialize(dims, eps:)
          super()
          self.weight = MLX::Core.ones([dims])
          @eps = eps
        end

        def call(x)
          MLX::Core.rms_norm(weight * x, nil, @eps)
        end
      end

      def self.residual_gate_coefficients(gate, temperature: 0.3, eps: 1e-3)
        mx = MLX::Core
        logits = gate.astype(mx.float32) / temperature
        beta = mx.sigmoid(logits)
        alpha = mx.sqrt(mx.maximum(mx.sigmoid(-logits) * (beta + 1.0), eps))
        [alpha, beta]
      end

      def self.interleave_rope_rows(weight, head_dim)
        shape = weight.shape
        weight.reshape(-1, 2, head_dim / 2, *shape.drop(1)).swapaxes(1, 2).reshape(shape)
      end

      def self.row_parallel_linear(linear, x, group)
        raise ArgumentError, "Row-parallel projections must have no bias" if linear[:bias]

        rows = linear.weight.shape[0] / group.size
        block = linear.weight[(group.rank * rows)...((group.rank + 1) * rows)]
        Models.gather_last_axis(MLX::Core.matmul(x, block.T), group)
      end

      # Large expert tensors exceed the copy size of a single MLX kernel.
      # Only shard packed matrices and their block scales. Global NVFP4
      # scales are per expert and are shared by all ranks.
      def self.shard_experts_inplace(mod, direction, group)
        mx = MLX::Core
        mod.parameters.each do |key, value|
          next unless value.is_a?(MLX::Core::Array) && value.ndim >= 3

          axis = direction == "all-to-sharded" ? -2 : -1
          width = value.shape[axis] / group.size
          range = (group.rank * width)...((group.rank + 1) * width)
          step = [1, (1 << 31) / (2 * (value.size / value.shape[0]))].max
          chunks = (0...value.shape[0]).step(step).map do |i|
            part = value[i...(i + step)]
            part = axis == -2 ? part[:ellipsis, range, :all] : part[:ellipsis, range]
            part = mx.contiguous(part)
            mx.eval(part)
            part
          end
          mod[key] = chunks.one? ? chunks.first : mx.concatenate(chunks, 0)
        end
      end

      class Attention < MLX::NN::Module
        attr_reader :n_heads, :n_kv_heads, :head_dim

        def initialize(args, use_rope:)
          super()
          @n_heads = args.num_attention_heads
          @n_kv_heads = args.num_key_value_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          @query_scale = args.qk_scale_factor
          @eps = args.rms_norm_eps
          @rope_base = args.rope_theta if use_rope
          output = 2 * (@n_heads + @n_kv_heads) * @head_dim
          self.qkvg_proj = MLX::NN::Linear.new(args.hidden_size, output, bias: false)
          self.o_proj = MLX::NN::Linear.new(@n_heads * @head_dim, args.hidden_size, bias: false)
        end

        def call(x, mask: nil, cache: nil)
          batch, length, = x.shape
          q_dim = @n_heads * @head_dim
          kv_dim = @n_kv_heads * @head_dim
          qkvg = qkvg_proj.call(x)
          options = {
            n_heads: @n_heads, n_kv_heads: @n_kv_heads, head_dim: @head_dim,
            eps: @eps, query_scale: @query_scale,
          }
          q, k = if @rope_base
            Kernels.qk_norm_rope(qkvg, **options, rope_base: @rope_base, offset: cache&.offset || 0)
          else
            Kernels.qk_norm(qkvg, **options)
          end
          _, v, gate = MLX::Core.split(qkvg, [q_dim + kv_dim, q_dim + 2 * kv_dim], -1)
          q = q.swapaxes(1, 2)
          k = k.swapaxes(1, 2)
          v = v.reshape(batch, length, @n_kv_heads, -1).swapaxes(1, 2)
          k, v = cache.update_and_fetch(k, v) if cache
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: mask)
          o_proj.call(Kernels.rms_norm_sigmoid_gate(out, gate, eps: @eps))
        end

        def shard(group)
          q_dim = @n_heads * @head_dim
          kv_dim = @n_kv_heads * @head_dim
          segments = [q_dim, q_dim + kv_dim, q_dim + 2 * kv_dim]
          self.qkvg_proj = MLX::NN.shard_linear(qkvg_proj, "all-to-sharded", segments: segments, group: group)
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @n_heads /= group.size
          @n_kv_heads /= group.size
        end
      end

      class PreciseSwiGLU < MLX::NN::Module
        def call(x, gate)
          Activations.precise_swiglu(x, gate, x)
        end
      end

      class MoEGate < MLX::NN::Module
        def initialize(dim, num_experts)
          super()
          self.weight = MLX::Core.zeros([num_experts, dim])
          self.e_score_correction_bias = MLX::Core.zeros([num_experts])
        end
      end

      class MoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          dim = args.hidden_size
          compressed = args.moe_hidden_size
          @top_k = args.num_experts_per_tok
          @route_scale = args.routed_scaling_factor
          @router_multiplier = args.output_multiplier
          self.gate = MoEGate.new(dim, args.num_local_experts)
          self.pre_expert_proj = MLX::NN::Linear.new(dim, compressed, bias: false)
          self.pre_expert_norm = MLX::NN::RMSNorm.new(compressed, eps: args.rms_norm_eps)
          self.experts = SwitchLayers::SwitchGLU.new(
            compressed, args.moe_intermediate_size, args.num_local_experts, activation: PreciseSwiGLU.new
          )
          experts.post_expert_norm = InputScaleRMSNorm.new(compressed, eps: args.post_norm_eps)
          self.post_expert_proj = MLX::NN::Linear.new(compressed, dim, bias: false)
        end

        def call(x)
          mx = MLX::Core
          group = @sharding_group
          x = MLX::NN.sum_gradients(group).call(x) if group
          split = group && group.size > 1 && x.size / x.shape[-1] <= 8 &&
            pre_expert_proj.is_a?(MLX::NN::Linear) && post_expert_proj.is_a?(MLX::NN::Linear)
          logits = mx.matmul(x.astype(mx.float32), gate.weight.T)
          indices, weights = Kernels.expert_routing(
            logits, gate.e_score_correction_bias, top_k: @top_k,
            multiplier: @router_multiplier, score_eps: 1e-15, route_scale: @route_scale
          )
          h = split ? MuseSpark.row_parallel_linear(pre_expert_proj, x, group) : pre_expert_proj.call(x)
          h = experts.call(pre_expert_norm.call(h), indices)
          h = mx.all_sum(h, group: group) if group
          norm = experts.post_expert_norm
          h = Kernels.post_expert_norm_combine(h, weights, norm_weight: norm.weight, eps: norm.eps)
          split ? MuseSpark.row_parallel_linear(post_expert_proj, h, group) : post_expert_proj.call(h)
        end
      end

      class TransformerBlock < MLX::NN::Module
        attr_reader :use_sliding

        def initialize(args, use_rope:, use_sliding:)
          super()
          dim = args.hidden_size
          @use_sliding = use_sliding
          @post_norm_eps = args.post_norm_eps
          self.input_layernorm = MLX::NN::RMSNorm.new(dim, eps: args.rms_norm_eps)
          self.self_attn = Attention.new(args, use_rope: use_rope)
          self.pre_feedforward_layernorm = MLX::NN::RMSNorm.new(dim, eps: args.rms_norm_eps)
          self.mlp = MoE.new(args)
          self.post_feedforward_layernorm = InputScaleRMSNorm.new(dim, eps: args.post_norm_eps)
          gate = MLX::Core.zeros([dim])
          self.add_attn_alpha, self.add_attn_beta = MuseSpark.residual_gate_coefficients(gate)
          self.add_ffn_alpha, self.add_ffn_beta = MuseSpark.residual_gate_coefficients(gate)
        end

        def call(x, mask: nil, cache: nil, attn_input: nil, next_norm: nil)
          attn_input ||= input_layernorm.call(x).astype(MLX::Core.bfloat16)
          r = self_attn.call(attn_input, mask: mask, cache: cache)
          h, ffn_input = Kernels.norm_add_norm(
            r, x, alpha: add_attn_alpha, beta: add_attn_beta, post_weight: nil,
            post_eps: @post_norm_eps, next_norm: pre_feedforward_layernorm
          )
          post = post_feedforward_layernorm
          Kernels.norm_add_norm(
            mlp.call(ffn_input), h, alpha: add_ffn_alpha, beta: add_ffn_beta,
            post_weight: post.weight, post_eps: post.eps, next_norm: next_norm
          )
        end
      end

      class WeightlessRMSNorm < MLX::NN::Module
        def initialize(eps: 1e-5)
          super()
          @eps = eps
        end

        def call(x)
          MLX::Core.rms_norm(x, nil, @eps)
        end
      end

      class PreciseLayerNorm < MLX::NN::LayerNorm
        def call(x)
          mx = MLX::Core
          out = mx.layer_norm(x.astype(mx.float32), weight.astype(mx.float32), bias.astype(mx.float32), @eps)
          out.astype(x.dtype)
        end
      end

      def self.precise_gelu(x)
        MLX::NN.gelu(x.astype(MLX::Core.float32)).astype(x.dtype)
      end

      def self.splice_vision_embeddings(residual, input_ids, vision_embeds:, patch_token_id:)
        return residual if vision_embeds.shape.first.zero?

        mx = MLX::Core
        mask = mx.equal(input_ids, patch_token_id)
        positions = mx.cumsum(mask.flatten).reshape(mask.shape) - 1
        indices = mx.clip(positions, 0, vision_embeds.shape.first - 1)
        rows = mx.take(vision_embeds, indices, 0).astype(residual.dtype)
        mx.where(mx.expand_dims(mask, -1), rows, residual)
      end

      def self.pixel_shuffle_downsample(x, grid_h:, grid_w:, factor: 2)
        channels = x.shape[-1]
        h = grid_h / factor
        w = grid_w / factor
        x = x.reshape(h, factor, w, factor, channels).transpose([0, 2, 4, 1, 3])
        x.reshape(h * w, channels * factor * factor)
      end

      # Round endpoints in the table dtype and compute the step in float32.
      def self.linspace(start, finish, steps, dtype:)
        mx = MLX::Core
        return mx.array([start], dtype: dtype) if steps == 1

        first = mx.array(start, dtype: dtype).astype(mx.float32)
        last = mx.array(finish, dtype: dtype).astype(mx.float32)
        step = (last - first) / (steps - 1)
        i = mx.arange(steps)
        mx.where(i < steps / 2, first + step * i, last - step * (steps - 1 - i)).astype(dtype)
      end

      # Bilinear sampling of a square position table, without aligning
      # corners. Out-of-bounds corners contribute zero.
      def self.position_embedding(table, size:, grid_h:, grid_w:, ij:)
        mx = MLX::Core
        dtype = table.dtype
        pos_h = linspace(-1 + 1.0 / grid_h, 1 - 1.0 / grid_h, grid_h, dtype: dtype)
        pos_w = linspace(-1 + 1.0 / grid_w, 1 - 1.0 / grid_w, grid_w, dtype: dtype)
        t = mx.arange(grid_h * grid_w)
        if ij
          x = mx.take(pos_w, t % grid_w, 0)
          y = mx.take(pos_h, mx.floor_divide(t, grid_w), 0)
        else
          x = mx.take(pos_h, t % grid_h, 0)
          y = mx.take(pos_w, mx.floor_divide(t, grid_h), 0)
        end
        ix = ((x.astype(mx.float32) + 1) * size - 1) / 2
        iy = ((y.astype(mx.float32) + 1) * size - 1) / 2
        x0 = mx.floor(ix)
        y0 = mx.floor(iy)
        table = table.astype(mx.float32)
        out = mx.zeros([grid_h * grid_w, table.shape[-1]], mx.float32)
        corners = [
          [x0, y0, (x0 + 1 - ix) * (y0 + 1 - iy)],
          [x0 + 1, y0, (ix - x0) * (y0 + 1 - iy)],
          [x0, y0 + 1, (x0 + 1 - ix) * (iy - y0)],
          [x0 + 1, y0 + 1, (ix - x0) * (iy - y0)],
        ]
        corners.each do |cx, cy, weight|
          inside = (cx >= 0) & (cx < size) & (cy >= 0) & (cy < size)
          idx = mx.clip(cy, 0, size - 1) * size + mx.clip(cx, 0, size - 1)
          rows = mx.take(table, idx.astype(mx.int32), 0)
          out = out + mx.expand_dims(mx.where(inside, weight, 0), -1) * rows
        end
        out.astype(dtype)
      end

      def self.attention_tiles(grid_h:, grid_w:, tile:)
        return if grid_h <= tile && grid_w <= tile

        mx = MLX::Core
        positions = mx.arange(grid_h * grid_w).reshape(grid_h, grid_w)
        groups = Hash.new { |h, shape| h[shape] = [] }
        (0...grid_h).step(tile) do |row|
          (0...grid_w).step(tile) do |column|
            block = positions[row...(row + tile), column...(column + tile)]
            groups[block.shape] << block.flatten
          end
        end
        indices = groups.values.map { |group| mx.stack(group) }
        order = mx.concatenate(indices.map(&:flatten), 0)
        [indices, mx.argsort(order)]
      end

      class VisionRoPE2D < MLX::NN::Module
        def initialize(head_dim:, theta: 10_000.0)
          super()
          mx = MLX::Core
          powers = mx.arange(0, head_dim / 4, 1, mx.float32) * 4.0 / head_dim
          @inv_freq = mx.reciprocal(mx.power(theta.to_f, powers))
        end

        def call(grid_h:, grid_w:)
          mx = MLX::Core
          shape = [grid_h, grid_w, @inv_freq.shape.first]
          fw = mx.arange(1, grid_w + 1, 1, mx.float32).reshape(1, -1, 1) * @inv_freq
          fh = mx.arange(1, grid_h + 1, 1, mx.float32).reshape(-1, 1, 1) * @inv_freq
          freqs = mx.concatenate([mx.broadcast_to(fw, shape), mx.broadcast_to(fh, shape)], -1)
          freqs = freqs.reshape(1, grid_h * grid_w, 1, -1)
          [mx.cos(freqs), mx.sin(freqs)]
        end
      end

      def self.apply_vision_rope(x, cos:, sin:)
        a = x[:ellipsis, (0..).step(2)]
        b = x[:ellipsis, (1..).step(2)]
        MLX::Core.stack([a * cos - b * sin, b * cos + a * sin], -1).reshape(x.shape).astype(x.dtype)
      end

      class VisionAttention < MLX::NN::Module
        def initialize(args)
          super()
          dim = args.hidden_size
          @heads = args.num_attention_heads
          @head_dim = args.head_dim
          @scale = @head_dim**-0.5
          self.qkv_proj = MLX::NN::Linear.new(dim, 3 * dim, bias: true)
          self.proj = MLX::NN::Linear.new(dim, dim, bias: true)
        end

        def call(x, cos:, sin:, tiles: nil)
          mx = MLX::Core
          count = x.shape[0]
          shape = [1, count, @heads, @head_dim]
          q, k, v = mx.split(qkv_proj.call(x), 3, -1)
          q = MuseSpark.apply_vision_rope(q.reshape(shape), cos: cos, sin: sin)
          k = MuseSpark.apply_vision_rope(k.reshape(shape), cos: cos, sin: sin)
          v = v.reshape(shape)
          if tiles
            groups, order = tiles
            chunks = groups.map do |indices|
              parts = [q, k, v].map { |a| mx.take(a[0], indices, 0) }
              attention(*parts).reshape(-1, @heads, @head_dim)
            end
            out = mx.take(mx.concatenate(chunks, 0), order, 0)
          else
            out = attention(q, k, v)
          end
          proj.call(out.reshape(count, -1))
        end

        private

        def attention(q, k, v)
          parts = [q, k, v].map { |a| a.swapaxes(1, 2) }
          MLX::Core.scaled_dot_product_attention(*parts, scale: @scale, mask: nil).swapaxes(1, 2)
        end
      end

      class VisionMLP < MLX::NN::Module
        def initialize(args)
          super()
          self.fc1 = MLX::NN::Linear.new(args.hidden_size, args.intermediate_size, bias: true)
          self.fc2 = MLX::NN::Linear.new(args.intermediate_size, args.hidden_size, bias: true)
        end

        def call(x)
          fc2.call(MuseSpark.precise_gelu(fc1.call(x)))
        end
      end

      class VisionBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.norm1 = PreciseLayerNorm.new(args.hidden_size, eps: args.layer_norm_eps)
          self.attn = VisionAttention.new(args)
          self.norm2 = PreciseLayerNorm.new(args.hidden_size, eps: args.layer_norm_eps)
          self.mlp = VisionMLP.new(args)
        end

        def call(x, cos:, sin:, tiles: nil)
          x = x + attn.call(norm1.call(x), cos: cos, sin: sin, tiles: tiles)
          x + mlp.call(norm2.call(x))
        end
      end

      class VisionAdapter < MLX::NN::Module
        def initialize(input_dims, dims)
          super()
          self.fc1 = MLX::NN::Linear.new(input_dims, dims, bias: false)
          self.fc2 = MLX::NN::Linear.new(dims, dims, bias: false)
        end

        def call(x)
          MuseSpark.precise_gelu(fc2.call(MuseSpark.precise_gelu(fc1.call(x))))
        end
      end

      class VisionPatchEmbedder < MLX::NN::Module
        def initialize(args)
          super()
          patch_dim = args.num_channels * args.patch_size**2 * args.patch_temporal
          self.patch_embedding = MLX::NN::Linear.new(patch_dim, args.hidden_size, bias: false)
          self.position_embedding_table = MLX::NN::Embedding.new(args.grid_size**2, args.hidden_size)
        end
      end

      class VisionTower < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.patch_embedder = VisionPatchEmbedder.new(args)
          self.ln_pre = PreciseLayerNorm.new(args.hidden_size, eps: args.layer_norm_eps)
          self.rope = VisionRoPE2D.new(head_dim: args.head_dim, theta: args.rope_parameters.fetch("rope_theta", 10_000.0))
          self.layers = Array.new(args.num_hidden_layers) { VisionBlock.new(args) }
          self.ln_post = PreciseLayerNorm.new(args.hidden_size, eps: args.layer_norm_eps)
        end

        def call(pixel_values)
          mx = MLX::Core
          channels, height, width = pixel_values.shape
          patch = @args.patch_size
          temporal = @args.patch_temporal
          factor = @args.merge_size
          multiple = patch * factor
          unless (height % multiple).zero? && (width % multiple).zero?
            raise ArgumentError, "Image size #{height}x#{width} must be a multiple of #{multiple}"
          end

          gh = height / patch
          gw = width / patch
          image = mx.broadcast_to(mx.expand_dims(pixel_values, 0), [temporal, channels, height, width])
          patches = image.reshape(temporal, channels, gh, patch, gw, patch).transpose([2, 4, 0, 1, 3, 5])
          h = patch_embedder.patch_embedding.call(patches.reshape(gh * gw, -1))
          positions = MuseSpark.position_embedding(
            patch_embedder.position_embedding_table.weight, size: @args.grid_size, grid_h: gh, grid_w: gw,
            ij: @args.use_ij_pos_encoding
          )
          h = ln_pre.call(h + positions)
          cos, sin = rope.call(grid_h: gh, grid_w: gw)
          tiles = MuseSpark.attention_tiles(grid_h: gh, grid_w: gw, tile: @args.grid_size)
          layers.each_with_index do |layer, i|
            full = @args.layer_types[i] == "full_attention"
            h = layer.call(h, cos: cos, sin: sin, tiles: full ? nil : tiles)
          end
          MuseSpark.pixel_shuffle_downsample(ln_post.call(h), grid_h: gh, grid_w: gw, factor: factor)
        end
      end

      class MuseSparkTextModel < MLX::NN::Module
        include Shared::Pipeline

        attr_reader :args, :sliding_window

        def initialize(args)
          super()
          @args = args
          @sliding_window = args.sliding_window
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = args.layer_rope_theta.zip(args.layer_types).map do |theta, type|
            TransformerBlock.new(args, use_rope: !theta.to_f.zero?, use_sliding: type == "sliding_attention")
          end
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def fa_idx
          pipeline_layers.index { |layer| !layer.use_sliding } || 0
        end

        def swa_idx
          pipeline_layers.index(&:use_sliding)
        end

        def embed(inputs)
          MLX::Core.rms_norm(embed_tokens.call(inputs), nil, args.rms_norm_eps)
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          mx = MLX::Core
          h = (input_embeddings || embed(inputs)).astype(mx.float32)
          stages = pipeline_layers
          full = Models.create_attention_mask(h, cache&.[](fa_idx))
          sliding = Models.create_attention_mask(h, cache&.[](swa_idx), window_size: @sliding_window) if swa_idx
          attn_input = nil
          if pipeline_rank < pipeline_size - 1
            h = receive_hidden(h)
            first = stages.first.input_layernorm
            attn_input = Kernels.pre_norm(h, first, dtype: first.weight.dtype)
          end

          # Fuse the following block's normalization with the residual add.
          stages.each_with_index do |layer, i|
            h, attn_input = layer.call(
              h, mask: layer.use_sliding ? sliding : full, cache: cache&.[](i),
              attn_input: attn_input, next_norm: stages[i + 1]&.input_layernorm
            )
          end
          norm.call(send_hidden(h, cache&.last)).astype(mx.bfloat16)
        end
      end

      class MuseSparkModel < MLX::NN::Module
        def initialize(args)
          super()
          self.language_model = MuseSparkTextModel.new(args.text)
          if args.vision
            self.vision_tower = VisionTower.new(args.vision)
            self.vision_adapter = VisionAdapter.new(args.out_hidden_size, args.projector_hidden_size)
            self.vision_projection = MLX::NN::Linear.new(args.projector_hidden_size, args.text.hidden_size, bias: false)
          end
        end

        def layers
          language_model.layers
        end

        def start_idx
          language_model.start_idx
        end

        def end_idx
          language_model.end_idx
        end

        def pipeline(group, split: nil)
          language_model.pipeline(group, split: split)
        end
      end

      class Model < MLX::NN::Module
        ZERO_CENTERED_NORMS = %w[
          input_layernorm.weight pre_feedforward_layernorm.weight post_feedforward_layernorm.weight
          mlp.pre_expert_norm.weight mlp.experts.post_expert_norm.weight
        ].freeze
        RESIDUAL_GATES = {
          "post_attention_residual_gate.gate" => "add_attn",
          "post_feedforward_residual_gate.gate" => "add_ffn",
        }.freeze
        NVFP4_GLOBAL_FACTOR = 6.0 * 448.0

        attr_reader :args, :sharding_group

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = MuseSparkModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.text.hidden_size, args.text.vocab_size, bias: false)
          self.perception_emb_norm = WeightlessRMSNorm.new(eps: args.text.rms_norm_eps) if args.vision
        end

        def encode_image(pixel_values)
          raise ArgumentError, "This checkpoint has no vision tower" unless args.vision

          images = if pixel_values.is_a?(MLX::Core::Array)
            pixel_values.ndim == 3 ? [pixel_values] : Array.new(pixel_values.shape[0]) { |i| pixel_values[i] }
          else
            pixel_values
          end
          raise ArgumentError, "No images" if images.empty?
          raise ArgumentError, "Images must be (C, H, W)" unless images.all? { |image| image.ndim == 3 }

          tower = model.vision_tower
          dtype = tower.patch_embedder.patch_embedding.weight.dtype
          hidden = images.map { |image| model.vision_adapter.call(tower.call(image.astype(dtype))) }
          h = model.vision_projection.call(MLX::Core.concatenate(hidden, 0))
          perception_emb_norm.call(h)
        end

        def embed_inputs(inputs, pixel_values: nil)
          h = model.language_model.embed(inputs)
          return h unless pixel_values

          MuseSpark.splice_vision_embeddings(
            h, inputs, vision_embeds: encode_image(pixel_values), patch_token_id: args.image_token_id
          )
        end

        def call(inputs, cache: nil, input_embeddings: nil, pixel_values: nil)
          mx = MLX::Core
          if pixel_values
            raise ArgumentError, "Pass pixel_values or input_embeddings" if input_embeddings

            input_embeddings = embed_inputs(inputs, pixel_values: pixel_values)
          end
          h = model.language_model.call(inputs, cache: cache, input_embeddings: input_embeddings)
          out = lm_head.call(h.astype(lm_head.weight.dtype))
          out = Models.gather_last_axis(out, @sharding_group) if @sharding_group
          out = out.astype(mx.float32) * args.text.output_multiplier
          cap = args.text.final_logit_softcapping
          Activations.softcap(out, cap)
        end

        def sanitize(weights)
          drop = ["model.audio_tower."]
          drop += %w[model.vision_tower. model.vision_adapter. model.vision_projection.] unless args.vision
          converted = weights.keys.any? { |key| key.end_with?("_alpha") }
          result = {}
          weights.each do |key, value|
            next if key.start_with?(*drop)

            match = key.match(/\A(model\.language_model\.layers\.\d+\.)(.+)\z/)
            if match && !converted
              sanitize_layer!(result, match[1], match[2], value)
            else
              result[key] = value
            end
          end
          result.keys.each do |key|
            if key.end_with?("self_attn.q_proj.weight")
              fuse_attention!(result, key.delete_suffix("q_proj.weight"), vision: false)
            elsif key.start_with?("model.vision_tower.") && key.end_with?(".attn.q_proj.weight")
              fuse_attention!(result, key.delete_suffix("q_proj.weight"), vision: true)
            end
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          heads = args.text.num_key_value_heads
          vocab = args.text.vocab_size
          raise ArgumentError, "Group size must divide num_key_value_heads" unless (heads % group.size).zero?
          raise ArgumentError, "Group size must divide vocab_size" unless (vocab % group.size).zero?

          self.lm_head = MLX::NN.shard_linear(lm_head, "all-to-sharded", group: group)
          @sharding_group = group
          layers.each do |layer|
            layer.self_attn.shard(group)
            layer.mlp.sharding_group = group
            experts = layer.mlp.experts
            MuseSpark.shard_experts_inplace(experts.gate_proj, "all-to-sharded", group)
            MuseSpark.shard_experts_inplace(experts.up_proj, "all-to-sharded", group)
            MuseSpark.shard_experts_inplace(experts.down_proj, "sharded-to-all", group)
          end
          self
        end

        def quant_predicate
          lambda do |path, _|
            index = path[/\Amodel\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate|up|down)_proj\z/, 1]
            !index.nil? && index.to_i.between?(1, args.text.num_hidden_layers - 2)
          end
        end

        def cast_predicate
          ->(key) { !key.end_with?("_alpha", "_beta") }
        end

        def layers
          model.language_model.pipeline_layers
        end

        def make_cache
          layers.map do |layer|
            layer.use_sliding ? RotatingKVCache.new(max_size: args.text.sliding_window) : KVCache.new
          end
        end

        private

        def sanitize_layer!(result, prefix, suffix, value)
          mx = MLX::Core
          experts = prefix + "mlp.experts."
          case suffix
          when *RESIDUAL_GATES.keys
            key = prefix + RESIDUAL_GATES.fetch(suffix)
            result["#{key}_alpha"], result["#{key}_beta"] = MuseSpark.residual_gate_coefficients(value)
          when *ZERO_CENTERED_NORMS
            result[prefix + suffix] = (value.astype(mx.float32) + 1.0).astype(mx.bfloat16)
          when "mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj_weight_scale"
            part = suffix.end_with?("scale") ? "scales" : "weight"
            gate, up = mx.split(value, 2, 1)
            if part == "weight" && value.dtype == mx.uint8
              gate = gate.view(mx.uint32)
              up = up.view(mx.uint32)
            end
            result[experts + "gate_proj.#{part}"] = gate
            result[experts + "up_proj.#{part}"] = up
          when "mlp.experts.gate_up_proj_weight_scale_2"
            result[experts + "gate_proj.global_scale"] = value[:all, 0] * NVFP4_GLOBAL_FACTOR
            result[experts + "up_proj.global_scale"] = value[:all, 1] * NVFP4_GLOBAL_FACTOR
          when "mlp.experts.down_proj"
            result[experts + "down_proj.weight"] = value.dtype == mx.uint8 ? value.view(mx.uint32) : value
          when "mlp.experts.down_proj_weight_scale"
            result[experts + "down_proj.scales"] = value
          when "mlp.experts.down_proj_weight_scale_2"
            result[experts + "down_proj.global_scale"] = value * NVFP4_GLOBAL_FACTOR
          when "mlp.experts.gate_up_proj_input_scale", "mlp.experts.down_proj_input_scale"
            return
          else
            result[prefix + suffix] = value
          end
        end

        def fuse_attention!(result, prefix, vision:)
          projections = vision ? %w[q k v] : %w[q k v gate]
          head_dim = vision ? args.vision.head_dim : args.text.head_dim
          output = vision ? "qkv_proj" : "qkvg_proj"
          parts = vision ? %w[weight bias] : %w[weight scales biases]
          parts.each do |part|
            keys = projections.map { |projection| "#{prefix}#{projection}_proj.#{part}" }
            next unless keys.all? { |key| result.key?(key) }

            q, k, *rest = keys.map { |key| result.delete(key) }
            q = MuseSpark.interleave_rope_rows(q, head_dim)
            k = MuseSpark.interleave_rope_rows(k, head_dim)
            result["#{prefix}#{output}.#{part}"] = MLX::Core.concatenate([q, k, *rest], 0)
          end
        end
      end

      Models.register("muse_spark", Model, ModelArgs)
    end
  end
end

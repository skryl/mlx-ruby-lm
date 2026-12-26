# frozen_string_literal: true

require_relative "../mla"
require_relative "../rope_utils"

module MlxLm
  module Models
    module Shared
      # Store one compressed KV vector and one positional key per token.
      # Decode projects the query into the latent space. Prefill instead
      # expands keys and values per head so it can use the SDPA kernel.
      class LatentAttention < MLX::NN::Module
        attr_reader :num_heads, :q_lora_rank

        def initialize(args, eps:, bias: false, output: :o_proj, scaling: nil, traditional: nil,
                       scale_query: false, scale_latent: false)
          super()
          @num_heads = args.num_attention_heads
          @q_lora_rank = args.q_lora_rank
          @kv_rank = args.kv_lora_rank
          @nope_dim = args.qk_nope_head_dim
          @rope_dim = args.qk_rope_head_dim
          @head_dim = @nope_dim + @rope_dim
          @scale = Models.apply_yarn_mscale(@head_dim**-0.5, scaling)
          @output_name = output
          dim = args.hidden_size
          @query_scale = Math.sqrt(dim.to_f / @q_lora_rank) if scale_query && @q_lora_rank
          @latent_scale = Math.sqrt(dim.to_f / @kv_rank) if scale_latent
          if @q_lora_rank
            self.q_a_proj = MLX::NN::Linear.new(dim, @q_lora_rank, bias: bias)
            self.q_a_layernorm = MLX::NN::RMSNorm.new(@q_lora_rank, eps: eps)
            self.q_b_proj = MLX::NN::Linear.new(@q_lora_rank, @num_heads * @head_dim, bias: false)
          else
            self.q_proj = MLX::NN::Linear.new(dim, @num_heads * @head_dim, bias: false)
          end
          self.kv_a_proj_with_mqa = MLX::NN::Linear.new(dim, @kv_rank + @rope_dim, bias: bias)
          self.kv_a_layernorm = MLX::NN::RMSNorm.new(@kv_rank, eps: eps)
          self.embed_q = MLA::MultiLinear.new(@nope_dim, @kv_rank, @num_heads)
          self.unembed_out = MLA::MultiLinear.new(@kv_rank, args.v_head_dim, @num_heads)
          self[output] = MLX::NN::Linear.new(@num_heads * args.v_head_dim, dim, bias: bias)
          unless traditional.nil?
            self.rope = Models.initialize_rope(
              @rope_dim, args.rope_theta, traditional, scaling,
              max_position_embeddings: args.max_position_embeddings
            )
          end
        end

        def call(x, mask: nil, cache: nil, attn_scale: nil)
          mx = MLX::Core
          b, length, = x.shape
          qr = q_a_layernorm.call(q_a_proj.call(x)) if @q_lora_rank
          query = qr ? q_b_proj.call(qr) : q_proj.call(x)
          query = query.reshape(b, length, @num_heads, @head_dim).swapaxes(1, 2)
          query = query * @query_scale if @query_scale
          q, q_pe = mx.split(query, [@nope_dim], -1)
          compressed, k_pe = mx.split(kv_a_proj_with_mqa.call(x), [@kv_rank], -1)
          latent = mx.expand_dims(kv_a_layernorm.call(compressed), 1)
          latent = latent * @latent_scale if @latent_scale
          k_pe = mx.expand_dims(k_pe, 1)
          if self[:rope]
            offset = cache&.offset || 0
            q_pe = rope.call(q_pe, offset: offset)
            k_pe = rope.call(k_pe, offset: offset)
          end
          if attn_scale
            q = q * attn_scale
            q_pe = q_pe * attn_scale
          end
          latent, k_pe = cache.update_and_fetch(latent, k_pe) if cache
          # A sparse indexer can select cached keys using the same low-rank query.
          latent, k_pe, mask = yield(qr, latent, k_pe) if block_given?
          output = attend(q, q_pe, latent, k_pe, cache, mask)
          output = gate_output(x, output.swapaxes(1, 2))
          self[@output_name].call(output.reshape(b, length, -1))
        end

        # Each rank owns disjoint heads for the query and the two absorbed
        # matrices. The cache still contains the complete shared latent.
        def shard(group)
          query = @q_lora_rank ? :q_b_proj : :q_proj
          self[query] = MLX::NN.shard_linear(self[query], "all-to-sharded", group: group)
          self.g_proj = MLX::NN.shard_linear(g_proj, "all-to-sharded", group: group) if self[:g_proj]
          self[@output_name] = MLX::NN.shard_linear(self[@output_name], "sharded-to-all", group: group)
          @num_heads /= group.size
          start = @num_heads * group.rank
          [embed_q, unembed_out].each do |projection|
            projection.apply { |w| w[start...(start + @num_heads)] }
          end
        end

        def self.absorb_weights!(weights, prefix, args, quantized: true)
          mx = MLX::Core
          source = "#{prefix}.kv_b_proj"
          value = weights.delete("#{source}.weight")
          return unless value

          scales = weights.delete("#{source}.scales")
          if scales
            raise ArgumentError, "Quantized kv_b_proj weights are not supported" unless quantized

            bits = value.shape[-1] * 32 / args.kv_lora_rank
            group_size = args.kv_lora_rank / scales.shape[-1]
            biases = weights.delete("#{source}.biases")
            value = mx.dequantize(value, scales, biases, group_size: group_size, bits: bits)
          end
          value = value.reshape(args.num_attention_heads, args.qk_nope_head_dim + args.v_head_dim, -1)
          key, val = mx.split(value, [args.qk_nope_head_dim], 1)
          {"embed_q" => key.swapaxes(1, 2), "unembed_out" => val}.each do |name, matrix|
            path = "#{prefix}.#{name}"
            matrix = mx.contiguous(matrix)
            if scales
              matrix, weights["#{path}.scales"], weights["#{path}.biases"] =
                mx.quantize(matrix, group_size: group_size, bits: bits)
            end
            weights["#{path}.weight"] = matrix
          end
        end

        private

        def attend(q, q_pe, latent, k_pe, cache, mask)
          mx = MLX::Core
          bias = mx.matmul(q_pe * @scale, k_pe.swapaxes(-1, -2))
          bias = mx.where(mask, bias, mx.finfo(bias.dtype).min) if mask
          decode = q.shape[2] == 1
          if decode
            q = embed_q.call(q)
            k = v = latent
          else
            k = embed_q.call(latent, transpose: false)
            v = unembed_out.call(latent)
          end
          out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: @scale, mask: bias)
          decode ? unembed_out.call(out) : out
        end

        def gate_output(_x, output)
          output
        end
      end
    end
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "activations"
require_relative "rope_utils"

module MlxLm
  module Models
    module MinimaxM3VL
      class GemmaRMSNorm < MLX::NN::Module
        def initialize(dims, eps: 1e-6)
          super()
          self.weight = MLX::Core.zeros([dims])
          @eps = eps
        end

        def call(x)
          MLX::Core.rms_norm(x, weight + 1.0, @eps)
        end
      end

      class TextArgs < BaseModelArgs
        field :model_type, default: ""
        field :hidden_size, default: 6144
        field :intermediate_size, default: 3072
        field :dense_intermediate_size, default: 12_288
        field :shared_intermediate_size, default: 3072
        field :num_attention_heads, default: 64
        field :num_key_value_heads, default: 4
        field :num_hidden_layers, default: 60
        field :num_local_experts, default: 128
        field :num_experts_per_tok, default: 4
        field :max_position_embeddings, default: 1_048_576
        field :rms_norm_eps, default: 1e-6
        field :rope_theta, default: 5000000.0
        field :rope_parameters, default: nil
        field :head_dim, default: 128
        field :rotary_dim, default: nil
        field :partial_rotary_factor, default: 0.5
        field :vocab_size, default: 200_064
        field :tie_word_embeddings, default: false
        field :routed_scaling_factor, default: 2.0
        field :use_qk_norm, default: true
        field :use_gemma_norm, default: true
        field :swiglu_alpha, default: 1.702
        field :swiglu_limit, default: 7.0
        field :mlp_layer_types, default: nil
        field :moe_layer_freq, default: nil
        field :layer_types, default: nil
        field :sparse_attention_config, default: nil
        field :sparse_attention_freq, default: nil
        field :index_n_heads, default: nil
        field :index_head_dim, default: nil
        field :index_block_size, default: nil
        field :index_topk_blocks, default: nil
        field :index_local_blocks, default: 1

        def initialize(**kwargs)
          super
          sparse = @sparse_attention_config || {}
          @index_n_heads = sparse.fetch("sparse_num_index_heads", @index_n_heads)
          @index_head_dim = sparse.fetch("sparse_index_dim", @index_head_dim)
          @index_block_size = sparse.fetch("sparse_block_size", @index_block_size)
          @index_topk_blocks = sparse.fetch("sparse_topk_blocks", @index_topk_blocks)
          @index_local_blocks = sparse.fetch("sparse_local_block", @index_local_blocks)
          @sparse_attention_freq = sparse.fetch("sparse_attention_freq", @sparse_attention_freq)
          rope = @rope_parameters || {}
          @rope_theta = rope.fetch("rope_theta", @rope_theta)
          @partial_rotary_factor = rope.fetch("partial_rotary_factor", @partial_rotary_factor)
          @rotary_dim ||= (@head_dim * @partial_rotary_factor).to_i
        end

        def is_moe(index)
          return @mlp_layer_types[index] == "sparse" if @mlp_layer_types
          return ![0, false, nil].include?(@moe_layer_freq[index]) if @moe_layer_freq

          true
        end

        def is_sparse_attn(index)
          return false unless @index_block_size
          return @layer_types[index] != "full_attention" if @layer_types
          return ![0, false, nil].include?(@sparse_attention_freq[index]) if @sparse_attention_freq

          true
        end

        def norm_class
          @use_gemma_norm ? GemmaRMSNorm : MLX::NN::RMSNorm
        end

        def activation
          Activations::SwigluOAI.new(alpha: @swiglu_alpha, limit: @swiglu_limit)
        end
      end

      class ModelArgs < BaseModelArgs
        field :text_config
        field :model_type, default: "minimax_m3_vl"

        def initialize(**kwargs)
          super
          @text_config = TextArgs.from_dict(@text_config) if @text_config.is_a?(Hash)
        end
      end

      class DenseMLP < MLX::NN::Module
        def initialize(hidden, inter, activation:)
          super()
          self.gate_proj = MLX::NN::Linear.new(hidden, inter, bias: false)
          self.up_proj = MLX::NN::Linear.new(hidden, inter, bias: false)
          self.down_proj = MLX::NN::Linear.new(inter, hidden, bias: false)
          self.activation = activation
        end

        def call(x)
          down_proj.call(activation.call(up_proj.call(x), gate_proj.call(x)))
        end
      end

      class SparseMoeBlock < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          @k = args.num_experts_per_tok
          @scale = args.routed_scaling_factor
          self.gate = MLX::NN::Linear.new(args.hidden_size, args.num_local_experts, bias: false)
          self.e_score_correction_bias = MLX::Core.zeros([args.num_local_experts])
          activation = args.activation
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            args.hidden_size, args.intermediate_size, args.num_local_experts, activation: activation
          )
          self.shared_experts = DenseMLP.new(args.hidden_size, args.shared_intermediate_size, activation: activation)
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          flat = x.reshape(-1, x.shape[-1])
          logits = gate.call(flat).astype(mx.float32)
          indices, scores = Shared::Experts.select(
            mx.sigmoid(logits), @k, bias: e_score_correction_bias, normalize: true
          )
          scores = (scores * @scale).astype(flat.dtype)
          routed = switch_mlp.call(flat, indices) * mx.expand_dims(scores, -1)
          out = routed.sum(-2) + shared_experts.call(flat)
          out = mx.all_sum(out, group: @sharding_group) if @sharding_group
          out.reshape(x.shape)
        end
      end

      class Attention < Shared::QKNormAttention
        attr_reader :is_sparse_attn, :index_n_heads

        def initialize(args, layer_idx)
          super(args, norm: args.use_qk_norm ? args.norm_class : nil)
          self.rope = Models.initialize_rope(
            args.rotary_dim, args.rope_theta, false, args.rope_parameters,
            max_position_embeddings: args.max_position_embeddings
          )
          @is_sparse_attn = args.is_sparse_attn(layer_idx)
          return unless @is_sparse_attn

          @index_n_heads = args.index_n_heads
          @index_head_dim = args.index_head_dim
          @block_size = args.index_block_size
          @topk = args.index_topk_blocks
          @local = args.index_local_blocks
          self.index_q_proj = MLX::NN::Linear.new(args.hidden_size, @index_n_heads * @index_head_dim, bias: false)
          self.index_k_proj = MLX::NN::Linear.new(args.hidden_size, @index_head_dim, bias: false)
          self.index_q_norm = args.norm_class.new(@index_head_dim, eps: args.rms_norm_eps)
          self.index_k_norm = args.norm_class.new(@index_head_dim, eps: args.rms_norm_eps)
          self.index_rope = Models.initialize_rope(
            [args.rotary_dim, @index_head_dim].min, args.rope_theta, false, args.rope_parameters,
            max_position_embeddings: args.max_position_embeddings
          )
        end

        def call(x, mask: nil, cache: nil)
          kv = cache&.[](0)
          index = cache&.[](1)
          mask = block_mask(x, mask, kv&.offset || 0, index) if @is_sparse_attn
          output = super(x, mask: mask, cache: kv)
          # Even when the block budget is not exhausted, the index keys are
          # needed by the next step. Evaluate them alongside the main cache.
          Shared.cache_dependency(kv, [index.keys, index.values]) if index
          output
        end

        def shard(group)
          heads = [n_heads, n_kv_heads]
          heads << @index_n_heads if @is_sparse_attn
          unless heads.all? { |n| (n % group.size).zero? }
            raise ArgumentError, "Head counts #{heads.inspect} must all be divisible by #{group.size}"
          end
          %i[q_proj k_proj v_proj].each do |key|
            self[key] = MLX::NN.shard_linear(self[key], "all-to-sharded", group: group)
          end
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          @n_heads /= group.size
          @n_kv_heads /= group.size
          if @is_sparse_attn
            self.index_q_proj = MLX::NN.shard_linear(index_q_proj, "all-to-sharded", group: group)
            @index_n_heads /= group.size
          end
        end

        private

        def normalize_qk(q, k)
          self[:q_norm] ? super : [q, k]
        end

        def block_mask(x, mask, offset, cache)
          mx = MLX::Core
          b, length, = x.shape
          heads = @index_n_heads
          dim = @index_head_dim
          k = index_k_norm.call(index_k_proj.call(x).reshape(b, length, 1, dim)).swapaxes(1, 2)
          k = index_rope.call(k, offset: offset)
          k, = cache.update_and_fetch(k, mx.zeros([b, 1, length, 0], k.dtype)) if cache
          slots = k.shape[2]
          full, tail = slots.divmod(@block_size)
          count = full + (tail.positive? ? 1 : 0)
          return mask if @topk >= count

          q = index_q_norm.call(index_q_proj.call(x).reshape(b, length, heads, dim)).swapaxes(1, 2)
          q = index_rope.call(q, offset: offset)
          positions = mx.arange(slots - length, slots)
          valid = mask.is_a?(MLX::Core::Array) ? mask : mx.arange(slots) <= mx.expand_dims(positions, -1)
          scores = mx.matmul(q.astype(mx.float32), k.astype(mx.float32).swapaxes(-1, -2))
          # A future key must neither win a block nor become visible when
          # another key in the same block wins.
          scores = mx.where(valid, scores, -Float::INFINITY)
          split = full * @block_size
          blocks = scores[:ellipsis, 0...split].reshape(b, heads, length, full, @block_size).max(-1)
          if tail.positive?
            last = scores[:ellipsis, split..].max(axis: -1, keepdims: true)
            blocks = mx.concatenate([blocks, last], -1)
          end
          if @local.positive?
            current = mx.expand_dims(mx.floor_divide(positions, @block_size), -1)
            ids = mx.arange(count)
            local = mx.logical_and(ids <= current, ids > current - @local)
            blocks = mx.where(local, Float::INFINITY, blocks)
          end
          indices = mx.argpartition(-blocks, @topk - 1, -1)[:ellipsis, 0...@topk]
          keep = mx.put_along_axis(mx.zeros(blocks.shape, mx.bool_), mx.stop_gradient(indices), mx.array(true), -1)
          keep = mx.logical_and(mx.repeat(keep, @block_size, -1)[:ellipsis, 0...slots], valid)
          mx.repeat(keep, @n_heads / heads, 1)
        end
      end

      class DecoderLayer < MLX::NN::Module
        attr_reader :is_moe

        def initialize(args, layer_idx)
          super()
          self.self_attn = Attention.new(args, layer_idx)
          @is_moe = args.is_moe(layer_idx)
          if @is_moe
            self.block_sparse_moe = SparseMoeBlock.new(args)
          else
            self.mlp = DenseMLP.new(args.hidden_size, args.dense_intermediate_size, activation: args.activation)
          end
          self.input_layernorm = args.norm_class.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = args.norm_class.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil)
          h = x + self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
          ffn = @is_moe ? block_sparse_moe : mlp
          h + ffn.call(post_attention_layernorm.call(h))
        end
      end

      class TextModel < MLX::NN::Module
        include Shared::Pipeline

        def initialize(args)
          super()
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| DecoderLayer.new(args, i) }
          self.norm = args.norm_class.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(inputs, cache: nil)
          h = embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first&.[](0))
          h = receive_hidden(h)
          pipeline_layers.each_with_index do |layer, i|
            h = layer.call(h, mask: mask, cache: cache&.[](i))
          end
          norm.call(send_hidden(h, cache&.last&.[](0)))
        end
      end

      class LanguageModel < MLX::NN::Module
        def initialize(args)
          super()
          @args = args
          self.model = TextModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil)
          h = model.call(inputs, cache: cache)
          @args.tie_word_embeddings ? model.embed_tokens.as_linear(h) : lm_head.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.language_model = LanguageModel.new(args.text_config)
        end

        def call(inputs, cache: nil)
          language_model.call(inputs, cache: cache)
        end

        def model
          language_model.model
        end

        def layers
          model.pipeline_layers
        end

        def pipeline(group, split: nil)
          model.pipeline(group, split: split)
        end

        def make_cache
          layers.map do |layer|
            layer.self_attn.is_sparse_attn ? CacheList.new(KVCache.new, KVCache.new) : CacheList.new(KVCache.new)
          end
        end

        def sanitize(weights)
          mx = MLX::Core
          config = args.text_config
          result = {}
          weights.each do |key, value|
            next if key.delete_prefix("model.").start_with?("vision_tower.", "multi_modal_projector.", "patch_merge_mlp.")

            key = key.sub(/\Amodel\.language_model\./, "language_model.model.")
            key = "language_model.#{key}" if key.start_with?("lm_head.")
            result[key] = value
          end
          result.delete("language_model.lm_head.weight") if config.tie_word_embeddings
          result.keys.grep(/\.weight_scale_inv\z/).each do |key|
            base = key.delete_suffix(".weight_scale_inv")
            result["#{base}.scales"] = result.delete(key)
            result["#{base}.weight"] = result.fetch("#{base}.weight").view(mx.uint32)
          end
          # Compressed-tensors divides the product by G. NVFP4 in MLX
          # multiplies it by global_scale / (6 * 448).
          result.keys.grep(/\.weight_packed\z/).each do |key|
            base = key.delete_suffix(".weight_packed")
            result["#{base}.weight"] = result.delete(key).view(mx.uint32)
            result["#{base}.scales"] = result.delete("#{base}.weight_scale")
            result["#{base}.global_scale"] = 2688.0 / result.delete("#{base}.weight_global_scale")
            result.delete("#{base}.input_global_scale")
          end
          config.num_hidden_layers.times do |i|
            prefix = "language_model.model.layers.#{i}"
            moe = "#{prefix}.block_sparse_moe"
            %w[gate_proj up_proj down_proj].each do |projection|
              next unless result.key?("#{moe}.#{projection}.weight")

              %w[weight scales biases].each do |part|
                value = result.delete("#{moe}.#{projection}.#{part}")
                result["#{prefix}.mlp.#{projection}.#{part}"] = value if value
              end
            end
            split_shared_experts!(result, moe, config.num_local_experts)
            if result.key?("#{moe}.experts.0.w1.weight")
              Shared::Experts.stack!(
                result, moe, config.num_local_experts,
                projections: {"w1" => "gate_proj", "w2" => "down_proj", "w3" => "up_proj"},
                suffixes: %w[weight scales biases global_scale]
              )
            end
          end
          result
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          layers.each do |layer|
            layer.self_attn.shard(group)
            if layer.is_moe
              moe = layer.block_sparse_moe
              Shared.shard_mlp(moe.switch_mlp, group, in_place: true)
              Shared.shard_mlp(moe.shared_experts, group, in_place: true)
              moe.sharding_group = group
            else
              Shared.shard_mlp(layer.mlp, group)
            end
          end
          self
        end

        def cast_predicate
          ->(key) { !key.include?("e_score_correction_bias") && !key.include?("block_sparse_moe.gate.") }
        end

        def quant_predicate
          ->(path, _) { path.end_with?("block_sparse_moe.gate") ? {group_size: 64, bits: 8} : true }
        end

        private

        def split_shared_experts!(result, moe, count)
          mx = MLX::Core
          %w[gate_up_proj gate_proj up_proj down_proj].each do |projection|
            prefix = "#{moe}.switch_mlp.#{projection}"
            next unless result["#{prefix}.weight"]&.shape&.first == count + 1

            %w[weight scales biases].each do |part|
              value = result["#{prefix}.#{part}"]
              next unless value

              result["#{prefix}.#{part}"] = mx.contiguous(value[0...count])
              result["#{moe}.shared_experts.#{projection}.#{part}"] = mx.contiguous(value[count])
            end
          end
          %w[switch_mlp shared_experts].each do |owner|
            %w[weight scales biases].each do |part|
              fused = result.delete("#{moe}.#{owner}.gate_up_proj.#{part}")
              next unless fused

              gate, up = mx.split(fused, 2, -2)
              result["#{moe}.#{owner}.gate_proj.#{part}"] = mx.contiguous(gate)
              result["#{moe}.#{owner}.up_proj.#{part}"] = mx.contiguous(up)
            end
          end
        end
      end

      Models.register("minimax_m3_vl", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "shared/decoder"
require_relative "shared/distributed"
require_relative "shared/experts"
require_relative "shared/latent_attention"
require_relative "shared/causal_conv"
require_relative "gated_delta"

module MlxLm
  module Models
    module KimiK3
      class TextArgs < BaseModelArgs
        field :model_type, default: "kimi_linear"
        field :vocab_size, default: 163_840
        field :hidden_size, default: 7168
        field :num_hidden_layers, default: 93
        field :num_attention_heads, default: 96
        field :num_key_value_heads, default: 96
        field :intermediate_size, default: 33_792
        field :rms_norm_eps, default: 1e-5
        field :max_position_embeddings, default: 1_048_576
        field :linear_attn_config, default: nil
        field :hidden_act, default: "situ"
        field :activation_situ_beta, default: nil
        field :activation_situ_linear_beta, default: nil
        field :attn_res_block_size, default: nil
        field :q_lora_rank, default: nil
        field :kv_lora_rank, default: nil
        field :qk_nope_head_dim, default: nil
        field :qk_rope_head_dim, default: nil
        field :v_head_dim, default: nil
        field :mla_use_nope, default: true
        field :mla_use_output_gate, default: false
        field :num_experts, default: nil
        field :num_experts_per_token, default: 16
        field :num_shared_experts, default: 0
        field :moe_intermediate_size, default: nil
        field :moe_router_activation_func, default: "sigmoid"
        field :moe_renormalize, default: true
        field :routed_scaling_factor, default: 1.0
        field :first_k_dense_replace, default: 0
        field :moe_layer_freq, default: 1
        field :use_grouped_topk, default: true
        field :num_expert_group, default: 1
        field :topk_group, default: 1
        field :routed_expert_hidden_size, default: nil
        field :latent_moe_use_norm, default: false
        field :tie_word_embeddings, default: false

        def initialize(**kwargs)
          super
          raise ArgumentError, "Unsupported activation #{@hidden_act.inspect}" unless @hidden_act == "situ"
          unless @moe_router_activation_func == "sigmoid"
            raise ArgumentError, "Unsupported MoE router activation #{@moe_router_activation_func.inspect}"
          end
        end

        def activation
          SiTU.new(@activation_situ_beta || 1.0, @activation_situ_linear_beta)
        end
      end

      class ModelArgs < BaseModelArgs
        field :text_config
        field :model_type, default: "kimi_k3"

        def self.from_dict(params)
          return super if params.key?("text_config")

          new(model_type: params.fetch("model_type", "kimi_k3"), text_config: params)
        end

        def initialize(**kwargs)
          super
          @text_config = TextArgs.from_dict(@text_config) if @text_config.is_a?(Hash)
        end
      end

      class SiTU < MLX::NN::Module
        def initialize(beta = 1.0, linear_beta = nil)
          super()
          @beta = beta
          @linear_beta = linear_beta
        end

        def call(x, gate)
          mx = MLX::Core
          dtype = x.dtype
          x = x.astype(mx.float32)
          gate = gate.astype(mx.float32)
          activation = mx.tanh(gate / @beta) * @beta * mx.sigmoid(gate)
          x = mx.tanh(x / @linear_beta) * @linear_beta if @linear_beta
          (activation * x).astype(dtype)
        end
      end

      class KimiK3MLP < MLX::NN::Module
        def initialize(args, intermediate_size: nil)
          super()
          dim = args.hidden_size
          hidden = intermediate_size || args.intermediate_size
          self.gate_proj = MLX::NN::Linear.new(dim, hidden, bias: false)
          self.up_proj = MLX::NN::Linear.new(dim, hidden, bias: false)
          self.down_proj = MLX::NN::Linear.new(hidden, dim, bias: false)
          self.activation = args.activation
        end

        def call(x)
          down_proj.call(activation.call(up_proj.call(x), gate_proj.call(x)))
        end
      end

      # Cache one inverse RMS per completed residual block. The current
      # partial block is a separate candidate in every attention-residual mix.
      class ResidualBlocks
        attr_reader :raw, :inv_rms

        def initialize(eps)
          @eps = eps
        end

        def restore(raw)
          @raw = raw
          @inv_rms = inverse_rms(raw)
        end

        def append(x)
          mx = MLX::Core
          part = mx.expand_dims(x, 0)
          inv = inverse_rms(part)
          @raw = @raw ? mx.concatenate([@raw, part], 0) : part
          @inv_rms = @inv_rms ? mx.concatenate([@inv_rms, inv], 0) : inv
        end

        def mix(partial, norm, projection)
          return partial unless @raw

          mx = MLX::Core
          weight = norm.weight.astype(mx.float32) * projection.weight.reshape(-1)
          last = mx.matmul(partial.astype(mx.float32), weight) * inverse_rms(partial)
          prior = mx.matmul(@raw.astype(mx.float32), weight) * @inv_rms
          logits = mx.concatenate([prior, mx.expand_dims(last, 0)], 0)
          scores = mx.expand_dims(mx.softmax(logits, axis: 0, precise: true), -1)
          out = (scores[0...-1] * @raw).sum(0) + scores[-1] * partial
          out.astype(partial.dtype)
        end

        private

        def inverse_rms(x)
          mx = MLX::Core
          mx.rsqrt(x.astype(mx.float32).square.mean(-1) + @eps)
        end
      end

      class ShortConv1d < MLX::NN::Module
        def initialize(channels, kernel_size)
          super()
          self.conv = Shared.depthwise_conv(channels, kernel_size)
        end

        def call(x, cache: nil, mask: nil)
          MLX::NN.silu(Shared.causal_conv(x, conv, cache, 0, mask: mask))
        end
      end

      class KimiK3DeltaAttention < MLX::NN::Module
        attr_reader :num_heads, :head_dim, :projection_dim

        def initialize(args, layer_idx)
          super()
          cfg = args.linear_attn_config
          @layer_idx = layer_idx
          @num_heads = cfg.fetch("num_heads")
          @head_dim = cfg.fetch("head_dim")
          @kernel = cfg.fetch("short_conv_kernel_size")
          @projection_dim = @num_heads * @head_dim
          @lower_bound = cfg["gate_lower_bound"]
          @full_rank_gate = cfg.fetch("use_full_rank_gate", false)

          dim = args.hidden_size
          self.qkv_proj = MLX::NN::Linear.new(dim, 3 * @projection_dim, bias: false)
          self.qkv_conv = ShortConv1d.new(3 * @projection_dim, @kernel)
          self.f_a_proj = MLX::NN::Linear.new(dim, @head_dim, bias: false)
          self.f_b_proj = MLX::NN::Linear.new(@head_dim, @projection_dim, bias: false)
          self.b_proj = MLX::NN::Linear.new(dim, @num_heads, bias: false)
          if @full_rank_gate
            self.g_proj = MLX::NN::Linear.new(dim, @projection_dim, bias: false)
          else
            self.g_a_proj = MLX::NN::Linear.new(dim, @head_dim, bias: false)
            self.g_b_proj = MLX::NN::Linear.new(@head_dim, @projection_dim, bias: false)
          end
          self.A_log = MLX::Core.log(MLX::Core.uniform([@num_heads], 1.0, 16.0))
          self.dt_bias = MLX::Core.zeros([@projection_dim])
          self.o_norm = MLX::NN::RMSNorm.new(@head_dim, eps: args.rms_norm_eps)
          self.o_proj = MLX::NN::Linear.new(@projection_dim, dim, bias: false)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          shape = [batch, length, @num_heads, @head_dim]
          qkv = qkv_conv.call(qkv_proj.call(x), cache: cache, mask: mask)
          q, k, v = mx.split(qkv, 3, -1).map { |part| part.reshape(shape) }
          q, k = GatedDelta.normalize_qk(q, k, inv_scale: @head_dim**-0.5, eps: 1e-6)
          decay = f_b_proj.call(f_a_proj.call(x)).reshape(shape)
          out, state = GatedDelta.gated_delta_update(
            q, k, v, decay, b_proj.call(x),
            self.A_log.reshape(@num_heads, 1), dt_bias.reshape(@num_heads, @head_dim),
            cache&.[](1), mask, use_kernel: !training, lower_bound: @lower_bound
          )
          if cache
            cache[1] = state
            cache.advance(length)
          end
          gate = @full_rank_gate ? g_proj.call(x) : g_b_proj.call(g_a_proj.call(x))
          out = o_norm.call(out.reshape(shape)) * mx.sigmoid(gate.reshape(shape))
          o_proj.call(out.reshape(batch, length, -1))
        end

        def shard(group)
          count = @num_heads / group.size
          start = group.rank * count
          stop = start + count
          self.qkv_proj = MLX::NN.shard_linear(qkv_proj, "all-to-sharded", segments: 3, group: group)
          [:f_b_proj, :b_proj, @full_rank_gate ? :g_proj : :g_b_proj].each do |key|
            self[key] = MLX::NN.shard_linear(self[key], "all-to-sharded", group: group)
          end
          self.o_proj = MLX::NN.shard_linear(o_proj, "sharded-to-all", group: group)
          weight = qkv_conv.conv.weight
          segments = Array.new(3) do |i|
            pos = i * @projection_dim
            weight[(pos + start * @head_dim)...(pos + stop * @head_dim)]
          end
          self.A_log = self.A_log[start...stop]
          self.dt_bias = dt_bias[(start * @head_dim)...(stop * @head_dim)]
          @num_heads = count
          @projection_dim = count * @head_dim
          self.qkv_conv = ShortConv1d.new(3 * @projection_dim, @kernel)
          qkv_conv.conv.weight = MLX::Core.concatenate(segments, 0)
        end
      end

      class KimiK3MLAAttention < Shared::LatentAttention
        def initialize(args)
          raise ArgumentError, "Only NoPE MLA is supported" unless args.mla_use_nope

          super(args, eps: 1e-6)
          if args.mla_use_output_gate
            self.g_proj = MLX::NN::Linear.new(args.hidden_size, num_heads * args.v_head_dim, bias: false)
          end
        end

        private

        def gate_output(x, output)
          return output unless self[:g_proj]

          output * MLX::Core.sigmoid(g_proj.call(x)).reshape(output.shape)
        end
      end

      class KimiK3SparseMoE < MLX::NN::Module
        attr_accessor :sharding_group

        def initialize(args)
          super()
          @args = args
          dim = args.hidden_size
          latent = args.routed_expert_hidden_size
          self.gate = MLX::NN::Linear.new(dim, args.num_experts, bias: false)
          self.switch_mlp = SwitchLayers::SwitchGLU.new(
            latent || dim, args.moe_intermediate_size, args.num_experts, activation: args.activation
          )
          self.e_score_correction_bias = MLX::Core.zeros([args.num_experts])
          if latent
            self.routed_expert_down_proj = MLX::NN::Linear.new(dim, latent, bias: false)
            self.routed_expert_up_proj = MLX::NN::Linear.new(latent, dim, bias: false)
            self.routed_expert_norm = MLX::NN::RMSNorm.new(latent, eps: args.rms_norm_eps) if args.latent_moe_use_norm
          end
          if args.num_shared_experts.to_i.positive?
            size = args.moe_intermediate_size * args.num_shared_experts
            self.shared_experts = KimiK3MLP.new(args, intermediate_size: size)
          end
        end

        def call(x)
          mx = MLX::Core
          x = MLX::NN.sum_gradients(@sharding_group).call(x) if @sharding_group
          logits = gate.call(x)
          k = @args.num_experts_per_token
          indices, scores = Shared::Experts.select(
            mx.sigmoid(logits.astype(mx.float32)), k, bias: e_score_correction_bias.astype(mx.float32),
            n_group: @args.num_expert_group, topk_group: @args.topk_group,
            mask_value: 0.0, normalize: k > 1 && @args.moe_renormalize
          )
          scores = (scores * @args.routed_scaling_factor).astype(logits.dtype)
          routed = self[:routed_expert_down_proj] ? routed_expert_down_proj.call(x) : x
          y = (switch_mlp.call(routed, indices) * mx.expand_dims(scores, -1)).sum(-2)
          shared = self[:shared_experts]&.call(x)
          if @sharding_group
            if shared
              combined = mx.all_sum(mx.concatenate([y, shared], -1), group: @sharding_group)
              y, shared = mx.split(combined, [y.shape[-1]], -1)
            else
              y = mx.all_sum(y, group: @sharding_group)
            end
          end
          y = routed_expert_norm.call(y) if self[:routed_expert_norm]
          y = routed_expert_up_proj.call(y) if self[:routed_expert_up_proj]
          shared ? y + shared : y
        end
      end

      class KimiK3DecoderLayer < MLX::NN::Module
        attr_reader :is_linear, :use_attn_res, :is_block_start

        def initialize(args, index)
          super()
          @is_linear = args.linear_attn_config.fetch("kda_layers").include?(index + 1)
          self.self_attn = @is_linear ? KimiK3DeltaAttention.new(args, index) : KimiK3MLAAttention.new(args)
          self.mlp = if args.num_experts.to_i.positive? && index >= args.first_k_dense_replace && (index % args.moe_layer_freq).zero?
            KimiK3SparseMoE.new(args)
          else
            KimiK3MLP.new(args)
          end
          self.input_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.post_attention_layernorm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          @use_attn_res = !args.attn_res_block_size.nil?
          return unless @use_attn_res

          @is_block_start = (index % args.attn_res_block_size).zero?
          self.self_attention_res_proj = MLX::NN::Linear.new(args.hidden_size, 1, bias: false)
          self.self_attention_res_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          self.mlp_res_proj = MLX::NN::Linear.new(args.hidden_size, 1, bias: false)
          self.mlp_res_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
        end

        def call(x, mask: nil, cache: nil, blocks: nil)
          unless @use_attn_res
            h = x + self_attn.call(input_layernorm.call(x), mask: mask, cache: cache)
            return [h + mlp.call(post_attention_layernorm.call(h)), blocks]
          end

          h = blocks.mix(x, self_attention_res_norm, self_attention_res_proj)
          blocks.append(x) if @is_block_start
          y = self_attn.call(input_layernorm.call(h), mask: mask, cache: cache)
          partial = @is_block_start ? y : x + y
          h = blocks.mix(partial, mlp_res_norm, mlp_res_proj)
          [partial + mlp.call(post_attention_layernorm.call(h)), blocks]
        end
      end

      class KimiK3TextModel < MLX::NN::Module
        include Shared::Pipeline
        attr_reader :args, :in_blocks, :ssm_idx, :attn_idx

        def initialize(args)
          super()
          @args = args
          self.embed_tokens = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| KimiK3DecoderLayer.new(args, i) }
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          if args.attn_res_block_size
            self.output_attn_res_proj = MLX::NN::Linear.new(args.hidden_size, 1, bias: false)
            self.output_attn_res_norm = MLX::NN::RMSNorm.new(args.hidden_size, eps: args.rms_norm_eps)
          end
          @end_idx = layers.length
          @in_blocks = 0
          set_cache_indices
        end

        def pipeline(group, split: nil)
          base, extra = layers.length.divmod(group.size)
          split ||= Array.new(group.size) { |i| base + (i < extra ? 1 : 0) }.reverse
          super(group, split: split)
          size = args.attn_res_block_size
          @in_blocks = (start_idx + size - 1) / size if size
          set_cache_indices
          self
        end

        def call(inputs, cache: nil)
          mx = MLX::Core
          h = embed_tokens.call(inputs)
          dtype = h.dtype
          ssm_mask = Models.create_ssm_mask(h, cache&.[](@ssm_idx)) if @ssm_idx
          attn_mask = Models.create_attention_mask(h, cache&.[](@attn_idx), return_array: true) if @attn_idx
          blocks = ResidualBlocks.new(args.rms_norm_eps) if args.attn_res_block_size
          if pipeline_rank < pipeline_size - 1 && blocks
            packed = mx.recv([@in_blocks + 1, *h.shape], dtype, pipeline_rank + 1)
            h = packed[-1]
            blocks.restore(packed[0...-1])
          else
            h = receive_hidden(h)
          end

          pipeline_layers.each_with_index do |layer, i|
            mask = layer.is_linear ? ssm_mask : attn_mask
            h, blocks = layer.call(h, mask: mask, cache: cache&.[](i), blocks: blocks)
          end
          if pipeline_rank.positive?
            packed = blocks ? mx.concatenate([blocks.raw, mx.expand_dims(h, 0)], 0) : h
            sent = mx.send(packed.astype(dtype), pipeline_rank - 1)
            h = blocks ? sent[-1] : sent
            Shared.cache_dependency(cache.last, h) if cache&.last
          elsif blocks
            h = blocks.mix(h, output_attn_res_norm, output_attn_res_proj)
          end
          h = mx.all_gather(h.astype(dtype))[0...h.shape[0]] if pipeline_size > 1
          norm.call(h)
        end

        private

        def set_cache_indices
          @ssm_idx = pipeline_layers.index(&:is_linear)
          @attn_idx = pipeline_layers.index { |layer| !layer.is_linear }
        end
      end

      class LanguageModel < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model = KimiK3TextModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil)
          h = model.call(inputs, cache: cache)
          args.tie_word_embeddings ? model.embed_tokens.as_linear(h) : lm_head.call(h)
        end

        def layers
          model.pipeline_layers
        end

        def make_cache
          layers.map { |layer| layer.is_linear ? ArraysCache.new(2) : KVCache.new }
        end

        def sanitize(weights)
          result = {}
          weights.each do |key, value|
            next if key.start_with?("model.mtp", "mtp")
            next if args.tie_word_embeddings && key == "lm_head.weight"
            index = key[/\Amodel\.layers\.(\d+)\./, 1]
            next if index && index.to_i >= args.num_hidden_layers

            key = key.sub(/(self_attention_res|mlp_res|output_attn_res)\.(proj|norm)_weight\z/, '\1_\2.weight')
            result[key] = value
          end
          model.layers.each_with_index do |layer, i|
            next unless layer

            prefix = "model.layers.#{i}"
            sanitize_experts!(result, prefix) if layer.mlp.is_a?(KimiK3SparseMoE)
            sanitize_delta!(result, "#{prefix}.self_attn") if layer.is_linear
            Shared::LatentAttention.absorb_weights!(result, "#{prefix}.self_attn", args)
          end
          result
        end

        def cast_predicate
          ->(path) { !path.include?("e_score_correction_bias") && !path.end_with?("A_log", "dt_bias") }
        end

        def quant_predicate
          lambda do |path, _|
            next({group_size: 64, bits: 8}) if path.end_with?("mlp.gate")

            !path.end_with?("res_proj")
          end
        end

        private

        def sanitize_experts!(weights, prefix)
          mx = MLX::Core
          src = "#{prefix}.block_sparse_moe"
          dst = "#{prefix}.mlp"
          {"w1" => "gate_proj", "w2" => "down_proj", "w3" => "up_proj"}.each do |original, target|
            if weights.key?("#{src}.experts.0.#{original}.weight_packed")
              packed, scales = %w[weight_packed weight_scale].map do |suffix|
                mx.stack(Array.new(args.num_experts) do |expert|
                  weights.delete("#{src}.experts.#{expert}.#{original}.#{suffix}")
                end)
              end
              weights["#{dst}.switch_mlp.#{target}.weight"] = packed.view(mx.uint32)
              weights["#{dst}.switch_mlp.#{target}.scales"] = scales
            else
              Shared::Experts.stack!(
                weights, prefix, args.num_experts, source: "block_sparse_moe.experts",
                target: "mlp.switch_mlp", projections: {original => target}
              )
            end
          end
          %w[
            shared_experts.gate_proj shared_experts.up_proj shared_experts.down_proj
            routed_expert_down_proj routed_expert_up_proj routed_expert_norm gate
            switch_mlp.gate_proj switch_mlp.up_proj switch_mlp.down_proj
          ].each do |name|
            %w[weight scales biases].each do |suffix|
              value = weights.delete("#{src}.#{name}.#{suffix}")
              weights["#{dst}.#{name}.#{suffix}"] = value if value
            end
          end
          %w[gate.e_score_correction_bias e_score_correction_bias].each do |name|
            value = weights.delete("#{src}.#{name}")
            weights["#{dst}.e_score_correction_bias"] = value if value
          end
        end

        def sanitize_delta!(weights, prefix)
          mx = MLX::Core
          %w[q k v].each do |part|
            value = weights.delete("#{prefix}.#{part}_conv1d.weight")
            next unless value

            weights["#{prefix}.#{part}_conv.conv.weight"] = value.ndim == 3 ? value.moveaxis(2, 1) : value
          end
          %w[dt_bias A_log].each do |name|
            key = "#{prefix}.#{name}"
            weights[key] = weights[key].reshape(-1) if weights[key]&.ndim.to_i > 1
          end
          a_log = "#{prefix}.A_log"
          count = args.linear_attn_config.fetch("num_heads")
          weights[a_log] = weights[a_log][0...count] if weights[a_log] && weights[a_log].size > count
          suffixes = ["conv.conv.weight"]
          suffixes += %w[proj.weight proj.scales proj.biases] unless weights.key?("#{prefix}.qkv_proj.weight")
          suffixes.each do |suffix|
            fused = "#{prefix}.qkv_#{suffix}"
            parts = %w[q k v].map { |part| "#{prefix}.#{part}_#{suffix}" }
            next if weights.key?(fused) || !parts.all? { |key| weights.key?(key) }

            weights[fused] = mx.concatenate(parts.map { |key| weights.delete(key) }, 0)
          end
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
          language_model.layers
        end

        def make_cache
          language_model.make_cache
        end

        def shard(group = nil)
          group ||= MLX::Core.init
          return self if group.size == 1

          layers.each do |layer|
            layer.self_attn.shard(group)
            mlp = layer.mlp
            if mlp.is_a?(KimiK3SparseMoE)
              mlp.sharding_group = group
              Shared.shard_mlp(mlp.switch_mlp, group, in_place: true)
              Shared.shard_mlp(mlp.shared_experts, group, in_place: true) if mlp[:shared_experts]
            else
              Shared.shard_mlp(mlp, group)
            end
          end
          self
        end

        def sanitize(weights)
          text = weights.reject do |key, _|
            key.start_with?("vision_tower", "vision_model", "multi_modal_projector", "mm_projector")
          end
          text = text.transform_keys { |key| key.delete_prefix("language_model.") }
          language_model.sanitize(text).transform_keys { |key| "language_model.#{key}" }
        end

        def cast_predicate
          language_model.cast_predicate
        end

        def quant_predicate
          language_model.quant_predicate
        end
      end

      Models.register("kimi_k3", Model, ModelArgs)
    end
  end
end

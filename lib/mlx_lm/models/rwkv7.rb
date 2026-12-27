# frozen_string_literal: true

require_relative "cache"
require_relative "shared/gpu_trace_cache"
require_relative "shared/recurrent"

module MlxLm
  module Models
    module Rwkv7
      class ModelArgs < BaseModelArgs
        field :model_type, default: "rwkv7"
        field :vocab_size
        field :hidden_size
        field :intermediate_size
        field :norm_eps, default: 1e-5
        field :head_dim
        field :num_hidden_layers
        field :a_low_rank_dim
        field :v_low_rank_dim
        field :gate_low_rank_dim
        field :decay_low_rank_dim
        field :tie_word_embeddings, default: false
      end

      def self.addcmul(x, y, z)
        x + y * z
      end

      def self.l2_norm(x)
        mx = MLX::Core
        x / mx.maximum(mx.sqrt(mx.square(x).sum(axis: -1, keepdims: true)), 1e-7)
      end

      def self.wkv7_step_ops(r, w, k, v, a, b, state)
        mx = MLX::Core
        sa = mx.matmul(state, mx.expand_dims(a, -1))
        sab = mx.matmul(sa, mx.expand_dims(b, -2))
        vk = mx.matmul(mx.expand_dims(v, -1), mx.expand_dims(k, -2))
        state = state * mx.expand_dims(w, -2) + vk + sab
        [mx.matmul(state, mx.expand_dims(r, -1)), state]
      end

      # The one-token path has a fixed state update. Keep every activation
      # and the previous state live, including when the graph is replayed.
      DECODE = lambda do |*inputs, state|
        r = inputs.first
        y, updated = wkv7_step_ops(*inputs.map { |x| MLX::Core.squeeze(x, 1) }, state)
        [y.reshape(r.shape).astype(r.dtype), updated]
      end
      private_constant :DECODE

      def self.make_wkv7_kernel
        mx = MLX::Core
        return unless mx.metal_is_available

        # A SIMD group carries one row of the time-mixing state through the
        # sequence. Keep the recurrence in float32 until the final cache write.
        mx::Fast.metal_kernel(
          name: "wkv7_kernel", input_names: %w[r w k v a b state_in], output_names: %w[y state_out],
          source: <<~METAL
            constexpr uint elements = D / 32;
            uint n = thread_position_in_grid.z;
            uint row = thread_position_in_grid.y;
            uint first = elements * thread_index_in_simdgroup;
            uint base = (n * D + row) * D + first;
            uint length = r_shape[1];
            uint pos = (n / H * length * H + n % H) * D;
            float state[elements];
            for (uint i = 0; i < elements; ++i)
              state[i] = float(state_in[base + i]);

            for (uint t = 0; t < length; ++t, pos += H * D) {
              float sa = 0.0f;
              for (uint i = 0; i < elements; ++i) {
                sa += state[i] * float(a[pos + first + i]);
                state[i] *= float(w[pos + first + i]);
              }
              sa = simd_sum(sa);
              float out = 0.0f;
              for (uint i = 0; i < elements; ++i) {
                uint j = pos + first + i;
                state[i] += float(k[j]) * float(v[pos + row]) + sa * float(b[j]);
                out += state[i] * float(r[j]);
              }
              out = simd_sum(out);
              if (thread_index_in_simdgroup == 0) y[pos + row] = InT(out);
            }
            for (uint i = 0; i < elements; ++i)
              state_out[base + i] = InT(state[i]);
          METAL
        )
      end

      def self.wkv7_kernel(r, w, k, v, a, b, state, mask: nil)
        mx = MLX::Core
        batch, length, heads, dim = r.shape
        state ||= mx.zeros([batch, heads, dim, dim], r.dtype)
        inputs = [r, w, k, v, a, b]
        # The custom Metal recurrence has no VJP. Traced inputs, including
        # a trainable initial state, need the differentiable MLX recurrence.
        if !mask && (dim % 32).zero? && mx.metal_is_available && mx.default_device.type == :gpu &&
            state.respond_to?(:tracer?) && !state.tracer? && inputs.none?(&:tracer?)
          @kernel ||= make_wkv7_kernel
          return @kernel.call(
            inputs: [r, w, k, v, a, b, state], template: [["InT", r.dtype], ["H", heads], ["D", dim]],
            grid: [32, dim, batch * heads], threadgroup: [32, 4, 1], output_shapes: [r.shape, state.shape],
            output_dtypes: [r.dtype, r.dtype]
          )
        end

        if length == 1
          step = DECODE
          if !mask && mx::Fast.respond_to?(:compile_graph) && mx.default_device.type == :cpu &&
              mx.compile_key(state) && inputs.all? { |input| mx.compile_key(input) }
            step = @decode ||= mx::Fast.compile_graph(DECODE)
          end
          y, updated = step.call(*inputs, state)
          updated = mx.where(mask.reshape(batch, 1, 1, 1), updated, state) if mask
          return [y, updated]
        end

        Shared::Recurrent.chunks(inputs, state, mask, heads * dim * dim, &method(:wkv7_chunk))
      end

      # The v*k outer products and the readout are independent across tokens.
      # Keep the rank-one state correction inside the recurrence.
      def self.wkv7_chunk(r, w, k, v, a, b, state, mask)
        mx = MLX::Core
        batch, length, heads, dim = r.shape
        vk = mx.split(mx.expand_dims(v, -1) * mx.expand_dims(k, -2), length, 1)
        gains = mx.split(mx.expand_dims(w, -2), length, 1)
        left = mx.split(mx.expand_dims(a, -1), length, 1)
        right = mx.split(mx.expand_dims(b, -2), length, 1)
        valid = mx.split(mask.reshape(batch, length, 1, 1, 1), length, 1) if mask
        state = mx.expand_dims(state, 1)
        states = Array.new(length) do |i|
          correction = mx.matmul(state, left[i]) * right[i]
          updated = state * gains[i] + vk[i] + correction
          state = valid ? mx.where(valid[i], updated, state) : updated
          updated
        end
        y = mx.matmul(mx.concatenate(states, 1), mx.expand_dims(r, -1))
        [y.reshape(batch, length, heads, dim).astype(r.dtype), mx.squeeze(state, 1)]
      end
      private_class_method :wkv7_chunk

      class LayerNormPerHead < MLX::NN::Module
        def initialize(head_dim, num_heads, eps:)
          super()
          self.weight = MLX::Core.zeros([num_heads, head_dim])
          self.bias = MLX::Core.zeros([num_heads, head_dim])
          @eps = eps
        end

        def call(x)
          weight * MLX::Core.layer_norm(x, nil, nil, @eps) + bias
        end
      end

      class LoRA < MLX::NN::Module
        def initialize(input_dim, output_dim, low_rank_dim, bias: true, activation: "tanh")
          super()
          activation = case activation
          when nil then MLX::NN::Identity.new
          when "sigmoid" then MLX::NN::Sigmoid.new
          when "tanh" then MLX::NN::Tanh.new
          when "relu" then MLX::NN::ReLU.new
          else raise ArgumentError, "Unsupported activation type #{activation.inspect}"
          end
          self.lora = [
            MLX::NN::Linear.new(input_dim, low_rank_dim, bias: false), activation,
            MLX::NN::Linear.new(low_rank_dim, output_dim, bias: bias),
          ]
        end

        def call(x)
          lora[2].call(lora[1].call(lora[0].call(x)))
        end
      end

      class TokenShift < MLX::NN::Module
        def call(x, state)
          mx = MLX::Core
          batch, length, dim = x.shape
          state ||= mx.zeros([batch, 1, dim], x.dtype)
          length == 1 ? state : mx.concatenate([state, x[:all, 0...-1, :all]], 1)
        end

        def shift_and_cache(x, cache, slot, mask)
          mx = MLX::Core
          x = mx.where(mx.expand_dims(mask, -1), x, 0) if mask
          previous = call(x, cache&.[](slot))
          if cache
            cache[slot] = if cache.lengths
              last = mx.clip(cache.lengths - 1, 0, x.shape[1] - 1).reshape(-1, 1, 1)
              valid = (cache.lengths > 0).reshape(-1, 1, 1)
              mx.where(valid, mx.take_along_axis(x, last, 1), previous[:all, 0...1, :all])
            else
              x[:all, -1.., :all]
            end
          end
          previous
        end
      end

      class Rwkv7ChannelMixing < MLX::NN::Module
        def initialize(args)
          super()
          self.key = MLX::NN::Linear.new(args.hidden_size, args.intermediate_size, bias: false)
          self.value = MLX::NN::Linear.new(args.intermediate_size, args.hidden_size, bias: false)
          self.x_k = MLX::Core.zeros([args.hidden_size])
          self.token_shift = TokenShift.new
        end

        def call(x, cache = nil, mask: nil)
          previous = token_shift.shift_and_cache(x, cache, 2, mask)
          mixed = Rwkv7.addcmul(x, previous - x, x_k)
          value.call(MLX::NN.relu2(key.call(mixed)))
        end
      end

      class Rwkv7TimeMixing < MLX::NN::Module
        GPU_TRACES = Shared::GPUTraceCache.new
        CPU_TRACES = Shared::TraceCache.new
        MIX_INPUTS = lambda do |x, previous, *weights|
          delta = previous - x
          weights.map { |weight| Rwkv7.addcmul(x, delta, weight) }
        end
        PREPARE_KEYS = lambda do |key, iclr, k_k, k_a|
          kk = Rwkv7.l2_norm(key * k_k)
          [key * (1 + (iclr - 1) * k_a), -kk, kk * iclr]
        end
        private_constant :CPU_TRACES, :GPU_TRACES, :MIX_INPUTS, :PREPARE_KEYS

        def initialize(args, layer_idx)
          super()
          @layer_idx = layer_idx
          dim = args.hidden_size
          @head_dim = args.head_dim
          @num_heads = dim / @head_dim
          self.token_shift = TokenShift.new
          %i[x_r x_w x_k x_v x_a x_g].each { |name| self[name] = MLX::Core.zeros([1, 1, dim]) }
          %i[k_k k_a r_k].each { |name| self[name] = MLX::Core.zeros([@num_heads, @head_dim]) }
          %i[r_proj k_proj v_proj o_proj].each { |name| self[name] = MLX::NN::Linear.new(dim, dim, bias: false) }
          self.g_norm = LayerNormPerHead.new(@head_dim, @num_heads, eps: 64e-5)
          self.w_lora = LoRA.new(dim, dim, args.decay_low_rank_dim)
          self.v_lora = LoRA.new(dim, dim, args.v_low_rank_dim, activation: nil) if layer_idx.positive?
          self.a_lora = LoRA.new(dim, dim, args.a_low_rank_dim, activation: nil)
          self.g_lora = LoRA.new(dim, dim, args.gate_low_rank_dim, activation: "sigmoid", bias: false)
        end

        def call(x, v_first, cache = nil, mask: nil)
          mx = MLX::Core
          input_shape = x.shape
          shape = [input_shape[0], input_shape[1], @num_heads, @head_dim]
          previous = token_shift.shift_and_cache(x, cache, 0, mask)
          xr, xw, xk, xv, xa, xg = mix(MIX_INPUTS, x, previous, x_r, x_w, x_k, x_v, x_a, x_g)

          key = k_proj.call(xk).reshape(shape)
          value = v_proj.call(xv).reshape(shape)
          receptance = r_proj.call(xr).reshape(shape)
          iclr = mx.sigmoid(a_lora.call(xa)).reshape(shape)
          gate = g_lora.call(xg)
          if @layer_idx.zero?
            v_first = value
          else
            blend = mx.sigmoid(v_lora.call(xv)).reshape(shape)
            value = Rwkv7.addcmul(value, v_first - value, blend)
          end

          decay = mx.sigmoid(w_lora.call(xw).reshape(shape)).astype(mx.float32)
          decay = mx.exp(decay * -0.606531).astype(receptance.dtype)
          key, a, b = mix(PREPARE_KEYS, key, iclr, k_k, k_a)
          out, state = Rwkv7.wkv7_kernel(receptance, decay, key, value, a, b, cache&.[](1), mask: mask)
          cache[1] = state if cache
          out = g_norm.call(out) + (receptance * key * r_k).sum(axis: -1, keepdims: true) * value
          [o_proj.call(out.reshape(input_shape) * gate), v_first]
        end

        private

        # Keep cache mutation and learned projections outside the traces.
        # Each operation takes every input and parameter as a live tensor.
        def mix(operation, x, *inputs)
          mx = MLX::Core
          if (generation = Shared::GPUTraceCache.key(x)) &&
              inputs.all? { |input| Shared::GPUTraceCache.key(input) == generation }
            operation = GPU_TRACES.fetch(generation, operation) { mx.native_compile(operation, nil, nil, true) }
          elsif mx::Fast.respond_to?(:compile_graph) && (generation = mx.compile_key(x)) &&
              x.shape_at(1) == 1 && mx.default_device.type == :cpu &&
              inputs.all? { |input| mx.compile_key(input) == generation }
            operation = CPU_TRACES.fetch(generation, operation) { mx::Fast.compile_graph(operation) }
          end
          operation.call(x, *inputs)
        end
      end

      class Rwkv7Layer < MLX::NN::Module
        def initialize(args, layer_idx)
          super()
          self.pre_norm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.norm_eps) if layer_idx.zero?
          self.attn = Rwkv7TimeMixing.new(args, layer_idx)
          self.ffn = Rwkv7ChannelMixing.new(args)
          self.attn_norm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.norm_eps)
          self.ffn_norm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.norm_eps)
        end

        def call(x, v_first, cache = nil, mask: nil)
          x = pre_norm.call(x) if self[:pre_norm]
          h, v_first = attn.call(attn_norm.call(x), v_first, cache, mask: mask)
          h = x + h
          out = h + ffn.call(ffn_norm.call(h), cache, mask: mask)
          cache.advance(h.shape[1]) if cache
          [out, v_first]
        end
      end

      class Rwkv7Model < MLX::NN::Module
        def initialize(args)
          super()
          self.embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { |i| Rwkv7Layer.new(args, i) }
          self.norm = MLX::NN::LayerNorm.new(args.hidden_size, eps: args.norm_eps)
        end

        def call(inputs, cache: nil)
          h = embeddings.call(inputs)
          mask = Models.create_ssm_mask(h, cache&.first)
          v_first = nil
          layers.each_with_index do |layer, i|
            h, v_first = layer.call(h, v_first, cache&.[](i), mask: mask)
          end
          norm.call(h)
        end
      end

      class Model < MLX::NN::Module
        attr_reader :args

        def initialize(args)
          super()
          @args = args
          self.model_type = args.model_type
          self.model = Rwkv7Model.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil)
          h = model.call(inputs, cache: cache)
          args.tie_word_embeddings ? model.embeddings.as_linear(h) : lm_head.call(h)
        end

        def make_cache
          layers.map { ArraysCache.new(3) }
        end

        def layers
          model.layers
        end

        def sanitize(weights)
          weights.to_h do |key, value|
            if key.include?("k_k") || key.include?("k_a") || key.include?("g_norm")
              value = value.reshape(args.hidden_size / args.head_dim, args.head_dim)
            end
            [key, value]
          end
        end

        def quant_predicate
          ->(path, _) { path.include?("lora.2") || path.include?("embeddings") ? {bits: 8} : true }
        end
      end

      Models.register("rwkv7", Model, ModelArgs)
    end
  end
end

# frozen_string_literal: true

require_relative "activations"
require_relative "cache"
require_relative "shared/causal_conv"
require_relative "shared/recurrent"

module MlxLm
  module Models
    module Mamba
      class ModelArgs < BaseModelArgs
        field :model_type, default: "mamba"
        field :vocab_size
        field :hidden_size, default: nil
        field :intermediate_size, default: nil
        field :state_size, default: nil
        field :num_hidden_layers, default: nil
        field :conv_kernel, default: nil
        field :use_bias, default: nil
        field :use_conv_bias, default: nil
        field :time_step_rank, default: "auto"
        field :tie_word_embeddings, default: true
        field :use_bcdt_rms, default: false
        field :mixer_rms_eps, default: 1e-6

        field :d_model, default: nil
        field :d_inner, default: nil
        field :d_state, default: nil
        field :n_layer, default: nil
        field :n_layers, default: nil
        field :d_conv, default: nil
        field :bias, default: nil
        field :conv_bias, default: nil

        def initialize(**kwargs)
          super

          @hidden_size ||= @d_model
          @intermediate_size ||= @d_inner
          @state_size ||= @d_state
          @num_hidden_layers ||= @n_layer
          @num_hidden_layers ||= @n_layers
          @conv_kernel ||= @d_conv
          @use_bias = @bias if @use_bias.nil?
          @use_conv_bias = @conv_bias if @use_conv_bias.nil?

          @use_bcdt_rms = true if @model_type == "falcon_mamba"

          @hidden_size ||= 768
          @time_step_rank = (@hidden_size.to_f / 16.0).ceil if @time_step_rank == "auto"
          @intermediate_size ||= 1536
          @state_size ||= 16
          @num_hidden_layers ||= 24
          @conv_kernel ||= 4
          @use_bias = true if @use_bias.nil?
          @use_conv_bias = true if @use_conv_bias.nil?
        end
      end

      class MambaBlock < MLX::NN::Module
        def initialize(args)
          super()

          @hidden_size = args.hidden_size
          @ssm_state_size = args.state_size
          @conv_kernel_size = args.conv_kernel
          @intermediate_size = args.intermediate_size
          @time_step_rank = args.time_step_rank.to_i
          @use_conv_bias = args.use_conv_bias
          @use_bcdt_rms = args.use_bcdt_rms
          @mixer_rms_eps = args.mixer_rms_eps

          self.in_proj = MLX::NN::Linear.new(
            @hidden_size,
            @intermediate_size * 2,
            bias: args.use_bias
          )

          self.conv1d = MLX::NN::Conv1d.new(
            @intermediate_size,
            @intermediate_size,
            @conv_kernel_size,
            groups: @intermediate_size,
            bias: @use_conv_bias,
            padding: 0
          )

          self.x_proj = MLX::NN::Linear.new(
            @intermediate_size,
            @time_step_rank + 2 * @ssm_state_size,
            bias: false
          )
          self.dt_proj = MLX::NN::Linear.new(@time_step_rank, @intermediate_size, bias: true)

          mx = MLX::Core
          a = mx.repeat(
            mx.arange(1.0, @ssm_state_size + 1.0, 1.0).reshape([1, @ssm_state_size]),
            @intermediate_size,
            0
          )
          self.A_log = mx.log(a)
          self.D = mx.ones([@intermediate_size])

          self.out_proj = MLX::NN::Linear.new(
            @intermediate_size,
            @hidden_size,
            bias: args.use_bias
          )
        end

        def call(x, cache, mask: nil)
          mx = MLX::Core
          projected, gate = mx.split(in_proj.call(x), 2, -1)
          conv_out = Shared.causal_conv(projected, conv1d, cache, 0, mask: mask)
          hidden = MLX::NN.silu(conv_out)
          decay = -mx.exp(self.A_log)
          outputs, state = scan(hidden, decay, cache&.[](1), mask)
          if cache
            cache[1] = state
            cache.advance(hidden.shape[1])
          end
          out_proj.call(Activations.swiglu(gate, outputs))
        end

        def ssm_step(x, a, state = nil)
          mx = MLX::Core
          delta, b, c = project_state(x)
          update = mx.expand_dims(delta * x, -1) * mx.expand_dims(b, -2)
          update = state * mx.exp(mx.expand_dims(delta, -1) * a) + update if state
          y = mx.squeeze(mx.matmul(update, mx.expand_dims(c, -1)), -1)
          [y + self.D * x, update]
        end

        private

        def project_state(x)
          mx = MLX::Core
          parts = mx.split(x_proj.call(x), [@time_step_rank, @time_step_rank + @ssm_state_size], -1)
          delta, b, c = normalize_state(*parts)
          [MLX::NN.softplus(dt_proj.call(delta)), b, c]
        end

        def normalize_state(delta, b, c)
          return [delta, b, c] unless @use_bcdt_rms

          [delta, b, c].map { |part| MLX::Core.rms_norm(part, nil, @mixer_rms_eps) }
        end

        # Batch the projections and readout, leaving only the actual
        # recurrence in the token loop.
        def scan(x, a, state, mask)
          mx = MLX::Core
          if x.shape[1] == 1 && !mask
            y, state = ssm_step(mx.squeeze(x, 1), a, state)
            return [mx.expand_dims(y, 1), state]
          end

          size = @intermediate_size * @ssm_state_size
          Shared::Recurrent.chunks([x], state, mask, size) do |part, previous, valid|
            delta, b, c = project_state(part)
            inputs = mx.expand_dims(delta * part, -1) * mx.expand_dims(b, -2)
            decay = mx.exp(mx.expand_dims(delta, -1) * a)
            states, carry = Shared::Recurrent.affine_scan(inputs, decay, previous, valid)
            y = mx.matmul(states, mx.expand_dims(c, -1))
            [mx.squeeze(y, -1) + self.D * part, carry]
          end
        end
      end

      class ResidualBlock < MLX::NN::Module
        def initialize(args)
          super()
          self.mixer = MambaBlock.new(args)
          self.norm = MLX::NN::RMSNorm.new(args.hidden_size)
        end

        def call(x, cache, mask: nil)
          mixer.call(norm.call(x), cache, mask: mask) + x
        end
      end

      class MambaModel < MLX::NN::Module
        def initialize(args)
          super()
          self.embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          self.layers = Array.new(args.num_hidden_layers) { ResidualBlock.new(args) }
          self.norm_f = MLX::NN::RMSNorm.new(args.hidden_size)
        end

        def call(x, cache)
          hidden = embeddings.call(x)
          layer_cache = cache || [nil] * layers.length
          mask = Models.create_ssm_mask(hidden, layer_cache.first)

          layers.each_with_index do |layer, i|
            hidden = layer.call(hidden, layer_cache[i], mask: mask)
          end

          norm_f.call(hidden)
        end
      end

      class Model < MLX::NN::Module
        def initialize(args)
          super()
          self.args = args
          self.model_type = args.model_type
          self.backbone = MambaModel.new(args)
          self.lm_head = MLX::NN::Linear.new(args.hidden_size, args.vocab_size, bias: false) unless args.tie_word_embeddings
        end

        def call(inputs, cache: nil)
          hidden = backbone.call(inputs, cache)

          if args.tie_word_embeddings
            backbone.embeddings.as_linear(hidden)
          else
            lm_head.call(hidden)
          end
        end

        def make_cache
          Array.new(layers.length) { MlxLm::ArraysCache.new(2) }
        end

        def layers
          backbone.layers
        end

        def sanitize(weights)
          sanitized = {}
          weights.each do |name, param|
            current = param
            if name.include?("conv1d.weight") && _transpose_conv_weight?(param)
              current = MLX::Core.swapaxes(param, 1, 2)
            end
            # Older Ruby conversions used lower-case names for these two state parameters.
            name = name.delete_suffix("a_log") + "A_log" if name.end_with?(".mixer.a_log")
            name = name.delete_suffix("d") + "D" if name.end_with?(".mixer.d")
            sanitized[name] = current
          end
          sanitized
        end

        private

        def _transpose_conv_weight?(param)
          return false unless param.respond_to?(:shape)
          return false unless param.shape.is_a?(Array)
          return false unless param.shape.length >= 3

          param.shape[-1] != 1
        end
      end

      Models.register("mamba", Model, ModelArgs)
    end
  end
end

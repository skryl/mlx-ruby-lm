# frozen_string_literal: true

require_relative "causal_conv"
require_relative "../ssm"

module MlxLm
  module Models
    module Shared
      # The input projection packs a gate, the depthwise convolution input
      # and one time step per head. Each architecture supplies its gated norm.
      class Mamba2Mixer < MLX::NN::Module
        def initialize(args, heads:, head_dim:, groups:, state_dim:, kernel:, conv_bias:,
                       out_bias: args.mamba_proj_bias)
          super()
          mx = MLX::Core
          @num_heads = heads
          @head_dim = head_dim
          @groups = groups
          @state_dim = state_dim
          @intermediate = @num_heads * @head_dim
          @conv_dim = @intermediate + 2 * @groups * @state_dim
          @time_step_limit = args.time_step_limit
          self.conv1d = Shared.depthwise_conv(@conv_dim, kernel, bias: conv_bias)
          self.in_proj = MLX::NN::Linear.new(
            args.hidden_size, @intermediate + @conv_dim + @num_heads, bias: args.mamba_proj_bias
          )
          self.dt_bias = mx.ones([@num_heads])
          self.A_log = mx.log(mx.arange(1, @num_heads + 1, 1, mx.float32))
          self.D = mx.ones([@num_heads])
          self.norm = yield @intermediate
          self.out_proj = MLX::NN::Linear.new(@intermediate, args.hidden_size, bias: out_bias)
        end

        def call(x, mask: nil, cache: nil)
          mx = MLX::Core
          batch, length, = x.shape
          gate, projected, dt = mx.split(in_proj.call(x), [@intermediate, @intermediate + @conv_dim], -1)
          conv = MLX::NN.silu(Shared.causal_conv(projected, conv1d, cache, 0, mask: mask))
          h, b, c = mx.split(conv, [@intermediate, @intermediate + @groups * @state_dim], -1)
          h = h.reshape(batch, length, @num_heads, @head_dim)
          b = b.reshape(batch, length, @groups, @state_dim)
          c = c.reshape(batch, length, @groups, @state_dim)
          y, state = SSM.ssm_update(
            h, self.A_log, b, c, self.D.astype(h.dtype), dt, dt_bias, state: cache&.[](1),
            time_step_limit: @time_step_limit, mask: mask, lengths: cache&.lengths
          )
          if cache
            cache[1] = state
            cache.advance(length)
          end
          out_proj.call(norm.call(y.reshape(batch, length, @intermediate), gate))
        end
      end
    end
  end
end

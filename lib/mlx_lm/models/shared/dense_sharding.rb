# frozen_string_literal: true

require_relative "distributed"

module MlxLm
  module Models
    module Shared
      def self.shard_attention(attention, group)
        unless (attention.n_heads % group.size).zero? && (attention.n_kv_heads % group.size).zero?
          raise ArgumentError, "Attention and KV head counts must be divisible by the group size"
        end
        %i[q_proj k_proj v_proj o_proj].each do |name|
          direction = name == :o_proj ? "sharded-to-all" : "all-to-sharded"
          attention[name] = MLX::NN.shard_linear(attention[name], direction, group: group)
        end
        attention.n_heads /= group.size
        attention.n_kv_heads /= group.size
      end

      module DenseSharding
        def shard(group = nil)
          group ||= MLX::Core::Distributed.init
          layers.each do |layer|
            Shared.shard_attention(layer.self_attn, group)
            Shared.shard_mlp(layer.mlp, group)
          end
          self
        end
      end
    end
  end
end

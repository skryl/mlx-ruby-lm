# frozen_string_literal: true

require_relative "../pipeline"

module MlxLm
  module Models
    module Shared
      # Pipeline stages run in decreasing rank order. Keep the last cache
      # update dependent on the send so lazy evaluation cannot elide it.
      module Pipeline
        include PipelineMixin

        private

        def receive_hidden(h)
          return h if pipeline_rank == pipeline_size - 1

          MLX::Core.recv_like(h, pipeline_rank + 1)
        end

        def send_hidden(h, cache)
          return h if pipeline_size == 1

          mx = MLX::Core
          unless pipeline_rank.zero?
            h = mx.send(h, pipeline_rank - 1)
            Shared.cache_dependency(cache, h) if cache
          end
          mx.all_gather(h)[0...h.shape[0]]
        end
      end

      def self.cache_dependency(cache, dependency)
        if cache.is_a?(ArraysCache)
          cache[0] = MLX::Core.depends(cache[0], dependency)
        else
          state = cache.state.dup
          state[0] = MLX::Core.depends(state[0], dependency)
          cache.state = state
        end
      end

      # The routed and shared experts accumulate partial outputs locally and
      # perform a single all-reduce, unlike a stand-alone dense MLP.
      def self.shard_mlp(mlp, group, in_place: false)
        %i[gate_proj up_proj down_proj].each do |projection|
          direction = projection == :down_proj ? "sharded-to-all" : "all-to-sharded"
          if in_place
            MLX::NN.shard_inplace(mlp[projection], direction, group: group)
          else
            mlp[projection] = MLX::NN.shard_linear(mlp[projection], direction, group: group)
          end
        end
      end
    end
  end
end

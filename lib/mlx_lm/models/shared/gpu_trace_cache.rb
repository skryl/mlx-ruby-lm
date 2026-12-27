# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # MLX decides whether to compile when it creates the callable. Drop
      # traces after a mode change, and bound configuration growth when a
      # process serves many different models.
      class GPUTraceCache
        LIMIT = 32

        if MLX::Core.respond_to?(:gpu_compile_key)
          def self.key(x)
            MLX::Core.gpu_compile_key(x)
          end
        else
          # Earlier bindings cannot report runtime compilation changes.
          def self.key(_x)
            nil
          end
        end

        def initialize
          @graphs = {}
        end

        def fetch(generation, configuration)
          if @generation != generation
            @graphs.clear
            @generation = generation
          end

          @graphs.fetch(configuration) do
            graph = yield
            @graphs.shift if @graphs.size >= LIMIT
            @graphs[configuration] = graph
          end
        end
      end
    end
  end
end

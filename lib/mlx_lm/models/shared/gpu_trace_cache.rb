# frozen_string_literal: true

require_relative "trace_cache"

module MlxLm
  module Models
    module Shared
      class GPUTraceCache < TraceCache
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
      end
    end
  end
end

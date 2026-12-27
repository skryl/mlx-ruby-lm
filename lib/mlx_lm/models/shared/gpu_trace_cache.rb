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

        # The owner of a method does not change when a class redefines it.
        # Check each distinct kind of layer before replacing its calls with
        # a trace, in addition to the per-instance override checks.
        def self.original_call?(klass)
          defined?(Inference) && Inference.original_forward?(klass)
        end
      end
    end
  end
end

# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # Build one graph for a repeated, stateless inference shape. Training,
      # generation with any cache and nonstandard inputs keep normal dispatch.
      class Inference
        MX = MLX::Core
        HOT_CALLS = 4

        module Tokens
          def call(inputs, cache: nil)
            return super if !cache.nil? || training || block_given?
            result = Inference.run(self, inputs)
            result || super
          end
        end

        module Embeddings
          def call(inputs, cache: nil, input_embeddings: nil)
            return super if !cache.nil? || !input_embeddings.nil? || training || block_given?
            result = Inference.run(self, inputs)
            result || super
          end
        end

        def self.install(registry)
          return unless MX.respond_to?(:compile_key) && MX.respond_to?(:capture_guard)

          @models = {}
          registry.each_value do |klass, _|
            method = klass.instance_method(:call)
            hook = case method.parameters
                   when [[:req, :inputs], [:key, :cache]] then Tokens
                   when [[:req, :inputs], [:key, :cache], [:key, :input_embeddings]] then Embeddings
                   end
            next unless hook
            next if klass.ancestors.include?(hook) && method.owner != hook

            klass.prepend(hook) unless method.owner == hook
            @models[klass] = true
          end
          @models.freeze
          @builtins = {}
          [MLX::NN::Module, MlxLm::BaseModelArgs].each { |base| record_classes(base) }
          @builtins.freeze
        end

        def self.record_classes(base)
          base.subclasses.each do |klass|
            record_classes(klass)
            name = klass.name
            next unless name&.start_with?("MLX::NN::", "MlxLm::Models::")

            file, = Object.const_source_location(name)
            root = name.start_with?("MLX::NN::") ? File.dirname(MLX::NN::Module.instance_method(:eval).source_location[0]) : __dir__
            @builtins[klass] = true if file&.start_with?(File.expand_path("..", root) + "/")
          end
        end
        private_class_method :record_classes

        def self.builtin?(klass)
          @builtins.key?(klass)
        end

        def self.run(model, x)
          return unless (generation = MX.compile_key(x)) && x.ndim == 2 && x.size.positive?
          return if model.frozen? || !@models.key?(model.class)

          device = MX.default_device
          return unless device.type == :gpu || MX::Fast.respond_to?(:compile_graph)

          plan = model.instance_variable_get(:@_inference_plan)
          if !plan || !plan.owner?(model)
            plan = new(model)
            model.instance_variable_set(:@_inference_plan, plan)
          end
          plan.call(x, generation, device)
        end

        def initialize(model)
          @model = model
        end

        def owner?(model)
          @model.equal?(model)
        end

        def call(x, generation, device)
          return if @busy

          key = [generation, MX.default_stream(device), x.dtype, x.shape]
          if @key != key
            @key = key
            @count = 1
            clear
            return
          end
          return if @unsupported
          if @graph
            return @graph.call(x, *@weights) if @guard.unchanged?

            clear
            @count = 1
            return
          end
          return if (@count += 1) < HOT_CALLS

          prepare(x, device)
        end

        private

        def clear
          @guard = @graph = @weights = nil
          @unsupported = false
        end

        def prepare(x, device)
          @busy = true
          begin
            @unsupported = true
            objects = {}.compare_by_identity
            return unless collect(@model, objects)
            return unless (@guard = MX.capture_guard(objects.keys))

            @weights = objects.keys.grep(MX::Array)
            graph = if device.type == :gpu
              MX.native_compile(method(:trace), nil, nil, false)
            else
              MX::Fast.compile_graph(method(:trace))
            end
            result = graph.call(x, *@weights)
            @graph = graph
            @unsupported = false
            result
          rescue RuntimeError, ArgumentError, TypeError, NotImplementedError
            # A valid model may use an operation that cannot be recorded.
            # Retry once on the live layers. Errors there propagate normally.
            nil
          ensure
            @guard = @weights = nil if @unsupported
            @busy = false
          end
        end

        # Restrict graph reuse to built-in modules and plain configuration
        # data. Track the entire mutable structure, including non-state RoPE
        # tensors, child lists, scalar settings and strings.
        def collect(node, seen)
          return true if seen.key?(node)

          case node
          when nil, true, false, Integer, Float, Symbol then return true
          when Method then return node.receiver.equal?(MLX::NN)
          end
          seen[node] = true
          case node
          when String, MX::Array then true
          when Hash
            node.all? { |k, v| collect(k, seen) && collect(v, seen) }
          when Array
            node.all? { |v| collect(v, seen) }
          when MLX::NN::Module, MlxLm::BaseModelArgs
            return false unless Inference.builtin?(node.class)
            return false if node.is_a?(MLX::NN::Module) && node.training

            node.instance_variables.all? do |name|
              name == :@_no_grad || name == :@_inference_plan || collect(node.instance_variable_get(name), seen)
            end
          else false
          end
        end

        # Trace on private layer copies. The model's live state is never
        # populated with tracers, even briefly. Preserve shared parameters.
        def trace(x, *params)
          memo = {}.compare_by_identity
          @weights.each_with_index { |weight, i| memo[weight] = params.fetch(i) }
          copy(@model, memo).call(x)
        end

        def copy(node, memo)
          return memo[node] if memo.key?(node)

          case node
          when MLX::NN::Module, MlxLm::BaseModelArgs
            dest = memo[node] = node.dup
            node.instance_variables.each do |name|
              next if name == :@_no_grad || name == :@_inference_plan

              dest.instance_variable_set(name, copy(node.instance_variable_get(name), memo))
            end
          when Hash
            dest = memo[node] = node.dup
            node.each { |key, item| dest[key] = copy(item, memo) }
          when Array
            dest = memo[node] = []
            node.each { |item| dest << copy(item, memo) }
          else return node
          end
          dest
        end
      end
    end
  end
end

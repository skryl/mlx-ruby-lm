# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # Build one graph for a repeated, stateless inference shape. Training,
      # generation with any cache and nonstandard inputs keep normal dispatch.
      class Inference
        MX = MLX::Core
        HOT_CALLS = 4

        # Preserve the keyword interface used by generation and adapters.
        module Tokens
          def call(inputs, cache: nil)
            Inference.run(self, inputs, cache.nil? && !block_given?) || super
          end
        end

        module Embeddings
          def call(inputs, cache: nil, input_embeddings: nil)
            plain = cache.nil? && input_embeddings.nil? && !block_given?
            Inference.run(self, inputs, plain) || super
          end
        end

        module Masked
          def call(inputs, mask: nil, cache: nil)
            Inference.run(self, inputs, mask.nil? && cache.nil? && !block_given?) || super
          end
        end

        module MaskedX
          def call(x, mask: nil, cache: nil)
            Inference.run(self, x, mask.nil? && cache.nil? && !block_given?) || super
          end
        end

        module InputX
          def call(x, cache: nil)
            Inference.run(self, x, cache.nil? && !block_given?) || super
          end
        end

        module TokenIDs
          def call(tokens, cache: nil)
            Inference.run(self, tokens, cache.nil? && !block_given?) || super
          end
        end

        module Options
          def call(inputs = nil, **options)
            Inference.run(self, inputs, options.empty? && !block_given?) || super
          end
        end

        module Multimodal
          def call(inputs, cache: nil, input_embeddings: nil, pixel_values: nil)
            plain = cache.nil? && input_embeddings.nil? && pixel_values.nil? && !block_given?
            Inference.run(self, inputs, plain) || super
          end
        end

        SIGNATURES = [Tokens, Embeddings, Masked, MaskedX, InputX, TokenIDs, Options, Multimodal].to_h do |hook|
          [hook.instance_method(:call).parameters, hook]
        end.freeze
        CONFIGS = [NemotronNas::AttentionConfig, NemotronNas::FFNConfig, NemotronNas::BlockConfig].freeze

        def self.install(registry)
          return unless MX.respond_to?(:compile_key) && MX.respond_to?(:capture_guard) &&
            MX::Fast.respond_to?(:compile_graph)

          @models = {}
          registry.each_value do |klass, _|
            method = klass.instance_method(:call)
            hook = SIGNATURES[method.parameters]
            next unless hook
            next if klass.ancestors.include?(hook) && method.owner != hook

            klass.prepend(hook) unless method.owner == hook
            @models[klass] = hook
          end
          @models.freeze
          @builtins = CONFIGS.to_h { |klass| [klass, true] }
          @forwards = {}
          record_classes(MLX::NN::Module, File.dirname(MLX::NN::Module.instance_method(:eval).source_location[0]))
          record_classes(MlxLm::BaseModelArgs, nil)
          @builtins.freeze
          @forwards.freeze
        end

        def self.record_classes(base, nn_root)
          base.subclasses.each do |klass|
            record_classes(klass, nn_root)
            name = klass.name
            next unless name&.start_with?("MLX::NN::", "MlxLm::Models::")

            file, = Object.const_source_location(name)
            root = name.start_with?("MLX::NN::") ? nn_root : File.expand_path("..", __dir__)
            next unless root && file&.start_with?(root + "/")

            @builtins[klass] = true
            @forwards[klass] = forward(klass) if klass <= MLX::NN::Module && klass.method_defined?(:call)
          end
        end
        private_class_method :record_classes

        def self.forward(klass)
          method = klass.instance_method(:call)
          hook = @models[klass]
          hook && method.owner == hook ? method.super_method : method
        end
        private_class_method :forward

        def self.builtin?(klass)
          @builtins.key?(klass)
        end

        def self.original_forward?(klass)
          @forwards && @forwards[klass] == forward(klass)
        rescue NameError
          false
        end

        def self.run(model, x, plain)
          plan = model.instance_variable_get(:@_inference_plan)
          unless plain && !model.training && (generation = MX.compile_key(x)) && x.ndim == 2 && x.size.positive?
            model.instance_variable_set(:@_inference_plan, nil) if plan && !model.frozen?
            return
          end
          return if model.frozen? || !@models.key?(model.class)

          device = MX.default_device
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
            return @graph.call(x, *@weights) if @guard.unchanged? && original_forwards?

            clear
            @count = 1
            return
          end
          return if (@count += 1) < HOT_CALLS

          prepare(x, device)
        end

        private

        def clear
          @guard = @graph = @weights = @classes = nil
          @unsupported = false
        end

        def original_forwards?
          @classes.all? { |klass| Inference.original_forward?(klass) }
        end

        def prepare(x, device)
          @busy = true
          begin
            @unsupported = true
            objects = {}.compare_by_identity
            return unless collect(@model, objects)
            @classes = objects.keys.grep(MLX::NN::Module).map(&:class).uniq
            return unless original_forwards?
            return unless (@guard = MX.capture_guard(objects.keys))

            @weights = objects.keys.grep(MX::Array)
            # Replay fixed tensor slots on either device. Metal benefits from
            # kernel fusion. CPU keeps the native eager RoPE and RMSNorm ops.
            fuse = device.type == :gpu && ENV["MLX_LM_FUSE_INFERENCE"] != "0"
            graph = MX::Fast.compile_graph(method(:trace), fuse: fuse)
            result = graph.call(x, *@weights)
            @graph = graph
            @unsupported = false
            result
          rescue RuntimeError, ArgumentError, TypeError, NotImplementedError
            # A valid model may use an operation that cannot be recorded.
            # Retry once on the live layers. Errors there propagate normally.
            nil
          ensure
            @guard = @weights = @classes = nil if @unsupported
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
          when MLX::NN::Module, MlxLm::BaseModelArgs, *CONFIGS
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
          when MLX::NN::Module, MlxLm::BaseModelArgs, *CONFIGS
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

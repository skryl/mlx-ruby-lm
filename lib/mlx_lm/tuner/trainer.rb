# frozen_string_literal: true

require "fileutils"

module MlxLm
  module Tuner
    class TrainingArgs
      DEFAULTS = {
        batch_size: 4,
        iters: 100,
        val_batches: 25,
        steps_per_report: 10,
        steps_per_eval: 200,
        steps_per_save: 100,
        max_seq_length: 2048,
        adapter_file: "adapters.safetensors",
        grad_checkpoint: false,
        grad_accumulation_steps: 1,
        clear_cache_threshold: 0,
      }.freeze

      ATTRS = DEFAULTS.keys.freeze
      attr_accessor(*ATTRS)

      def initialize(**kwargs)
        unknown = kwargs.keys - ATTRS
        unless unknown.empty?
          raise ArgumentError, "unknown TrainingArgs keys: #{unknown.join(', ')}"
        end

        ATTRS.each do |attr|
          public_send("#{attr}=", kwargs.fetch(attr, DEFAULTS[attr]))
        end
      end

      def to_h
        ATTRS.each_with_object({}) do |attr, out|
          out[attr] = public_send(attr)
        end
      end
    end

    module_function

    def build_schedule(config)
      config = config.transform_keys(&:to_s)
      args = config.fetch("arguments")
      schedules = MLX::Optimizers::Schedulers
      schedule = case config.fetch("name").to_s
      when "step_decay" then schedules.step_decay(args.fetch(0), args.fetch(1), step_size: args.fetch(2))
      when "exponential_decay" then schedules.exponential_decay(*args)
      when "cosine_decay" then schedules.cosine_decay(args.fetch(0), decay_steps: args.fetch(1), end_value: args.fetch(2, 0.0))
      when "linear_schedule" then schedules.linear_schedule(args.fetch(0), args.fetch(1), steps: args.fetch(2))
      else raise ArgumentError, "Unknown learning rate schedule #{config['name']}"
      end
      warmup = config.fetch("warmup", 0)
      return schedule unless warmup.positive?

      initial = schedules.linear_schedule(config.fetch("warmup_init", 0.0), args.first, steps: warmup)
      schedules.join_schedules([initial, schedule], [warmup + 1])
    end

    def default_loss(model, batch, lengths)
      mx = MLX::Core
      inputs = batch[:all, 0...-1]
      targets = batch[:all, 1..]
      scores = model.call(inputs)
      steps = mx.arange(1, targets.shape[1] + 1)
      mask = mx.logical_and(mx.greater_equal(steps, lengths[:all, 0...1]), mx.less_equal(steps, lengths[:all, 1..]))
      count = mx.sum(mask)
      losses = MLX::NN::Losses.cross_entropy(scores, targets)
      [mx.sum((losses * mask).astype(mx.float32)) / mx.maximum(count, 1), count]
    end

    def iterate_batches(dataset, batch_size:, max_seq_length: 2048, loop: false, seed: nil, comm_group: nil)
      raise ArgumentError, "batch_size must be positive" unless batch_size.positive?
      raise ArgumentError, "max_seq_length must be at least 2" if max_seq_length < 2
      raise ArgumentError, "Dataset has fewer than #{batch_size} examples" if dataset.size < batch_size

      rank, workers = comm_group ? [comm_group.rank, comm_group.size] : [0, 1]
      raise ArgumentError, "batch_size must be divisible by the number of workers" unless (batch_size % workers).zero?

      dataset = CacheDataset.new(dataset) if dataset.respond_to?(:process)
      dataset_samples = lambda do |index|
        item = dataset[index]
        item.is_a?(Array) && item.length == 2 && item.first.respond_to?(:length) ? item : [item, 0]
      end
      sorted = (0...dataset.size).sort_by { |i| dataset_samples.call(i).first.length }
      groups = sorted.each_slice(batch_size).filter_map do |indices|
        next if indices.size != batch_size

        indices.drop(rank).each_slice(workers).map(&:first)
      end
      rng = seed.nil? ? Random.new : Random.new(seed)
      Enumerator.new do |batches|
        Kernel.loop do
          groups.shuffle(random: rng).each do |group|
            rows = group.map { |i| dataset_samples.call(i) }
            longest = rows.map { |tokens, _| tokens.length }.max
            width = [1 + ((longest + 31) / 32) * 32, max_seq_length].min
            lengths = rows.map { |tokens, offset| [offset, [tokens.length, width].min] }
            raise ArgumentError, "A batch needs at least two tokens" if width < 2
            inputs = rows.map do |tokens, _|
              prefix = tokens.first(width)
              prefix + Array.new(width - prefix.length, 0)
            end
            batches << [MLX::Core.array(inputs, dtype: MLX::Core.int32), MLX::Core.array(lengths, dtype: MLX::Core.int32)]
          end
          break unless loop
        end
      end
    end

    def evaluate(model, dataset, batch_size:, num_batches: -1, max_seq_length: 2048, loss: method(:default_loss),
                 iterate_batches: method(:iterate_batches), clear_cache_threshold: 0, progress_callback: nil)
      raise ArgumentError, "num_batches must be positive or -1" if num_batches.zero? || num_batches < -1

      mx = MLX::Core
      world = mx.init
      model.eval
      total, tokens = mx.array(0.0), mx.array(0)
      batches = iterate_batches.call(dataset, batch_size: batch_size, max_seq_length: max_seq_length,
                                     comm_group: world)
      batches.each_with_index do |batch, index|
        value, count = loss.call(model, *batch)
        total += value * count
        tokens += count
        mx.eval(total, tokens)
        mx.clear_cache if mx.get_cache_memory > clear_cache_threshold
        progress_callback&.call
        break if index + 1 == num_batches
      end
      if world.size > 1
        total = mx.all_sum(total, group: world)
        tokens = mx.all_sum(tokens, group: world)
      end
      raise ArgumentError, "No unmasked validation tokens" if tokens.item.zero?

      (total / tokens).item
    end

    # Apply checkpointing only to the requested instance. The returned
    # cleanup proc restores the original method when training exits.
    def grad_checkpoint(layer)
      original = layer.method(:call)
      checkpointed = MLX::NN.checkpoint(layer, original)
      layer.define_singleton_method(:call) { |*args, **options| checkpointed.call(*args, **options) }
      lambda do
        layer.singleton_class.remove_method(:call)
        layer.define_singleton_method(:call, original) if original.owner == layer.singleton_class
      end
    end

    def train(model, optimizer, train_dataset, val_dataset: nil, args: TrainingArgs.new,
              loss: method(:default_loss), iterate_batches: method(:iterate_batches), training_callback: nil, seed: nil)
      %i[batch_size iters steps_per_report steps_per_eval steps_per_save grad_accumulation_steps].each do |key|
        raise ArgumentError, "#{key} must be at least one" unless args.public_send(key).positive?
      end

      mx = MLX::Core
      world = mx.init
      restorers = []
      model.layers.each { |layer| restorers << grad_checkpoint(layer) } if args.grad_checkpoint
      model.train
      value_grad = MLX::NN.value_and_grad(model, loss)
      gradient = nil
      losses, count = mx.array(0.0), mx.array(0)
      steps = trained_tokens = accumulated = 0
      elapsed = 0.0
      batches = iterate_batches.call(train_dataset, batch_size: args.batch_size, max_seq_length: args.max_seq_length,
                                     loop: true, seed: seed || (world.size > 1 ? 0 : nil), comm_group: world)
      batches.each_with_index do |batch, index|
        iteration = index + 1
        if val_dataset && val_dataset.size.positive? &&
           (iteration == 1 || iteration == args.iters || (iteration % args.steps_per_eval).zero?)
          start = Generate.clock
          validation_loss = evaluate(model, val_dataset, batch_size: args.batch_size, num_batches: args.val_batches,
                                     max_seq_length: args.max_seq_length, loss: loss, iterate_batches: iterate_batches,
                                     clear_cache_threshold: args.clear_cache_threshold)
          model.train
          training_callback&.on_val_loss_report(iteration: index, val_loss: validation_loss, val_time: Generate.clock - start)
        end

        start = Generate.clock
        (loss_value, tokens), current = value_grad.call(model, *batch)
        gradient = gradient ? MLX::Utils.tree_map(->(a, b) { a + b }, gradient, current) : current
        accumulated += 1
        if accumulated == args.grad_accumulation_steps || iteration == args.iters
          gradient = MLX::NN.average_gradients(gradient, group: world)
          gradient = MLX::Utils.tree_map(->(v) { v / accumulated }, gradient) if accumulated > 1
          optimizer.update(model, gradient)
          gradient = nil
          accumulated = 0
        end
        losses += loss_value
        count += tokens
        steps += 1
        state = [model.trainable_parameters, optimizer.state, gradient, losses, count]
        mx.eval(*MLX::Utils.tree_flatten(state).map(&:last).grep(mx::Array))
        mx.clear_cache if mx.get_cache_memory > args.clear_cache_threshold
        elapsed += Generate.clock - start

        if (iteration % args.steps_per_report).zero? || iteration == args.iters
          if world.size > 1
            losses = mx.all_sum(losses, group: world)
            count = mx.all_sum(count, group: world)
          end
          tokens = count.item
          trained_tokens += tokens
          training_callback&.on_train_loss_report(
            iteration: iteration, train_loss: losses.item / (steps * world.size),
            learning_rate: optimizer.learning_rate.item, iterations_per_second: steps / elapsed,
            tokens_per_second: tokens / elapsed, trained_tokens: trained_tokens, peak_memory: mx.get_peak_memory / 1e9
          )
          losses, count, steps, elapsed = mx.array(0.0), mx.array(0), 0, 0.0
        end

        if args.adapter_file && world.rank.zero?
          checkpoint = (iteration % args.steps_per_save).zero?
          save_trainable(model, args.adapter_file, checkpoint ? iteration : nil) if checkpoint || iteration == args.iters
        end
        break if iteration == args.iters
      end
      model
    ensure
      restorers&.reverse_each(&:call)
    end

    def save_trainable(model, file, iteration = nil)
      weights = MLX::Utils.tree_flatten(model.trainable_parameters).to_h
      directory = File.dirname(file)
      FileUtils.mkdir_p(directory)
      MLX::Core.save_safetensors(file.to_s, weights)
      return unless iteration

      checkpoint = File.join(directory, format("%07d_adapters.safetensors", iteration))
      MLX::Core.save_safetensors(checkpoint, weights)
    end

    def print_trainable_parameters(model)
      total = Quantize.total_parameters(model)
      trainable = MLX::Utils.tree_flatten(model.trainable_parameters).sum { |_, value| value.size }
      puts format("Trainable parameters: %.3f%% (%.3fM/%.3fM)", 100.0 * trainable / total, trainable / 1e6, total / 1e6)
    end
  end
end

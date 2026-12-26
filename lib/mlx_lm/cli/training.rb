# frozen_string_literal: true

module MlxLm
  module CLI
    class TrainingReporter < Tuner::TrainingCallback
      def on_train_loss_report(info) = puts(JSON.generate(info))
      def on_val_loss_report(info) = puts(JSON.generate(info))
    end

    module_function

    def training_options(parser, args)
      parser.on("--data PATH", "Directory with train.jsonl, valid.jsonl or test.jsonl") { |v| args[:data] = v }
      parser.on("--train", "Fit an adapter and save it under --adapter-path") { args[:train] = true }
      parser.on("--test", "Measure test-set loss") { args[:test] = true }
      parser.on("--fine-tune-type TYPE", %w[lora dora full]) { |v| args[:fine_tune_type] = v }
      parser.on("--mask-prompt", "Train only on the completion") { args[:mask_prompt] = true }
      parser.on("--grad-checkpoint", "Recompute hidden states during backpropagation") { args[:grad_checkpoint] = true }
      %i[batch_size iters val_batches steps_per_report steps_per_eval steps_per_save max_seq_length
         grad_accumulation_steps clear_cache_threshold num_layers rank seed].each do |key|
        numeric_option(parser, args, key, Integer)
      end
      %i[learning_rate scale dropout].each { |key| numeric_option(parser, args, key, Float) }
    end
    private_class_method :training_options

    def run_lora(args)
      raise ArgumentError, "Provide --train or --test" unless args[:train] || args[:test]
      raise ArgumentError, "--data must name a local directory" unless args[:data] && File.directory?(args[:data])

      model, tokenizer = LoadUtils.load(args[:model], **args.slice(:revision, :download))
      train, valid, test = Tuner.load_local_dataset(args[:data], tokenizer, mask_prompt: args[:mask_prompt])
      directory = args.fetch(:adapter_path, "adapters")
      adapter_file = File.join(directory, "adapters.safetensors")
      training_args = Tuner::TrainingArgs.new(**args.slice(*Tuner::TrainingArgs::ATTRS), adapter_file: adapter_file)
      if args[:train]
        raise ArgumentError, "Adapter output already exists at #{directory}" if File.exist?(adapter_file)
        raise ArgumentError, "Missing train.jsonl examples" unless train.size.positive?

        MLX::Core::Random.seed(args[:seed]) if args[:seed]
        config = prepare_training(model, args)
        optimizer = MLX::Optimizers::Adam.new(learning_rate: args.fetch(:learning_rate, 1e-5))
        Tuner.print_trainable_parameters(model) if args[:verbose]
        Tuner.train(model, optimizer, train, val_dataset: valid, args: training_args, seed: args[:seed],
                    training_callback: TrainingReporter.new)
        Config.save(config, File.join(directory, "adapter_config.json"))
      elsif args[:adapter_path]
        Tuner.load_adapters(model, directory)
      end
      if args[:test]
        raise ArgumentError, "Missing test.jsonl examples" unless test.size.positive?

        loss = Tuner.evaluate(model, test, batch_size: training_args.batch_size, max_seq_length: training_args.max_seq_length)
        puts JSON.generate(test_loss: loss, perplexity: Math.exp(loss))
      end
    end

    def prepare_training(model, args)
      count = args.fetch(:num_layers, model.layers.size)
      raise ArgumentError, "Requested #{count} layers, model has #{model.layers.size}" if count > model.layers.size

      mode = args.fetch(:fine_tune_type, "lora")
      config = {"fine_tune_type" => mode, "num_layers" => count}
      model.freeze
      if mode == "full"
        layers = count.positive? ? model.layers.last(count) : model.layers
        layers.each(&:unfreeze)
      else
        params = {"rank" => args.fetch(:rank, 8), "dropout" => args.fetch(:dropout, 0.0),
                  "scale" => args.fetch(:scale, 20.0)}
        config["lora_parameters"] = params
        Tuner.apply_lora_layers(model, num_layers: count, config: params, use_dora: mode == "dora")
      end
      config
    end
    private_class_method :prepare_training
  end
end

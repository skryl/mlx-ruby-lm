# frozen_string_literal: true

require "optparse"
require_relative "cli/training"

module MlxLm
  module CLI
    COMMANDS = %w[generate chat server cache_prompt convert benchmark perplexity lora].freeze
    LOAD_OPTIONS = %i[adapter_path revision download].freeze
    KV_OPTIONS = %i[max_kv_size prefill_step_size kv_bits kv_group_size quantized_kv_start].freeze
    module_function

    def parse_args(argv)
      command = argv.shift
      unless COMMANDS.include?(command)
        raise ArgumentError, "Unknown command '#{command}'. Valid commands: #{COMMANDS.join(', ')}"
      end

      args = default_args.merge(command: command)
      parser = OptionParser.new do |opts|
        opts.banner = "Usage: mlx_lm #{command} --model PATH [options]"
        opts.on("--model MODEL", "--hf-path MODEL", "Local path or Hugging Face ID") { |v| args[:model] = v }
        opts.on("--adapter-path PATH", "LoRA, DoRA or fine-tuned weights") { |v| args[:adapter_path] = v }
        opts.on("--revision REVISION", "Hugging Face revision") { |v| args[:revision] = v }
        opts.on("--download", "Download the model using hf") { args[:download] = true }

        if %w[generate chat cache_prompt perplexity].include?(command)
          opts.on("--prompt TEXT", "Input text, or - for stdin") { |v| args[:prompt] = v }
          opts.on("--eos-token TOKEN", "Additional end-of-sequence token") { |v| args[:eos_token] = v }
          opts.on("--ignore-chat-template", "Use a raw prompt") { args[:ignore_chat_template] = true }
          opts.on("--system-prompt TEXT", "System message") { |v| args[:system_prompt] = v }
        end
        if %w[generate chat cache_prompt].include?(command)
          KV_OPTIONS.each { |key| numeric_option(opts, args, key, Integer) }
          opts.on("--prompt-cache-file PATH", "Read or save a prompt cache") { |v| args[:prompt_cache_file] = v }
        end
        if %w[generate chat].include?(command)
          opts.on("--temp TEMP", "--temperature TEMP", Float, "Sampling temperature") { |v| args[:temp] = v }
          %i[top_p min_p xtc_probability xtc_threshold repetition_penalty presence_penalty frequency_penalty].each do |key|
            numeric_option(opts, args, key, Float)
          end
          %i[top_k min_tokens_to_keep seed repetition_context_size presence_context_size frequency_context_size
             num_draft_tokens].each { |key| numeric_option(opts, args, key, Integer) }
          opts.on("--stop WORD", "Stop string, may be repeated") { |v| (args[:stop_words] ||= []) << v }
          opts.on("--draft-model PATH", "Use speculative decoding") { |v| args[:draft_model] = v }
        end
        if %w[generate chat benchmark].include?(command)
          opts.on("--max-tokens N", Integer, "Maximum tokens to generate") { |v| args[:max_tokens] = v }
        end
        case command
        when "lora"
          training_options(opts, args)
        when "server"
          opts.on("--host HOST", "Server host") { |v| args[:host] = v }
          opts.on("--port PORT", Integer, "Server port") { |v| args[:port] = v }
        when "convert"
          opts.on("--mlx-path PATH", "New output directory") { |v| args[:mlx_path] = v }
          opts.on("--dtype DTYPE", ConvertUtils::MODEL_CONVERSION_DTYPES) { |v| args[:dtype] = v }
          opts.on("-q", "--quantize", "Pack model weights") { args[:quantize] = true }
          opts.on("--dequantize", "Expand packed weights") { args[:dequantize] = true }
          opts.on("--q-mode MODE", Quantize::DEFAULTS.keys) { |v| args[:q_mode] = v }
          opts.on("--quant-predicate RECIPE", ConvertUtils::QUANT_RECIPES) { |v| args[:quant_predicate] = v }
          %i[q_bits q_group_size].each { |key| numeric_option(opts, args, key, Integer) }
        when "benchmark"
          numeric_option(opts, args, :prompt_tokens, Integer)
        when "perplexity"
          numeric_option(opts, args, :batch_size, Integer)
        end
        opts.on("--verbose", "Print performance statistics") { args[:verbose] = true }
      end
      parser.parse!(argv)
      raise ArgumentError, "Unexpected arguments: #{argv.join(' ')}" unless argv.empty?

      args
    end

    def numeric_option(parser, args, key, type)
      parser.on("--#{key.to_s.tr('_', '-')} N", type) { |v| args[key] = v }
    end
    private_class_method :numeric_option

    def default_args
      {
        command: nil, model: nil, prompt: "", max_tokens: 256, temp: 0.0, top_p: 1.0, seed: nil,
        repetition_penalty: nil, repetition_context_size: 20, host: "127.0.0.1", port: 8080,
        system_prompt: nil, verbose: false
      }
    end

    def run(argv = ARGV)
      if argv.empty? || %w[--help -h].include?(argv.first)
        return puts "Usage: mlx_lm <#{COMMANDS.join('|')}> [options]"
      end
      return puts MlxLm::VERSION if argv.first == "--version"

      args = parse_args(argv.dup)
      raise ArgumentError, "--model is required" if args[:model].to_s.empty?

      args[:prompt] = $stdin.read if args[:prompt] == "-"
      case args[:command]
      when "generate" then run_generate(args)
      when "chat" then run_chat(args)
      when "server" then run_server(args)
      when "lora" then run_lora(args)
      when "cache_prompt" then run_cache_prompt(args)
      when "convert"
        options = args.slice(*LOAD_OPTIONS, :mlx_path, :dtype, :quantize, :dequantize, :q_mode, :q_bits,
                             :q_group_size, :quant_predicate)
        ConvertUtils.convert(args.fetch(:model), **options)
      when "benchmark"
        model, tokenizer, config = LoadUtils.load(args[:model], **args.slice(*LOAD_OPTIONS), return_config: true)
        size = config["vocab_size"] || config.dig("text_config", "vocab_size") || tokenizer.vocab_size
        statistics = Benchmark.measure_generation(model, prompt_tokens: args.fetch(:prompt_tokens, 32),
                                                  gen_tokens: args[:max_tokens], vocab_size: size)
        puts JSON.generate(statistics.merge(Benchmark.model_stats(model)))
      when "perplexity"
        model, tokenizer = load_model(args)
        puts Perplexity.compute(model, tokenizer.encode(args[:prompt]), batch_size: args[:batch_size])
      end
    end

    def load_model(args)
      model, tokenizer = LoadUtils.load(args.fetch(:model), **args.slice(*LOAD_OPTIONS))
      tokenizer.add_eos_token(args[:eos_token]) if args[:eos_token]
      [model, tokenizer]
    end
    private_class_method :load_model

    def generation_options(args, tokenizer, model)
      options = SampleUtils.generation_options(tokenizer, args)
      options.merge!(args.slice(*KV_OPTIONS, :max_tokens, :num_draft_tokens, :stop_words))
      if args[:draft_model]
        options[:draft_model], draft_tokenizer = LoadUtils.load(args[:draft_model], **args.slice(:revision, :download))
        raise ArgumentError, "Draft and primary vocabularies differ" unless draft_tokenizer.vocab_size == tokenizer.vocab_size
      end
      if args[:prompt_cache_file]
        cache, metadata = Cache.load_prompt_cache(args[:prompt_cache_file], model, return_metadata: true)
        if metadata["model"] && metadata["model"] != args[:model]
          raise ArgumentError, "The prompt cache belongs to #{metadata['model']}"
        end
        options[:prompt_cache] = cache
      end
      options
    end
    private_class_method :generation_options

    def messages(args)
      history = []
      history << {role: "system", content: args[:system_prompt]} if args[:system_prompt]
      history << {role: "user", content: args[:prompt]} unless args[:prompt].empty?
      history
    end
    private_class_method :messages

    def prompt_for(args, tokenizer, cache: false)
      return tokenizer.encode(args[:prompt], add_special_tokens: false) if !cache && args[:prompt_cache_file]
      return Generate.tokenize(tokenizer, args[:prompt]) if args[:ignore_chat_template]
      return Generate.tokenize(tokenizer, args[:prompt]) unless tokenizer.has_chat_template || args[:system_prompt]

      tokenizer.apply_chat_template(messages(args), add_generation_prompt: !cache, continue_final_message: cache)
    end
    private_class_method :prompt_for

    def run_generate(args)
      model, tokenizer = load_model(args)
      options = generation_options(args, tokenizer, model)
      text = Generate.generate(model, tokenizer, prompt_for(args, tokenizer), verbose: args[:verbose], **options)
      puts text unless args[:verbose]
      text
    end

    def run_cache_prompt(args)
      raise ArgumentError, "--prompt-cache-file is required" unless args[:prompt_cache_file]

      model, tokenizer = load_model(args)
      cache = Cache.make_prompt_cache(model, max_kv_size: args[:max_kv_size])
      prompt = prompt_for(args, tokenizer, cache: true)
      Generate.generate_step(prompt, model, **args.slice(*KV_OPTIONS), prompt_cache: cache, max_tokens: 0).each {}
      metadata = {"model" => args[:model], "tokenizer_config" => JSON.generate(args.slice(:eos_token))}
      Cache.save_prompt_cache(args[:prompt_cache_file], cache, metadata: metadata)
    end

    def run_chat(args)
      model, tokenizer = load_model(args)
      history = messages(args)
      options = generation_options(args, tokenizer, model)
      initial_cache = options.delete(:prompt_cache)
      pending = !args[:prompt].empty?
      loop do
        unless pending
          print "> "
          $stdout.flush
          input = $stdin.gets&.strip
          break if input.nil? || input.empty? || %w[exit quit].include?(input)

          history << {role: "user", content: input}
        end
        pending = false
        prompt = if args[:ignore_chat_template]
          history.map { |message| message[:content] }.join("\n")
        else
          tokenizer.apply_chat_template(history)
        end
        text = +""
        # Recompute full turns so an arbitrary template can change its earlier
        # markers without appending the same conversation twice to the cache.
        options[:prompt_cache] = initial_cache.map(&:dup) if initial_cache
        Generate.stream_generate(model, tokenizer, prompt, **options).each do |part|
          print part.text
          $stdout.flush
          text << part.text
        end
        puts
        history << {role: "assistant", content: text}
      end
    end

    def run_server(args)
      Server.start(model_path: args.fetch(:model), host: args[:host], port: args[:port],
                   load_options: args.slice(*LOAD_OPTIONS))
    end
  end
end

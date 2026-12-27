# frozen_string_literal: true

require "json"
require "open3"

module MlxLm
  module LoadUtils
    module_function

    def load(model_path, tokenizer_config: nil, model_config: nil, adapter_path: nil, lazy: false,
             strict: true, return_config: false, revision: "main", download: false, **options)
      path = resolve_path(model_path, revision: revision, download: download)
      model, config = load_model(path, model_config: model_config, lazy: lazy, strict: strict, **options)
      load_adapters(model, adapter_path) if adapter_path
      tokenizer = load_tokenizer(path, tokenizer_config, eos_token_ids: config["eos_token_id"])
      return_config ? [model, tokenizer, config] : [model, tokenizer]
    end

    # A local directory or cached Hub snapshot works offline. An explicit
    # download uses the optional Hugging Face CLI and its configured credentials.
    def resolve_path(path, revision: "main", download: false)
      path = path.to_s
      return path if File.directory?(path)

      unless path.match?(%r{\A[\w.-]+/[\w.-]+\z}) && path.split("/").none? { |s| s.start_with?("-", ".") }
        raise Errno::ENOENT, "Model directory not found: #{path}"
      end
      unless revision.match?(%r{\A[\w.-]+(?:/[\w.-]+)*\z}) && revision.split("/").none? { |s| s == ".." }
        raise ArgumentError, "Invalid model revision"
      end
      root = ENV.fetch("HF_HUB_CACHE") { File.join(ENV.fetch("HF_HOME", File.expand_path("~/.cache/huggingface")), "hub") }
      repo = File.join(root, "models--#{path.gsub('/', '--')}")
      ref = File.join(repo, "refs", revision)
      commit = File.file?(ref) ? File.read(ref).strip : revision
      if commit.match?(/\A\h{40,64}\z/)
        snapshot = File.join(repo, "snapshots", commit)
        return snapshot if File.directory?(snapshot) && !download
      end
      raise Errno::ENOENT, "No cached snapshot for #{path} at #{revision}" unless download

      begin
        stdout, stderr, status = Open3.capture3(
          "hf", "download", path, "--revision", revision, "--include",
          "*.json", "model*.safetensors", "*.txt", "*.jinja", "*.tiktoken", "tokenizer.model"
        )
      rescue Errno::ENOENT
        raise LoadError, "Model downloads need the optional Hugging Face 'hf' command"
      end
      snapshot = stdout.lines.last.to_s.strip
      raise "Failed to download #{path}: #{stderr}" unless status.success? && File.directory?(snapshot)

      snapshot
    end

    def load_model(model_path, lazy: false, strict: true, model_config: nil, get_model_classes: nil)
      config = Config.load(model_path).merge((model_config || {}).transform_keys(&:to_s))
      if config["model_file"] && !get_model_classes
        raise ArgumentError, "Provide an explicit Ruby get_model_classes callable for custom architectures"
      end
      model_class, args_class = (get_model_classes || Models.method(:get_classes)).call(config)
      weights = WeightUtils.load_sharded_safetensors(model_path, strict: strict)

      if !config.key?("quantization_config")
        extra = File.join(model_path, "hf_quant_config.json")
        nested = config["text_config"]&.fetch("quantization_config", nil)
        nested ||= JSON.parse(File.read(extra)) if File.file?(extra)
        config["quantization_config"] = nested if nested
      end
      model = model_class.new(args_class.from_dict(config))
      weights = model.sanitize(weights) if model.respond_to?(:sanitize)
      weights = prepare_quantization(model, config, weights)
      model.eval
      model.load_weights(weights, strict: strict)
      if !lazy && strict && !get_model_classes && defined?(Models::Shared::ProjectionRows)
        Models::Shared::ProjectionRows.prepare(model, weights)
      end
      MLX::Core.eval(*MLX::Utils.tree_flatten(model.parameters).map(&:last)) unless lazy
      [model, config]
    end

    def prepare_quantization(model, config, weights)
      quant = config["quantization"]
      legacy = config["quantization_config"]
      if !quant && legacy
        case legacy["quant_method"]
        when "bitnet"
          Models.bitnet_quantize(model, legacy)
        when "mxfp4", "mxfp8", "nvfp4"
          quant = Quantize.params(mode: legacy["quant_method"])
        when "fp8"
          if legacy["scale_fmt"] == "ue8m0" && legacy["weight_block_size"] == [32, 32]
            quant = Quantize.params(mode: "mxfp8")
          end
        when "compressed-tensors"
          quant = Quantize.compressed_tensors_quantization(legacy)
        when "modelopt"
          settings = legacy.fetch("quantization", legacy)
          raise ArgumentError, "ModelOpt requires NVFP4" unless settings["quant_algo"] == "NVFP4"

          quant = Quantize.params(mode: "nvfp4", group_size: settings["group_size"])
        when "awq", "gptq"
          weights, quant = Quantize.transform_awq_weights(weights, legacy)
        when nil
          quant = legacy if legacy["bits"] && legacy["group_size"]
        end
      end
      return weights unless quant

      config["quantization"] = config["quantization_config"] = quant
      Quantize.quantize_model(
        model, config, mode: quant.fetch("mode", "affine"), group_size: quant["group_size"], bits: quant["bits"],
        weights: weights, quantize_input: config.fetch("quantize_activations", false)
      )
      weights
    end
    private_class_method :prepare_quantization

    def load_tokenizer(model_path, tokenizer_config_extra = nil, eos_token_ids: nil, tokenizer_config: nil)
      path = File.join(model_path, "tokenizer.json")
      raise Errno::ENOENT, "Tokenizer not found at #{path}" unless File.file?(path)

      config = File.file?(File.join(model_path, "config.json")) ? Config.load(model_path) : {}
      defaults = config["model_type"] == "muse_spark" ? Models::MuseSpark::TOKENIZER_DEFAULTS : {}
      overrides = tokenizer_config || tokenizer_config_extra || {}
      TokenizerWrapper.new(
        model_path.to_s, eos_token_id: eos_token_ids || config["eos_token_id"],
        defaults: defaults, config: overrides
      )
    end

    def load_adapters(model, path)
      config_path = File.join(path, "adapter_config.json")
      config = JSON.parse(File.read(config_path))
      case config.fetch("fine_tune_type", "lora")
      when "lora", "dora"
        Tuner.apply_lora_layers(model, num_layers: config["num_layers"],
                               config: config.fetch("lora_parameters", {}), use_dora: config["fine_tune_type"] == "dora")
      when "full"
        # The checkpoint directly overlays a subset of the model parameters.
      else
        raise ArgumentError, "Unsupported adapter type #{config['fine_tune_type']}"
      end
      weights = WeightUtils.load_safetensors(File.join(path, "adapters.safetensors"))
      allowed = MLX::Utils.tree_flatten(model.parameters).to_h
      unless config["fine_tune_type"] == "full"
        allowed.select! { |name, _| %w[lora_a lora_b m].include?(name.split(".").last) }
      end
      errors = weights.filter_map do |name, tensor|
        parameter = allowed[name]
        if parameter.nil?
          "#{name} is not an adapter parameter"
        elsif tensor.shape != parameter.shape
          "#{name} has shape #{tensor.shape}, expected #{parameter.shape}"
        end
      end
      raise ArgumentError, "Incompatible adapter tensors in #{path}\n#{errors.join("\n")}" unless errors.empty?

      model.load_weights(weights, strict: false)
      model.eval
      model
    end

    def sharded_load(path, tensor_group: nil, pipeline_group: nil, return_config: false, **options)
      model, tokenizer, config = load(path, **options, lazy: true, return_config: true)
      if pipeline_group
        target = [model, model.respond_to?(:model) && model.model].find { |candidate| candidate.respond_to?(:pipeline) }
        raise ArgumentError, "Model does not support pipeline parallelism" unless target

        target.pipeline(pipeline_group)
      end
      if tensor_group || !pipeline_group
        raise ArgumentError, "Model does not support tensor parallelism" unless model.respond_to?(:shard)

        model.shard(tensor_group || MLX::Core.init)
      end
      MLX::Core.eval(*MLX::Utils.tree_flatten(model.parameters).map(&:last))
      return_config ? [model, tokenizer, config] : [model, tokenizer]
    end

    def pipeline_load(path, **options)
      sharded_load(path, **options, pipeline_group: MLX::Core.init)
    end

    def save(path, model, tokenizer, config, max_file_size_gb: 5, keep_vision_config: false)
      index = WeightUtils.save_model(path, model, max_file_size_gb: max_file_size_gb)
      Config.save(config, File.join(path, "config.json"), keep_vision_config: keep_vision_config)
      tokenizer&.save_pretrained(path)
      index
    end

    def load_config(path) = Config.load(path)
    def save_config(config, path, **options) = Config.save(config, path, **options)
    def make_shards(weights, **options) = WeightUtils.make_shards(weights, **options)
    def save_model(path, model, **options) = WeightUtils.save_model(path, model, **options)
    def get_total_parameters(model) = Quantize.total_parameters(model)
    def compute_bits_per_weight(model) = Quantize.bits_per_weight(model)
    def quantize_model(model, config, **options) = Quantize.quantize_model(model, config, **options)
    def dequantize_model(model) = Quantize.dequantize_model(model)
    def infer_quant_config(path, layer, weights) = Quantize.infer_quant_config(path, layer, weights)

    def common_prefix_len(left, right)
      count = 0
      limit = [left.size, right.size].min
      count += 1 while count < limit && left[count] == right[count]
      count
    end

    def does_model_support_input_embeddings(model)
      model.method(:call).parameters.any? { |kind, name| kind == :keyrest || name == :input_embeddings }
    end
  end
end

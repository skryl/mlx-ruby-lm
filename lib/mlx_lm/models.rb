require_relative "models/base"

module MlxLm
  module Models
    # Model registry: maps architecture name to [Model, ModelArgs] classes.
    # Additional architectures register themselves here.
    REGISTRY = {}

    # Remapping for architectures that share implementation
    REMAPPING = {
      "mistral" => "llama",
      "llava" => "mistral3",
      "phi-msft" => "phixtral",
      "falcon_mamba" => "mamba",
      "joyai_llm_flash" => "deepseek_v3",
      "kimi_k2" => "deepseek_v3",
      "qwen2_5_vl" => "qwen2_vl",
      "minimax_m2" => "minimax",
      "iquestcoder" => "llama",
      "xverse" => "llama",
      "gemma4_unified" => "gemma4",
      "deepseek_v41_text" => "deepseek_v41",
    }.freeze

    module_function

    def register(name, model_class, args_class)
      REGISTRY[name] = [model_class, args_class]
    end

    def get_classes(config)
      model_type = config["model_type"] || config[:model_type]
      raise ArgumentError, "config.json missing 'model_type' field" unless model_type

      architectures = Array(config["architectures"] || config[:architectures])
      canonical = if model_type == "bailing_hybrid" && architectures.include?("BailingMoeV3ForCausalLM")
        "bailing_moe_v3"
      else
        REMAPPING.fetch(model_type, model_type)
      end

      unless REGISTRY.key?(canonical)
        raise ArgumentError, "Model architecture '#{model_type}' (canonical: '#{canonical}') not found in registry. Available: #{REGISTRY.keys.join(', ')}"
      end

      REGISTRY[canonical]
    end
  end
end

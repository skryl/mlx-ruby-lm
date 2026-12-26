# frozen_string_literal: true

require "json"

module MlxLm
  module Config
    FLOAT_TAGS = {"Infinity" => Float::INFINITY, "-Infinity" => -Float::INFINITY, "NaN" => Float::NAN}.freeze
    module_function

    def load(model_path)
      config = decode_tagged_floats(JSON.parse(File.read(File.join(model_path, "config.json"))))
      path = File.join(model_path, "generation_config.json")
      if File.file?(path)
        begin
          eos = JSON.parse(File.read(path))["eos_token_id"]
          config["eos_token_id"] = eos unless eos.nil?
        rescue JSON::ParserError
          # Generation metadata is optional, the model config is authoritative.
        end
      end
      config
    end

    def save(config, path, keep_vision_config: false)
      data = config.transform_keys(&:to_s).except("_name_or_path")
      data.delete("vision_config") unless keep_vision_config
      data["quantization_config"] = data["quantization"] if data.key?("quantization")
      File.write(path, JSON.pretty_generate(encode_tagged_floats(data.sort.to_h)) + "\n")
    end

    # Transformers represents non-finite floats as JSON objects so the file
    # remains valid JSON even for parsers that reject NaN and Infinity.
    def decode_tagged_floats(value)
      case value
      when Hash
        tag = value["__float__"]
        return FLOAT_TAGS.fetch(tag) if value.size == 1 && FLOAT_TAGS.key?(tag)

        value.transform_values { |item| decode_tagged_floats(item) }
      when Array then value.map { |item| decode_tagged_floats(item) }
      else value
      end
    end

    def encode_tagged_floats(value)
      case value
      when Hash then value.transform_values { |item| encode_tagged_floats(item) }
      when Array then value.map { |item| encode_tagged_floats(item) }
      when Float
        value.finite? ? value : {"__float__" => value.to_s}
      else value
      end
    end
  end
end

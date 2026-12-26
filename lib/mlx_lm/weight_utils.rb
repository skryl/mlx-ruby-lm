# frozen_string_literal: true

require "fileutils"
require "json"

module MlxLm
  module WeightUtils
    module_function

    # Native loading preserves packed uint32, half precision and BF16 data,
    # without allocating one Ruby object per scalar.
    def load_safetensors(path, return_metadata: false)
      MLX::Core.load(path.to_s, return_metadata: return_metadata)
    end

    def load_sharded_safetensors(directory, strict: true)
      index_path = File.join(directory, "model.safetensors.index.json")
      files = if File.file?(index_path)
        index = JSON.parse(File.read(index_path)).fetch("weight_map")
        index.values.uniq.sort.map do |name|
          unless name == File.basename(name) && name.end_with?(".safetensors")
            raise ArgumentError, "Invalid checkpoint shard name #{name.inspect}"
          end
          File.join(directory, name)
        end
      else
        Dir.glob(File.join(directory, "model*.safetensors")).sort
      end
      raise Errno::ENOENT, "No safetensors found in #{directory}" if files.empty? && strict

      files.each_with_object({}) do |file, weights|
        weights.merge!(load_safetensors(file)) do |name, _, value|
          raise ArgumentError, "Duplicate parameter #{name} in #{file}" if strict

          value
        end
      end
    end

    def make_shards(weights, max_file_size_gb: 5)
      raise ArgumentError, "Shard size must be positive" unless max_file_size_gb.positive?

      limit = (max_file_size_gb * (1 << 30)).to_i
      used = 0
      weights.each_with_object([]) do |(name, tensor), shards|
        if shards.empty? || used + tensor.nbytes > limit
          shards << {}
          used = 0
        end
        shards.last[name] = tensor
        used += tensor.nbytes
      end
    end

    def save_model(path, model, max_file_size_gb: 5)
      FileUtils.mkdir_p(path)
      weights = MLX::Utils.tree_flatten(model.parameters).to_h
      shards = make_shards(weights, max_file_size_gb: max_file_size_gb)
      metadata = {
        "total_size" => weights.values.sum(&:nbytes),
        "total_parameters" => Quantize.total_parameters(model)
      }
      mapping = {}
      shards.each_with_index do |shard, i|
        name = if shards.length == 1
          "model.safetensors"
        else
          format("model-%05d-of-%05d.safetensors", i + 1, shards.size)
        end
        MLX::Core.save_safetensors(File.join(path, name), shard, metadata: {"format" => "mlx"})
        shard.each_key { |key| mapping[key] = name }
      end
      index = {"metadata" => metadata, "weight_map" => mapping.sort.to_h}
      File.write(File.join(path, "model.safetensors.index.json"), JSON.pretty_generate(index) + "\n")
      index
    end

    def tree_unflatten(flat)
      MLX::Utils.tree_unflatten(flat)
    end
  end
end

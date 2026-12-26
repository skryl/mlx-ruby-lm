# frozen_string_literal: true

module MlxLm
  module Cache
    # Resolve only known cache types when deserializing file metadata.
    CLASSES = [
      KVCache, ConcatenateKVCache, QuantizedKVCache, RotatingKVCache,
      ChunkedKVCache, BatchKVCache, BatchRotatingKVCache, ArraysCache, CacheList
    ].to_h { |klass| [klass.name.split("::").last, klass] }.freeze

    module_function

    def class_name(cache)
      if defined?(Models::DeepseekV41::LayerCache) && cache.instance_of?(Models::DeepseekV41::LayerCache)
        return "LayerCache"
      end

      CLASSES.key(cache.class) || raise(ArgumentError, "Unsupported cache type #{cache.class}")
    end

    def cache_class(name)
      return Models::DeepseekV41::LayerCache if name == "LayerCache" && defined?(Models::DeepseekV41::LayerCache)

      CLASSES.fetch(name) { raise ArgumentError, "Unknown cache class #{name.inspect}" }
    end

    # The names and scalar tags follow mlx-lm's safetensors tree format.
    def save_prompt_cache(path, cache, metadata: {})
      mx = MLX::Core
      types = [""]
      tensors = MLX::Utils.tree_flatten(cache.map(&:state)).to_h do |name, value|
        tensor = case value
        when mx::Array
          value
        when Integer, Float, true, false
          types << [name, "scalar"]
          mx.array(value)
        when String
          types << [name, "string"]
          mx.array(value.codepoints, dtype: mx.int32)
        when nil
          types << [name, "none"]
          mx.array([])
        else
          raise ArgumentError, "Cannot serialize #{value.class} in a cache"
        end
        [name, tensor]
      end
      classes = cache.map { |c| class_name(c) }
      info = MLX::Utils.tree_flatten([metadata || {}, classes, types]).to_h
      mx.save_safetensors(path.to_s, tensors, metadata: info)
    end

    def load_prompt_cache(path, model = nil, return_metadata: false)
      arrays, info = MLX::Core.load(path.to_s, return_metadata: true)
      if arrays.key?("_meta_offsets")
        cache = load_legacy_cache(arrays, model)
        return return_metadata ? [cache, {}] : cache
      end

      metadata, classes, types = MLX::Utils.tree_unflatten(info)
      raise ArgumentError, "Invalid prompt cache metadata" unless types.is_a?(Array)

      types.drop(1).each do |name, type|
        tensor = arrays.fetch(name)
        arrays[name] = case type
        when "scalar" then tensor.item
        when "string" then tensor.to_a.pack("U*")
        when "none" then nil
        else raise ArgumentError, "Unknown scalar type #{type.inspect}"
        end
      end
      states = MLX::Utils.tree_unflatten(arrays)
      cache = classes.each_with_index.map do |name, i|
        cache_class(name).from_state(states.fetch(i))
      end
      return_metadata ? [cache, metadata] : cache
    end

    def load_legacy_cache(arrays, model)
      offsets = arrays.fetch("_meta_offsets").to_a
      count = model ? model.layers.size : offsets.size
      Array.new(count) do |i|
        KVCache.from_state([arrays["layer.#{i}.keys"], arrays["layer.#{i}.values"], offsets[i]])
      end
    end
    private_class_method :load_legacy_cache
  end
end

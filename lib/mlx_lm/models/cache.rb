# frozen_string_literal: true

require_relative "base"

module MlxLm
  class BaseCache
    def state = []
    def meta_state = ""
    def is_trimmable = false
    def size = 0

    def state=(value)
      raise ArgumentError, "This cache has no state" unless value.nil? || (value.respond_to?(:empty?) && value.empty?)
    end

    def meta_state=(value)
      return if value.nil? || (value.respond_to?(:empty?) && value.empty?)

      raise ArgumentError, "This cache has no metadata"
    end

    def nbytes
      state.flatten.grep(MLX::Core::Array).sum(&:nbytes)
    end

    def empty
      raise NotImplementedError, "Cache subclass must implement empty"
    end

    def self.from_state(state, meta_state = nil)
      obj = allocate
      obj.state = state
      obj.meta_state = meta_state if meta_state
      obj
    end

    def initialize_copy(other)
      super
      # Duplicate array handles, not device buffers. Updates must not mutate a stored prompt.
      self.state = MLX::Utils.tree_map(->(x) { x.is_a?(MLX::Core::Array) ? x.dup : x }, other.state)
    end
  end

  module Cache
    module_function

    def make_prompt_cache(model, max_kv_size: nil)
      cache = model.make_cache if model.respond_to?(:make_cache)
      cache ||= Array.new(model.layers.length) { KVCache.new }
      return cache unless max_kv_size

      cache.map do |entry|
        next entry unless entry.instance_of?(KVCache)

        RotatingKVCache.new(max_size: max_kv_size, keep: [4, max_kv_size - 1].min)
      end
    end

    def can_trim_prompt_cache(cache)
      cache.all?(&:is_trimmable)
    end

    def trim_prompt_cache(cache, num_tokens)
      return 0 if cache.empty? || !can_trim_prompt_cache(cache)

      cache.map { |entry| entry.trim(num_tokens) }.first
    end

    def create_attention_mask(n, offset, return_array: false, window_size: nil)
      return nil if n == 1 && !window_size
      return "causal" unless return_array || window_size

      Models.create_causal_mask(n, offset: offset, window_size: window_size)
    end
  end

  class KVCache < BaseCache
    attr_reader :offset, :keys, :values
    STEP = 256

    def initialize
      @keys = @values = nil
      @offset = 0
    end

    # Native attention can consume the buffers and offset directly. Slicing
    # them here would keep the old buffers alive until Ruby's next collection.
    def update_and_fetch(keys, values, prefix: true)
      finish = @offset + sequence_length(keys)
      @keys = append(@keys, keys, @offset, finish)
      @values = append(@values, values, @offset, @offset + sequence_length(values))
      @offset = finish
      prefix ? keys_and_values : [@keys, @values]
    end

    if MLX::Core::Fast.respond_to?(:try_prefix_update_attention!)
      def try_update_attention(queries, keys, values, scale, mask, sinks)
        return unless @keys && @values && !frozen?
        result = MLX::Core::Fast.try_prefix_update_attention!(
          queries, keys, values, @keys, @values, @offset, scale: scale, mask: mask, sinks: sinks
        )
        @offset += keys.shape_at(2) if result
        result
      end
    end

    def keys_and_values
      [prefix(@keys, @offset), prefix(@values, @offset)]
    end

    def state = [@keys, @values, @offset]

    def state=(data)
      @keys, @values, @offset = data
      @offset ||= @keys ? @keys.shape[2] : 0
    end

    def size = @offset
    def is_trimmable = true
    def empty = @keys.nil?

    def trim(n)
      n = n.clamp(0, @offset)
      @offset -= n
      n
    end

    def make_mask(n, **options)
      Cache.create_attention_mask(n, @offset, **options)
    end

    def to_quantized(group_size: 64, bits: 4)
      cache = QuantizedKVCache.new(group_size: group_size, bits: bits)
      cache.update_and_fetch(*keys_and_values) unless empty
      cache
    end

    def self.merge(caches)
      BatchKVCache.merge(caches)
    end

    private

    # Older 0.33 builds expose only the complete Ruby shape array.
    if MLX::Core::Array.method_defined?(:shape_at)
      def sequence_length(tensor) = tensor.shape_at(2)
    else
      def sequence_length(tensor) = tensor.shape[2]
    end

    def prefix(tensor, length)
      return tensor if tensor.nil? || sequence_length(tensor) == length

      tensor[:ellipsis, 0...length, :all]
    end

    # Grow in blocks on decode, so each token does not allocate and append to a new sequence.
    def append(buffer, values, start, finish)
      if !buffer || sequence_length(buffer) < finish
        shape = values.shape
        shape[2] = (finish + STEP - 1) / STEP * STEP - start
        padding = MLX::Core.zeros(shape, values.dtype)
        buffer = start.zero? ? padding : MLX::Core.concatenate([prefix(buffer, start), padding], 2)
      end
      buffer[:ellipsis, start...finish, :all] = values
      buffer
    end
  end

  class ConcatenateKVCache < KVCache
    def update_and_fetch(keys, values)
      @keys = @keys ? MLX::Core.concatenate([@keys, keys], 2) : keys
      @values = @values ? MLX::Core.concatenate([@values, values], 2) : values
      @offset += keys.shape[2]
      keys_and_values
    end

    def state = keys_and_values

    def trim(n)
      trimmed = super
      @keys, @values = keys_and_values
      trimmed
    end
  end

  class QuantizedKVCache < BaseCache
    attr_reader :offset, :group_size, :bits, :keys, :values

    def initialize(group_size: 64, bits: 8)
      @keys = @values = nil
      @offset = 0
      @group_size = group_size
      @bits = bits
    end

    def update_and_fetch(keys, values)
      @keys = append(@keys, keys)
      @values = append(@values, values)
      @offset += keys.shape[2]
      keys_and_values
    end

    def size = @offset
    def keys_and_values = [@keys, @values]
    def state = [@keys, @values, *meta_state]
    def meta_state = [@offset, @group_size, @bits]
    def is_trimmable = true
    def empty = @keys.nil?

    def state=(data)
      @keys, @values, *meta = data
      if meta.empty?
        @offset = @keys ? @keys.first.shape[2] : 0
      else
        self.meta_state = meta
        # Python cache tensors may include spare capacity.
        @keys, @values = sliced(@offset)
      end
    end

    def meta_state=(meta)
      @offset, @group_size, @bits = meta.map(&:to_i)
    end

    def trim(n)
      n = n.clamp(0, @offset)
      @offset -= n
      @keys, @values = sliced(@offset)
      n
    end

    def make_mask(n, **options)
      Cache.create_attention_mask(n, @offset, **options)
    end

    private

    def append(packed, values)
      mx = MLX::Core
      incoming = mx.quantize(values, @group_size, @bits)
      return incoming unless packed

      packed.zip(incoming).map { |pair| mx.concatenate(pair, 2) }
    end

    def sliced(length)
      [@keys, @values].map do |packed|
        packed&.map { |x| x.shape[2] == length ? x : x[:ellipsis, 0...length, :all] }
      end
    end
  end

  class RotatingKVCache < BaseCache
    attr_reader :offset, :max_size, :keep, :keys, :values, :index

    def initialize(max_size:, keep: 0)
      raise ArgumentError, "keep must be in [0, max_size)" unless keep >= 0 && keep < max_size

      @max_size, @keep = max_size, keep
      @keys = @values = nil
      @offset = @index = 0
    end

    def size = [@offset, @max_size].min
    def empty = @keys.nil?
    def is_trimmable = @offset < @max_size
    def keys_and_values = [@keys, @values]
    def meta_state = [@keep, @max_size, @offset]
    def state = [@keys, @values, @offset, @keep, @max_size, @index]

    def state=(data)
      @keys, @values, @offset, keep, max_size, @index = data
      @max_size = max_size if max_size
      @keep = keep if keep
      @offset ||= @keys ? @keys.shape[2] : 0
      @index ||= @keys ? @keys.shape[2] : 0
      if @keys && @keys.shape[2] > @offset
        @keys, @values = keys_and_values.map { |x| x[:ellipsis, 0...@offset, :all] }
      end
    end

    def meta_state=(meta)
      @keep, @max_size, @offset = meta.map(&:to_i)
    end

    def update_and_fetch(keys, values)
      n = keys.shape[2]
      if empty
        @keys, @values = keys, values
        @index = n
      elsif n == 1 && @keys.shape[2] >= @max_size
        if @keys.shape[2] > @max_size
          @keys, @values = keys_and_values.map { |x| compact(x, @max_size) }
          @index = @max_size
        end
        @index = @keep if @index == @max_size
        # Keep prior outputs and tensors passed by the caller immutable.
        @keys, @values = keys_and_values.zip([keys, values]).map do |buffer, token|
          out = buffer.dup
          out[:ellipsis, @index...(@index + 1), :all] = token
          out
        end
        @index += 1
      else
        # A block of n queries needs n - 1 extra positions for the first queries in the block.
        @keys, @values = temporal_order.zip([keys, values]).map do |previous, incoming|
          MLX::Core.concatenate([compact(previous, @max_size - 1), incoming], 2)
        end
        @index = @keys.shape[2]
      end
      @offset += n
      keys_and_values
    end

    def temporal_order
      return keys_and_values if empty || @index == @keys.shape[2]

      keys_and_values.map do |x|
        MLX::Core.concatenate([
          x[:ellipsis, 0...@keep, :all], x[:ellipsis, @index.., :all],
          x[:ellipsis, @keep...@index, :all]
        ], 2)
      end
    end

    def make_mask(n, window_size: nil, return_array: false)
      if n > 1
        window_size ||= @max_size
        offset = [@max_size - 1, @offset].min
        return "causal" if offset + n <= window_size && !return_array

        return Models.create_causal_mask(n, offset: offset, window_size: window_size)
      end
      return nil if !window_size || @offset < window_size || @max_size <= window_size

      length = [@offset + 1, @max_size].min
      mask = MLX::Core.greater_equal(MLX::Core.arange(length), length - window_size)
      MLX::Core.roll(mask, (@index >= @max_size ? @keep : @index) + 1)
    end

    def trim(n)
      return 0 unless is_trimmable

      n = n.clamp(0, @offset)
      @index -= n
      @offset -= n
      @keys, @values = keys_and_values.map { |x| x[:ellipsis, 0...@index, :all] } unless empty
      n
    end

    def self.merge(caches)
      BatchRotatingKVCache.merge(caches)
    end

    private

    def compact(x, length)
      return x if x.shape[2] <= length

      start = x.shape[2] - length + @keep
      return x[:ellipsis, start.., :all] if @keep.zero?

      MLX::Core.concatenate([x[:ellipsis, 0...@keep, :all], x[:ellipsis, start.., :all]], 2)
    end
  end

  class ChunkedKVCache < ConcatenateKVCache
    attr_reader :chunk_size, :start_position

    def initialize(chunk_size)
      super()
      @chunk_size = chunk_size
      @start_position = 0
    end

    def maybe_trim_front
      excess = size - @chunk_size
      return unless excess.positive?

      @start_position += excess
      @keys, @values = [@keys, @values].map { |x| x[:ellipsis, excess.., :all] }
    end

    def size = @offset - @start_position
    def keys_and_values = [@keys, @values]
    def state = [@keys, @values, @offset, @chunk_size, @start_position]
    def meta_state = [@chunk_size, @start_position]

    def state=(data)
      @keys, @values, @offset, chunk_size, start_position = data
      @chunk_size = chunk_size if chunk_size
      @start_position = start_position || @start_position || 0
      @offset ||= @start_position + (@keys ? @keys.shape[2] : 0)
      @keys, @values = keys_and_values.map { |x| prefix(x, size) }
    end

    def meta_state=(meta)
      @chunk_size, @start_position = meta.map(&:to_i)
    end

    def trim(n)
      n = n.clamp(0, size)
      @offset -= n
      @keys, @values = keys_and_values.map { |x| prefix(x, size) }
      n
    end

    def make_mask(n, **options)
      Cache.create_attention_mask(n, size, **options)
    end
  end

  class ArraysCache < BaseCache
    attr_reader :cache
    attr_accessor :left_padding, :lengths

    def initialize(size, left_padding: nil)
      @cache = Array.new(size)
      @left_padding = left_padding && MLX::Core.array(left_padding)
      @lengths = nil
    end

    def batch_size
      @cache.compact.first&.shape&.first || @left_padding&.size || @lengths&.size || 1
    end

    def []=(idx, value)
      @cache[idx] = value
    end

    def [](idx) = @cache[idx]
    def state = [@cache, @left_padding, @lengths]
    def meta_state = [@left_padding, @lengths]
    def empty = @cache.compact.empty?
    def nbytes = @cache.compact.sum(&:nbytes)

    def state=(data)
      if data.first.is_a?(::Array)
        @cache, @left_padding, @lengths = data
      else
        @cache = data
      end
    end

    def meta_state=(data)
      @left_padding, @lengths = data
    end

    def filter(indices)
      indices = Cache.indices_array(indices)
      self.state = MLX::Utils.tree_map(->(x) { MLX::Core.take(x, indices, 0) if x }, state)
    end

    def extend(other)
      raise ArgumentError, "Expected equal numbers of states" unless other.cache.size == @cache.size

      mx = MLX::Core
      a_size, b_size = batch_size, other.batch_size
      append = lambda do |a, b|
        template = a || b
        next unless template

        a ||= mx.zeros([a_size, *template.shape.drop(1)], template.dtype)
        b ||= mx.zeros([b_size, *template.shape.drop(1)], template.dtype)
        mx.concatenate([a, b], 0)
      end
      @cache = @cache.zip(other.cache).map { |a, b| append.call(a, b) }
      @left_padding = append.call(@left_padding, other.left_padding)
      @lengths = append.call(@lengths, other.lengths)
    end

    def extract(idx)
      copy = dup
      copy.filter([idx])
      copy
    end

    def prepare(lengths: nil, **_kwargs)
      @lengths = lengths && MLX::Core.array(lengths)
    end

    def finalize
      @lengths = @left_padding = nil
    end

    def advance(n)
      @lengths -= n if @lengths
      @left_padding -= n if @left_padding
    end

    def make_mask(n)
      mx = MLX::Core
      pos = mx.arange(n).reshape([1, n])
      mask = mx.greater_equal(pos, @left_padding.reshape([-1, 1])) if @left_padding
      if @lengths
        in_length = mx.less(pos, @lengths.reshape([-1, 1]))
        mask = mask ? mx.logical_and(mask, in_length) : in_length
      end
      mask
    end

    def self.merge(caches)
      out = new(caches.first.cache.length)
      if caches.all?(&:empty)
        out.left_padding = MLX::Core.zeros([caches.size], MLX::Core.int32)
        return out
      end

      out.cache.each_index do |i|
        template = caches.filter_map { |cache| cache[i] }.first
        next unless template

        rows = caches.map { |cache| cache[i] || MLX::Core.zeros_like(template) }
        out[i] = MLX::Core.concatenate(rows, 0)
      end
      out
    end
  end

  class CacheList < BaseCache
    attr_reader :caches

    def initialize(*caches)
      @caches = caches
    end

    def [](idx) = @caches[idx]
    def is_trimmable = @caches.all?(&:is_trimmable)
    def size = @caches.map(&:size).max || 0
    def empty = @caches.all?(&:empty)
    def nbytes = @caches.sum(&:nbytes)

    def trim(n)
      Cache.trim_prompt_cache(@caches, n)
    end

    def state
      @caches.map { |cache| [cache.state, Cache.class_name(cache)] }
    end

    def state=(data)
      @caches = data.map { |sub_state, name| Cache.cache_class(name).from_state(sub_state) }
    end

    def meta_state
      [@caches.map { |c| Cache.class_name(c) }, @caches.map(&:meta_state)]
    end

    def meta_state=(data)
      @caches.zip(data[1]).each { |c, meta| c.meta_state = meta }
    end

    def self.from_state(state, meta_state = nil)
      if meta_state && state.any? && !state.first[1].is_a?(String)
        names, metas = meta_state
        return new(*state.each_with_index.map { |s, i| Cache.cache_class(names[i]).from_state(s, metas[i]) })
      end
      super
    end

    def filter(indices)
      @caches.each { |c| c.filter(indices) if c.respond_to?(:filter) }
    end

    def extend(other)
      @caches.zip(other.caches).each do |cache, other_cache|
        cache.extend(other_cache) unless cache.method(:extend).owner == Kernel
      end
    end

    def self.merge(caches)
      merged = caches.first.caches.each_index.map do |i|
        batch = caches.map { |c| c[i] }
        batch.first.class.merge(batch)
      end
      new(*merged)
    end

    def extract(idx)
      CacheList.new(*@caches.map { |c| c.extract(idx) })
    end

    def prepare(**kwargs)
      @caches.each { |c| c.prepare(**kwargs) if c.respond_to?(:prepare) }
    end

    def finalize
      @caches.each { |c| c.finalize if c.respond_to?(:finalize) }
    end
  end
end

require_relative "cache/batch"
require_relative "cache/storage"
require_relative "cache/prompt"

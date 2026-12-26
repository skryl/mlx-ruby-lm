# frozen_string_literal: true

module MlxLm
  module Cache
    module_function

    def indices_array(values)
      values.is_a?(MLX::Core::Array) ? values : MLX::Core.array(values, dtype: MLX::Core.int32)
    end

    def dynamic_roll(x, shifts, axis)
      mx = MLX::Core
      length = x.shape.fetch(axis)
      columns = mx.arange(length).reshape([*Array.new(axis, 1), length, *Array.new(x.ndim - axis - 1, 1)])
      offsets = shifts.reshape([*shifts.shape, *Array.new(x.ndim - shifts.ndim, 1)])
      mx.take_along_axis(x, mx.remainder(columns - offsets, length), axis)
    end
  end

  # Logical offsets are per sequence, while storage has one shared index.
  class BatchKVCache < BaseCache
    attr_reader :left_padding, :offset

    def initialize(size = nil, left_padding: nil)
      left_padding ||= size.is_a?(::Array) ? size : Array.new(size || 0, 0)
      @left_padding = Cache.indices_array(left_padding)
      @offset = -@left_padding
      @storage = KVCache.new
      @right_padding = nil
    end

    def keys = @storage.keys
    def values = @storage.values
    def size = @storage.size
    def empty = @storage.empty
    def is_trimmable = @storage.is_trimmable
    def nbytes = @storage.nbytes
    def keys_and_values = @storage.keys_and_values
    def state = [keys, values, @offset, @left_padding, size]

    def state=(data)
      k, v, @offset, @left_padding, length = data
      @storage = KVCache.from_state([k, v, length])
      @right_padding = nil
    end

    def update_and_fetch(keys, values)
      result = @storage.update_and_fetch(keys, values)
      @offset += keys.shape[2]
      result
    end

    def prepare(left_padding: nil, lengths: nil, right_padding: nil)
      if left_padding
        raise ArgumentError, "Cannot add left padding to a populated cache" unless empty

        pad = Cache.indices_array(left_padding)
        @left_padding += pad
        @offset -= pad
      end
      @right_padding = Cache.indices_array(right_padding) if right_padding
    end

    def finalize
      return unless @right_padding

      roll_padding(@right_padding)
      @right_padding = nil
    end

    def make_mask(n, window_size: nil, return_array: true)
      Models.create_causal_mask(n, offset: size, left_padding: @left_padding, window_size: window_size)
    end

    def trim(n)
      amount = @storage.trim(n)
      @offset -= amount
      amount
    end

    def filter(indices)
      indices = Cache.indices_array(indices)
      select_rows(indices)
      first = empty || indices.size.zero? ? 0 : @left_padding.min.item.clamp(0, size)
      if first.positive?
        k, v = keys_and_values.map { |x| x[:ellipsis, first.., :all] }
        set_storage(k, v, size - first)
        @left_padding -= first
      end
    end

    def extend(other)
      raise ArgumentError, "Expected two caches of the same type" unless self.class == other.class

      width = [size, other.size].max
      mx = MLX::Core
      unless width.zero?
        k, v = [self, other].map(&:temporal_order).transpose.map do |pair|
          template = pair.compact.first
          rows = [self, other].zip(pair).map do |cache, x|
            self.class.pad(x, template, cache.offset.size, width, cache.size)
          end
          mx.concatenate(rows, 0)
        end
      end
      @left_padding = mx.concatenate([@left_padding + (width - size), other.left_padding + (width - other.size)])
      @offset = mx.concatenate([@offset, other.offset])
      set_storage(k, v, width)
    end

    def temporal_order = keys_and_values

    def extract(index)
      k, v = extract_row(index)
      KVCache.from_state([k, v])
    end

    def self.merge(caches)
      width = caches.map(&:size).max || 0
      padding = caches.map { |c| width - c.size }
      out = make_batch(caches, padding)
      unless width.zero?
        k, v = caches.map { |c| c.respond_to?(:temporal_order) ? c.temporal_order : c.keys_and_values }.transpose.map do |items|
          template = items.compact.first
          rows = caches.zip(items).map { |cache, x| pad(x, template, 1, width, cache.size) }
          MLX::Core.concatenate(rows, 0)
        end
        out.send(:set_storage, k, v, width)
      end
      out.instance_variable_set(:@offset, Cache.indices_array(caches.map(&:offset)))
      out
    end

    def self.make_batch(_caches, padding)
      new(left_padding: padding)
    end

    def self.pad(tensor, template, batch, width, used)
      mx = MLX::Core
      if tensor && tensor.shape[2] > used
        tensor = tensor[:ellipsis, (tensor.shape[2] - used).., :all]
      end
      return tensor if width == used

      zeros = mx.zeros([batch, template.shape[1], width - used, template.shape[-1]], template.dtype)
      tensor ? mx.concatenate([zeros, tensor], 2) : zeros
    end

    private

    def extract_row(index)
      return [nil, nil] if empty

      padding = @left_padding[index].item.clamp(0, size)
      temporal_order.map do |x|
        start = x.shape[2] - size + padding
        MLX::Core.contiguous(x[index...(index + 1), :all, start.., :all])
      end
    end

    def select_rows(indices)
      k, v = temporal_order.map { |x| MLX::Core.take(x, indices, 0) if x }
      @offset = MLX::Core.take(@offset, indices, 0)
      @left_padding = MLX::Core.take(@left_padding, indices, 0)
      @right_padding = MLX::Core.take(@right_padding, indices, 0) if @right_padding
      set_storage(k, v, k ? k.shape[2] : 0)
    end

    def set_storage(k, v, width)
      @storage = KVCache.from_state([k, v, width])
    end

    def roll_padding(shifts)
      return if empty

      k, v = temporal_order.map { |x| Cache.dynamic_roll(x, shifts, 2) }
      set_storage(k, v, k.shape[2])
      @offset -= shifts
      @left_padding += shifts
    end
  end

  class BatchRotatingKVCache < BatchKVCache
    attr_reader :max_size

    def initialize(maximum = nil, max_size: maximum, left_padding:)
      super(left_padding: left_padding)
      @max_size = max_size
      @storage = RotatingKVCache.new(max_size: max_size)
      @lengths = nil
    end

    def rotated = @storage.index < size
    def temporal_order = @storage.temporal_order

    def state
      [keys, values, @offset, @left_padding, @max_size, @storage.offset, @storage.index, rotated]
    end

    def state=(data)
      k, v, @offset, @left_padding, @max_size, total, index, = data
      @storage = RotatingKVCache.from_state([k, v, total, 0, @max_size, index])
      @lengths = @right_padding = nil
    end

    def prepare(left_padding: nil, lengths: nil, right_padding: nil)
      super(left_padding: left_padding)
      if right_padding && Cache.indices_array(right_padding).max.item.positive?
        @lengths = Cache.indices_array(lengths) + @offset
      end
    end

    def finalize
      roll_excess if @lengths
      @lengths = nil
    end

    def update_and_fetch(keys, values)
      roll_excess if @lengths
      @left_padding -= discarded
      super
    end

    def make_mask(n, window_size: nil, return_array: true)
      offset = [@max_size - 1, @storage.offset].min
      mask = Models.create_causal_mask(n, offset: offset, window_size: window_size || @max_size,
        left_padding: @left_padding - discarded)
      if n == 1 && size == @max_size
        index = @storage.index
        mask = MLX::Core.roll(mask, (index >= @max_size ? 0 : index) + 1, -1)
      end
      mask
    end

    def filter(indices)
      indices = Cache.indices_array(indices)
      select_rows(indices)
      @lengths = MLX::Core.take(@lengths, indices, 0) if @lengths
    end

    def extend(other)
      raise ArgumentError, "Mismatched cache sizes" unless @max_size == other.max_size

      super
    end

    def extract(index)
      k, v = extract_row(index)
      RotatingKVCache.from_state([k, v, @offset[index].item, 0, @max_size, k ? k.shape[2] : 0])
    end

    def self.make_batch(caches, padding)
      max_size = caches.first.max_size
      unless caches.all? { |cache| cache.max_size == max_size && cache.keep.zero? }
        raise ArgumentError, "Expected matching rotating cache sizes without a fixed prefix"
      end

      new(max_size: max_size, left_padding: padding)
    end

    private

    def roll_excess
      roll_padding(MLX::Core.maximum(@offset - @lengths, 0))
    end

    def discarded
      empty ? 0 : [keys.shape[2] - @max_size + 1, 0].max
    end

    def set_storage(k, v, width)
      @storage = RotatingKVCache.from_state([k, v, width, 0, @max_size, width])
    end
  end
end

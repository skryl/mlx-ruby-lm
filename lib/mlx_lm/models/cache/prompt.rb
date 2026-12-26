# frozen_string_literal: true

module MlxLm
  class TokenBuffer
    STEP = 256

    attr_reader :state, :size

    def initialize(tokens = [])
      @state = Cache.indices_array(tokens || [])
      @size = @state.size
    end

    def tokens = @state[0...@size]

    def update_and_fetch(input)
      mx = MLX::Core
      input = Cache.indices_array(input)
      finish = @size + input.size
      if finish > @state.size
        capacity = (finish + STEP - 1) / STEP * STEP
        @state = mx.concatenate([@state, mx.zeros([capacity - @state.size], mx.int32)])
      end
      @state[@size...finish] = input
      @size = finish
      tokens
    end
  end

  PromptTrieResult = Struct.new(:model, :exact, :shorter, :longer, :common_prefix, keyword_init: true)

  # Each terminal stores the original sequence. Finding the nearest extension
  # does not need to allocate successively longer prefix arrays.
  class PromptTrie
    Entry = Struct.new(:tokens, :value)
    private_constant :Entry

    def initialize
      @models = {}
    end

    def add(model, tokens, value)
      node = (@models[model] ||= {})
      tokens.each { |token| node = (node[token] ||= {}) }
      previous = node[:entry]
      node[:entry] = Entry.new(tokens.dup.freeze, value)
      previous&.value
    end

    def get(model, tokens)
      node = tokens.reduce(@models.fetch(model)) { |parent, token| parent.fetch(token) }
      node.fetch(:entry).value
    end

    def pop(model, tokens)
      node = @models.fetch(model)
      parents = tokens.map do |token|
        parent = node
        node = parent.fetch(token)
        parent
      end
      entry = node.delete(:entry) { raise KeyError, "Missing cache entry" }
      parents.reverse_each.with_index do |parent, i|
        break unless node.empty?

        parent.delete(tokens[-i - 1])
        node = parent
      end
      @models.delete(model) if @models[model].empty?
      entry.value
    end

    def pop_prefixes(model, tokens)
      prefixes = []
      node = @models.fetch(model)
      tokens.each_with_index do |token, i|
        entry = node.delete(:entry)
        prefixes << [i, entry.value] if entry
        node = node.fetch(token)
      end
      prefixes
    end

    def search(model, tokens)
      result = PromptTrieResult.new(model: model, common_prefix: 0)
      node = @models[model]
      return result unless node

      count = 0
      shorter = nil
      while count < tokens.length && node.key?(tokens[count])
        node = node[tokens[count]]
        count += 1
        shorter = node[:entry] if node.key?(:entry)
      end
      if count == tokens.size && node.key?(:entry)
        result.exact = tokens
        return result
      end
      result.shorter = shorter&.tokens
      result.common_prefix = count
      return result if count.zero?

      queue = [node]
      until queue.empty?
        node = queue.shift
        if node.key?(:entry)
          result.longer = node[:entry].tokens
          break
        end
        queue.concat(node.values)
      end
      result
    end
  end

  class LRUPromptCache
    CacheEntry = Struct.new(:prompt_cache, :nbytes, :cache_type)
    TYPES = %w[assistant user system].freeze

    attr_reader :nbytes, :max_size, :max_bytes

    def initialize(max_size: 10, max_bytes: 1 << 63)
      @max_size = max_size
      @max_bytes = max_bytes
      @trie = PromptTrie.new
      @orders = TYPES.to_h { |type| [type, {}] }
      @bytes = Hash.new(0)
      @nbytes = 0
    end

    def size = @orders.values.sum(&:length)
    alias length size

    def fetch_nearest_cache(model, tokens)
      result = @trie.search(model, tokens)
      return [fetch(model, result.exact), []] if result.exact

      if result.longer && result.common_prefix > (result.shorter&.size || 0)
        cache = @trie.get(model, result.longer).prompt_cache
        if Cache.can_trim_prompt_cache(cache)
          cache = fetch(model, result.longer)
          prefix = [tokens.size - 1, result.common_prefix].min
          Cache.trim_prompt_cache(cache, result.longer.size - prefix)
          return [cache, tokens.drop(prefix)]
        end
      end

      return [fetch(model, result.shorter), tokens.drop(result.shorter.size)] if result.shorter

      [nil, tokens]
    end

    def insert_cache(model, tokens, prompt_cache, cache_type: "assistant")
      order = @orders.fetch(cache_type)
      tokens = tokens.dup.freeze
      entry = CacheEntry.new(prompt_cache.map(&:dup), prompt_cache.sum(&:nbytes), cache_type)
      previous = @trie.add(model, tokens, entry)
      forget(model, tokens, previous) if previous
      order[[model, tokens]] = true
      @nbytes += entry.nbytes
      @bytes[cache_type] += entry.nbytes
      if Cache.can_trim_prompt_cache(prompt_cache)
        @trie.pop_prefixes(model, tokens).each do |length, old|
          forget(model, tokens.take(length), old)
        end
      end
      trim_to(n_sequences: @max_size, n_bytes: @max_bytes)
    end

    def trim_to(n_sequences: nil, n_bytes: nil)
      while size.positive? && ((n_sequences && size > n_sequences) || (n_bytes && @nbytes > n_bytes))
        # Prefer retaining prompts shared across requests when queues are equally long.
        _, order = @orders.max_by { |_type, queue| queue.size }
        model, tokens = order.keys.first
        forget(model, tokens, @trie.pop(model, tokens))
      end
    end

    def stats_by_type
      @orders.to_h do |type, order|
        [type, {"n_sequences" => order.size, "n_bytes" => @bytes[type]}]
      end
    end

    private

    def forget(model, tokens, entry)
      @orders[entry.cache_type].delete([model, tokens])
      @nbytes -= entry.nbytes
      @bytes[entry.cache_type] -= entry.nbytes
    end

    def fetch(model, tokens)
      entry = @trie.get(model, tokens)
      queue = @orders.fetch(entry.cache_type)
      key = [model, tokens]
      queue.delete(key)
      queue[key] = true
      entry.prompt_cache.map(&:dup)
    end
  end
end

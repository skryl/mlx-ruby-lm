# frozen_string_literal: true

require_relative "batch_stats"

module MlxLm
  BatchResponse = Struct.new(
    :index, :response, :texts, :stats, :caches, :token_ids, :logprobs, keyword_init: true
  )

  class Batch
    attr_reader :items
    def initialize(items) = @items = Array(items)
    def size = @items.size
  end

  # A single row follows its cache through prefill, decoding, and filtering.
  # Storing the row fields together avoids misaligning per-request settings.
  class SequenceBatch
    Row = Struct.new(:uid, :tokens, :sampler, :processors, :stops, :max_tokens, :history, :generated,
                     :matcher, keyword_init: true)
    attr_reader :model, :prompt_cache, :rows, :fallback_sampler

    def initialize(model, uids:, prompt_cache:, tokens: nil, samplers: nil, fallback_sampler: nil,
                   logits_processors: nil, stop_sequences: nil, max_tokens: nil)
      @model, @prompt_cache = model, prompt_cache
      @fallback_sampler = fallback_sampler || SampleUtils.method(:greedy_sampler)
      [tokens, samplers, logits_processors, stop_sequences, max_tokens].compact.each do |values|
        raise ArgumentError, "Expected one option per sequence" unless values.size == uids.size
      end
      @rows = uids.each_with_index.map do |uid, i|
        Row.new(uid: uid, tokens: Array(tokens&.[](i)).dup, sampler: samplers&.[](i) || @fallback_sampler,
                processors: Array(logits_processors&.[](i)), stops: stop_sequences&.[](i) || StopSequences.new,
                max_tokens: max_tokens&.[](i) || 256, generated: 0)
      end
    end

    def size = @rows.size
    alias length size
    def empty? = @rows.empty?
    def uids = @rows.map(&:uid)
    def tokens = @rows.map(&:tokens)
    def max_tokens = @rows.map(&:max_tokens)
    def samplers = @rows.map(&:sampler)
    def logits_processors = @rows.map(&:processors)
    def stop_sequences = @rows.map(&:stops)
    def extract_cache(index) = @prompt_cache.map { |layer| layer.extract(index) }

    def extend(batch)
      return self if batch.empty?
      raise ArgumentError, "Cannot extend batches from different models" unless model.equal?(batch.model)

      if empty?
        @prompt_cache = batch.prompt_cache
      else
        @prompt_cache.zip(batch.prompt_cache).each { |a, b| a.extend(b) }
      end
      @rows.concat(batch.rows)
      self
    end

    def filter(keep)
      @rows = @rows.values_at(*keep)
      if keep.empty?
        @prompt_cache = []
      else
        @prompt_cache.each { |layer| layer.filter(keep) }
      end
      self
    end

    private

    def options
      {uids: uids, tokens: tokens, prompt_cache: @prompt_cache, samplers: samplers,
       logits_processors: logits_processors, fallback_sampler: @fallback_sampler, stop_sequences: stop_sequences,
       max_tokens: max_tokens}
    end
  end

  class PromptProcessingBatch < SequenceBatch
    Response = Struct.new(:uid, :progress, :end_of_segment, :end_of_prompt, keyword_init: true)
    attr_reader :prefill_step_size

    def initialize(model, uids:, caches:, prefill_step_size: 2048, **options)
      raise ArgumentError, "Expected one cache per sequence" unless uids.size == caches.size
      raise ArgumentError, "prefill_step_size must be positive" unless prefill_step_size.positive?

      @prefill_step_size = prefill_step_size
      merged = caches.transpose.map do |layers|
        type = layers.first.class
        unless type.respond_to?(:merge) && layers.all? { |entry| entry.instance_of?(type) }
          raise ArgumentError, "Unsupported cache combination for batched generation: #{layers.map(&:class).uniq}"
        end
        type.merge(layers)
      end
      super(model, uids: uids, prompt_cache: merged, **options)
    end

    def self.empty(model, fallback_sampler = nil, prefill_step_size: 2048)
      new(model, uids: [], caches: [], fallback_sampler: fallback_sampler, prefill_step_size: prefill_step_size)
    end

    def split(indices)
      if indices == (0...size).to_a
        other = dup
        @rows, @prompt_cache = [], []
        return other
      end

      other = dup
      other.send(:copy_cache)
      other.filter(indices)
      filter((0...size).to_a - indices)
      other
    end

    def copy_cache
      @prompt_cache = @prompt_cache.map(&:dup)
    end
    private :copy_cache

    def prompt(inputs)
      raise ArgumentError, "Expected one input per sequence" unless size == inputs.size
      return if empty?

      @rows.zip(inputs).each { |row, ids| row.tokens.concat(ids) }
      lengths = inputs.map(&:size)
      width = lengths.max
      return if width.zero?

      padding = lengths.map { |length| width - length }
      padded = padding.any?(&:positive?)
      if padded
        @prompt_cache.each { |entry| entry.prepare(lengths: lengths, right_padding: padding) }
        inputs = inputs.zip(padding).map { |ids, count| ids + Array.new(count, 0) }
      end
      tokens = Generate.token_array(inputs)
      (0...width).step(@prefill_step_size) do |start|
        @model.call(tokens[:all, start...[width, start + @prefill_step_size].min], cache: @prompt_cache)
        Generate.evaluate_cache(@prompt_cache)
        MLX::Core.clear_cache
      end
      if padded
        @prompt_cache.each(&:finalize)
        Generate.evaluate_cache(@prompt_cache)
      end
    end

    def generate(inputs)
      unless inputs.length == size && inputs.none?(&:empty?)
        raise ArgumentError, "Expected a final token for each sequence"
      end
      prompt(inputs.map { |ids| ids[0...-1] }) if inputs.any? { |ids| ids.size > 1 }
      output = GenerationBatch.new(@model, inputs: Generate.token_array(inputs.map(&:last)), **options)
      @rows, @prompt_cache = [], []
      output
    end
  end

  class GenerationBatch < SequenceBatch
    Response = Struct.new(:uid, :token, :logprobs, :finish_reason, :prompt_cache, :all_tokens, keyword_init: true)

    def initialize(model, inputs:, **options)
      super(model, **options)
      @rows.each do |row|
        row.history = TokenBuffer.new(row.tokens) unless row.processors.empty?
        row.matcher = row.stops.matcher
      end
      @next_tokens = inputs
      @next_logprobs = []
      advance unless empty?
    end

    def self.empty(model, fallback_sampler = nil)
      new(model, inputs: nil, uids: [], prompt_cache: [], fallback_sampler: fallback_sampler)
    end

    def extend(batch)
      return self if batch.empty?

      @next_tokens = empty? ? batch.next_tokens : MLX::Core.concatenate([@next_tokens, batch.next_tokens])
      @next_logprobs.concat(batch.next_logprobs)
      super
    end

    def filter(keep)
      @next_tokens = MLX::Core.take(@next_tokens, Cache.indices_array(keep), 0) unless keep.empty?
      @next_logprobs = @next_logprobs.values_at(*keep)
      super
    end

    def next
      return [] if empty?

      ids, logprobs = advance
      keep = []
      responses = @rows.each_with_index.map do |row, i|
        row.generated += 1
        reason = if row.matcher.advance(ids[i])
          "stop"
        elsif row.generated >= row.max_tokens
          "length"
        end
        keep << i unless reason
        Response.new(uid: row.uid, token: ids[i], logprobs: logprobs[i], finish_reason: reason,
                     prompt_cache: reason && extract_cache(i), all_tokens: reason && row.tokens)
      end
      filter(keep) if keep.size < size
      responses
    end

    protected

    attr_reader :next_tokens, :next_logprobs

    private

    def advance
      mx = MLX::Core
      inputs, current_logprobs = @next_tokens, @next_logprobs
      logits = @model.call(inputs.reshape(-1, 1), cache: @prompt_cache)[:all, -1, :all]
      if @rows.any?(&:history)
        logits = mx.concatenate(@rows.each_with_index.map do |row, i|
          scores = logits[i...(i + 1)]
          history = row.history&.update_and_fetch(inputs[i...(i + 1)])
          row.processors.reduce(scores) { |value, processor| processor.call(history, value) }
        end)
      end
      logprobs = logits - mx.logsumexp(logits, axis: -1, keepdims: true)
      sampler = @rows.first.sampler
      @next_tokens = if @rows.all? { |row| row.sampler.equal?(sampler) }
        sampler.call(logprobs).reshape(-1)
      else
        mx.concatenate(@rows.each_with_index.map { |row, i| row.sampler.call(logprobs[i...(i + 1)]).reshape(-1) })
      end
      @next_logprobs = Array.new(size) { |i| logprobs[i] }
      mx.async_eval(@next_tokens, logprobs)
      mx.eval(inputs, *current_logprobs)
      ids = inputs.to_a
      @rows.zip(ids).each { |row, token| row.tokens << token }
      [ids, current_logprobs]
    end
  end
end

require_relative "batch_generator"

# frozen_string_literal: true

module MlxLm
  # Continuous batching with separate prompt and decoding queues. Every call
  # to next decodes one token per active sequence and prefills at most one
  # chunk per incoming prompt, respecting segment boundaries.
  class BatchGenerator
    include Enumerable

    Request = Struct.new(:uid, :segments, :length, :processed, :cache, :tokens, :max_tokens, :sampler,
                         :processors, :stops, keyword_init: true)
    private_constant :Request

    attr_reader :stream, :model, :max_tokens, :prefill_step_size, :prefill_batch_size,
                :completion_batch_size, :max_kv_size, :counters

    def initialize(model, max_tokens: 128, stop_tokens: nil, sampler: nil, logits_processors: nil,
                   completion_batch_size: 32, prefill_batch_size: 8, prefill_step_size: 2048,
                   max_kv_size: nil, stream: nil)
      if model.is_a?(Enumerator)
        @enum = model
        return
      end
      unless [completion_batch_size, prefill_batch_size, prefill_step_size].all?(&:positive?)
        raise ArgumentError, "Batch and prefill sizes must be positive"
      end

      @model, @max_tokens, @stream, @max_kv_size = model, max_tokens, stream, max_kv_size
      @sampler = sampler || SampleUtils.method(:greedy_sampler)
      @processors = Array(logits_processors)
      @stops = StopSequences.new(stop_tokens)
      @completion_batch_size = [completion_batch_size, prefill_batch_size].max
      @prefill_batch_size, @prefill_step_size = prefill_batch_size, prefill_step_size
      @next_uid, @pending, @processing = 0, [], {}
      @prompt = PromptProcessingBatch.empty(model, @sampler, prefill_step_size: prefill_step_size)
      @generation = GenerationBatch.empty(model, @sampler)
      @counters = BatchCounters.new
      @started = @counters.snapshot
      limit = MLX::Core.device_info["max_recommended_working_set_size"]
      @old_limit = MLX::Core.set_wired_limit(limit) if limit
    end

    def close
      return unless @old_limit

      @stream ? MLX::Core.synchronize(@stream) : MLX::Core.synchronize
      MLX::Core.set_wired_limit(@old_limit)
      @old_limit = nil
    end

    def stats
      return BatchCountersSnapshot.between(@started, @counters.snapshot) unless block_given?

      start = @counters.snapshot
      result = BatchStats.new
      begin
        yield result
      ensure
        elapsed = BatchCountersSnapshot.between(start, @counters.snapshot)
        elapsed.to_h.each { |key, value| result.public_send("#{key}=", value) }
      end
      result
    end

    def insert(prompts, **options)
      insert_segments(prompts.map { |prompt| [prompt] }, **options)
    end

    def insert_segments(segments, max_tokens: nil, caches: nil, all_tokens: nil, samplers: nil,
                        logits_processors: nil, stop_sequences: nil)
      n = segments.length
      limits = max_tokens.is_a?(Array) ? max_tokens : Array.new(n, max_tokens || @max_tokens)
      [limits, caches, all_tokens, samplers, logits_processors, stop_sequences].compact.each do |option|
        raise ArgumentError, "Expected #{n} per-sequence options, got #{option.size}" unless option.size == n
      end
      requests = segments.each_with_index.map do |pieces, i|
        uid = @next_uid + i
        pieces = pieces.map { |piece| piece.to_a.dup }.reject(&:empty?)
        raise ArgumentError, "Empty prompt for sequence #{uid}" if pieces.empty?
        raise ArgumentError, "max_tokens must be positive for sequence #{uid}" unless limits[i].positive?

        pieces << [pieces.last.pop] if pieces.last.size > 1
        Request.new(
          uid: uid, segments: pieces, length: pieces.sum(&:size), processed: 0,
          cache: caches&.[](i) || Cache.make_prompt_cache(@model, max_kv_size: @max_kv_size),
          tokens: Array(all_tokens&.[](i)).dup, max_tokens: limits[i], sampler: samplers&.[](i) || @sampler,
          processors: logits_processors&.[](i) || @processors, stops: stop_sequences&.[](i) || @stops
        )
      end
      @pending.concat(requests)
      @next_uid += n
      requests.map(&:uid)
    end

    def extract_cache(uids)
      ids = uids.to_set
      results = {}
      @pending.each do |row|
        results[row.uid] = [row.cache, row.tokens.dup] if ids.include?(row.uid)
      end
      [@prompt, @generation].each do |batch|
        batch.rows.each_with_index do |row, index|
          results[row.uid] = [batch.extract_cache(index), row.tokens.dup] if ids.include?(row.uid)
        end
      end
      results
    end

    def remove(uids, return_prompt_caches: false)
      caches = return_prompt_caches ? extract_cache(uids) : {}
      ids = uids.to_set
      @pending.reject! { |request| ids.include?(request.uid) }
      @processing.reject! { |uid, _| ids.include?(uid) }
      [@prompt, @generation].each do |batch|
        keep = batch.uids.each_index.reject { |i| ids.include?(batch.rows[i].uid) }
        batch.filter(keep) if keep.size < batch.size
      end
      caches
    end

    def prompt_cache_nbytes
      @pending.sum { |request| request.cache.sum(&:nbytes) } +
        @prompt.prompt_cache.sum(&:nbytes) + @generation.prompt_cache.sum(&:nbytes)
    end

    def next
      return @enum.next if @enum

      Generate.on_stream(@stream) do
        decoded = decode
        [prefill, decoded]
      end
    end

    def next_generated
      loop do
        progress, decoded = self.next
        return decoded if !decoded.empty? || progress.empty?
      end
    end

    def each
      return enum_for(:each) unless block_given?

      if @enum
        @enum.each { |item| yield item }
      else
        loop do
          responses = next_generated
          break if responses.empty?
          responses.each { |response| yield response }
        end
      end
    end

    private

    def decode
      return [] if @generation.empty?

      start = Generate.clock
      tokens = @generation.next
      @counters.decode_time += Generate.clock - start
      @counters.generation_tokens += tokens.size
      @counters.generation_steps += 1
      MLX::Core.clear_cache if (@counters.generation_steps % 512).zero?
      tokens
    end

    def admit_requests
      count = [@pending.size, @prefill_batch_size - @prompt.size,
               @completion_batch_size - @generation.size - @prompt.size].min
      return unless count.positive?

      rows = @pending.shift(count)
      incoming = PromptProcessingBatch.new(
        @model, uids: rows.map(&:uid), caches: rows.map(&:cache), tokens: rows.map(&:tokens),
        max_tokens: rows.map(&:max_tokens), samplers: rows.map(&:sampler), fallback_sampler: @sampler,
        logits_processors: rows.map(&:processors), stop_sequences: rows.map(&:stops),
        prefill_step_size: @prefill_step_size
      )
      @prompt.extend(incoming)
      rows.each { |request| @processing[request.uid] = request }
    end

    def prefill
      return [] if @generation.size >= @completion_batch_size

      start = Generate.clock
      admit_requests
      return [] if @prompt.empty?

      responses = []
      ready = @prompt.uids.each_index.select { |i| @processing.fetch(@prompt.rows[i].uid).segments.size == 1 }
      unless ready.empty?
        last = @prompt.split(ready)
        inputs = last.uids.map do |uid|
          request = @processing.delete(uid)
          responses << PromptProcessingBatch::Response.new(
            uid: uid, progress: [request.length, request.length], end_of_prompt: true, end_of_segment: true
          )
          request.segments.first
        end
        @generation.extend(last.generate(inputs))
        @counters.prompt_tokens += inputs.size
      end

      chunks = @prompt.uids.map do |uid|
        request = @processing.fetch(uid)
        segment = request.segments.first
        ids = segment.shift(@prefill_step_size)
        request.segments.shift if segment.empty?
        request.processed += ids.size
        responses << PromptProcessingBatch::Response.new(
          uid: uid, progress: [request.processed, request.length],
          end_of_segment: segment.empty?, end_of_prompt: false
        )
        ids
      end
      @prompt.prompt(chunks)
      @counters.prompt_tokens += chunks.sum(&:length)
      @counters.prompt_time += Generate.clock - start
      responses
    end
  end

  module Generate
    module_function

    # Keep the original Array<String> return for callers without metadata
    # options. return_stats or any return_* detail selects BatchResponse.
    def batch_generate(model, tokenizer, prompts, prompt_caches: nil, max_tokens: 128, verbose: false,
                       return_prompt_caches: false, return_token_ids: false, return_logprobs: false,
                       return_stats: false, **options)
      tokenizer = TokenizerWrapper.new(tokenizer) unless tokenizer.is_a?(TokenizerWrapper)
      generator, inputs = setup_batch(model, tokenizer, prompts, max_tokens, prompt_caches, options)
      ids = Array.new(inputs.size) { [] }
      scores = Array.new(inputs.size) { [] } if return_logprobs
      caches = Array.new(inputs.size) if return_prompt_caches
      stats = generator.stats do
        generator.each do |response|
          uid = response.uid
          caches[uid] = response.prompt_cache if caches && response.finish_reason
          next if response.finish_reason == "stop"

          ids[uid] << response.token
          scores[uid] << response.logprobs[response.token].item if scores
        end
      end
      texts = ids.map { |tokens| tokenizer.decode(tokens) }
      if verbose
        puts format("Prompt: %d tokens, %.3f tokens-per-sec", stats.prompt_tokens, stats.prompt_tps)
        puts format("Generation: %d tokens, %.3f tokens-per-sec", stats.generation_tokens, stats.generation_tps)
      end
      return texts unless return_stats || return_prompt_caches || return_token_ids || return_logprobs

      BatchResponse.new(texts: texts, stats: stats, caches: caches, token_ids: return_token_ids ? ids : nil, logprobs: scores)
    ensure
      generator&.close
    end

    def stream_batch_generate(model, tokenizer, prompts, prompt_caches: nil, max_tokens: 128, **options)
      tokenizer = TokenizerWrapper.new(tokenizer) unless tokenizer.is_a?(TokenizerWrapper)
      BatchGenerator.new(Enumerator.new do |output|
        generator, inputs = setup_batch(model, tokenizer, prompts, max_tokens, prompt_caches, options)
        counts = Array.new(inputs.size, 0)
        decoders = Array.new(inputs.size) { tokenizer.detokenizer.dup.tap(&:reset) }
        generator.each do |response|
          uid, reason = response.uid, response.finish_reason
          segment = reason == "stop" ? "" : decoders[uid].add_token(response.token)
          segment += decoders[uid].finalize if reason
          counts[uid] += 1
          stats = generator.stats
          item = GenerationResponse.new(
            text: segment, token: response.token, logprobs: response.logprobs, from_draft: false,
            prompt_tokens: inputs[uid].size, prompt_tps: stats.prompt_tps,
            generation_tokens: counts[uid], generation_tps: stats.generation_tps,
            peak_memory: stats.peak_memory, finish_reason: reason
          )
          output << BatchResponse.new(index: uid, response: item)
        end
      ensure
        generator&.close
      end)
    end

    def setup_batch(model, tokenizer, prompts, limits, caches, options)
      inputs = prompts.map { |prompt| tokenize(tokenizer, prompt).to_a }
      per_prompt = options.slice(:samplers, :all_tokens, :stop_sequences)
      batch_options = options.except(*per_prompt.keys)
      batch_options[:stop_tokens] ||= tokenizer.eos_token_ids.to_a
      generator = BatchGenerator.new(model, **batch_options)
      generator.insert(inputs, max_tokens: limits, caches: caches, **per_prompt)
      [generator, inputs]
    rescue StandardError
      generator&.close
      raise
    end
    private_class_method :setup_batch
  end
end

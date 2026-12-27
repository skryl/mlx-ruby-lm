# frozen_string_literal: true

require_relative "generate/stop_sequences"

module MlxLm
  GenerationResponse = Struct.new(
    :text, :token, :logprobs, :from_draft, :prompt_tokens, :prompt_tps,
    :generation_tokens, :generation_tps, :peak_memory, :finish_reason,
    keyword_init: true
  )
  Response = GenerationResponse

  module Generate
    DEFAULT_QUANTIZED_KV_START = 5000

    module_function

    def maybe_quantize_kv_cache(prompt_cache, quantized_kv_start, kv_group_size, kv_bits)
      return unless kv_bits

      prompt_cache.map! do |entry|
        if entry.respond_to?(:to_quantized) && entry.offset >= quantized_kv_start
          entry.to_quantized(group_size: kv_group_size, bits: kv_bits)
        else
          entry
        end
      end
    end

    def wired_limit(model, streams = nil)
      mx = MLX::Core
      limit = mx.device_info["max_recommended_working_set_size"]
      return yield unless limit

      old_limit = mx.set_wired_limit(limit)
      begin
        if model.respond_to?(:parameters)
          size = MLX::Utils.tree_flatten(model.parameters).sum { |_, param| param.nbytes }
          warn "Model occupies over 90% of the recommended working set" if size > 0.9 * limit
        end
        yield
      ensure
        streams ? streams.each { |stream| mx.synchronize(stream) } : mx.synchronize
        mx.set_wired_limit(old_limit)
      end
    end

    def generate_step(
      prompt, model, stream: nil, max_tokens: 256, sampler: nil, logits_processors: nil,
      max_kv_size: nil, prompt_cache: nil, prefill_step_size: 2048,
      kv_bits: nil, kv_group_size: 64, quantized_kv_start: DEFAULT_QUANTIZED_KV_START,
      prompt_progress_callback: nil, input_embeddings: nil
    )
      prompt = token_array(prompt)
      total = input_embeddings ? input_embeddings.shape.first : prompt.size
      validate_generation(total, max_tokens, prefill_step_size)
      if input_embeddings
        unless model.method(:call).parameters.any? { |k, v| k == :keyrest || v == :input_embeddings }
          raise ArgumentError, "Model does not support input embeddings"
        end
        unless input_embeddings.ndim == 2 && (prompt.size.zero? || prompt.size == total)
          raise ArgumentError, "Input embeddings must have shape [prompt length, hidden size] or use an empty prompt"
        end
      end

      mx = MLX::Core
      sampler ||= SampleUtils.method(:greedy_sampler)
      processors = Array(logits_processors)
      Enumerator.new do |output|
        cache = prompt_cache || Cache.make_prompt_cache(model, max_kv_size: max_kv_size)
        history = TokenBuffer.new(prompt) unless processors.empty?
        infer = lambda do |tokens, embeddings|
          inputs = mx.expand_dims(tokens, 0)
          logits = if embeddings
            model.call(inputs, cache: cache, input_embeddings: mx.expand_dims(embeddings, 0))
          else
            model.call(inputs, cache: cache)
          end
          maybe_quantize_kv_cache(cache, quantized_kv_start, kv_group_size, kv_bits) if kv_bits
          logits
        end

        prompt_progress_callback&.call(0, total)
        index = 0
        while index < total - 1
          finish = [index + prefill_step_size, total - 1].min
          on_stream(stream) do
            infer.call(prompt[index...finish], input_embeddings&.[](index...finish))
            evaluate_cache(cache)
          end
          index = finish
          prompt_progress_callback&.call(index, total)
          mx.clear_cache
        end

        step = lambda do |tokens, embeddings|
          on_stream(stream) do
            logits = infer.call(tokens, embeddings)[:all, -1, :all]
            sampled, logprobs = sample_logits(logits, sampler, processors, history&.tokens)
            mx.async_eval(sampled, logprobs)
            [sampled, logprobs[0]]
          end
        end

        current, probabilities = step.call(prompt[index..], input_embeddings&.[](index..))
        # Reading current.item waits for the first sample. Queue the next
        # forward pass first unless the caller needs a prompt-complete
        # callback or requested prefill only.
        if prompt_progress_callback || max_tokens.zero?
          mx.eval(current)
          prompt_progress_callback&.call(total, total)
        end
        count = 0
        # Pipeline one decode ahead. A stopped stream's ordinary KV cache
        # includes the last returned token, ready for a continuation.
        while count != max_tokens
          history&.update_and_fetch(current)
          following, next_probabilities = step.call(current, nil)
          output.yield [current.item, probabilities]
          current, probabilities = following, next_probabilities
          count += 1
          mx.clear_cache if (count % 256).zero?
        end
      end
    end

    # Propose multiple tokens cheaply, then verify all candidates in one target
    # forward pass. Cache rollback runs on early exits as well as mismatches.
    def speculative_generate_step(
      prompt, model, draft_model, stream: nil, num_draft_tokens: 2, max_tokens: 256,
      sampler: nil, logits_processors: nil, prompt_cache: nil, prefill_step_size: 512,
      kv_bits: nil, kv_group_size: 64, quantized_kv_start: DEFAULT_QUANTIZED_KV_START
    )
      prompt = token_array(prompt)
      validate_generation(prompt.size, max_tokens, prefill_step_size)
      raise ArgumentError, "num_draft_tokens must be positive" unless num_draft_tokens.positive?

      mx = MLX::Core
      sampler ||= SampleUtils.method(:greedy_sampler)
      processors = Array(logits_processors)
      Enumerator.new do |output|
        model_cache = Cache.make_prompt_cache(model)
        draft_cache = Cache.make_prompt_cache(draft_model)
        if prompt_cache
          split = model_cache.length
          unless prompt_cache.length == split + draft_cache.length
            raise ArgumentError, "Expected prompt caches for both the main and draft models"
          end
          model_cache, draft_cache = prompt_cache.first(split), prompt_cache.drop(split)
        end
        unless Cache.can_trim_prompt_cache(model_cache + draft_cache)
          raise ArgumentError, "Speculative decoding requires trimmable caches"
        end

        run = lambda do |network, cache, tokens|
          result = network.call(mx.expand_dims(tokens, 0), cache: cache)
          maybe_quantize_kv_cache(cache, quantized_kv_start, kv_group_size, kv_bits)
          result[0]
        end
        [[model, model_cache], [draft_model, draft_cache]].each do |network, cache|
          (0...(prompt.size - 1)).step(prefill_step_size) do |start|
            finish = [start + prefill_step_size, prompt.size - 1].min
            on_stream(stream) do
              run.call(network, cache, prompt[start...finish])
              evaluate_cache(cache)
            end
            mx.clear_cache
          end
        end
        next_token = draft_input = prompt[-1..]
        history = prompt unless processors.empty?
        count = 0
        while count != max_tokens
          proposals = max_tokens.negative? ? num_draft_tokens : [num_draft_tokens, max_tokens - count].min
          accepted = 0
          drafts, predictions, logprobs = on_stream(stream) do
            candidate_history = history
            candidates = Array.new(proposals) do
              logits = run.call(draft_model, draft_cache, draft_input)[-1..]
              draft_input, = sample_logits(logits, sampler, processors, candidate_history)
              mx.async_eval(draft_input)
              candidate_history = mx.concatenate([candidate_history, draft_input]) if candidate_history
              draft_input
            end
            test_tokens = mx.concatenate([next_token, *candidates])
            logits = run.call(model, model_cache, test_tokens)
            if processors.empty?
              tokens, probs = sample_logits(logits, sampler, processors, nil)
            else
              rows = (0..proposals).map do |i|
                prefix = i.zero? ? history : mx.concatenate([history, test_tokens[1..i]])
                sample_logits(logits[i...(i + 1)], sampler, processors, prefix)
              end
              tokens, probs = rows.transpose.map { |outputs| mx.concatenate(outputs) }
            end
            mx.eval(tokens, test_tokens, probs)
            [test_tokens[1..].to_a, tokens.to_a, probs]
          end

          begin
            while accepted < proposals && predictions[accepted] == drafts[accepted]
              i = accepted
              accepted += 1
              count += 1
              output.yield [predictions[i], logprobs[i], true]
            end
            break if count == max_tokens

            count += 1
            output.yield [predictions[accepted], logprobs[accepted], false]
            next_token = token_array([predictions[accepted]])
            draft_input = accepted == proposals ? token_array([drafts.last, predictions.last]) : next_token
            history = mx.concatenate([history, token_array(predictions.first(accepted + 1))]) if history
          ensure
            rejected = proposals - accepted
            Cache.trim_prompt_cache(model_cache, rejected)
            Cache.trim_prompt_cache(draft_cache, [rejected - 1, 0].max)
            prompt_cache&.replace(model_cache + draft_cache)
          end
        end
      end
    end

    def stream_generate(model, tokenizer, prompt, max_tokens: 256, draft_model: nil, stream: nil,
                        stop_words: nil, **kwargs)
      raise ArgumentError, "Use -1 for unlimited generation" if max_tokens.zero?

      tokenizer = TokenizerWrapper.new(tokenizer) unless tokenizer.is_a?(TokenizerWrapper)
      prompt = tokenize(tokenizer, prompt)
      prompt_size = kwargs[:input_embeddings]&.shape&.first || prompt.size
      if draft_model
        kwargs.delete(:max_kv_size)
        kwargs.delete(:prompt_progress_callback)
        raise ArgumentError, "Speculative decoding does not support input embeddings" if kwargs.delete(:input_embeddings)
        generator = speculative_generate_step(prompt, model, draft_model, max_tokens: max_tokens, stream: stream, **kwargs)
      else
        kwargs.delete(:num_draft_tokens)
        generator = generate_step(prompt, model, max_tokens: max_tokens, stream: stream, **kwargs)
      end

      Enumerator.new do |output|
        stops = Array(stop_words).reject(&:empty?)
        matcher = TextStateMachine.new("normal" => stops.map { |word| [word, nil] }).make_state unless stops.empty?
        detokenizer = tokenizer.detokenizer
        detokenizer.reset
        wired_limit(model, stream && [stream]) do
          start = clock
          prompt_tps = nil
          generator.each_with_index do |(token, logprobs, draft), index|
            if index.zero?
              prompt_tps = rate(prompt_size, start)
              start = clock
            end

            stop = tokenizer.eos_token_ids.include?(token)
            finish = stop ? "stop" : ("length" if index + 1 == max_tokens)
            segment = stop ? "" : detokenizer.add_token(token)
            segment += detokenizer.finalize if finish
            if matcher
              matcher, segment, state = TextStateMachine.step(matcher, segment)
              finish = "stop" unless state
              segment += TextStateMachine.flush(matcher)[1] if finish && state
            end
            output << GenerationResponse.new(
              text: segment, token: token, logprobs: logprobs, from_draft: !!draft,
              prompt_tokens: prompt_size, prompt_tps: prompt_tps,
              generation_tokens: index + 1, generation_tps: rate(index + 1, start),
              peak_memory: MLX::Core.get_peak_memory / 1e9, finish_reason: finish
            )
            break if finish
          end
        end
      end
    end

    def generate(model, tokenizer, prompt, verbose: false, **kwargs)
      text = +""
      response = nil
      stream_generate(model, tokenizer, prompt, **kwargs).each do |part|
        text << part.text
        response = part
        if verbose
          print part.text
          $stdout.flush
        end
      end
      if verbose && response
        puts
        puts "=" * 10
        puts format("Prompt: %d tokens, %.3f tokens-per-sec", response.prompt_tokens, response.prompt_tps)
        puts format("Generation: %d tokens, %.3f tokens-per-sec", response.generation_tokens, response.generation_tps)
        puts format("Peak memory: %.3f GB", response.peak_memory)
      end
      text
    end

    def tokenize(tokenizer, prompt)
      if prompt.is_a?(String)
        bos = tokenizer.bos_token
        prompt = tokenizer.encode(prompt, add_special_tokens: !bos || !prompt.start_with?(bos))
      end
      token_array(prompt)
    end

    def token_array(input)
      return input if input.is_a?(MLX::Core::Array)

      MLX::Core.array(input || [], dtype: MLX::Core.uint32)
    end

    def sample_logits(logits, sampler, processors, history)
      if history && history.size.positive?
        processors.each { |process| logits = process.call(history, logits) }
      end
      probabilities = logits - MLX::Core.logsumexp(logits, axis: -1, keepdims: true)
      sampled = sampler.call(probabilities)
      sampled = sampled.reshape(-1) unless sampled.is_a?(MLX::Core::Array) && sampled.ndim == 1
      [sampled, probabilities]
    end

    def evaluate_cache(cache)
      tensors = cache.map(&:state).flatten.grep(MLX::Core::Array)
      MLX::Core.eval(*tensors) unless tensors.empty?
    end

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    def rate(tokens, start) = tokens.to_f / [clock - start, 1e-9].max
    def on_stream(stream)
      return yield unless stream

      MLX::Core.stream(stream) { yield }
    end

    def validate_generation(total, max_tokens, prefill_step_size)
      raise ArgumentError, "Either prompt or input embeddings must be provided" if total.zero?
      raise ArgumentError, "max_tokens must be non-negative or -1" if max_tokens < -1
      raise ArgumentError, "prefill_step_size must be positive" unless prefill_step_size.positive?
    end
    private_class_method :validate_generation
  end
end

require_relative "generate/batch"

# frozen_string_literal: true

require_relative "../test_helper"

class Generation032Test < Minitest::Test
  include ParityTestHelpers

  MX = MLX::Core
  Generate = MlxLm::Generate
  StateMachine = MlxLm::TextStateMachine

  class CountingModel
    attr_reader :layers, :calls

    def initialize(step = 1)
      @step, @layers, @calls = step, [nil], []
    end

    def call(tokens, cache: nil, input_embeddings: nil)
      ids = input_embeddings ? input_embeddings[:ellipsis, 0].astype(MX.int32) : tokens
      @calls << ids.to_a
      batch, length = ids.shape
      cache&.each do |entry|
        states = MX.broadcast_to(ids.reshape(batch, 1, length, 1), [batch, 1, length, 64]).astype(MX.float32)
        entry.update_and_fetch(states, states)
      end
      target = MX.remainder(ids + @step, 16)
      MX.equal(target.reshape(batch, length, 1), MX.arange(16)).astype(MX.float32) * 100
    end
  end

  class StringTokenizer
    def decode(ids, **_) = ids.join
    def encode(text, **_) = Struct.new(:ids).new(text.chars.map(&:to_i))
  end

  def tokenizer(eos = [])
    MlxLm::TokenizerWrapper.new(StringTokenizer.new, eos_token_id: eos)
  end

  def test_chunk_progress_history_and_quantized_cache
    model = CountingModel.new
    cache = MlxLm::Cache.make_prompt_cache(model)
    history = []
    progress = []
    steps = Generate.generate_step(
      [1, 2, 3, 4, 5, 6], model, max_tokens: 3, prompt_cache: cache, prefill_step_size: 2,
      kv_bits: 4, kv_group_size: 64, quantized_kv_start: 3,
      logits_processors: [->(tokens, logits) { history << tokens.to_a; logits }],
      prompt_progress_callback: ->(done, total) { progress << [done, total] }
    )
    assert_empty model.calls
    assert_equal [7, 8, 9], steps.map(&:first)
    assert_equal [[0, 6], [2, 6], [4, 6], [5, 6], [6, 6]], progress
    assert_equal (1..6).to_a, history.first
    assert_equal (1..9).to_a, history.last
    assert_instance_of MlxLm::QuantizedKVCache, cache.first
    assert_equal 9, cache.first.offset
  end

  def test_embeddings_only_and_invalid_lengths
    embeddings = MX.array([[1.0], [2.0], [3.0]])
    model = CountingModel.new
    steps = Generate.generate_step([], model, input_embeddings: embeddings, max_tokens: 2, stream: MX.new_stream(MX.cpu))
    assert_equal [4, 5], steps.map(&:first)
    assert_raises(ArgumentError) { Generate.generate_step([], model) }
    assert_raises(ArgumentError) { Generate.generate_step([1], model, prefill_step_size: 0) }
    assert_raises(ArgumentError) { Generate.generate_step([1], model, input_embeddings: embeddings) }
    assert_raises(ArgumentError) { Generate.stream_generate(model, tokenizer, [1], max_tokens: 0) }
  end

  def test_prefill_and_first_yield_have_distinct_cache_boundaries
    model = CountingModel.new
    cache = MlxLm::Cache.make_prompt_cache(model)
    assert_empty Generate.generate_step([1, 2, 3], model, prompt_cache: cache, max_tokens: 0).to_a
    assert_equal 3, cache.first.offset
    assert_equal [1, 2, 3], model.calls.flatten

    events = []
    steps = Generate.generate_step(
      [4], model, prompt_cache: cache, max_tokens: 2,
      prompt_progress_callback: ->(done, total) { events << [done, total, cache.first.offset] }
    )
    assert_equal 5, steps.next.first
    assert_equal [[0, 1, 3], [1, 1, 4]], events
    assert_equal 5, cache.first.offset
    assert_equal 6, steps.next.first
    assert_equal 6, cache.first.offset
    assert_raises(StopIteration) { steps.next }
  end

  def test_scalar_and_vector_samplers_keep_one_token_of_lookahead
    [->(p) { MX.argmax(p) }, ->(p) { MX.argmax(p, -1) }].each do |sampler|
      model = CountingModel.new
      cache = MlxLm::Cache.make_prompt_cache(model)
      steps = Generate.generate_step([1], model, prompt_cache: cache, sampler: sampler, max_tokens: 4)
      first, second = steps.take(2)
      assert_equal [2, 3], [first.first, second.first]
      assert_equal [16], second.last.shape
      assert_equal 3, cache.first.offset
      assert_equal [1, 2, 3], model.calls.flatten
    end
  end

  def test_length_stop_and_repeated_decoding
    model = CountingModel.new
    tok = tokenizer([5])
    responses = Generate.stream_generate(model, tok, "12", max_tokens: 2).to_a
    assert_equal ["3", "4"], responses.map(&:text)
    assert_equal [nil, "length"], responses.map(&:finish_reason)
    assert_equal 2, responses.last.generation_tokens
    assert_operator responses.last.generation_tps, :>, 0
    refute responses.last.from_draft
    responses = Generate.stream_generate(model, tok, "12", max_tokens: -1).to_a
    assert_equal ["3", "4", ""], responses.map(&:text)
    assert_equal "stop", responses.last.finish_reason
    assert_equal "3", Generate.generate(model, tok, "12", max_tokens: 1)
  end

  def test_speculative_acceptance_and_rollback
    model = CountingModel.new
    draft = CountingModel.new
    accepted = Generate.speculative_generate_step([1, 2], model, draft, max_tokens: 5, num_draft_tokens: 2).to_a
    assert_equal [3, 4, 5, 6, 7], accepted.map(&:first)
    assert_equal [true, true, false, true, true], accepted.map(&:last)
    assert_equal 3, model.calls.size

    incorrect = CountingModel.new(2)
    cache = [MlxLm::KVCache.new, MlxLm::KVCache.new]
    rejected = Generate.speculative_generate_step(
      [1, 2], model, incorrect, max_tokens: 3, num_draft_tokens: 3, prompt_cache: cache,
      logits_processors: MlxLm::SampleUtils.make_logits_processors(presence_penalty: 0.2)
    ).to_a
    assert_equal [3, 4, 5], rejected.map(&:first)
    refute rejected.any?(&:last)
    assert_equal [4, 4], cache.map(&:offset)

    streamed = Generate.stream_generate(model, tokenizer([4]), "12", max_tokens: 8, draft_model: draft).to_a
    assert_equal [3, 4], streamed.map(&:token)
    assert streamed.all?(&:from_draft)
    assert_equal "stop", streamed.last.finish_reason
    assert_raises(ArgumentError) do
      Generate.speculative_generate_step([1], model, draft, prompt_cache: [MlxLm::ArraysCache.new(1), cache.last]).first
    end
  end

  def test_overlapping_stop_sequences_and_independent_matchers
    sequences = MlxLm::StopSequences.new([[], [1, 2, 3], [2, 1], [4]])
    a, b = sequences.matcher, sequences.matcher
    assert_equal [false, false, true, false, true], [1, 2, 1, 2, 3].map { |t| a.advance(t) }
    refute b.advance(3)
    assert b.advance(4)
    matcher = Generate.make_stop_sequences(tokenizer([5]), ["12"]).matcher
    refute matcher.advance(1)
    assert matcher.advance(2)
    assert matcher.advance(5)
  end

  def test_control_markers_across_chunks
    machine = StateMachine.new("normal" => [["<think>", "reasoning"], ["STOP", nil]],
                               "reasoning" => [["</think>", "normal"]])
    state, text, name = StateMachine.step(machine.make_state, "æ<th")
    assert_equal ["æ", "normal"], [text, name]
    state, parts = StateMachine.split(state, "ink>α</think>βST")
    assert_equal [["normal", ""], ["reasoning", "α"], ["normal", "β"]], parts
    assert_equal "ST", StateMachine.flush(state)[1]
    assert_equal "", StateMachine.flush(StateMachine.discard(state).first)[1]
    state, parts = StateMachine.split(state, "OPmore")
    assert_nil state.first
    assert_equal [["normal", ""], [nil, ""]], parts
  end

  def test_batch_generation_mixed_lengths_and_per_request_options
    model = CountingModel.new
    prompts = [[1, 2], [2], [3, 4, 5, 6]]
    result = Generate.batch_generate(
      model, tokenizer([6]), prompts, max_tokens: [3, 5, 2], prefill_step_size: 2,
      return_prompt_caches: true, return_token_ids: true, return_logprobs: true
    )
    assert_equal ["345", "345", "78"], result.texts
    assert_equal [[3, 4, 5], [3, 4, 5], [7, 8]], result.token_ids
    assert_equal [5, 5, 6], result.caches.map { |cache| cache.first.offset }
    assert_equal [3, 3, 2], result.logprobs.map(&:length)
    assert model.calls.any? { |call| call.length > 1 }, "Expected a batched forward pass"
    assert_equal 7, result.stats.prompt_tokens
    assert_equal 9, result.stats.generation_tokens
    assert_operator result.stats.generation_steps, :<, 9
    assert_operator result.stats.prompt_tps, :>, 0
    assert_operator result.stats.generation_tps, :>, 0
    assert_equal ["345", "345", "78"], Generate.batch_generate(model, tokenizer([6]), prompts, max_tokens: [3, 5, 2])
    streamed = Generate.stream_batch_generate(model, tokenizer([6]), prompts, max_tokens: [3, 5, 2]).to_a
    grouped = streamed.group_by(&:index).sort.map(&:last)
    assert_equal ["345", "345", "78"], grouped.map { |group| group.map { |item| item.response.text }.join }
    assert_equal %w[length stop length], grouped.map { |group| group.last.response.finish_reason }
  end

  def test_batch_admission_cache_extraction_removal_and_resume
    generator = MlxLm::BatchGenerator.new(CountingModel.new, prefill_batch_size: 2, completion_batch_size: 2)
    assert_raises(ArgumentError) { generator.insert([[1], []]) }
    assert_raises(ArgumentError) { generator.insert([[1]], max_tokens: [0]) }
    assert_raises(ArgumentError) { generator.insert([[1]], samplers: [nil, nil]) }
    assert_equal [0, 1, 2], generator.insert_segments([[[1, 2], [3, 4]], [[1]], [[4]]], max_tokens: [2, 3, 1])
    pending = generator.extract_cache([2]).fetch(2)
    assert pending.first.first.empty
    progress, responses = generator.next
    assert_empty responses
    assert_equal [[1, 1], [2, 4]], progress.map(&:progress)
    assert_equal [true, false], progress.map(&:end_of_prompt)
    assert progress.all?(&:end_of_segment)
    assert_operator generator.prompt_cache_nbytes, :>, 0
    current = generator.remove([0], return_prompt_caches: true).fetch(0)
    assert_equal [1, 2], current.last
    assert_equal 2, current.first.first.offset
    assert_equal [3], generator.insert([[3, 4]], caches: [current.first], all_tokens: [current.last], max_tokens: 2)
    final = generator.select(&:finish_reason).sort_by(&:uid)
    assert_equal [1, 2, 3], final.map(&:uid)
    assert_equal [[1, 2, 3, 4], [4, 5], [1, 2, 3, 4, 5, 6]], final.map(&:all_tokens)
    assert_equal 0, generator.prompt_cache_nbytes
  ensure
    generator&.close
  end

  def test_batched_prefill_matches_individual_cached_inference
    configs = %w[transformers_032 qwen_hybrid].map do |name|
      JSON.parse(File.read(File.join(fixtures_dir, "#{name}.json")))
    end
    [configs.first.fetch("llama"), configs.last.fetch("qwen3_5")].each do |config|
      klass, args_class = MlxLm::Models.get_classes(config)
      model = klass.new(args_class.from_dict(config))
      model.eval
      prompts = [[1, 3, 4, 7], [1, 2, 3], [4, 5, 8, 1, 2]]
      expected = prompts.map { |prompt| Generate.generate_step(prompt, model, max_tokens: 3).map(&:first) }
      result = Generate.batch_generate(model, tokenizer, prompts, max_tokens: 3, return_token_ids: true,
                                       prefill_batch_size: 3, prefill_step_size: 2)
      assert_equal expected, result.token_ids, config["model_type"]
    end
  end

  def test_batch_counters_high_water_mark_and_times
    a = MlxLm::BatchCountersSnapshot.new(measured_at: 4.0, peak_memory: 2, prompt_tokens: 1)
    b = MlxLm::BatchCountersSnapshot.new(measured_at: 12.0, peak_memory: 1, prompt_tokens: 21,
                                          prompt_time: 2.0, generation_tokens: 30, generation_steps: 10, decode_time: 5.0)
    elapsed = MlxLm::BatchCountersSnapshot.between(a, b)
    assert_equal 2, elapsed.peak_memory
    assert_equal 10.0, elapsed.prompt_tps
    assert_equal 5.0, elapsed.generation_tps
    assert_equal 6.0, elapsed.decode_tps
    assert_equal 1.0, elapsed.overhead_time
    assert_equal 2, (elapsed + elapsed).peak_memory
    assert_equal 60, (elapsed + elapsed).generation_tokens
  end
end

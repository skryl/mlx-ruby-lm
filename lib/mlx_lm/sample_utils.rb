# frozen_string_literal: true

module MlxLm
  module SampleUtils
    module_function

    SAMPLER_KEYS = %i[temp top_p min_p min_tokens_to_keep top_k xtc_probability xtc_threshold].freeze
    PROCESSOR_KEYS = %i[logit_bias repetition_penalty repetition_context_size presence_penalty presence_context_size
                        frequency_penalty frequency_context_size].freeze

    def generation_options(tokenizer, args)
      MLX::Core::Random.seed(args[:seed]) if args[:seed]
      options = args.slice(*SAMPLER_KEYS).compact
      if options[:xtc_probability]&.positive?
        options[:xtc_special_tokens] = tokenizer.eos_token_ids.to_a + tokenizer.encode("\\n", add_special_tokens: false)
      end
      {sampler: make_sampler(**options), logits_processors: make_logits_processors(**args.slice(*PROCESSOR_KEYS).compact)}
    end

    def make_sampler(
      temp: 0.0, top_p: 0.0, min_p: 0.0, min_tokens_to_keep: 1, top_k: 0,
      xtc_probability: 0.0, xtc_threshold: 0.1, xtc_special_tokens: nil
    )
      raise ArgumentError, "Temperature must be non-negative" if temp.negative?
      raise ArgumentError, "top_p must be in [0, 1]" unless top_p.between?(0, 1)
      raise ArgumentError, "min_p must be in [0, 1]" unless min_p.between?(0, 1)
      raise ArgumentError, "top_k must be a non-negative integer" unless top_k.is_a?(Integer) && top_k >= 0
      return method(:greedy_sampler).to_proc if temp.zero?

      filters = []
      filters << ->(x) { apply_top_p(x, top_p) } if top_p.positive? && top_p < 1.0
      filters << ->(x) { apply_min_p(x, min_p, min_tokens_to_keep) } unless min_p.zero?
      if xtc_probability.positive?
        filters << ->(x) { apply_xtc(x, xtc_probability, xtc_threshold, xtc_special_tokens) }
      end
      filters << ->(x) { apply_top_k(x, top_k) } if top_k.positive?
      lambda do |logprobs|
        filters.each { |filter| logprobs = filter.call(logprobs) }
        categorical_sampling(logprobs, temp)
      end
    end

    def make_logits_processors(
      logit_bias: nil, repetition_penalty: nil, repetition_context_size: 20,
      presence_penalty: nil, presence_context_size: 20, frequency_penalty: nil, frequency_context_size: 20
    )
      processors = []
      if logit_bias && !logit_bias.empty?
        indices = MLX::Core.array(logit_bias.keys.map { |token| Integer(token) }, dtype: MLX::Core.int32)
        values = MLX::Core.array(logit_bias.values)
        processors << ->(_, logits) { logits.at[:ellipsis, indices].add(values) }
      end
      if repetition_penalty && !repetition_penalty.zero?
        processors << make_repetition_penalty(repetition_penalty, repetition_context_size)
      end
      if presence_penalty && !presence_penalty.zero?
        processors << make_presence_penalty(presence_penalty, presence_context_size)
      end
      if frequency_penalty && !frequency_penalty.zero?
        processors << make_frequency_penalty(frequency_penalty, frequency_context_size)
      end
      processors
    end

    def greedy_sampler(logprobs)
      MLX::Core.argmax(logprobs, -1)
    end

    def apply_top_k(logprobs, top_k)
      mx = MLX::Core
      vocab_size = logprobs.shape[-1]
      unless top_k.is_a?(Integer) && top_k.positive? && top_k < vocab_size
        raise ArgumentError, "top_k must be an integer in (0, #{vocab_size})"
      end
      rest = mx.argpartition(-logprobs, top_k - 1, -1)[:ellipsis, top_k..]
      mx.put_along_axis(logprobs, rest, mx.array(-Float::INFINITY, dtype: logprobs.dtype), -1)
    end

    def apply_min_p(logprobs, min_p, min_tokens_to_keep = 1)
      mx = MLX::Core
      raise ArgumentError, "min_p must be in [0, 1]" unless min_p.between?(0, 1)
      unless min_tokens_to_keep.is_a?(Integer) && min_tokens_to_keep.positive?
        raise ArgumentError, "min_tokens_to_keep must be a positive integer"
      end
      return logprobs if min_p.zero? || min_tokens_to_keep >= logprobs.shape[-1]

      threshold = mx.max(logprobs, axis: -1, keepdims: true) + Math.log(min_p)
      remove = mx.less(logprobs, threshold)
      if min_tokens_to_keep > 1
        best = mx.argpartition(logprobs, -min_tokens_to_keep, -1)[:ellipsis, -min_tokens_to_keep..]
        remove = mx.put_along_axis(remove, best, mx.array(false), -1)
      end
      mx.where(remove, -Float::INFINITY, logprobs)
    end

    # Accumulate the mass of higher-ranked tokens in float32. The threshold
    # keeps equal-probability tokens together even for unnormalized inputs.
    def apply_top_p(logprobs, top_p)
      mx = MLX::Core
      raise ArgumentError, "top_p must be in (0, 1]" unless top_p.positive? && top_p <= 1.0
      return logprobs if top_p == 1.0

      sorted = mx.sort(logprobs, axis: -1)
      probs = mx.exp(sorted.astype(mx.float32))
      above = mx.cumsum(probs, axis: -1, reverse: true, inclusive: false)
      mass = above[:ellipsis, 0...1] + probs[:ellipsis, 0...1]
      dropped = mx.sum(mx.greater_equal(above, mass * top_p), axis: -1, keepdims: true)
      threshold = mx.take_along_axis(sorted, dropped, -1)
      mx.where(mx.less(logprobs, threshold), -Float::INFINITY, logprobs)
    end

    def apply_xtc(logits, xtc_probability, xtc_threshold, xtc_special_tokens = nil)
      raise ArgumentError, "threshold must be in [0, 0.5]" unless xtc_threshold.between?(0, 0.5)
      raise ArgumentError, "probability must be in [0, 1]" unless xtc_probability.between?(0, 1)

      mx = MLX::Core
      probs = mx.softmax(logits, axis: -1)
      eligible = mx.where(mx.greater(probs, xtc_threshold), probs, Float::INFINITY)
      mask = mx.greater(probs, mx.min(eligible, axis: -1, keepdims: true))
      mask[:ellipsis, xtc_special_tokens] = false if xtc_special_tokens && !xtc_special_tokens.empty?
      mx.where(mx.greater(mx::Random.uniform(0, 1), xtc_probability), logits, mx.where(mask, -Float::INFINITY, logits))
    end

    def categorical_sampling(logits, temp)
      MLX::Core::Random.categorical(logits * (1.0 / temp))
    end

    def make_repetition_penalty(penalty, context_size = 20)
      raise ArgumentError, "penalty must be a non-negative number" unless penalty.is_a?(Numeric) && penalty >= 0

      process_recent(context_size) do |logits, indices|
        mx = MLX::Core
        selected = mx.take_along_axis(logits, indices, -1)
        selected = mx.where(mx.less(selected, 0.0), selected * penalty, selected / penalty)
        mx.put_along_axis(logits, indices, selected, -1)
      end
    end

    def make_presence_penalty(penalty, context_size = 20)
      process_recent(context_size) do |logits, indices|
        mx = MLX::Core
        selected = mx.take_along_axis(logits, indices, -1) - penalty
        mx.put_along_axis(logits, indices, selected, -1)
      end
    end

    def make_frequency_penalty(penalty, context_size = 20)
      process_recent(context_size) do |logits, indices|
        logits.at[:ellipsis, indices.reshape(-1)].subtract(penalty)
      end
    end

    # Keep token history on device. The same 1D history can be used with
    # either a single row or a batch of candidate logits.
    def process_recent(context_size, &apply)
      lambda do |tokens, logits|
        next logits if tokens.nil? || tokens.size.zero?

        mx = MLX::Core
        tokens = mx.array(tokens, dtype: mx.int32) unless tokens.is_a?(mx::Array)
        recent = tokens.reshape(-1)
        recent = recent[-context_size..] if context_size&.positive? && context_size < recent.size
        indices = recent.reshape([*Array.new(logits.ndim - 1, 1), -1])
        apply.call(logits, indices)
      end
    end
    private_class_method :process_recent
  end
end

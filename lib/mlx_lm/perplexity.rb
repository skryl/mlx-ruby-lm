# frozen_string_literal: true

module MlxLm
  module Perplexity
    module_function

    def compute(model, tokens, batch_size: nil)
      score = log_likelihood(model, tokens, batch_size: batch_size)
      Math.exp(-score / (tokens.size - 1).to_f)
    end

    # Carry the model's causal cache across chunks. Index the next-token
    # scores on the device instead of synchronizing for each token.
    def log_likelihood(model, tokens, batch_size: nil)
      mx = MLX::Core
      ids = Generate.token_array(tokens)
      raise ArgumentError, "Expected at least two tokens" unless ids.ndim == 1 && ids.size >= 2

      width = batch_size || ids.size - 1
      raise ArgumentError, "batch_size must be a positive integer" unless width.is_a?(Integer) && width.positive?

      cache = Cache.make_prompt_cache(model) if width < ids.size - 1
      total = 0.0
      (0...(ids.size - 1)).step(width) do |start|
        stop = [start + width, ids.size - 1].min
        inputs = ids[start...stop].reshape(1, -1)
        targets = ids[(start + 1)..stop].reshape(1, -1, 1)
        logits = (cache ? model.call(inputs, cache: cache) : model.call(inputs)).astype(mx.float32)
        actual = mx.take_along_axis(logits, targets, -1)
        total += mx.sum(actual - mx.logsumexp(logits, axis: -1, keepdims: true)).item
      end
      total
    end
  end
end

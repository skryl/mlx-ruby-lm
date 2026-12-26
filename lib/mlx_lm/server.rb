# frozen_string_literal: true

require "json"
require "securerandom"

module MlxLm
  module Server
    # Response schema for non-streaming chat completion
    class ChatCompletionResponse
      def initialize(model:, content:, prompt_tokens:, completion_tokens:, finish_reason: "stop")
        @model = model
        @content = content
        @prompt_tokens = prompt_tokens
        @completion_tokens = completion_tokens
        @finish_reason = finish_reason
        @id = "chatcmpl-#{SecureRandom.hex(12)}"
        @created = Time.now.to_i
      end

      def to_hash
        {
          "id" => @id,
          "object" => "chat.completion",
          "created" => @created,
          "model" => @model,
          "choices" => [
            {
              "index" => 0,
              "message" => {
                "role" => "assistant",
                "content" => @content,
              },
              "finish_reason" => @finish_reason,
            }
          ],
          "usage" => {
            "prompt_tokens" => @prompt_tokens,
            "completion_tokens" => @completion_tokens,
            "total_tokens" => @prompt_tokens + @completion_tokens,
          }
        }
      end

      def to_json
        JSON.generate(to_hash)
      end
    end

    # Streaming chunk response
    class ChatCompletionChunk
      def initialize(model:, content:, finish_reason: nil, id: nil, created: nil)
        @model = model
        @content = content
        @finish_reason = finish_reason
        @id = id || "chatcmpl-#{SecureRandom.hex(12)}"
        @created = created || Time.now.to_i
      end

      def to_hash
        {
          "id" => @id,
          "object" => "chat.completion.chunk",
          "created" => @created,
          "model" => @model,
          "choices" => [
            {
              "index" => 0,
              "delta" => {
                "content" => @content,
              },
              "finish_reason" => @finish_reason,
            }
          ]
        }
      end

      def to_sse
        "data: #{JSON.generate(to_hash)}\n\n"
      end
    end

    # GET /v1/models response
    class ModelsListResponse
      def initialize(models:)
        @models = models
      end

      def to_hash
        {
          "object" => "list",
          "data" => @models.map { |m|
            {
              "id" => m,
              "object" => "model",
              "created" => Time.now.to_i,
              "owned_by" => "mlx-lm",
            }
          }
        }
      end

      def to_json
        JSON.generate(to_hash)
      end
    end

    class StopCondition
      attr_reader :stop_strings, :max_tokens

      def initialize(stop: nil, max_tokens: nil)
        @stop_strings = Array(stop).compact.map(&:to_s)
        @max_tokens = max_tokens
      end

      def met?(text:, generated_tokens:)
        return true if max_tokens && generated_tokens.to_i >= max_tokens.to_i
        return false if stop_strings.empty?

        stop_strings.any? { |stop| text.include?(stop) }
      end
    end

    CacheEntry = Struct.new(
      :key,
      :value,
      :created_at,
      :last_access_at,
      keyword_init: true
    )

    SearchResult = Struct.new(
      :entry,
      :score,
      keyword_init: true
    )

    class LRUPromptCache
      def initialize(max_entries: 128)
        raise ArgumentError, "max_entries must be non-negative" if max_entries.negative?

        @max_entries = max_entries
        @store = {}
        @lru = []
      end

      def get(key)
        entry = @store[key]
        return nil unless entry

        entry.last_access_at = Time.now
        touch(key)
        entry.value
      end

      def put(key, value)
        now = Time.now
        entry = CacheEntry.new(key: key, value: value, created_at: now, last_access_at: now)
        @store[key] = entry
        touch(key)
        evict! while @store.length > @max_entries
        entry
      end

      def search(prefix)
        key = @store.keys.find { |k| k.start_with?(prefix.to_s) }
        return nil unless key

        entry = @store[key]
        SearchResult.new(entry: entry, score: entry.value.to_s.length)
      end

      def size
        @store.size
      end

      private

      def touch(key)
        @lru.delete(key)
        @lru << key
      end

      def evict!
        oldest = @lru.shift
        @store.delete(oldest)
      end
    end

    class ModelDescription
      attr_reader :id, :object, :created, :owned_by

      def initialize(id:, object: "model", created: Time.now.to_i, owned_by: "mlx-lm")
        @id = id
        @object = object
        @created = created
        @owned_by = owned_by
      end

      def to_hash
        {
          "id" => id,
          "object" => object,
          "created" => created,
          "owned_by" => owned_by,
        }
      end
    end

    SamplingArguments = Struct.new(
      :temperature,
      :top_p,
      :top_k,
      :min_p,
      :seed,
      :repetition_penalty,
      :repetition_context_size,
      keyword_init: true
    )

    LogitsProcessorArguments = Struct.new(
      :repetition_penalty,
      :repetition_context_size,
      keyword_init: true
    )

    GenerationArguments = Struct.new(
      :max_tokens,
      :sampler,
      :logits_processors,
      :stop,
      keyword_init: true
    )

    GenerationContext = Struct.new(
      :model,
      :tokenizer,
      :request,
      :prompt,
      :sampling,
      :generation,
      :prompt_cache,
      :time_budget,
      keyword_init: true
    )

    class TimeBudget
      def initialize(seconds: nil, deadline: nil)
        @deadline = deadline || (seconds ? Time.now + seconds : nil)
      end

      def expired?
        return false if @deadline.nil?

        Time.now >= @deadline
      end

      def remaining_seconds
        return nil if @deadline.nil?

        [@deadline - Time.now, 0.0].max
      end
    end

    class ModelProvider
      def initialize(loader: nil)
        @loader = loader || ->(path) { LoadUtils.load(path) }
        @cache = {}
      end

      def load(model_path)
        @cache[model_path] ||= @loader.call(model_path)
      end
    end
  end
end

require_relative "server/request"
require_relative "server/generator"
require_relative "server/http"

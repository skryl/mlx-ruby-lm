# frozen_string_literal: true

module MlxLm
  module Server
    class Response < ChatCompletionResponse
      def initialize(chat: true, reasoning: "", tool_calls: [], logprobs: [], **options)
        super(**options)
        @chat, @reasoning, @tool_calls, @logprobs = chat, reasoning, tool_calls, logprobs
      end

      def to_hash
        data = super
        choice = data["choices"].first
        if @chat
          message = choice["message"]
          message["reasoning"] = @reasoning unless @reasoning.empty?
          message["tool_calls"] = @tool_calls unless @tool_calls.empty?
        else
          data["object"] = "text_completion"
          data["id"] = data["id"].sub("chatcmpl-", "cmpl-")
          choice["text"] = choice.delete("message").fetch("content")
        end
        choice["logprobs"] = {"content" => @logprobs} unless @logprobs.empty?
        data
      end
    end

    # The parser is per-request so split markers, tool arguments and call
    # indices never leak from one stream into another.
    class ResponseParser
      def initialize(tokenizer, request, prompt)
        @tokenizer, @request = tokenizer, request
        initial = "normal"
        if request.chat? && tokenizer.has_thinking &&
           tokenizer.rfind_think_start(prompt) > tokenizer.rfind_think_end(prompt)
          initial = "reasoning"
        end
        machine = request.chat? ? Generate.make_text_state_machine(tokenizer) : TextStateMachine.new
        initial = tokenizer.response_initial_state || initial if request.chat?
        @cursor = machine.make_state(initial: initial)
        @tool_text = +""
        @tool_count = 0
      end

      def parse(response)
        @cursor, segments = TextStateMachine.split(@cursor, response.text)
        if response.finish_reason
          @cursor, trailing, name = TextStateMachine.flush(@cursor)
          segments << [name, trailing]
        end
        content, reasoning, tools = +"", +"", []
        segments.each do |state, text|
          tools.concat(finish_tool) if state != "tool" && !@tool_text.empty?
          case state
          when "tool" then @tool_text << text
          when "reasoning" then reasoning << text
          when "normal" then content << text
          end
        end
        tools.concat(finish_tool) if response.finish_reason && !@tool_text.empty?
        reason = response.finish_reason
        reason = "tool_calls" if reason && @tool_count.positive?
        [content, reasoning, tools, reason]
      end

      private

      def finish_tool
        text = @tool_text
        @tool_text = +""
        return [] unless @tokenizer.tool_parser

        parsed = @tokenizer.tool_parser.call(text, @request.tools)
        (parsed.is_a?(Array) ? parsed : [parsed]).map do |function|
          function = function.dup
          id = function.delete("id") || "call_#{SecureRandom.hex(12)}"
          args = function.fetch("arguments", {})
          function["arguments"] = JSON.generate(args) unless args.is_a?(String)
          tool = {"id" => id, "type" => "function", "function" => function}
          tool["index"] = @tool_count if @request.stream
          @tool_count += 1
          tool
        end
      rescue JSON::ParserError, ArgumentError, KeyError
        # A length limit can truncate the arguments before a complete call.
        []
      end
    end

    class ResponseGenerator
      Part = Struct.new(:text, :reasoning, :tool_calls, :finish_reason, :prompt_tokens,
                        :generation_tokens, :logprobs, :token, keyword_init: true)

      def initialize(model_provider: ModelProvider.new, prompt_cache: MlxLm::LRUPromptCache.new)
        @model_provider, @prompt_cache = model_provider, prompt_cache
        @mutex = Mutex.new
      end

      def generate(request, model_path:)
        text, reasoning, tools, probabilities = +"", +"", [], []
        last = nil
        stream(request, model_path: model_path).each do |part|
          text << part.text
          reasoning << part.reasoning
          tools.concat(part.tool_calls)
          probabilities << part.logprobs if part.logprobs
          last = part
        end
        Response.new(model: request.model || model_path, content: text, reasoning: reasoning, tool_calls: tools,
                     logprobs: probabilities, chat: request.chat?, prompt_tokens: last.prompt_tokens,
                     completion_tokens: last.generation_tokens, finish_reason: last.finish_reason)
      end

      def stream(request, model_path:)
        model, tokenizer = @model_provider.load(model_path)
        prompt = if request.chat?
          template_options = request.template_options.transform_keys(&:to_sym).except(
            :tokenize, :tools, :template, :chat_template, :bos_token, :eos_token
          )
          tokenizer.apply_chat_template(request.messages, **template_options, tools: request.tools)
        else
          tokenizer.encode(request.prompt)
        end
        raise ArgumentError, "Prompt is empty" if prompt.empty?
        parser = ResponseParser.new(tokenizer, request, prompt)
        # Validate sampling before returning a streaming HTTP response.
        options = SampleUtils.generation_options(tokenizer, request.sampling.except(:seed))
        Enumerator.new do |output|
          @mutex.synchronize do
            seed = request.sampling[:seed]
            MLX::Core::Random.seed(seed) if seed
            cache, suffix = cached_prompt(model, model_path, prompt, options)
            tokens = prompt.dup
            Generate.stream_generate(model, tokenizer, suffix, **options, prompt_cache: cache,
                                     max_tokens: request.max_tokens, stop_words: request.stop).each do |response|
              tokens << response.token
              text, reasoning, calls, finish = parser.parse(response)
              probabilities = token_logprobs(response, tokenizer, request.top_logprobs) if request.logprobs
              output << Part.new(text: text, reasoning: reasoning, tool_calls: calls, finish_reason: finish,
                                 prompt_tokens: prompt.size, generation_tokens: response.generation_tokens,
                                 logprobs: probabilities, token: response.token)
            end
            @prompt_cache&.insert_cache(model_path, tokens, cache)
          end
        end
      end

      private

      def cached_prompt(model, key, tokens, options)
        # History-dependent logits processors need all prompt tokens.
        if @prompt_cache && options[:logits_processors].empty?
          cache, suffix = @prompt_cache.fetch_nearest_cache(key, tokens)
          if cache && suffix.empty? && Cache.can_trim_prompt_cache(cache)
            Cache.trim_prompt_cache(cache, 1)
            suffix = tokens.last(1)
          end
          return [cache, suffix] if cache && !suffix.empty?
        end
        [Cache.make_prompt_cache(model), tokens]
      end

      def token_logprobs(response, tokenizer, count)
        mx = MLX::Core
        probabilities, id = response.logprobs, response.token
        info = {"id" => id, "token" => tokenizer.id_to_token(id), "logprob" => probabilities[id].item}
        if count.positive?
          ids = mx.argsort(-probabilities)[0...[count, probabilities.size].min]
          values = mx.take(probabilities, ids, 0)
          info["top_logprobs"] = ids.to_a.zip(values.to_a).map do |index, value|
            {"id" => index, "token" => tokenizer.id_to_token(index), "logprob" => value}
          end
        end
        info
      end
    end
  end
end

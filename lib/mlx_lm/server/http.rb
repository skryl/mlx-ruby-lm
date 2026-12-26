# frozen_string_literal: true

module MlxLm
  module Server
    class APIHandler
      def initialize(response_generator: ResponseGenerator.new)
        @response_generator = response_generator
      end

      def parse_request(payload)
        CompletionRequest.from_hash(payload)
      end

      def handle_chat_completion(payload, model_path:)
        request = parse_request(payload)
        raise ArgumentError, "Expected chat messages" unless request.chat?

        handle_completion_request(request, model_path)
      end

      def handle_completion(payload, model_path:)
        request = parse_request(payload)
        raise ArgumentError, "Expected a text prompt" if request.chat?

        handle_completion_request(request, model_path)
      end

      private

      def handle_completion_request(request, model_path)
        return @response_generator.generate(request, model_path: model_path).to_hash unless request.stream

        stream = @response_generator.stream(request, model_path: model_path)
        metadata = {
          "model" => request.model || model_path, "created" => Time.now.to_i,
          "id" => (request.chat? ? "chatcmpl-" : "cmpl-") + SecureRandom.hex(12),
          "object" => request.chat? ? "chat.completion.chunk" : "text_completion"
        }
        Enumerator.new do |output|
          stream.each_with_index do |part, index|
            choice = {"index" => 0, "finish_reason" => part.finish_reason}
            if request.chat?
              delta = {"content" => part.text}
              delta["role"] = "assistant" if index.zero?
              delta["reasoning"] = part.reasoning unless part.reasoning.empty?
              delta["tool_calls"] = part.tool_calls unless part.tool_calls.empty?
              choice["delta"] = delta
            else
              choice["text"] = part.text
            end
            choice["logprobs"] = {"content" => [part.logprobs]} if part.logprobs
            output << "data: #{JSON.generate(metadata.merge('choices' => [choice]))}\n\n"
            next unless part.finish_reason && request.include_usage

            usage = {"prompt_tokens" => part.prompt_tokens, "completion_tokens" => part.generation_tokens,
                     "total_tokens" => part.prompt_tokens + part.generation_tokens}
            output << "data: #{JSON.generate(metadata.merge('choices' => [], 'usage' => usage))}\n\n"
          end
          output << "data: [DONE]\n\n"
        end
      end
    end

    module_function

    # Keep the model path under server control. The request's model name is a
    # response label and cannot select a file or trigger a Hub download.
    def build(model_path:, host: "127.0.0.1", port: 8080, load_options: {}, model_provider: nil,
              prompt_cache: MlxLm::LRUPromptCache.new, **server_options)
      require "webrick"

      provider = model_provider || ModelProvider.new(loader: ->(path) { LoadUtils.load(path, **load_options) })
      provider.load(model_path)
      handler = APIHandler.new(response_generator: ResponseGenerator.new(model_provider: provider, prompt_cache: prompt_cache))
      server = WEBrick::HTTPServer.new(Port: port, BindAddress: host, **server_options)
      server.mount_proc "/v1/models" do |request, response|
        raise WEBrick::HTTPStatus::MethodNotAllowed unless request.request_method == "GET"

        response["Content-Type"] = "application/json"
        response.body = ModelsListResponse.new(models: [model_path]).to_json
      end
      {"/v1/chat/completions" => :handle_chat_completion, "/v1/completions" => :handle_completion}.each do |path, method|
        server.mount_proc path do |request, response|
          raise WEBrick::HTTPStatus::MethodNotAllowed unless request.request_method == "POST"

          result = handler.public_send(method, JSON.parse(request.body.to_s), model_path: model_path)
          if result.is_a?(Enumerator)
            response["Content-Type"] = "text/event-stream"
            response["Cache-Control"] = "no-cache"
            response.chunked = true
            response.body = proc { |out| result.each { |chunk| out.write(chunk) } }
          else
            response["Content-Type"] = "application/json"
            response.body = JSON.generate(result)
          end
        rescue JSON::ParserError, ArgumentError, KeyError => error
          response.status = 400
          response["Content-Type"] = "application/json"
          response.body = JSON.generate("error" => {"message" => error.message, "type" => "invalid_request_error"})
        end
      end
      server
    end

    def start(**options)
      server = build(**options)
      previous = trap("INT") { server.shutdown }
      server.start
    ensure
      trap("INT", previous) if previous
    end
  end
end

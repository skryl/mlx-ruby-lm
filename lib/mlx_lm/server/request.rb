# frozen_string_literal: true

module MlxLm
  module Server
    class ChatCompletionRequest
      attr_reader :model, :messages, :prompt, :max_tokens, :temperature, :top_p, :stream, :stop,
                  :tools, :sampling, :template_options, :logprobs, :top_logprobs, :include_usage

      def self.from_hash(payload)
        raise ArgumentError, "Expected a JSON object" unless payload.is_a?(Hash)

        options = payload.transform_keys(&:to_s)
        sampling = {}
        (SampleUtils::SAMPLER_KEYS + SampleUtils::PROCESSOR_KEYS + [:seed]).each do |key|
          sampling[key] = options[key.to_s] unless options[key.to_s].nil?
        end
        new(
          model: options["model"], messages: options.fetch("messages", []), prompt: options["prompt"],
          max_tokens: options["max_completion_tokens"] || options["max_tokens"] || 256,
          temperature: options["temperature"] || options["temp"] || 0.0, top_p: options.fetch("top_p", 1.0),
          stream: options.fetch("stream", false), stop: options["stop"], tools: options["tools"],
          template_options: options.fetch("chat_template_kwargs", {}), sampling: sampling,
          logprobs: options.fetch("logprobs", false), top_logprobs: options.fetch("top_logprobs", 0),
          include_usage: options["stream_options"].is_a?(Hash) && options["stream_options"]["include_usage"]
        )
      end

      def initialize(model:, messages: [], prompt: nil, max_tokens: 256, temperature: 0.0, top_p: 1.0, stream: false,
                     stop: nil, tools: nil, template_options: {}, sampling: {}, logprobs: false, top_logprobs: 0,
                     include_usage: false)
        @model, @messages, @prompt, @max_tokens = model, messages, prompt, max_tokens
        @temperature, @top_p, @stream, @stop = temperature, top_p, stream, stop
        @sampling = sampling.merge(temp: temperature, top_p: top_p)
        @tools, @template_options, @include_usage = tools, template_options, include_usage
        @logprobs, @top_logprobs = logprobs, top_logprobs
        validate!
      end

      def chat? = @prompt.nil?

      private

      def validate!
        valid_input = chat? ? valid_messages? : @prompt.is_a?(String) && !@prompt.empty?
        raise ArgumentError, "Provide a non-empty prompt or an array of chat messages" unless valid_input
        unless @max_tokens.is_a?(Integer) && @max_tokens.positive?
          raise ArgumentError, "max_tokens must be a positive integer"
        end
        unless [true, false].include?(@stream) && [true, false].include?(@logprobs)
          raise ArgumentError, "stream and logprobs must be booleans"
        end
        unless @top_logprobs.is_a?(Integer) && @top_logprobs.between?(0, 20)
          raise ArgumentError, "top_logprobs must be between 0 and 20"
        end
        raise ArgumentError, "tools must be an array" unless @tools.nil? || @tools.is_a?(Array)
        raise ArgumentError, "chat_template_kwargs must be an object" unless @template_options.is_a?(Hash)
        raise ArgumentError, "stop must contain non-empty strings" unless Array(@stop).all? { |s| s.is_a?(String) && !s.empty? }

        @sampling.each do |key, value|
          if key == :logit_bias
            unless value.is_a?(Hash) && value.all? { |id, n| id.to_s.match?(/\A\d+\z/) && n.is_a?(Numeric) }
              raise ArgumentError, "logit_bias must map token IDs to numbers"
            end
          elsif key == :seed || key == :top_k || key == :min_tokens_to_keep || key.to_s.end_with?("_size")
            raise ArgumentError, "#{key} must be a non-negative integer" unless value.is_a?(Integer) && !value.negative?
          elsif !value.is_a?(Numeric) || !value.finite?
            raise ArgumentError, "#{key} must be a finite number"
          end
        end
      end

      def valid_messages?
        @messages.is_a?(Array) && !@messages.empty? && @messages.all? do |message|
          message.is_a?(Hash) && (message["role"] || message[:role]).is_a?(String)
        end
      end
    end

    class CompletionRequest < ChatCompletionRequest
    end
  end
end

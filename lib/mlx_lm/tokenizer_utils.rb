# frozen_string_literal: true

require "tokenizers"
require "json"
require "set"
require "fileutils"
require_relative "tool_parsers"

module MlxLm
  class TokenizerWrapper
    THINK_MARKERS = [%w[<think> </think>], %w[<longcat_think> </longcat_think>], %w[<|think:start|> <|think:end|>]].freeze
    MUSE_RESPONSE = {
      "initial_state" => "header",
      "transitions" => {
        "header" => [
          ["to=self<|message|>", "reasoning"], ["to=user<|message|>", "normal"],
          ["to=commentary<|message|>", "normal"], ["<atem:function_calls>", "tool"]
        ],
        "reasoning" => [["<|eom|>", "header"]],
        "normal" => [["<|eom|>", "header"], ["<|eot|>", "normal"]]
      }
    }.freeze

    attr_reader :tokenizer, :config, :eos_token_ids, :think_start, :think_end, :think_start_tokens,
                :think_end_tokens, :tool_call_start, :tool_call_end, :tool_call_start_tokens,
                :tool_call_end_tokens, :tool_parser_type, :tool_parser, :response_transitions,
                :response_initial_state, :structural_markers, :chat_template

    def initialize(path_or_tokenizer, eos_token: nil, eos_token_id: nil, eos_token_ids: nil, config: nil,
                   defaults: {}, detokenizer_class: nil, chat_template: nil, tool_parser: nil,
                   tool_call_start: nil, tool_call_end: nil, response_format: nil)
      @config = {}
      if path_or_tokenizer.is_a?(String) || path_or_tokenizer.respond_to?(:to_path)
        path = File.path(path_or_tokenizer)
        @tokenizer = Tokenizers::Tokenizer.from_file(File.join(path, "tokenizer.json"))
        tc = File.join(path, "tokenizer_config.json")
        @config = JSON.parse(File.read(tc)) if File.file?(tc)
        template_path = File.join(path, "chat_template.jinja")
        @config["chat_template"] ||= File.read(template_path) if File.file?(template_path)
      else
        @tokenizer = path_or_tokenizer
      end
      @config.merge!((config || {}).transform_keys(&:to_s))
      @config["eos_token"] = eos_token if eos_token
      @detokenizer_class = detokenizer_class || decoder_class
      ids = eos_token_ids || eos_token_id || @config["eos_token_ids"] || @config["eos_token_id"] || defaults["eos_token_ids"]
      @eos_token_ids = Array(ids).compact.map { |id| Integer(id) }.to_set
      token_id = token_to_id(self.eos_token) if self.eos_token
      @eos_token_ids << token_id if token_id
      @eos_token_ids << @tokenizer.eos_token_id if @tokenizer.respond_to?(:eos_token_id) && @tokenizer.eos_token_id

      setup_thinking
      @chat_template = chat_template || @config["chat_template"]
      @template_type = @config.fetch("chat_template_type", defaults["chat_template_type"])
      @tool_parser_type = @config.fetch("tool_parser_type", defaults["tool_parser_type"])
      @tool_parser_type ||= ToolParsers.infer(@chat_template, self)
      if @tool_parser_type
        markers = ToolParsers::MARKERS.fetch(@tool_parser_type) do
          raise ArgumentError, "Unknown tool parser #{@tool_parser_type}"
        end
        @config["tool_parser_type"] = @tool_parser_type
        tool_call_start ||= markers.first
        tool_call_end ||= markers.last
        tool_parser ||= ->(text, tools = nil) { ToolParsers.parse(@tool_parser_type, text, tools) }
      end
      @tool_parser, @tool_call_start, @tool_call_end = tool_parser, tool_call_start, tool_call_end
      @tool_call_start_tokens = marker_tokens(tool_call_start)
      @tool_call_end_tokens = marker_tokens(tool_call_end)
      response_format ||= @config["response_format"]
      response_format ||= MUSE_RESPONSE if @template_type == "muse_spark"
      @response_initial_state = response_format&.fetch("initial_state", nil)
      @response_transitions = response_format&.fetch("transitions", {}) || {}
    end

    def encode(text, add_special_tokens: true)
      output = @tokenizer.encode(text, add_special_tokens: add_special_tokens)
      output.respond_to?(:ids) ? output.ids : output
    end

    def decode(ids, skip_special_tokens: false)
      @tokenizer.decode(ids, skip_special_tokens: skip_special_tokens)
    end

    def encode_batch(texts, **kwargs) = texts.map { |text| encode(text, **kwargs) }
    def batch_decode(sequences, **kwargs) = sequences.map { |ids| decode(ids, **kwargs) }
    def eos_token = token_content("eos_token")
    def eos_token_id = @eos_token_ids.first
    def bos_token = token_content("bos_token")
    def bos_token_id = @config["bos_token_id"] || (bos_token && token_to_id(bos_token))
    def vocab_size = @tokenizer.vocab_size
    alias size vocab_size
    alias length vocab_size
    def id_to_token(id) = @tokenizer.id_to_token(id)
    def token_to_id(token)
      @tokenizer.token_to_id(token) if @tokenizer.respond_to?(:token_to_id)
    end

    def eos_token_ids=(ids)
      @eos_token_ids = Array(ids).map { |id| Integer(id) }.to_set
    end

    def add_eos_token(token)
      id = Integer(token, exception: false) || token_to_id(token.to_s)
      raise ArgumentError, "Unknown EOS token #{token.inspect}" unless id

      @eos_token_ids << id
    end

    def detokenizer = @detokenizer_class.new(self)
    def has_chat_template = !@chat_template.nil? || !@template_type.nil? || @tokenizer.respond_to?(:apply_chat_template)
    def has_thinking = !@think_start.nil?
    def has_tool_calling = !@tool_call_start.nil?
    def think_start_id = single_token(@think_start_tokens)
    def think_end_id = single_token(@think_end_tokens)
    def find_think_start(tokens, start = nil, finish = nil) = find(tokens, @think_start_tokens, start, finish)
    def find_think_end(tokens, start = nil, finish = nil) = find(tokens, @think_end_tokens, start, finish)
    def rfind_think_start(tokens, start = nil, finish = nil) = find(tokens, @think_start_tokens, start, finish, true)
    def rfind_think_end(tokens, start = nil, finish = nil) = find(tokens, @think_end_tokens, start, finish, true)

    def xtml?
      %w[<|open|> <|close|> <|sep|> <|end_of_msg|>].all? { |marker| token_to_id(marker) }
    end

    def apply_chat_template(messages, tokenize: true, add_generation_prompt: true, **options)
      if @tokenizer.respond_to?(:apply_chat_template) && !@chat_template.respond_to?(:call)
        return @tokenizer.apply_chat_template(messages, tokenize: tokenize,
                                               add_generation_prompt: add_generation_prompt, **options)
      end
      text = if @chat_template.respond_to?(:call)
        @chat_template.call(messages, add_generation_prompt: add_generation_prompt, **options)
      else
        ChatTemplate.apply(messages, template: @template_type || :default, chat_template: @chat_template,
                           bos_token: bos_token, eos_token: eos_token, add_generation_prompt: add_generation_prompt,
                           **options)
      end
      tokenize ? encode(text, add_special_tokens: false) : text
    end

    def save_pretrained(path)
      FileUtils.mkdir_p(path)
      @tokenizer.save(File.join(path, "tokenizer.json"))
      config = @config.merge("eos_token_ids" => @eos_token_ids.to_a)
      config["chat_template_type"] ||= @template_type if @template_type
      File.write(File.join(path, "tokenizer_config.json"), JSON.pretty_generate(config) + "\n")
    end

    private

    def decoder_class
      decoder = @tokenizer.decoder if @tokenizer.respond_to?(:decoder)
      case decoder.class.name
      when "Tokenizers::Decoders::ByteLevel" then BPEStreamingDetokenizer
      when "Tokenizers::Decoders::Metaspace" then SPMStreamingDetokenizer
      else NaiveStreamingDetokenizer
      end
    end

    def setup_thinking
      @think_start, @think_end = THINK_MARKERS.find { |pair| pair.all? { |item| token_to_id(item) } }
      if !@think_start && token_to_id("<|channel>") && token_to_id("<channel|>")
        @think_start, @think_end = "<|channel>thought", "<channel|>"
      end
      @structural_markers = []
      if xtml?
        @think_start ||= "<|open|>think<|sep|>"
        @think_end ||= "<|close|>think<|sep|>"
        @structural_markers = %w[<|open|>response<|sep|> <|close|>response<|sep|> <|close|>message<|sep|>]
      end
      @think_start_tokens, @think_end_tokens = marker_tokens(@think_start), marker_tokens(@think_end)
    end

    def marker_tokens(marker)
      return nil unless marker
      return [] if marker.empty?

      id = token_to_id(marker)
      id ? [id] : encode(marker, add_special_tokens: false)
    end

    def token_content(key)
      token = @config[key]
      token.is_a?(Hash) ? token["content"] : token
    end

    def single_token(ids)
      return nil unless ids
      raise ArgumentError, "Thinking marker spans multiple tokens" unless ids.length == 1

      ids.first
    end

    def find(tokens, marker, start, finish, reverse = false)
      return -1 unless marker && !marker.empty?

      tokens = tokens.to_a
      positions = ([start || 0, 0].max..([finish || tokens.size, tokens.size].min - marker.length))
      positions = positions.reverse_each if reverse
      positions.find { |index| tokens[index, marker.length] == marker } || -1
    end
  end

  # The generic decoder re-decodes the current line only. Hold partial UTF-8
  # characters until a subsequent token completes the character.
  class StreamingDetokenizer
    attr_reader :last_segment, :tokens, :text

    def initialize(tokenizer_wrapper)
      @tokenizer = tokenizer_wrapper
      reset
    end

    def add_token(token_id)
      @tokens << token_id
      @pending << token_id
      decoded = @tokenizer.decode(@pending).sub(/\uFFFD+\z/, "")
      update_line(decoded)
    end

    def finalize
      decoded = @pending.empty? ? "" : @tokenizer.decode(@pending)
      update_line(decoded, final: true)
    end

    def reset
      @tokens, @pending, @text, @last_segment, @line_length = [], [], +"", "", 0
    end

    private

    def update_line(decoded, final: false)
      segment = decoded[@line_length..] || ""
      if final || decoded.end_with?("\n")
        @pending.clear
        @line_length = 0
      else
        @line_length = decoded.length
      end
      emit(segment)
    end

    def emit(segment)
      @text << segment
      @last_segment = segment
    end
  end

  class NaiveStreamingDetokenizer < StreamingDetokenizer
  end

  class SPMStreamingDetokenizer < StreamingDetokenizer
    def initialize(tokenizer, trim_space: true)
      @trim_space = trim_space
      super(tokenizer)
    end

    def reset
      super
      @bytes = +"".b
    end

    def add_token(token)
      @tokens << token
      piece = @tokenizer.id_to_token(token)
      @bytes << token_bytes(piece)
      flush
    end

    def finalize = flush(force: true)

    private

    def token_bytes(piece)
      if (match = /\A<0x([a-fA-F0-9]{2})>\z/.match(piece))
        [match[1].hex].pack("C")
      else
        piece.tr("▁", " ").b
      end
    end

    def flush(force: false)
      text = @bytes.dup.force_encoding(Encoding::UTF_8)
      return emit("") unless force || text.valid_encoding?

      text = text.delete_prefix(" ") if @text.empty? && @trim_space
      @bytes.clear
      emit(text.scrub)
    end
  end

  class BPEStreamingDetokenizer < SPMStreamingDetokenizer
    # Invert the byte-to-Unicode map used by GPT-2 byte-level tokenizers.
    visible = [*(33..126), *(161..172), *(174..255)]
    skipped = (0..255).to_a - visible
    BYTE_DECODER = visible.to_h { |code| [code, code] }
      .merge(skipped.each_with_index.to_h { |byte, index| [index + 256, byte] }).freeze

    def initialize(tokenizer, trim_space: false)
      super
    end

    private

    def token_bytes(piece)
      bytes = +"".b
      piece.each_codepoint do |point|
        byte = BYTE_DECODER[point]
        bytes << (byte || point.chr(Encoding::UTF_8).b)
      end
      bytes
    end
  end

  class NewlineTokenizer
    def initialize(separator: "\n")
      @separator = separator
    end

    def encode(text) = text.to_s.split(@separator, -1)
    def decode(chunks) = Array(chunks).join(@separator)
  end

  def self.no_bos_or_eos(sequence, bos, eos)
    ids = sequence.dup
    ids.shift if ids.first == bos
    ids.pop if ids.last == eos
    ids
  end
end

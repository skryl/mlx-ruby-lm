# frozen_string_literal: true

require "json"
require "strscan"

module MlxLm
  module ToolParsers
    MARKERS = {
      "function_gemma" => ["<start_function_call>", "<end_function_call>"],
      "gemma4" => ["<|tool_call>", "<tool_call|>"],
      "glm47" => ["<tool_call>", "</tool_call>"],
      "json_tools" => ["<tool_call>", "</tool_call>"],
      "kimi_k2" => ["<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"],
      "kimi_k3" => ["<|open|>tools<|sep|>", "<|close|>tools<|sep|>"],
      "laguna" => ["<tool_call>", "</tool_call>"],
      "longcat" => ["<longcat_tool_call>", "</longcat_tool_call>"],
      "minicpm5" => ["<function name=", "</function>"],
      "minimax_m2" => ["<minimax:tool_call>", "</minimax:tool_call>"],
      "mistral" => ["[TOOL_CALLS]", ""],
      "muse_spark" => ["<atem:function_calls>", "</atem:function_calls>"],
      "pythonic" => ["<|tool_call_start|>", "<|tool_call_end|>"],
      "qwen3_coder" => ["<tool_call>", "</tool_call>"],
    }.freeze

    # Literal grammar for nested arrays, objects, Gemma delimiters and
    # Python-style keyword arguments. It never runs generated code.
    class Literals
      def initialize(text)
        @input = StringScanner.new(text)
      end

      def value(depth = 0)
        raise ArgumentError, "Tool arguments too deeply nested" if depth > 64
        @input.skip(/\s*/)
        if consume(/\{/)
          pairs(/\}/, /:/, depth + 1)
        elsif consume(/\[/)
          list(/\]/) { value(depth + 1) }
        elsif (literal = consume(/"(?:[^"\\]|\\.)*"/m))
          JSON.parse(literal)
        elsif (literal = consume(/'(?:[^'\\]|\\.)*'/m))
          body = literal[1...-1].gsub(/\\'/, "'").gsub(/(?<!\\)"/, '\\"')
          JSON.parse('"' + body + '"')
        elsif (marker = consume(/<escape>|<\|"\|>/))
          chunk = @input.scan_until(/#{Regexp.escape(marker)}/) || raise(ArgumentError, "Unterminated string")
          chunk.delete_suffix(marker)
        elsif (literal = consume(/-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/))
          JSON.parse(literal)
        elsif consume(/(?:true|True)\b/)
          true
        elsif consume(/(?:false|False)\b/)
          false
        elsif consume(/(?:null|None)\b/)
          nil
        else
          raise ArgumentError, "Invalid literal in tool arguments"
        end
      end

      def complete_value
        result = value
        raise ArgumentError, "Trailing data in tool arguments" unless finished?
        result
      end

      def pythonic
        expect(/\[/)
        calls = list(/\]/) do
          name = expect(/[A-Za-z_][\w.]*/)
          expect(/\(/)
          {"name" => name, "arguments" => pairs(/\)/, /=/, 1)}
        end
        raise ArgumentError, "Unexpected data following tool calls" unless finished?
        calls
      end

      def headers(pattern)
        calls = []
        while @input.scan_until(pattern)
          name = @input[1]
          args = value
          raise ArgumentError, "Expected object arguments" unless args.is_a?(Hash)
          calls << {"name" => name, "arguments" => args}
        end
        calls
      end

      private

      def consume(pattern)
        @input.skip(/\s*/)
        @input.scan(pattern)
      end

      def expect(pattern)
        consume(pattern) || raise(ArgumentError, "Unexpected token in tool call")
      end

      def finished?
        @input.skip(/\s*/)
        @input.eos?
      end

      def list(ending)
        values = []
        until consume(ending)
          values << yield
          break if consume(ending)
          expect(/,/)
        end
        values
      end

      def pairs(ending, separator, depth)
        list(ending) do
          key = consume(/[\w.-]+/) || value(depth)
          raise ArgumentError, "Expected a string key" unless key.is_a?(String)
          expect(separator)
          [key, value(depth)]
        end.to_h
      end
    end
    private_constant :Literals

    module_function

    def infer(template, tokenizer)
      text = template.to_s
      return "minimax_m2" if text.include?("<minimax:tool_call>")
      return "gemma4" if text.include?("<|tool_call>") && text.include?("<tool_call|>")
      return "function_gemma" if text.include?("<start_function_call>")
      return "longcat" if text.include?("<longcat_tool_call>")
      return "glm47" if text.include?("<arg_key>")
      return "pythonic" if text.include?("<|tool_list_start|>") || text.include?("<|tool_call_start|>")
      return "qwen3_coder" if text.match?(/<tool_call>(?:\s|\\n)*<function=/)
      return "kimi_k2" if text.include?("<|tool_calls_section_begin|>")
      return "minicpm5" if text.include?('<function name="') && text.include?('<param name="')
      return "mistral" if text.include?("[TOOL_CALLS]")
      return "muse_spark" if text.include?("<atem:function_calls>")
      return "json_tools" if text.include?("<tool_call>") && text.include?("tool_call.name")
      return "kimi_k3" if tokenizer.xtml?
      return "pythonic" if MARKERS.fetch("pythonic").all? { |token| tokenizer.token_to_id(token) }

      nil
    end

    def parse(type, text, tools = nil)
      type = type.to_s
      left, right = MARKERS.fetch(type) { raise ArgumentError, "Unknown tool parser #{type}" }
      text = text.strip.delete_prefix(left).delete_suffix(right).strip
      calls = case type
      when "json_tools" then return JSON.parse(text)
      when "gemma4", "function_gemma" then Literals.new(text).headers(/call:([\w-]+)\s*/)
      when "pythonic" then Literals.new(text).pythonic
      when "mistral" then mistral(text)
      when "kimi_k2" then return kimi_k2(text)
      when "kimi_k3" then return kimi_k3(text)
      when "glm47", "laguna", "longcat" then return key_values(text, tools)
      when "qwen3_coder" then return qwen_coder(text, tools)
      when "muse_spark", "minimax_m2", "minicpm5" then xml_calls(type, text, tools)
      end
      raise ArgumentError, "No function provided" if calls.empty?

      calls.size == 1 ? calls.first : calls
    rescue JSON::ParserError => error
      raise ArgumentError, "Invalid tool arguments: #{error.message}"
    end

    def deserialize(value)
      Literals.new(value).complete_value
    rescue ArgumentError, JSON::ParserError
      value
    end

    def schema(tools, name)
      functions = Array(tools).filter_map { |item| item["function"] || item[:function] }
      target = functions.find { |function| (function["name"] || function[:name]) == name }
      return {} unless target

      params = target["parameters"] || target[:parameters] || {}
      params["properties"] || params[:properties] || {}
    end

    def convert(value, property, qwen: false)
      return nil if value.downcase == "null"
      return value if property.nil? && qwen

      property ||= {}
      type = property["type"] || property[:type]
      if type.nil? && (choices = property["anyOf"] || property["oneOf"])
        type = choices.filter_map { |entry| entry["type"] }
      end
      type = Array(type).find { |t| t != "null" }.to_s.downcase
      case type
      when "str", "string", "text", "char", "enum", "varchar" then value
      when /\A(?:u?int|long|short|unsigned)/
        number = Float(value)
        raise ArgumentError, "Invalid integer literal" if number.to_i != number
        number.to_i
      when /\A(?:num|float)/ then Float(value)
      when "boolean", "bool", "binary" then value.downcase == "true"
      else
        result = deserialize(value)
        return value if qwen && type.empty? && !result.is_a?(Hash) && !result.is_a?(Array)
        result
      end
    end

    def key_values(text, tools)
      return JSON.parse(text) if text.start_with?("{")

      text = text.gsub("<longcat_arg_", "<arg_").gsub("</longcat_arg_", "</arg_")
      name, body = text.split(/(?=<arg_key>)/, 2)
      if body.nil?
        name, rest = text.split(/\s+/, 2)
        args = rest ? deserialize(rest) : {}
        args = {"raw" => rest} unless args.is_a?(Hash)
      else
        name = name.strip
        props = schema(tools, name)
        args = body.scan(%r{<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>}m).to_h do |key, raw|
          key = key.strip
          property = props[key] || props[key.to_sym]
          [key, convert(raw.strip, property)]
        end
      end
      {"name" => name, "arguments" => args}
    end

    def mistral(text)
      return Literals.new(text).headers(/([\w-]+)\s*\[ARGS\]\s*/) unless text.start_with?("[")

      JSON.parse(text).map do |entry|
        raise ArgumentError, "Missing tool name" unless entry.is_a?(Hash) && entry["name"].is_a?(String)

        arguments = entry.fetch("arguments", {})
        arguments = JSON.parse(arguments) if arguments.is_a?(String)
        raise ArgumentError, "Expected argument object" unless arguments.is_a?(Hash)
        entry.slice("id", "name").merge("arguments" => arguments)
      end
    end

    def kimi_k2(text)
      parts = text.scan(/<\|tool_call_begin\|>(.*?)<\|tool_call_end\|>/m).flatten
      (parts.empty? ? [text] : parts).map do |call|
        match = /\A\s*((?:functions\.)?(.+?):\d+)\s*<\|tool_call_argument_begin\|>(.*)\z/m.match(call)
        raise ArgumentError, "Missing Kimi tool call" unless match

        {"id" => match[1], "name" => match[2], "arguments" => deserialize(match[3].strip)}
      end
    end

    def attributes(text)
      text.scan(/(\w+)="([^"]*)"/).to_h.transform_values { |item| item.gsub("&quot;", '"').gsub("&amp;", "&") }
    end

    def kimi_k3(text)
      calls = text.scan(/<\|open\|>call(.*?)<\|sep\|>(.*?)<\|close\|>call<\|sep\|>/m).filter_map do |attrs, body|
        name = attributes(attrs).fetch("tool")
        raw = body[/<\|open\|>json.*?<\|sep\|>(.*?)<\|close\|>json<\|sep\|>/m, 1]
        arguments = if raw
          JSON.parse(raw)
        else
          body.scan(/<\|open\|>argument(.*?)<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>/m).to_h do |tags, value|
            params = attributes(tags)
            [params.fetch("key"), params.fetch("type", "string") == "string" ? value : deserialize(value)]
          end
        end
        {"name" => name, "arguments" => arguments} if arguments.is_a?(Hash) && !name.empty?
      rescue JSON::ParserError, KeyError
        nil
      end
      raise ArgumentError, "No Kimi tool call found" if calls.empty?

      calls
    end

    def qwen_coder(text, tools)
      name = text[/<function=\s*([^\s<>]+)/, 1]
      raise ArgumentError, "Missing function name" unless name

      props = schema(tools, name)
      args = text.scan(%r{<parameter=\s*([^\s<>]+)>?(.*?)</parameter>}m).to_h do |key, raw|
        value = raw.delete_prefix("\n").delete_suffix("\n")
        [key, convert(value, props[key] || props[key.to_sym], qwen: true)]
      end
      {"name" => name, "arguments" => args}
    end

    def xml_calls(type, text, tools)
      fn, param = case type
      when "minicpm5" then ["function", "param"]
      when "muse_spark" then ["atem:invoke", "atem:parameter"]
      else ["invoke", "parameter"]
      end
      text = "<function name=#{text}" if type == "minicpm5" && !text.start_with?("<function")
      # Ignore closing tags inside parameter values by scanning whole
      # parameters before considering the next invocation boundary.
      names = /(?:\s+)name\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]+))/
      start_tag = /<#{fn}\b[^>]*>/
      param_tag = %r{<#{param}\b([^>]*)>(.*?)</#{param}>}m
      scanner = StringScanner.new(text)
      calls = []
      while scanner.scan_until(start_tag)
        begin_tag = scanner.matched
        name = names.match(begin_tag)&.captures&.compact&.first
        next unless name

        properties = schema(tools, name)
        arguments = {}
        while scanner.scan_until(%r{(?=<#{param}\b|</#{fn}>)}m)
          break if scanner.scan(%r{</#{fn}>})
          break unless scanner.scan(param_tag)
          key = names.match(scanner[1])&.captures&.compact&.first
          next unless key

          raw = scanner[2]
          value = raw[/\A\s*<!\[CDATA\[(.*?)\]\]>\s*\z/m, 1] || raw.strip
          arguments[key] = type == "muse_spark" ? deserialize(value) : convert(value, properties[key] || properties[key.to_sym])
        end
        calls << {"name" => name, "arguments" => arguments}
      end
      calls
    end
  end
end

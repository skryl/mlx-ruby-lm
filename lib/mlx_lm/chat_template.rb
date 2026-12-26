# frozen_string_literal: true

require "open3"
require "json"

module MlxLm
  module ChatTemplate
    module_function

    def apply(messages, template: :default, chat_template: nil, add_generation_prompt: true,
              continue_final_message: false, **options)
      if add_generation_prompt && continue_final_message
        raise ArgumentError, "Cannot continue a message and start another one"
      end

      messages = messages.map { |message| message.transform_keys(&:to_s) }
      if template.to_s == "deepseek_v32"
        return deepseek(messages, add_generation_prompt: add_generation_prompt,
                        continue_final_message: continue_final_message, **options)
      end
      if chat_template && !chat_template.empty?
        return render_jinja(chat_template, messages, add_generation_prompt: add_generation_prompt,
                            continue_final_message: continue_final_message, **options)
      end
      if template.to_s == "muse_spark"
        return muse_spark(messages, add_generation_prompt: add_generation_prompt, **options)
      end
      apply_default(messages, add_generation_prompt: add_generation_prompt,
                    continue_final_message: continue_final_message)
    end

    def apply_default(messages, add_generation_prompt: true, continue_final_message: false)
      parts = messages.map do |message|
        role = message["role"] || message[:role]
        content = message["content"] || message[:content]
        "<|im_start|>#{role}\n#{content}<|im_end|>"
      end
      parts.last&.delete_suffix!("<|im_end|>") if continue_final_message
      parts << "<|im_start|>assistant" if add_generation_prompt
      parts.join("\n")
    end

    def apply_chatml(messages, **options) = apply_default(messages, **options)

    def deepseek(messages, add_generation_prompt:, continue_final_message:, enable_thinking: true,
                 thinking_mode: nil, context: [], add_default_bos_token: true, tools: nil, **_)
      thinking = thinking_mode ? thinking_mode == "thinking" : enable_thinking
      full = context + messages
      latest = full.rindex { |message| %w[user developer].include?(message["role"]) } || -1
      prompt = +(add_default_bos_token && context.empty? ? "<｜begin▁of▁sentence｜>" : "")
      messages.each_with_index do |message, i|
        idx = context.length + i
        content = message["content"].to_s
        marker = thinking && idx >= latest ? "<think>" : "</think>"
        case message.fetch("role")
        when "system", "developer"
          schemas = tools || message["tools"]
          extra = +""
          if schemas && !schemas.empty?
            specs = schemas.map { |tool| JSON.generate(tool["function"] || tool[:function] || tool) }
            extra << "\n\n## Tools\n\n<functions>\n#{specs.join("\n")}\n</functions>"
          end
          if message["response_format"]
            extra << "\n\n## Response Format\n\n#{JSON.generate(message['response_format'])}"
          end
          if message["role"] == "developer"
            prompt << "<｜User｜>#{extra}\n\n# The user's message is: #{content}<｜Assistant｜>#{marker}"
          else
            prompt << content << extra
          end
        when "user"
          prompt << "<｜User｜>#{content}<｜Assistant｜>#{marker}"
        when "assistant"
          if thinking && idx > latest
            prompt << message["reasoning_content"].to_s << "</think>"
          end
          prompt << content
          if (calls = message["tool_calls"]) && !calls.empty?
            prompt << "\n\n<｜DSML｜function_calls>\n"
            prompt << calls.map { |call| dsml_invoke(call) }.join("\n")
            prompt << "\n</｜DSML｜function_calls>"
          end
          prompt << "<｜end▁of▁sentence｜>"
        when "tool"
          prompt << "\n\n<function_results>" if idx.zero? || full[idx - 1]["role"] != "tool"
          prompt << "\n<result>#{content}</result>"
          prompt << "\n</function_results>\n\n#{marker}" if full[idx + 1]&.fetch("role", nil) != "tool"
        else
          raise ArgumentError, "Unsupported chat role #{message['role'].inspect}"
        end
      end
      prompt.delete_suffix!("<｜Assistant｜><think>") unless add_generation_prompt
      prompt.delete_suffix!("<｜end▁of▁sentence｜>") if continue_final_message
      prompt
    end

    def dsml_invoke(call)
      function = (call["function"] || call[:function]).transform_keys(&:to_s)
      args = function.fetch("arguments")
      args = JSON.parse(args) if args.is_a?(String)
      entries = args.map do |key, value|
        string = value.is_a?(String)
        %(<｜DSML｜parameter name="#{key}" string="#{string}">#{string ? value : JSON.generate(value)}</｜DSML｜parameter>)
      end
      %(<｜DSML｜invoke name="#{function.fetch('name')}">\n#{entries.join("\n")}\n</｜DSML｜invoke>)
    end

    def muse_spark(messages, add_generation_prompt:, bos_token: nil, **_)
      text = messages.map do |message|
        role = message.fetch("role")
        target = role == "assistant" ? "user" : "assistant"
        "<|start|>#{role} to=#{target}<|message|>#{message['content']}<|eot|>"
      end.join
      text << "<|start|>assistant" if add_generation_prompt
      bos_token.to_s + text
    end

    # External checkpoint templates are Jinja programs. Use an isolated,
    # immutable sandbox when this optional renderer is needed. No checkpoint
    # Python module or custom tokenizer code is imported.
    JINJA_RENDERER = <<~'PY'
      import datetime, json, sys
      from jinja2.sandbox import ImmutableSandboxedEnvironment
      def fail(message):
          raise ValueError(message)
      data = json.load(sys.stdin)
      env = ImmutableSandboxedEnvironment(
          trim_blocks=True, lstrip_blocks=True,
          extensions=["jinja2.ext.loopcontrols"])
      env.filters["tojson"] = lambda value, **opts: json.dumps(value, **{"ensure_ascii": False, **opts})
      env.globals.update(raise_exception=fail, strftime_now=lambda fmt: datetime.datetime.now().strftime(fmt))
      template = data.pop("template").replace("{% generation %}", "").replace("{% endgeneration %}", "")
      sys.stdout.write(env.from_string(template).render(**data))
    PY

    def render_jinja(template, messages, add_generation_prompt:, continue_final_message:, **options)
      if template.is_a?(Array)
        template = template.to_h { |item| [item.fetch("name"), item.fetch("template")] }
      end
      if template.is_a?(Hash)
        key = options[:tools] && template.key?("tool_use") ? "tool_use" : "default"
        template = template.fetch(key)
      end
      data = options.merge(template: template, messages: messages, add_generation_prompt: add_generation_prompt)
      data[:bos_token] ||= ""
      data[:eos_token] ||= ""
      out, err, status = Open3.capture3("python3", "-I", "-c", JINJA_RENDERER, stdin_data: JSON.generate(data))
      raise ArgumentError, "Chat template rendering failed: #{err.lines.last&.strip}" unless status.success?

      if continue_final_message && (last = messages.last&.fetch("content", nil))
        index = out.rindex(last)
        out = out[0...(index + last.size)] if index
      end
      out
    rescue Errno::ENOENT
      raise LoadError, "Checkpoint Jinja templates require Python 3 with Jinja2 or a Ruby chat_template callable"
    end
  end
end

# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class Tokenizer032Test < Minitest::Test
  include ParityTestHelpers

  Parsers = MlxLm::ToolParsers

  def test_all_tool_parser_formats_match_the_reference
    tools = [{"function" => {"name" => "f", "parameters" => {"properties" => {
      "x" => {"type" => "integer"}, "city" => {"type" => "string"}
    }}}}]
    examples = {
      "function_gemma" => "call:f{x:7,city:<escape>Tokyo<escape>}",
      "gemma4" => 'call:f{x:7,city:<|"|>Tokyo<|"|>,nested:{vals:[1,2]}}',
      "glm47" => "f<arg_key>x</arg_key><arg_value>7</arg_value>",
      "json_tools" => '{"name":"f","arguments":{"x":7}}',
      "kimi_k2" => 'functions.f:0<|tool_call_argument_begin|>{"x":7}',
      "kimi_k3" => '<|open|>call tool="f" index="1"<|sep|><|open|>argument key="x" type="integer"<|sep|>7<|close|>argument<|sep|><|close|>call<|sep|>',
      "laguna" => "f<arg_key>city</arg_key><arg_value>007</arg_value>",
      "longcat" => "f<longcat_arg_key>x</longcat_arg_key><longcat_arg_value>7</longcat_arg_value>",
      "minicpm5" => '<function name="f"><param name="x">7</param><param name="city"><![CDATA[Tokyo]]></param></function>',
      "minimax_m2" => '<invoke name="f"><parameter name="x">7</parameter></invoke>',
      "mistral" => 'f[ARGS]{"x":7}f[ARGS]{"x":8}',
      "muse_spark" => '<atem:invoke name="f"><atem:parameter name="x">7</atem:parameter><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke>',
      "pythonic" => "[f(x=7, city='New York, NY'), f(x=8, args=[{'bool': True}])]",
      "qwen3_coder" => "<function=f>\n<parameter=x>\n7\n</parameter>\n</function>"
    }
    assert_equal Parsers::MARKERS.keys.sort, examples.keys.sort
    expected = python_eval(<<~PY)
      import json, importlib
      tools = json.loads(#{tools.to_json.to_json})
      examples = json.loads(#{examples.to_json.to_json})
      result = {name: importlib.import_module("mlx_lm.tool_parsers."+name).parse_tool_call(text, tools)
                for name, text in examples.items()}
      print(json.dumps(result))
    PY
    examples.each { |name, text| assert_equal expected[name], Parsers.parse(name, text, tools), name }
    assert_raises(ArgumentError) { Parsers.parse("pythonic", "[f(x=arbitrary())]") }
    assert_raises(ArgumentError) { Parsers.parse("kimi_k3", "nonsense") }
    assert_raises(ArgumentError) { Parsers.parse("mistral", "f[ARGS]{") }
  end

  def test_checkpoint_overrides_special_tokens_and_independent_detokenizers
    tokenizer = MlxLm::LoadUtils.load_tokenizer(File.join(fixtures_dir, "gpt2_tokenizer"),
                                               {eos_token: {"content" => "<|endoftext|>"}, tool_parser_type: "gemma4"},
                                               eos_token_ids: 5)
    assert_includes tokenizer.eos_token_ids, 5
    assert_includes tokenizer.eos_token_ids, 50_256
    tokenizer.add_eos_token("6")
    assert_includes tokenizer.eos_token_ids, 6
    assert_raises(ArgumentError) { tokenizer.add_eos_token("<invalid_eos_token>") }
    assert_equal "<|tool_call>", tokenizer.tool_call_start
    assert tokenizer.has_tool_calling
    assert_equal "f", tokenizer.tool_parser.call("call:f{}")["name"]
    refute_same tokenizer.detokenizer, tokenizer.detokenizer
    text = " Hello 👋世界\nok!"
    decoder = tokenizer.detokenizer
    segments = tokenizer.encode(text).map { |id| decoder.add_token(id) }
    assert_equal text, segments.join + decoder.finalize
    assert_equal text, decoder.text
    refute_includes segments.join, "\uFFFD"

    Dir.mktmpdir do |dir|
      tokenizer.save_pretrained(dir)
      restored = MlxLm::LoadUtils.load_tokenizer(dir)
      assert_equal tokenizer.eos_token_ids, restored.eos_token_ids
      assert_equal tokenizer.tool_parser_type, restored.tool_parser_type
      assert_equal text, restored.decode(restored.encode(text))
    end
    assert_equal [1, 2], MlxLm.no_bos_or_eos([0, 1, 2, 3], 0, 3)
  end

  def test_partial_sentencepiece_bytes_and_thinking_search
    raw = Tokenizers::Tokenizer.from_file(File.join(fixtures_dir, "gpt2_tokenizer", "tokenizer.json"))
    raw.add_special_tokens(%w[<think> </think> <0xE2> <0x82> <0xAC> ▁hi])
    wrapper = MlxLm::TokenizerWrapper.new(raw)
    assert wrapper.has_thinking
    ids = [1, wrapper.think_start_id, wrapper.think_end_id, wrapper.think_start_id, wrapper.think_end_id]
    assert_equal 1, wrapper.find_think_start(ids)
    assert_equal 3, wrapper.rfind_think_start(ids)
    assert_equal 2, wrapper.find_think_end(ids)
    assert_equal 4, wrapper.rfind_think_end(ids)
    assert_equal(-1, wrapper.find_think_start(ids, 4))
    decoder = MlxLm::SPMStreamingDetokenizer.new(wrapper)
    pieces = %w[▁hi <0xE2> <0x82> <0xAC>].map { |piece| decoder.add_token(raw.token_to_id(piece)) }
    assert_equal ["hi", "", "", "€"], pieces
    assert_equal "hi€", decoder.text
  end

  def test_chat_and_response_state_templates
    messages = [{role: "system", content: "system"}, {role: "user", content: "hello"}]
    template = "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    tokenizer = MlxLm::TokenizerWrapper.new(File.join(fixtures_dir, "gpt2_tokenizer"), chat_template: template)
    assert_equal "system:system;user:hello;assistant", tokenizer.apply_chat_template(messages, tokenize: false)
    assert_equal "system:system;user:hello;", tokenizer.decode(tokenizer.apply_chat_template(messages, add_generation_prompt: false))
    assert_equal "<｜begin▁of▁sentence｜>system<｜User｜>hello<｜Assistant｜><think>",
                 MlxLm::ChatTemplate.apply(messages, template: "deepseek_v32")

    Dir.mktmpdir do |dir|
      FileUtils.cp(File.join(fixtures_dir, "gpt2_tokenizer", "tokenizer.json"), dir)
      File.write(File.join(dir, "config.json"), JSON.generate("model_type" => "muse_spark"))
      muse = MlxLm::LoadUtils.load_tokenizer(dir)
      assert_equal "muse_spark", muse.tool_parser_type
      assert_includes muse.eos_token_ids, 200_001
      assert_equal "header", muse.response_initial_state
      machine = MlxLm::Generate.make_text_state_machine(muse)
      state = machine.make_state(initial: muse.response_initial_state)
      _, parts = MlxLm::TextStateMachine.split(state, "to=self<|message|>note<|eom|>to=user<|message|>ok")
      assert_equal [["header", ""], ["reasoning", "note"], ["header", ""], ["normal", "ok"]], parts
    end
  end
end

# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"
require "net/http"
require "webrick"

class CliRuntime032Test < Minitest::Test
  include ParityTestHelpers

  MX = MLX::Core
  CLI = MlxLm::CLI
  Server = MlxLm::Server
  Loader = MlxLm::LoadUtils
  CONFIG = {
    "model_type" => "llama", "hidden_size" => 64, "num_hidden_layers" => 2, "vocab_size" => 128,
    "num_attention_heads" => 2, "num_key_value_heads" => 2, "intermediate_size" => 128,
    "rms_norm_eps" => 1e-6, "tie_word_embeddings" => false
  }.freeze

  def with_checkpoint
    Dir.mktmpdir do |dir|
      raw = Tokenizers::Tokenizer.new(
        Tokenizers::Models::WordLevel.new(vocab: (0...128).to_h { |i| ["word#{i}", i] }, unk_token: "word0")
      )
      raw.pre_tokenizer = Tokenizers::PreTokenizers::Whitespace.new
      klass, args = MlxLm::Models.get_classes(CONFIG)
      source = klass.new(args.from_dict(CONFIG)).eval
      Loader.save(dir, source, MlxLm::TokenizerWrapper.new(raw), CONFIG)
      yield dir, source
    end
  end

  def test_cli_inference_prefill_resume_and_perplexity
    with_checkpoint do |dir, source|
      cache = File.join(dir, "prefix.safetensors")
      CLI.run(["cache_prompt", "--model", dir, "--prompt", "word1 word2", "--prompt-cache-file", cache,
               "--prefill-step-size", "1"])
      restored, metadata = MlxLm::Cache.load_prompt_cache(cache, return_metadata: true)
      assert_equal [2, 2], restored.map(&:offset)
      assert_equal dir, metadata["model"]

      common = ["generate", "--model", dir, "--max-tokens", "3", "--seed", "5", "--top-k", "4", "--min-p", "0.1",
                "--repetition-penalty", "1", "--presence-penalty", "0", "--temperature", "0"]
      full, = capture_io { CLI.run(common + ["--prompt", "word1 word2 word3"]) }
      resumed, = capture_io { CLI.run(common + ["--prompt", "word3", "--prompt-cache-file", cache]) }
      assert_equal full, resumed
      assert_match(/word\d+/, full)
      assert_raises(ArgumentError) { CLI.run(%w[generate --prompt abc]) }
      assert_raises(ArgumentError) { CLI.run(["cache_prompt", "--model", dir]) }

      benchmark, = capture_io { CLI.run(["benchmark", "--model", dir, "--prompt-tokens", "3", "--max-tokens", "1"]) }
      metrics = JSON.parse(benchmark)
      assert_equal 3, metrics["prompt_tokens"]
      assert_equal Loader.get_total_parameters(source), metrics["total_params"]
      assert_operator metrics.fetch("generation_tps"), :>, 0

      perplexity, = capture_io do
        CLI.run(["perplexity", "--model", dir, "--prompt", "word1 word2 word3 word4 word5", "--batch-size", "2"])
      end
      expected = MlxLm::Perplexity.compute(source, [1, 2, 3, 4, 5])
      assert_in_delta expected, Float(perplexity), expected * 1e-5
      assert_raises(ArgumentError) { MlxLm::Perplexity.compute(source, [1]) }
    end
  end

  def test_cli_mixed_quantization_and_dequantization
    with_checkpoint do |dir, source|
      packed_dir, dense_dir = %w[packed restored].map { |name| File.join(dir, name) }
      CLI.run(["convert", "--hf-path", dir, "--mlx-path", packed_dir, "-q", "--q-group-size", "32",
               "--quant-predicate", "mixed_4_6"])
      quantized, tokenizer, config = Loader.load(packed_dir, return_config: true)
      assert_equal [2, 3], tokenizer.encode("word2 word3")
      assert_equal 6, quantized.lm_head.bits
      assert_equal 4, quantized.layers.first.self_attn.q_proj.bits
      assert_equal 6, config.dig("quantization", "lm_head", "bits")
      assert_equal Loader.get_total_parameters(source), Loader.get_total_parameters(quantized)
      CLI.run(["convert", "--model", packed_dir, "--mlx-path", dense_dir, "--dequantize", "--dtype", "float32"])
      dense, _, config = Loader.load(dense_dir, return_config: true)
      assert_nil config["quantization"]
      assert_instance_of MLX::NN::Linear, dense.lm_head
      ids = MX.array([[1, 3, 4]])
      assert_arrays_close quantized.call(ids).to_a, dense.call(ids).to_a, atol: 1e-3
      assert_raises(ArgumentError) { MlxLm::ConvertUtils.convert(dir, mlx_path: dense_dir) }
    end
  end

  def test_train_reload_and_fuse_from_local_jsonl
    with_checkpoint do |dir, _|
      adapters = File.join(dir, "adapters")
      data = [{"text" => "word1 word2 word3"}, {"text" => "word4 word3 word2"}]
      %w[train valid test].each do |name|
        File.write(File.join(dir, "#{name}.jsonl"), data.map(&:to_json).join("\n") + "\n")
      end
      common = ["lora", "--model", dir, "--data", dir, "--adapter-path", adapters, "--batch-size", "2",
                "--max-seq-length", "4", "--seed", "1"]
      out, = capture_io do
        CLI.run(common + ["--train", "--test", "--iters", "1", "--num-layers", "1", "--rank", "2"])
      end
      trained = JSON.parse(out.lines.last).fetch("test_loss")
      assert trained.finite?
      assert File.file?(File.join(adapters, "adapters.safetensors"))
      assert File.file?(File.join(adapters, "adapter_config.json"))
      reloaded, = capture_io { CLI.run(common + ["--test"]) }
      assert_in_delta trained, JSON.parse(reloaded.lines.last).fetch("test_loss"), 1e-5
      assert_raises(ArgumentError) { CLI.run(common + ["--train"]) }
      fused = File.join(dir, "fused")
      MlxLm.convert(dir, mlx_path: fused, adapter_path: adapters)
      model, tokenizer = MlxLm.load(fused)
      prompt = "word1 word2"
      response = MlxLm.generate(model, tokenizer, prompt, max_tokens: 2)
      assert_equal response, MlxLm.stream_generate(model, tokenizer, prompt, max_tokens: 2).map(&:text).join
      assert_equal [response], MlxLm.batch_generate(model, tokenizer, [prompt], max_tokens: 2)
    end
  end

  class Sequencer
    attr_reader :layers, :calls

    def initialize
      @layers, @calls = [nil], []
    end

    def call(tokens, cache: nil)
      @calls << tokens.to_a
      batch, length = tokens.shape
      states = MX.zeros([batch, 1, length, 4])
      cache.each { |entry| entry.update_and_fetch(states, states) }
      MX.equal((tokens + 1).reshape(batch, length, 1), MX.arange(16)).astype(MX.float32) * 100
    end
  end

  class Tokenizer
    def initialize(pieces) = @pieces = pieces
    def encode(*) = [1]
    def decode(ids, **) = ids.map { |id| id_to_token(id) }.join
    def id_to_token(id) = @pieces.fetch(id, "")
    def token_to_id(text) = @pieces.key(text)
  end

  def provider(pieces, model: Sequencer.new, **options)
    tokenizer = MlxLm::TokenizerWrapper.new(Tokenizer.new(pieces), **options)
    Server::ModelProvider.new(loader: ->(_) { [model, tokenizer] })
  end

  def test_tool_calls_reasoning_and_cross_token_stop_markers
    model = Sequencer.new
    pieces = {
      2 => "<think>", 3 => "scratch", 4 => "</think>", 5 => "ready", 6 => "<tool_call>",
      7 => '{"name":"lookup","arguments":{"id":7}}', 8 => "</tool_call>", 9 => "ST", 10 => "OP!", 11 => "hidden"
    }
    fixed = provider(pieces, model: model, config: {"tool_parser_type" => "json_tools"})
    runner = Server::ResponseGenerator.new(model_provider: fixed)
    request = Server::ChatCompletionRequest.from_hash(
      "model" => "name", "messages" => [{"role" => "user", "content" => "Prompt"}],
      "max_tokens" => 12, "stop" => ["STOP"], "logprobs" => true, "top_logprobs" => 3
    )
    result = runner.generate(request, model_path: "name").to_hash
    choice = result["choices"].first
    assert_equal "scratch", choice.dig("message", "reasoning")
    assert_equal "ready", choice.dig("message", "content")
    assert_equal "tool_calls", choice["finish_reason"]
    assert_equal "lookup", choice.dig("message", "tool_calls", 0, "function", "name")
    assert_equal '{"id":7}', choice.dig("message", "tool_calls", 0, "function", "arguments")
    assert_equal 3, choice.dig("logprobs", "content", 0, "top_logprobs").length
    assert_equal 1, result.dig("usage", "prompt_tokens")
    assert_equal 9, result.dig("usage", "completion_tokens")
    again = runner.generate(request, model_path: "name").to_hash
    assert_equal choice["message"]["content"], again.dig("choices", 0, "message", "content")
  end

  def test_real_http_requests_stream_usage_and_validation
    fixed = provider({2 => "A", 3 => "S", 4 => "TOP", 5 => "hidden"})
    server = Server.build(model_path: "fixed", model_provider: fixed, port: 0,
                          Logger: WEBrick::Log.new(File::NULL), AccessLog: [])
    thread = Thread.new { server.start }
    http = Net::HTTP.new("127.0.0.1", server.config[:Port], nil)
    http.open_timeout = http.read_timeout = 10
    assert_equal "fixed", JSON.parse(http.get("/v1/models").body).dig("data", 0, "id")
    payload = {"prompt" => "Question", "stop" => "STOP", "max_tokens" => 4}
    text = http.post("/v1/completions", JSON.generate(payload))
    assert_equal "200", text.code
    assert_equal "A", JSON.parse(text.body).dig("choices", 0, "text")
    payload = {"messages" => [{"role" => "user", "content" => "hi"}], "max_tokens" => 4, "stop" => "STOP",
               "stream" => true, "stream_options" => {"include_usage" => true}}
    response = http.post("/v1/chat/completions", JSON.generate(payload))
    assert_equal "200", response.code
    assert_equal "text/event-stream", response["content-type"]
    chunks = response.body.split("\n\n")
    assert_equal "data: [DONE]", chunks.pop
    data = chunks.map { |line| JSON.parse(line.delete_prefix("data: ")) }
    assert_equal 1, data.map { |row| row.fetch("id") }.uniq.size
    assert_equal 3, data.pop.dig("usage", "completion_tokens")
    assert_equal "A", data.map { |part| part.dig("choices", 0, "delta", "content") }.join
    assert_equal "stop", data.last.dig("choices", 0, "finish_reason")
    invalid = http.post("/v1/chat/completions", JSON.generate(payload.merge("max_tokens" => -1)))
    assert_equal "400", invalid.code
    assert_equal "invalid_request_error", JSON.parse(invalid.body).dig("error", "type")
  ensure
    server&.shutdown
    thread&.join
  end
end

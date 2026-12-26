# frozen_string_literal: true

require_relative "../model_parity_helpers"

class ExpandedArchitecturesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/expanded_architectures.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11]].freeze

  def test_mixed_attention_and_recurrent_decoders
    assert_reference_models(%w[gear laguna mellum muse_glimmer olmo_hybrid spark2_5])
  end

  def test_latent_attention_decoders
    assert_reference_models(%w[bailing_hybrid bailing_moe_v3 mistral4])
  end

  def test_sparse_and_multimodal_decoders
    assert_reference_models(%w[minimax_m3_vl kimi_k3 deepseek_v41])
  end

  def test_batched_chunked_decoding_after_cache_round_trip
    mx = MLX::Core
    tokens = mx.arange(0, 32, 1, mx.int32).reshape(2, 16) % 23
    CONFIGS.each do |name, config|
      mx.random_seed(19)
      model_class, args_class = MlxLm::Models.get_classes(config)
      model = model_class.new(args_class.from_dict(config))
      model.eval
      full = model.call(tokens)
      cache = MlxLm::Cache.make_prompt_cache(model)
      first = model.call(tokens[:all, 0...7], cache: cache)
      # An odd split leaves an incomplete group in DeepSeek's compressor.
      Dir.mktmpdir do |dir|
        path = File.join(dir, "prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        cache = MlxLm::Cache.load_prompt_cache(path)
      end
      middle = model.call(tokens[:all, 7...15], cache: cache)
      last = model.call(tokens[:all, -1..], cache: cache)
      joined = mx.concatenate([first, middle, last], 1)
      assert_operator (joined - full).abs.max.item, :<, 1e-4, "#{name} cached logits"

      next unless model.respond_to?(:shard)

      model.shard
      assert_operator (model.call(tokens) - full).abs.max.item, :<, 1e-4, "#{name} single rank"
    end
  end

  def test_muse_spark_vision_and_cached_text
    config = CONFIGS.fetch("muse_spark")
    mx = MLX::Core
    Dir.mktmpdir do |dir|
      checkpoint = File.join(dir, "muse_spark.safetensors")
      expected = python_eval(<<~PYTHON)
        import json, runpy
        reference = runpy.run_path(#{File.join(fixtures_dir, "muse_spark_reference.py").to_json})["reference"]
        print(json.dumps(reference(#{checkpoint.to_json})))
      PYTHON
      model_class, args_class = MlxLm::Models.get_classes(config)
      model = model_class.new(args_class.from_dict(config))
      model.load_weights(checkpoint)
      model.eval
      image = mx.arange(0, 3 * 8 * 12, 1, mx.float32).reshape(3, 8, 12) / 256
      tokens = mx.array([[1] + [config.fetch("image_token_id")] * 6 + [2]], dtype: mx.int32)
      cache = model.make_cache
      encoded = model.encode_image(image)
      embeddings = model.embed_inputs(tokens, pixel_values: image)
      full = model.call(tokens, pixel_values: image)
      prefill = model.call(tokens[:all, 0...-1], input_embeddings: embeddings[:all, 0...-1], cache: cache)
      decode = model.call(tokens[:all, -1..], cache: cache)
      [encoded, embeddings, full, prefill, decode].zip(expected).each_with_index do |(actual, reference), i|
        # The language tower rounds its hidden states to bfloat16.
        assert_arrays_close(reference, actual.to_a, atol: i < 2 ? 1e-5 : 1e-3, msg: "Muse Spark output #{i}")
      end
      assert_arrays_close(encoded.to_a, model.encode_image(mx.expand_dims(image, 0)).to_a)
      assert_raises(ArgumentError) { model.encode_image(image[:all, 0...7, :all]) }
      assert_raises(ArgumentError) { model.call(tokens, pixel_values: image, input_embeddings: embeddings) }
    end
  end
end

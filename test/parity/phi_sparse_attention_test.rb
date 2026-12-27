# frozen_string_literal: true

require_relative "../model_parity_helpers"

class PhiSparseAttentionTest < Minitest::Test
  include ModelParityHelpers

  PHI = MlxLm::Models::Phi3small
  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/sparse_transformers.json", __dir__))).freeze
  PHI_CONFIG = CONFIGS.fetch("phi3small")
  TOKENS = [[1, 4, 3, 2], [2, 3, 9, 4]].freeze

  def test_sparse_and_dense_phi_with_dummy_vocabulary_and_cache
    mx = MLX::Core
    Dir.mktmpdir do |dir|
      file = File.join(dir, "phi.safetensors")
      logits_file = File.join(dir, "logits.safetensors")
      reference = python_eval(<<~PYTHON)
        import json, mlx.core as mx
        from mlx_lm.models.phi3small import Model, ModelArgs
        from mlx_lm.models.cache import make_prompt_cache
        mx.random.seed(19)
        model = Model(ModelArgs.from_dict(#{PHI_CONFIG.to_json}))
        model.eval()
        model.save_weights(#{file.to_json})
        tokens = mx.array(#{TOKENS.to_json})
        cache = make_prompt_cache(model)
        logits = [model(tokens), model(tokens[:, :-1], cache=cache), model(tokens[:, -1:], cache=cache)]
        mx.save_safetensors(#{logits_file.to_json}, {str(i): x for i, x in enumerate(logits)})
        print(json.dumps([x.shape for x in logits]))
      PYTHON

      model = PHI::Model.new(PHI::ModelArgs.from_dict(PHI_CONFIG))
      model.load_weights(file, strict: true)
      model.eval
      cache = MlxLm::Cache.make_prompt_cache(model)
      tokens = mx.array(TOKENS)
      outputs = [model.call(tokens), model.call(tokens[:all, 0...-1], cache: cache)]
      path = File.join(dir, "prompt.safetensors")
      MlxLm::Cache.save_prompt_cache(path, cache)
      outputs << model.call(tokens[:all, -1..], cache: MlxLm::Cache.load_prompt_cache(path))
      expected = mx.load(logits_file)
      outputs.each_with_index do |logits, i|
        assert_equal reference.fetch(i), logits.shape
        target = expected.fetch(i.to_s)
        # Compare the entire vocabulary, including matching -Inf dummy tokens.
        error = mx.where(mx.equal(logits, target), 0, logits - target)
        assert_operator error.abs.max.item, :<, 1e-4
        assert mx.all(mx.equal(mx.take(logits, mx.array(PHI::Model::DUMMY_TOKEN_IDS), -1), -Float::INFINITY)).item
        assert mx.all(mx.isfinite(logits[:ellipsis, 100_266])).item
      end
    end
  end

  def test_block_boundaries_and_offset
    attention = PHI::Attention.new(PHI::ModelArgs.from_dict(PHI_CONFIG), 0)
    blocks, dense = attention.block_sparse_mask(35, 79)
    assert_equal [2, 2, 2, 3], blocks.shape
    assert_equal [2, 2, 35, 79], dense.shape
    assert_equal [[false, true, false], [false, true, true]], blocks[0, 0].to_a
    assert_equal [[true, true, false], [true, false, true]], blocks[0, 1].to_a
    refute dense[0, 1, 2, 64].item
    assert dense[0, 1, 3, 64].item

    invalid = PHI::ModelArgs.from_dict(PHI_CONFIG.merge("blocksparse_block_size" => 16))
    assert_raises(ArgumentError) { PHI::Attention.new(invalid, 0) }
  end

  def test_sparse_attention_matches_expanded_mask_at_local_window_boundaries
    mx = MLX::Core
    config = PHI_CONFIG.merge("blocksparse_num_local_blocks" => 2)
    attention = PHI::Attention.new(PHI::ModelArgs.from_dict(config), 0)
    [[1, 33], [32, 64], [32, 65], [33, 64], [35, 79]].each do |length, total|
      q = mx.random_uniform([1, 4, length, 4], -1.0, 1.0, mx.float32)
      k = mx.random_uniform([1, 2, total, 4], -1.0, 1.0, mx.float32)
      v = mx.random_uniform(k.shape, -1.0, 1.0, mx.float32)
      mask = MlxLm::Models.create_causal_mask(length, offset: total - length)
      _, dense = attention.block_sparse_mask(length, total)
      scores = mx.matmul(q * 0.25, mx.repeat(k, 2, 1).swapaxes(-1, -2)) + mask
      scores = mx.where(dense.reshape(4, length, total), scores, -Float::INFINITY)
      expected = mx.matmul(mx.softmax(scores, axis: -1, precise: true), mx.repeat(v, 2, 1))
      actual = attention.send(:block_sparse_attention, q, k, v, nil, mask)
      assert_operator (actual - expected).abs.max.item, :<, 1e-5
    end
  end

  def test_gegelu_interleaved_channels_and_changing_limits
    mx = MLX::Core
    pairs = [[-2.0, 3.0], [2.0, -3.0], [0.4, 1.7]]
    x = mx.array([pairs.flatten])
    [0.5, 2.5, 0.5].each do |limit|
      expected = pairs.map do |gate, linear|
        gate = [gate, limit].min
        gate / (1.0 + Math.exp(-1.702 * gate)) * (linear.clamp(-limit, limit) + 1.0)
      end
      assert_arrays_close expected, PHI.gegelu(x, limit).to_a
    end
  end

  def test_width_scaling_preserves_embedding_hooks_quantization_and_input_gradients
    mx = MLX::Core
    config = PHI_CONFIG.merge("hidden_size" => 32, "vocab_size" => 96, "mup_width_multiplier" => 3.0)
    model = PHI::Model.new(PHI::ModelArgs.from_dict(config))
    x = mx.random_uniform([2, 3, 32], -1.0, 1.0, mx.float32)
    project = ->(input) { model.send(:project_logits, input) }
    reference = ->(input) { model.model.embed_tokens.as_linear(input) / 3.0 }
    assert_operator (project.call(x) - reference.call(x)).abs.max.item, :<, 1e-5
    expected = mx.grad(->(input) { reference.call(input).sum }).call(x)
    actual = mx.grad(->(input) { project.call(input).sum }).call(x)
    assert_operator (actual - expected).abs.max.item, :<, 1e-5

    embedding = model.model.embed_tokens
    embedding.define_singleton_method(:as_linear) { |input| super(input) + 2.0 }
    assert_operator (project.call(x) - reference.call(x)).abs.max.item, :<, 1e-5
    model.model.embed_tokens = embedding.to_quantized(group_size: 32, bits: 4)
    assert_operator (project.call(x) - reference.call(x)).abs.max.item, :<, 1e-5
  end

  def test_router_trainable_probabilities_exclude_dropped_experts
    mx = MLX::Core
    gates = mx.array([[0.2, -0.1, 0.8, 1.4]])
    [MlxLm::Models::BailingMoe, MlxLm::Models::ExaoneMoe].each do |router|
      params = [mx.zeros([4]), 2, 2, 1, 1.0, false]
      params << "sigmoid" if router == MlxLm::Models::BailingMoe
      loss = ->(x) { mx.sum(router.group_expert_select(x, *params).last) }
      grad = mx.grad(loss).call(gates)
      expected = [0.8, 1.4].map { |x| Math.exp(-x) / (1 + Math.exp(-x))**2 }
      assert_arrays_close [0.0, 0.0, *expected], grad.to_a
    end
  end

  def test_low_rank_attention_and_parallel_expert_decoder
    configs = CONFIGS.slice("minicpm3", "phixtral")
    assert_reference_models(configs.keys, configs: configs)
  end
end

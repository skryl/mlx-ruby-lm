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

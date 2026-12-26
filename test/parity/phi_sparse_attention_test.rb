# frozen_string_literal: true

require_relative "../model_parity_helpers"

class PhiSparseAttentionTest < Minitest::Test
  include ModelParityHelpers

  PHI = MlxLm::Models::Phi3small
  PHI_CONFIG = {
    "model_type" => "phi3small", "hidden_size" => 16, "vocab_size" => 100_352,
    "dense_attention_every_n_layers" => 2, "ff_intermediate_size" => 24,
    "gegelu_limit" => 1.25, "num_hidden_layers" => 2, "layer_norm_epsilon" => 1e-5,
    "num_attention_heads" => 4, "num_key_value_heads" => 2, "blocksparse_block_size" => 32,
    "blocksparse_num_local_blocks" => 1, "blocksparse_vert_stride" => 2,
  }.freeze
  TOKENS = [[1, 4, 3, 2], [2, 3, 9, 4]].freeze

  def test_sparse_and_dense_phi_with_dummy_vocabulary_and_cache
    mx = MLX::Core
    Dir.mktmpdir do |dir|
      file = File.join(dir, "phi.safetensors")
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
        print(json.dumps([x[..., :12].tolist() for x in logits]))
      PYTHON

      model = PHI::Model.new(PHI::ModelArgs.from_dict(PHI_CONFIG))
      model.load_weights(file)
      model.eval
      cache = MlxLm::Cache.make_prompt_cache(model)
      tokens = mx.array(TOKENS)
      outputs = [
        model.call(tokens), model.call(tokens[:all, 0...-1], cache: cache), model.call(tokens[:all, -1..], cache: cache),
      ]
      outputs.zip(reference).each do |logits, expected|
        assert_arrays_close expected, logits[:ellipsis, 0...12].to_a, atol: 1e-4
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
    configs = {
      "minicpm3" => {
        "model_type" => "minicpm3", "hidden_size" => 32, "dim_model_base" => 16,
        "num_hidden_layers" => 2, "intermediate_size" => 64, "num_attention_heads" => 4,
        "num_key_value_heads" => 4, "rms_norm_eps" => 1e-5, "vocab_size" => 48,
        "q_lora_rank" => 8, "qk_nope_head_dim" => 4, "qk_rope_head_dim" => 4, "kv_lora_rank" => 8,
        "scale_depth" => 1.0, "scale_emb" => 1.25, "max_position_embeddings" => 256,
        "rope_theta" => 10_000.0, "rope_scaling" => {
          "original_max_position_embeddings" => 128, "short_factor" => 1.0, "long_factor" => 1.0,
        },
      },
      "phixtral" => {
        "model_type" => "phixtral", "num_vocab" => 48, "model_dim" => 32,
        "num_layers" => 2, "num_heads" => 4, "rotary_dim" => 4,
      },
    }
    assert_reference_models(configs.keys, configs: configs)
  end
end

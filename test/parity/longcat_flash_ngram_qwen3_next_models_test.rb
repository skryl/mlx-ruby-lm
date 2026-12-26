require_relative "../test_helper"
require_relative "../../lib/mlx_lm/models/longcat_flash_ngram"
require_relative "../../lib/mlx_lm/models/qwen3_next"

class LongcatFlashNgramQwen3NextModelsTest < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_longcat_flash_ngram_from_dict_forward_shape_and_sanitize_mapping
    args = MlxLm::Models::LongcatFlashNgram::ModelArgs.from_dict({
      "model_type" => "longcat_flash_ngram",
      "vocab_size" => 67,
      "hidden_size" => 32,
      "ffn_hidden_size" => 64,
      "expert_ffn_hidden_size" => 16,
      "num_layers" => 2,
      "num_attention_heads" => 4,
      "n_routed_experts" => 2,
      "zero_expert_num" => 1,
      "moe_topk" => 1,
      "kv_lora_rank" => 8,
      "q_lora_rank" => 8,
      "qk_rope_head_dim" => 8,
      "qk_nope_head_dim" => 8,
      "v_head_dim" => 8,
      "routed_scaling_factor" => 1.0,
      "max_position_embeddings" => 128,
      "rms_norm_eps" => 1e-5,
      "rope_theta" => 10_000.0,
      "attention_bias" => false,
      "norm_topk_prob" => true,
      "n_group" => 1,
      "topk_group" => 1,
      "first_k_dense_replace" => 0,
      "tie_word_embeddings" => false,
    })

    assert_equal 2, args.num_hidden_layers
    assert_equal 1, args.num_experts_per_tok
    assert_equal 16, args.moe_intermediate_size

    model = MlxLm::Models::LongcatFlashNgram::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 67], output.shape
    assert_equal 2, model.layers.length
    cache = model.make_cache
    assert_equal 3, cache.length
    assert_instance_of MlxLm::ArraysCache, cache.first
    assert_instance_of MlxLm::CacheList, cache.last

    embed_q_weight = @mx.array([[1.0, 2.0], [3.0, 4.0]], dtype: @mx.float32)
    weights = {
      "model.embed_tokens.weight" => @mx.zeros([67, 32]).astype(@mx.float32),
      "model.layers.0.self_attn.1.embed_q.weight" => embed_q_weight,
      "model.layers.0.mlp.experts.0.up_proj.weight" => @mx.array([[1.0, 2.0], [3.0, 4.0]], dtype: @mx.float32),
      "model.layers.0.mlp.experts.1.up_proj.weight" => @mx.array([[5.0, 6.0], [7.0, 8.0]], dtype: @mx.float32),
      "model.mtp.layers.2.mlp.up_proj.weight" => @mx.zeros([2, 2]).astype(@mx.float32),
    }

    sanitized = model.sanitize(weights)
    latent_projection = sanitized["model.layers.0.self_attn.1.embed_q.weight"]
    stacked = sanitized["model.layers.0.mlp.switch_mlp.up_proj.weight"]
    mapped_ngram_embed = sanitized["model.ngram_embeddings.word_embeddings.weight"]
    @mx.eval(latent_projection, stacked, mapped_ngram_embed)

    refute sanitized.key?("model.layers.0.self_attn.q_proj.weight")
    refute sanitized.key?("model.layers.0.mlp.experts.0.up_proj.weight")
    refute sanitized.key?("model.layers.0.mlp.experts.1.up_proj.weight")
    refute sanitized.key?("model.mtp.layers.2.mlp.up_proj.weight")
    refute sanitized.key?("model.embed_tokens.weight")
    assert sanitized.key?("model.layers.0.self_attn.1.embed_q.weight")
    assert sanitized.key?("model.layers.0.mlp.switch_mlp.up_proj.weight")
    assert sanitized.key?("model.ngram_embeddings.word_embeddings.weight")
    assert_equal embed_q_weight.to_a, latent_projection.to_a
    assert_equal [2, 2, 2], stacked.shape
    assert_equal [3, 32], model.layers.first.mlp.router.classifier.weight.shape
  end
end

class LongcatFlashNgramQwen3NextModelsQwen3NextTest < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_qwen3_next_forward_cache_and_expert_checkpoint_mapping
    args = MlxLm::Models::Qwen3Next::ModelArgs.from_dict({
      "model_type" => "qwen3_next",
      "vocab_size" => 71,
      "hidden_size" => 32,
      "intermediate_size" => 64,
      "moe_intermediate_size" => 24,
      "num_hidden_layers" => 2,
      "num_attention_heads" => 4,
      "num_key_value_heads" => 2,
      "num_experts" => 2,
      "num_experts_per_tok" => 1,
      "shared_expert_intermediate_size" => 20,
      "decoder_sparse_step" => 1,
      "mlp_only_layers" => [0],
      "linear_num_value_heads" => 2,
      "linear_num_key_heads" => 2,
      "linear_key_head_dim" => 8,
      "linear_value_head_dim" => 8,
      "linear_conv_kernel_dim" => 3,
      "max_position_embeddings" => 128,
      "rms_norm_eps" => 1e-5,
      "rope_theta" => 10_000.0,
      "partial_rotary_factor" => 0.5,
      "attention_bias" => false,
      "tie_word_embeddings" => false,
    })

    assert_equal 1, args.first_k_dense_replace
    assert_equal 1, args.num_shared_experts
    assert_equal 20, args.moe_shared_expert_intermediate_size

    model = MlxLm::Models::Qwen3Next::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 71], output.shape
    assert_equal 2, model.layers.length
    assert_instance_of MlxLm::Models::Qwen3Next::Qwen3NextMLP, model.layers.first.mlp
    assert_instance_of MlxLm::Models::Qwen3Next::Qwen3NextSparseMoeBlock, model.layers.last.mlp
    cache = model.make_cache
    assert_equal [MlxLm::ArraysCache, MlxLm::ArraysCache], cache.map(&:class)
    model.call(tokens, cache: cache)
    assert_equal [1, 2, 48], cache.first[0].shape
    assert_equal [1, 2, 8, 8], cache.first[1].shape

    prefix = "model.layers.1.mlp"
    gate_weight = @mx.ones([2, 32])
    weights = {
      "#{prefix}.gate.weight" => gate_weight,
      "#{prefix}.shared_expert.gate_proj.weight" => @mx.zeros([20, 32]),
      "model.embed_tokens.weight" => @mx.zeros([71, 32]),
      "model.mtp.layers.0.weight" => @mx.zeros([2, 2]),
      "model.layers.0.linear_attn.conv1d.weight" => @mx.zeros([48, 1, 3]),
      "model.layers.0.input_layernorm.weight" => @mx.zeros([32]),
    }
    %w[gate_proj up_proj down_proj].each do |projection|
      shape = projection == "down_proj" ? [32, 24] : [24, 32]
      2.times do |i|
        weights["#{prefix}.experts.#{i}.#{projection}.weight"] = @mx.ones(shape) * i
      end
    end

    sanitized = model.sanitize(weights)
    refute sanitized.keys.any? { |key| key.include?(".experts.") || key.include?(".mtp.") }
    assert_equal [2, 24, 32], sanitized.fetch("#{prefix}.switch_mlp.gate_proj.weight").shape
    assert_equal [2, 24, 32], sanitized.fetch("#{prefix}.switch_mlp.up_proj.weight").shape
    assert_equal [2, 32, 24], sanitized.fetch("#{prefix}.switch_mlp.down_proj.weight").shape
    assert_equal [0.0, 1.0], sanitized.fetch("#{prefix}.switch_mlp.up_proj.weight")[:all, 0, 0].to_a
    assert_equal [20, 32], sanitized.fetch("#{prefix}.shared_expert.gate_proj.weight").shape
    assert_equal [71, 32], sanitized.fetch("model.embed_tokens.weight").shape
    assert_equal [48, 3, 1], sanitized.fetch("model.layers.0.linear_attn.conv1d.weight").shape
    assert_equal [1.0] * 32, sanitized.fetch("model.layers.0.input_layernorm.weight").to_a
    assert_same gate_weight, sanitized.fetch("#{prefix}.gate.weight")
    assert_same sanitized, model.sanitize(sanitized)
  end
end

class LongcatFlashNgramQwen3NextModelsModelsRegisteredAndResolveTest < Minitest::Test
  def test_models_registered_and_resolve
    assert MlxLm::Models::REGISTRY.key?("longcat_flash_ngram"), "longcat_flash_ngram should be registered"
    assert MlxLm::Models::REGISTRY.key?("qwen3_next"), "qwen3_next should be registered"

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "longcat_flash_ngram" })
    assert_equal MlxLm::Models::LongcatFlashNgram::Model, model_class
    assert_equal MlxLm::Models::LongcatFlashNgram::ModelArgs, args_class

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "qwen3_next" })
    assert_equal MlxLm::Models::Qwen3Next::Model, model_class
    assert_equal MlxLm::Models::Qwen3Next::ModelArgs, args_class
  end
end

# frozen_string_literal: true

require_relative "../test_helper"

class LegacyAttentionTest < Minitest::Test
  MX = MLX::Core

  CONFIG = {
    hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 2, num_key_value_heads: 1,
    head_dim: 32, intermediate_size: 128, vocab_size: 64, num_local_experts: 4, num_experts_per_tok: 2,
    n_ctx: 32, n_embd: 64, n_head: 2, n_layer: 2, n_positions: 32, n_inner: 128, layer_norm_epsilon: 1e-5
  }.freeze

  def test_gemma_norms_use_shifted_live_weights_without_half_precision_overflow
    x = MX.array([[512.0, -512.0]], MX.float16)
    [MlxLm::Models::Gemma2::Gemma2RMSNorm.new(2), MlxLm::Models::Gemma3Text::RMSNorm.new(dims: 2)].each do |norm|
      norm.weight = MX.array([0.5, -0.5], MX.float16)
      assert_operator (norm.call(x) - MX.array([[1.5, -0.5]])).abs.max.item, :<, 2e-3
      norm.weight = MX.zeros([2], MX.float16)
      assert_operator (norm.call(x) - MX.array([[1.0, -1.0]])).abs.max.item, :<, 2e-3
    end
  end

  def test_softcapped_attention_groups_heads_with_causal_per_head_and_additive_masks
    q = MX.random_uniform([2, 4, 3, 8], -1.0, 1.0, MX.float32)
    causal = MlxLm::Models.create_causal_mask(3, offset: 3)
    per_head = MX.random_uniform([2, 4, 3, 6], -1.0, 1.0, MX.float32)
    [1, 2, 4].each do |heads|
      k = MX.random_uniform([2, heads, 6, 8], -1.0, 1.0, MX.float32)
      v = MX.random_uniform(k.shape, -1.0, 1.0, MX.float32)
      raw = MX.matmul(q * 0.5, MX.repeat(k, 4 / heads, 1).swapaxes(-1, -2))
      scores = MX.tanh(raw / 3.0) * 3.0
      [nil, "causal", causal, per_head, per_head > 0.0].each do |mask|
        actual = MlxLm::Models::Shared.softcapped_attention(q, k, v, scale: 0.5, cap: 3.0, mask: mask, cache: nil)
        expected = scores
        if mask
          mask = causal if mask.is_a?(String)
          expected = mask.dtype == MX.bool_ ? MX.where(mask, scores, MX.finfo(scores.dtype).min) : scores + mask
        end
        expected = MX.matmul(MX.softmax(expected, axis: -1, precise: true), MX.repeat(v, 4 / heads, 1))
        assert_operator (actual - expected).abs.max.item, :<, 1e-5
      end
    end
  end

  def test_quantized_decode_and_uneven_batched_prefill
    ids = [[1, 2, 3, 4], [1, 2], [3, 4, 5]]
    %w[gemma gemma2 gpt2 gpt_bigcode mixtral olmo2].each do |name|
      MX.random_seed(7)
      model_class, args_class = MlxLm::Models.get_classes(model_type: name)
      model = model_class.new(args_class.from_dict(CONFIG.merge(model_type: name)))
      model.eval

      cache = MlxLm::Cache.make_prompt_cache(model)
      output = MlxLm::Generate.generate_step(
        ids.first, model, max_tokens: 2, prompt_cache: cache, kv_bits: 8, quantized_kv_start: 0, kv_group_size: 32
      ).to_a
      assert_equal 2, output.size, name
      assert cache.all? { |entry| entry.is_a?(MlxLm::QuantizedKVCache) }, name
      assert output.all? { |_, scores| MX.all(MX.isfinite(scores)).item }, name

      individual = ids.map { |prompt| MlxLm::Generate.generate_step(prompt, model, max_tokens: 2).map(&:first) }
      batch = MlxLm::BatchGenerator.new(model, max_tokens: 2)
      batch.insert(ids)
      results = batch.group_by(&:uid).sort.map { |_, responses| responses.map(&:token) }
      assert_equal individual, results, name
      batch.close
    end
  end
end

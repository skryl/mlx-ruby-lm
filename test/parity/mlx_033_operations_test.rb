# frozen_string_literal: true

require_relative "../test_helper"

class Mlx033OperationsTest < Minitest::Test
  include ParityTestHelpers

  M = MLX::Core
  Models = MlxLm::Models
  Kernels = MlxLm::Kernels

  def test_rope_and_gated_delta_match_python
    x = (M.arange(48, dtype: M.float32) / 20).reshape([1, 3, 2, 8])
    ref = python_eval(<<~PYTHON)
      import json
      import mlx.core as mx
      from mlx_lm.models.rope_utils import initialize_rope, apply_yarn_mscale
      from mlx_lm.models.gated_delta import normalize_qk, gated_delta_update
      x = (mx.arange(48, dtype=mx.float32) / 20).reshape(1, 3, 2, 8)
      out = {}
      for kind in ["dynamic", "proportional", "yarn"]:
          config = {"rope_type": kind, "factor": 2.0, "partial_rotary_factor": 0.5}
          rope = initialize_rope(8, 10000, False, config, 4)
          out[kind] = rope(x, offset=5).tolist()
      out["scale"] = apply_yarn_mscale(0.1, {"type":"yarn", "factor":3, "mscale_all_dim":1.1})
      q, k = normalize_qk(x, x, inv_scale=8**-0.5, eps=1e-6)
      a = mx.ones([1,3,2])
      y, state = gated_delta_update(q, k, x, a, a, mx.zeros([2]), mx.ones([2]),
          lower_bound=-2.0, allow_neg_eigval=True, use_kernel=False)
      out.update(y=y.tolist(), state=state.tolist())
      print(json.dumps(out))
    PYTHON
    %w[dynamic proportional yarn].each do |kind|
      config = {"rope_type" => kind, "factor" => 2.0, "partial_rotary_factor" => 0.5}
      rope = Models.initialize_rope(8, 10_000, false, config, max_position_embeddings: 4)
      actual = rope.call(x, offset: 5)
      assert_arrays_close ref[kind], actual.to_a
      next unless kind == "yarn"

      roundtrip = rope.call(rope.call(x, offset: 7, scale: 0.75), offset: 7, scale: 0.75, inverse: true)
      assert_arrays_close x.to_a, roundtrip.to_a
    end
    assert_in_delta ref["scale"], Models.apply_yarn_mscale(0.1, type: "yarn", factor: 3, mscale_all_dim: 1.1)
    gdn = Models::GatedDelta
    q, k = gdn.normalize_qk(x, x, inv_scale: 8**-0.5, eps: 1e-6)
    a = M.ones([1, 3, 2])
    [true, false].each do |kernel|
      y, state = gdn.gated_delta_update(q, k, x, a, a, M.zeros([2]), M.ones([2]),
        lower_bound: -2.0, allow_neg_eigval: true, use_kernel: kernel)
      assert_arrays_close ref["y"], y.to_a
      assert_arrays_close ref["state"], state.to_a
    end
  end

  def test_quantized_attention_with_grouped_heads_and_batched_mask
    q = M.random_uniform([2, 4, 2, 32], -1.0, 1.0, M.float32)
    k, v = 2.times.map { M.random_uniform([2, 2, 4, 32], -1.0, 1.0, M.float32) }
    cache = MlxLm::QuantizedKVCache.new(group_size: 32, bits: 4)
    packed = cache.update_and_fetch(k, v)
    unpacked = packed.map { |t| M.dequantize(*t, group_size: 32, bits: 4) }
    mask = Models.create_causal_mask(2, offset: 2, left_padding: M.array([1, 0]), right_padding: M.array([0, 1]))
    assert_equal [2, 1, 2, 4], mask.shape
    [mask, "causal"].each do |m|
      expected = M.scaled_dot_product_attention(q, *unpacked, scale: 0.25, mask: m)
      actual = Models.scaled_dot_product_attention(q, *packed, cache: cache, scale: 0.25, mask: m)
      assert_arrays_close expected.to_a, actual.to_a
    end
    assert_raises(ArgumentError) do
      Models.scaled_dot_product_attention(q, *packed, cache: cache, scale: 0.25, sinks: M.ones([4]))
    end
  end

  def test_nvfp4_expert_scales
    layer = Models::SwitchLayers::SwitchLinear.new(32, 16, 2, bias: true)
    # Make an expert index mix-up observable, including repeated and reversed selections.
    weights = (M.arange(512, dtype: M.float32).reshape([16, 32]) - 255.5) / 2048
    layer.weight = M.stack([weights, weights * 4.0])
    quant = layer.to_quantized(mode: "nvfp4", global_scale: true)
    assert_arrays_close M.abs(layer.weight).max([-2, -1]).to_a, quant.global_scale.to_a
    # Match MLX's test_gather_qmm_global_scale oracle. By default Metal
    # dequantizes NVFP4 to bfloat16, rounding each weight before the sum.
    experts = 2.times.map do |i|
      M.dequantize(quant.weight[i], quant.scales[i], group_size: 16, bits: 4,
        mode: "nvfp4", global_scale: quant.global_scale[i], dtype: layer.weight.dtype)
    end
    x = M.ones([1, 1, 1, 32])
    assert_equal [M.float32, M.float32], experts.map(&:dtype)
    indices = M.array([[1, 0, 1]])
    expected = M.gather_mm(x, M.stack(experts).swapaxes(-1, -2), nil, indices)
    assert_arrays_close expected.to_a, quant.call(x, indices).to_a
    assert_raises(ArgumentError) { layer.to_quantized(global_scale: true, group_size: 32) }
  end

  def test_router_activations_and_residual_kernels
    gate = M.array([10.0, -2.0])
    x = M.array([9.0, -1.0])
    expected = [8.0 * 7 / (1.0 + Math.exp(-1.702 * 7)), 0.0]
    assert_arrays_close expected, Models::Activations::SwigluOAI.new.call(x, gate).to_a
    result = Models::Activations.precise_swiglu(x.astype(M.float16), gate, x)
    assert_equal M.float16, result.dtype

    indices, weights = Kernels.expert_routing(M.zeros([2, 4]), M.array([0.0, 1.0, 0.1, 1.1]),
      top_k: 2, multiplier: 1, score_eps: 0.0, route_scale: 2.0)
    assert_equal [[3, 1], [3, 1]], indices.to_a
    assert_equal [[1.0, 1.0], [1.0, 1.0]], weights.to_a
    experts = M.ones([2, 2, 8])
    x = Kernels.post_expert_norm_combine(experts, weights, norm_weight: M.ones([8]), eps: 1e-6)
    assert_arrays_close M.full([2, 8], 2.0).to_a, x.to_a
    norm = MLX::NN::RMSNorm.new(8)
    h, y = Kernels.norm_add_norm(x, x, alpha: M.ones([8]), beta: M.ones([8]), post_weight: nil,
      post_eps: 1e-6, next_norm: norm)
    assert_arrays_close M.full([2, 8], 3.0).to_a, h.to_a
    assert_arrays_close Kernels.pre_norm(h, norm, dtype: x.dtype).to_a, y.to_a
  end

  def test_qk_rope_and_attention_gate
    args = {n_heads: 2, n_kv_heads: 1, head_dim: 4, query_scale: 2.0, eps: 1e-6}
    raw = M.ones([2, 3, 24])
    offset = M.array([1, 7])
    q, k = Kernels.qk_norm(raw, **args)
    assert_arrays_close M.full([2, 3, 2, 4], 2.0).to_a, q.to_a
    assert_arrays_close M.ones([2, 3, 1, 4]).to_a, k.to_a
    rotated = Kernels.qk_norm_rope(raw, offset: offset, rope_base: 10_000, **args)
    [q, k].zip(rotated).each do |x, actual|
      expected = M.rope(x.swapaxes(1, 2), 4, true, 10_000, 1.0, offset).swapaxes(1, 2)
      assert_arrays_close expected.to_a, actual.to_a
    end
    output = Kernels.rms_norm_sigmoid_gate(q.swapaxes(1, 2), M.zeros([2, 3, 8]), eps: 1e-6)
    assert_arrays_close M.full([2, 3, 8], 0.5).to_a, output.to_a
  end
end

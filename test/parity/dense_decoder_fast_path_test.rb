# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/tuner/lora"

class DenseDecoderFastPathTest < Minitest::Test
  MX = MLX::Core
  Models = MlxLm::Models
  Llama = Models::Llama
  Qwen3 = Models::Qwen3

  PositionCache = Struct.new(:offset, :keys, :values) do
    def update_and_fetch(k, v)
      self.keys = k
      self.values = v
      [k, v]
    end
  end

  def test_full_attention_reuses_weights_across_shapes_and_masks
    [Llama, Qwen3].each do |family|
      attention = build_layer(family, quantized: family == Qwen3).self_attn
      [[1, 5], [1, 1], [2, 3], [1, 7], [1, 5]].each do |batch, length|
        x = hidden(batch, length)
        [nil, "causal", Models.create_causal_mask(length)].each do |mask|
          assert_same_tensor reference_attention(attention, x, mask), attention.call(x, mask: mask)
        end
      end

      x = hidden(1, 5)
      attention.o_proj.define_singleton_method(:call) { |input| super(input) + 0.25 }
      assert_same_tensor reference_attention(attention, x), attention.call(x)
    end
  end

  def test_decoder_blocks_match_explicit_sublayers_with_live_parameters
    [Llama, Qwen3].each do |family|
      [false, true].each do |quantized|
        dtype = quantized ? MX.bfloat16 : MX.float32
        layer = build_layer(family, quantized: quantized, dtype: dtype)
        [[1, 1], [1, 5], [2, 3]].each do |batch, length|
          x = hidden(batch, length).astype(dtype)
          [nil, "causal", Models.create_causal_mask(length)].each do |mask|
            assert_same_tensor reference_block(layer, x, mask), layer.call(x, mask: mask)
          end
        end
        x = hidden(1, 1).astype(dtype)
        layer.input_layernorm.weight = MX.zeros_like(layer.input_layernorm.weight)
        assert_same_tensor reference_block(layer, x), layer.call(x)
        layer.post_attention_layernorm.weight = MX.zeros_like(layer.post_attention_layernorm.weight)
        assert_same_tensor x, layer.call(x)
      end
    end
  end

  def test_decoder_block_preserves_replaced_modules_and_hooks
    layer = build_layer(Qwen3)
    x = hidden(1, 3)
    MX.eval(layer.call(x))
    adapter = MlxLm::Tuner::LoRALinear.from_base(layer.self_attn.v_proj, r: 2)
    adapter.lora_b = MX.ones_like(adapter.lora_b) * 0.125
    layer.self_attn.v_proj = adapter
    assert_same_tensor reference_block(layer, x), layer.call(x)

    layer = build_layer(Llama)
    MX.eval(layer.call(x))
    calls = []
    %i[input_layernorm self_attn post_attention_layernorm mlp].each do |key|
      layer[key].define_singleton_method(:call) do |input, **options|
        calls << key
        super(input, **options)
      end
    end
    MX.eval(layer.call(x))
    assert_equal %i[input_layernorm self_attn post_attention_layernorm mlp], calls
  end

  def test_required_layer_readers_follow_replacements_without_adding_optional_children
    layer = build_layer(Llama)
    replacement = build_layer(Llama)
    layer[:self_attn] = replacement.self_attn
    assert_same replacement.self_attn, layer.self_attn
    layer.mlp.state["up_proj"] = replacement.mlp.up_proj
    assert_same replacement.mlp.up_proj, layer.mlp.up_proj
    layer.mlp.gate_proj = replacement.mlp.gate_proj
    assert_same replacement.mlp.gate_proj, layer.mlp.gate_proj

    refute_respond_to layer.self_attn, :q_norm
    refute_respond_to layer.self_attn, :k_norm
    attention = Models::Shared::QKNormAttention.new(
      Qwen3::ModelArgs.new(hidden_size: 64, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 32),
      norm: nil
    )
    refute_respond_to attention, :q_norm
    refute_respond_to attention, :k_norm
    refute_respond_to attention, :rope

    callable = ->(x) { x }
    layer.mlp = callable
    assert_same callable, layer.mlp
  end

  def test_decoder_block_traces_preserve_gradients
    layer = build_layer(Qwen3)
    x = hidden(1, 3)
    MX.eval(layer.call(x, mask: "causal"))
    expected = MX.grad(->(input) { reference_block(layer, input, "causal").sum }).call(x)
    actual = MX.grad(->(input) { layer.call(input, mask: "causal").sum }).call(x)
    assert_same_tensor expected, actual

    [layer.self_attn.q_proj, layer.mlp.up_proj].each do |projection|
      original = projection.weight
      gradients = [-> { reference_block(layer, x, "causal") }, -> { layer.call(x, mask: "causal") }].map do |forward|
        MX.grad(lambda do |weight|
          projection.weight = weight
          forward.call.sum
        end).call(original)
      ensure
        projection.weight = original
      end
      assert_same_tensor(*gradients)
    end
  end

  def test_decoder_block_cache_updates_across_prompt_restore_trim_and_decode
    [Llama, Qwen3].each do |family|
      [false, true].each do |quantized|
        dtype = quantized ? MX.bfloat16 : MX.float32
        layer = build_layer(family, quantized: quantized, dtype: dtype)
        caches = [MlxLm::KVCache.new, MlxLm::KVCache.new]
        [5, 1, 1, 3, 1].each_with_index do |length, step|
          x = hidden(1, length).astype(dtype)
          mask = Models.create_attention_mask(x, caches.last)
          expected = reference_block(layer, x, mask, caches.first)
          assert_same_tensor expected, layer.call(x, mask: mask, cache: caches.last)
          assert_equal caches.first.offset, caches.last.offset
          caches.first.keys_and_values.zip(caches.last.keys_and_values) { |a, b| assert_same_tensor a, b }
          if step == 1
            caches.map! { |old| MlxLm::KVCache.new.tap { |fresh| fresh.state = old.state } }
          elsif step == 2
            caches.each { |cache| cache.trim(2) }
            layer.mlp.down_proj = build_layer(family, quantized: quantized, dtype: dtype).mlp.down_proj
          end
        end
      end
    end
  end

  def test_prefill_preserves_full_buffers_and_reuses_trimmed_storage
    layer = build_layer(Qwen3)
    expected_cache = MlxLm::KVCache.new
    actual_cache = MlxLm::KVCache.new
    [MlxLm::KVCache::STEP + 1, 5].each do |length|
      x = hidden(2, length)
      expected = reference_block(layer, x, "causal", expected_cache)
      assert_same_tensor expected, layer.call(x, mask: "causal", cache: actual_cache)
      assert_equal length, actual_cache.offset
      assert_same_tensor expected_cache.keys, actual_cache.keys
      assert_same_tensor expected_cache.values, actual_cache.values
      [expected_cache, actual_cache].each { |cache| cache.trim(length) }
    end
  end

  def test_fresh_prompt_buffers_are_independent_across_calls_and_masks
    layer = build_layer(Llama, quantized: true)
    prompts = ["causal", nil, "causal"].each_with_index.map do |mask, i|
      x = hidden(1, 3) + i
      expected = MlxLm::KVCache.new
      actual = MlxLm::KVCache.new
      assert_same_tensor reference_block(layer, x, mask, expected), layer.call(x, mask: mask, cache: actual)
      [expected, actual]
    end
    prompts.reverse_each do |expected, actual|
      x = hidden(1, 1)
      assert_same_tensor reference_block(layer, x, nil, expected), layer.call(x, cache: actual)
      assert_same_tensor expected.keys, actual.keys
      assert_same_tensor expected.values, actual.values
    end
  end

  def test_decode_plan_invalidates_after_live_parameter_and_configuration_changes
    layer = build_layer(Qwen3, quantized: true)
    x = hidden(1, 1)
    expected = MlxLm::KVCache.new
    actual = MlxLm::KVCache.new
    step = lambda do
      assert_same_tensor reference_block(layer, x, nil, expected), layer.call(x, cache: actual)
      assert_same_tensor expected.keys, actual.keys
      assert_same_tensor expected.values, actual.values
      layer.instance_variable_get(:@_decode_plan)
    end
    plan = step.call
    refute_nil plan if Models::Shared::GPUTraceCache.key(x) && MX.respond_to?(:capture_guard)
    assert_same plan, step.call

    layer.self_attn.k_norm.weight[0] = 0.125
    next_plan = step.call
    refute_same plan, next_plan if plan
    layer.mlp.up_proj.scales = layer.mlp.up_proj.scales * 0.25
    step.call
    layer.self_attn.rope.scale = 0.75
    step.call
    layer.input_layernorm.eps = 0.4
    layer.post_attention_layernorm.eps = 0.4
    step.call

    layer.self_attn.k_proj.define_singleton_method(:call) { |input| super(input) + 0.5 }
    assert_nil step.call
  end

  def test_decode_plan_releases_state_on_copy_training_and_uncached_calls
    layer = build_layer(Llama)
    x = hidden(1, 1)
    warm = -> { MX.eval(layer.call(x, cache: MlxLm::KVCache.new)) }
    warm.call
    assert_nil layer.dup.instance_variable_get(:@_decode_plan)
    layer.train
    assert_nil layer.instance_variable_get(:@_decode_plan)
    warm.call
    assert_nil layer.instance_variable_get(:@_decode_plan)
    layer.eval
    warm.call
    assert_same_tensor reference_block(layer, x), layer.call(x)
    assert_nil layer.instance_variable_get(:@_decode_plan)
    warm.call
    MX.disable_compile
    begin
      warm.call
      assert_nil layer.instance_variable_get(:@_decode_plan)
    ensure
      ENV.key?("MLX_DISABLE_COMPILE") ? MX.disable_compile : MX.enable_compile
    end
  end

  def test_post_attention_recording_failure_does_not_repeat_cache_write
    layer = build_layer(Qwen3)
    x = hidden(1, 1)
    expected = MlxLm::KVCache.new
    actual = MlxLm::KVCache.new
    step = lambda do
      assert_same_tensor reference_block(layer, x, nil, expected), layer.call(x, cache: actual)
      assert_equal expected.offset, actual.offset
      assert_same_tensor expected.keys, actual.keys
      assert_same_tensor expected.values, actual.values
    end
    step.call
    plan = layer.instance_variable_get(:@_decode_plan)
    if plan && Models::Shared::Projections.const_get(:FUSED_REPLAY)
      # Limit the injected recording failure to this layer's decode plan.
      graph = plan.instance_variable_get(:@graph).dup
      refute_nil graph.instance_variable_get(:@replay)
      attempts = 0
      graph.instance_variable_set(:@replay, lambda do |*|
        attempts += 1
        raise "[compile_graph] Unsupported primitive"
      end)
      plan.instance_variable_set(:@graph, graph)
    end
    step.call
    layer.mlp.gate_proj.weight = layer.mlp.gate_proj.weight * 0.5
    step.call
    assert_equal 1, attempts if attempts
  end

  def test_decode_plan_does_not_retain_traced_parameters_or_block_gradients
    layer = build_layer(Qwen3)
    x = hidden(1, 1)
    MX.eval(layer.call(x, cache: MlxLm::KVCache.new))
    projection = layer.mlp.up_proj
    original = projection.weight
    gradients = [false, true].map do |grouped|
      MX.grad(lambda do |weight|
        projection.weight = weight
        cache = MlxLm::KVCache.new
        output = grouped ? layer.call(x, cache: cache) : reference_block(layer, x, nil, cache)
        output.sum
      end).call(original)
    ensure
      projection.weight = original
    end
    assert_same_tensor(*gradients)
    assert_nil layer.instance_variable_get(:@_decode_plan)
  end

  def test_decoder_block_preserves_custom_cache_updates
    layer = build_layer(Qwen3)
    x = hidden(1, 3)
    calls = []
    caches = Array.new(2) do
      MlxLm::KVCache.new.tap do |cache|
        cache.define_singleton_method(:update_and_fetch) do |k, v|
          calls << offset
          super(k, v + 0.25)
        end
      end
    end
    2.times do
      expected = reference_block(layer, x, "causal", caches.first)
      assert_same_tensor expected, layer.call(x, mask: "causal", cache: caches.last)
    end
    assert_equal [0, 0, 3, 3], calls
  end

  def test_rotary_frequency_replacement_and_batch_offsets
    attention = build_layer(Qwen3).self_attn
    x = hidden(2, 3)
    [0, 11, 0, MX.array([3, 27], dtype: MX.int32)].each do |offset|
      expected = PositionCache.new(offset)
      actual = PositionCache.new(offset)
      assert_same_tensor reference_attention(attention, x, nil, expected), attention.call(x, cache: actual)
      assert_same_tensor expected.keys, actual.keys
    end

    attention.rope = MLX::NN::RoPE.new(32, freqs: MX.arange(1, 17, 1, MX.float32))
    assert_same_tensor reference_attention(attention, x), attention.call(x)
    calls = []
    attention.rope.define_singleton_method(:call) do |input, offset: 0|
      calls << offset
      super(input, offset: offset)
    end
    MX.eval(attention.call(x, cache: PositionCache.new(9)))
    assert_equal [9, 9], calls
  end

  def test_prompt_decode_and_cache_match_explicit_attention
    [Llama, Qwen3].each do |family|
      [false, true].each do |quantized|
        dtype = quantized ? MX.bfloat16 : MX.float32
        layer = build_layer(family, quantized: quantized, dtype: dtype)
        [1, 2].each do |batch|
          cache = MlxLm::KVCache.new
          expected_cache = MlxLm::KVCache.new
          [5, 1, 1].each do |length|
            x = hidden(batch, length).astype(dtype)
            mask = Models.create_attention_mask(x, cache)
            expected = reference_attention(layer.self_attn, x, mask, expected_cache)
            actual = layer.self_attn.call(x, mask: mask, cache: cache)
            assert_same_tensor expected, actual
            assert_equal expected_cache.offset, cache.offset
            expected_cache.keys_and_values.zip(cache.keys_and_values) { |a, b| assert_same_tensor a, b }
            assert_same_tensor reference_mlp(layer.mlp, x), layer.mlp.call(x)
          end
        end
      end
    end
  end

  def test_live_weight_and_scale_replacement_after_decode
    [false, true].each do |quantized|
      layer = build_layer(Qwen3, quantized: quantized)
      x = hidden(1, 1)
      MX.eval(layer.mlp.call(x), layer.self_attn.call(x))
      layer.self_attn.q_norm.weight = MX.zeros_like(layer.self_attn.q_norm.weight)
      gate = layer.mlp.gate_proj
      if quantized
        gate.scales = MX.zeros_like(gate.scales)
        gate.biases = MX.zeros_like(gate.biases)
      else
        gate.weight = MX.zeros_like(gate.weight)
      end
      assert_same_tensor reference_attention(layer.self_attn, x), layer.self_attn.call(x)
      assert_same_tensor MX.zeros_like(x), layer.mlp.call(x)
    end
  end

  def test_shared_mlp_traces_use_live_parameters_across_layers
    mlps = [Llama, Models::Qwen2].flat_map do |family|
      [build_layer(family).mlp, build_layer(family, quantized: true).mlp]
    end
    [hidden(1, 1), hidden(1, 4), hidden(2, 3).reshape(6, 64)].each do |x|
      (mlps + mlps.reverse).each do |mlp|
        assert_same_tensor reference_mlp(mlp, x), mlp.call(x)
      end
    end
  end

  def test_projection_hooks_and_adapters_after_decode
    layer = build_layer(Qwen3)
    attention = layer.self_attn
    x = hidden(1, 1)
    MX.eval(layer.mlp.call(x), attention.call(x))

    calls = []
    attention.q_proj.define_singleton_method(:call) do |input|
      calls << :project
      super(input) + 0.125
    end
    attention.q_norm.define_singleton_method(:call) do |input|
      calls << input.shape
      super(input)
    end
    actual = attention.call(x)
    assert_equal [:project, [1, 1, 4, 32]], calls
    assert_same_tensor reference_attention(attention, x), actual

    up = MlxLm::Tuner::LoRALinear.from_base(layer.mlp.up_proj, r: 2)
    up.lora_b = MX.ones_like(up.lora_b) * 0.125
    layer.mlp.up_proj = up
    assert_same_tensor reference_mlp(layer.mlp, x), layer.mlp.call(x)
  end

  def test_class_level_forward_replacement_is_observed_after_warmup
    x = hidden(1, 1)
    { MLX::NN::Linear => 7, MLX::NN::QuantizedLinear => 7, MLX::NN::RMSNorm => 4,
      MLX::NN::RoPE => 2, Qwen3::MLP => 1 }.each do |klass, expected|
      layer = build_layer(Qwen3, quantized: klass == MLX::NN::QuantizedLinear)
      cache = MlxLm::KVCache.new
      5.times { MX.eval(layer.call(x, cache: cache)) }
      original = klass.instance_method(:call)
      calls = 0
      begin
        klass.define_method(:call) do |*args, **options|
          calls += 1
          original.bind_call(self, *args, **options)
        end
        MX.eval(layer.call(x, cache: cache))
        assert_equal expected, calls, klass.name
      ensure
        klass.define_method(:call, original)
      end
    end
  end

  def test_bias_mixed_quantization_and_other_activations
    layer = build_layer(Llama, attention_bias: true, mlp_bias: true)
    x = hidden(1, 1)
    assert_same_tensor reference_attention(layer.self_attn, x), layer.self_attn.call(x)
    assert_same_tensor reference_mlp(layer.mlp, x), layer.mlp.call(x)

    mlp = build_layer(Qwen3, quantized: true).mlp
    mlp.up_proj = MLX::NN::QuantizedLinear.new(64, 128, bias: false, group_size: 32, bits: 8)
    assert_same_tensor reference_mlp(mlp, x), mlp.call(x)

    mlp = Models::Shared::GatedMLP.new(64, 128)
    assert_equal MLX::NN.method(:silu), mlp.activation
    MX.eval(mlp.call(x))
    mlp.activation = MLX::NN.method(:gelu)
    expected = mlp.down_proj.call(MLX::NN.gelu(mlp.gate_proj.call(x)) * mlp.up_proj.call(x))
    assert_same_tensor expected, mlp.call(x)
  end

  def test_live_additive_bias_is_separate_from_affine_offsets
    [false, true].each do |quantized|
      layer = build_layer(Llama, attention_bias: true, mlp_bias: true, quantized: quantized)
      x = hidden(1, 3)
      MX.eval(layer.call(x, mask: "causal"))
      [layer.self_attn.q_proj, layer.self_attn.o_proj, layer.mlp.down_proj].each do |projection|
        projection.bias = projection.bias + 0.375
      end
      assert_same_tensor reference_block(layer, x, "causal"), layer.call(x, mask: "causal")
      assert_same_tensor reference_mlp(layer.mlp, x), layer.mlp.call(x)

      expected_cache = MlxLm::KVCache.new
      actual_cache = MlxLm::KVCache.new
      [x, hidden(1, 1)].each do |input|
        mask = Models.create_attention_mask(input, actual_cache)
        expected = reference_block(layer, input, mask, expected_cache)
        assert_same_tensor expected, layer.call(input, mask: mask, cache: actual_cache)
      end

      layer.mlp.up_proj.state.delete("bias")
      layer.self_attn.v_proj.state.delete("bias")
      assert_same_tensor reference_block(layer, x, "causal"), layer.call(x, mask: "causal")
    end
  end

  def test_swiglu_varied_shapes_and_mlp_gradients
    [[1, 1, 32], [2, 5, 64], [1, 2, 3, 16]].each do |shape|
      gate = MX.ones(shape)
      x = gate * 0.25
      assert_same_tensor MLX::NN.silu(gate) * x, Models::Activations.swiglu(gate, x)
    end

    x = hidden(1, 1)
    mlp = build_layer(Llama).mlp
    MX.eval(mlp.call(x))
    expected = MX.grad(->(input) { reference_mlp(mlp, input).sum }).call(x)
    actual = MX.grad(->(input) { mlp.call(input).sum }).call(x)
    assert_same_tensor expected, actual
  end

  def test_shared_switch_and_recurrent_gates_preserve_operand_order
    gate = hidden(1, 3) - 0.5
    x = hidden(1, 3) + 0.125
    expected = Models::Activations.swiglu(gate, x)
    assert_same_tensor expected, Models::SwitchLayers::SwiGLU.new.call(x, gate)
    assert_same_tensor expected, Models::FalconH1::GatedSiLU.new.call(x, gate)

    [true, false].each do |norm_first|
      layer = Models::FalconH1::FalconH1RMSNormGated.new(64, norm_before_gate: norm_first)
      target = if norm_first
        Models::Activations.swiglu(gate, MX.rms_norm(x, layer.weight, 1e-6))
      else
        MX.rms_norm(expected, layer.weight, 1e-6)
      end
      assert_same_tensor target, layer.call(x, gate)
    end
  end

  def test_shared_attention_keeps_custom_normalization_and_output_hooks
    calls = []
    attention = Models::Shared::QKNormAttention.new(
      Qwen3::ModelArgs.new(hidden_size: 64, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 32)
    )
    attention.define_singleton_method(:normalize_qk) do |q, k|
      calls << [:normalize, q.shape, k.shape]
      [q * 0.5, k]
    end
    attention.define_singleton_method(:attend) do |q, k, v, mask, cache|
      calls << [:attend, q.shape, k.shape, v.shape]
      super(q, k, v, mask, cache)
    end
    attention.define_singleton_method(:gate_output) do |x, output|
      calls << [:gate, x.shape, output.shape]
      output * 0.25
    end
    [1, 5].each do |length|
      calls.clear
      y = attention.call(hidden(1, length))
      assert_equal [1, length, 64], y.shape
      assert_equal [
        [:normalize, [1, length, 128], [1, length, 64]],
        [:attend, [1, 4, length, 32], [1, 2, length, 32], [1, 2, length, 32]],
        [:gate, [1, length, 64], [1, length, 4, 32]],
      ], calls
    end
    cache = MlxLm::KVCache.new
    2.times { attention.call(hidden(1, 1), cache: cache) }
    assert_equal [:attend, [1, 4, 1, 32], [1, 2, 2, 32], [1, 2, 2, 32]], calls[-2]
    assert_equal 2, cache.offset
  end

  def test_normalized_attention_cache_matches_a_full_causal_pass
    attention = Models::Shared::QKNormAttention.new(
      Qwen3::ModelArgs.new(hidden_size: 64, num_attention_heads: 4, num_key_value_heads: 2, head_dim: 32)
    )
    x = hidden(1, 4)
    cache = MlxLm::KVCache.new
    expected = attention.call(x, mask: "causal")
    actual = MX.concatenate(MX.split(x, 4, 1).map { |part| attention.call(part, cache: cache) }, 1)
    assert MX.allclose(expected, actual, atol: 1e-5)
    assert_equal 4, cache.offset
  end

  private

  def build_layer(family, quantized: false, dtype: MX.float32, **options)
    args = family::ModelArgs.new(hidden_size: 64, intermediate_size: 128, head_dim: 32,
                                 num_attention_heads: 4, num_key_value_heads: 2,
                                 num_hidden_layers: 1, vocab_size: 64, **options)
    model = family::Model.new(args)
    MlxLm::Quantize.quantize_model(model, nil, bits: 4, group_size: 64) if quantized
    model.set_dtype(dtype)
    model.eval
    model.layers.first
  end

  def hidden(batch, length)
    count = batch * length * 64
    MX.arange(count, dtype: MX.float32).reshape(batch, length, 64) / count
  end

  def reference_attention(attention, x, mask = nil, cache = nil)
    batch, length, = x.shape
    q = attention.q_proj.call(x).reshape(batch, length, 4, 32)
    k = attention.k_proj.call(x).reshape(batch, length, 2, 32)
    v = attention.v_proj.call(x).reshape(batch, length, 2, 32)
    if attention.is_a?(Qwen3::Attention)
      q = attention.q_norm.call(q)
      k = attention.k_norm.call(k)
    end
    q = attention.rope.call(q.transpose(0, 2, 1, 3), offset: cache&.offset || 0)
    k = attention.rope.call(k.transpose(0, 2, 1, 3), offset: cache&.offset || 0)
    v = v.transpose(0, 2, 1, 3)
    k, v = cache.update_and_fetch(k, v) if cache
    out = Models.scaled_dot_product_attention(q, k, v, cache: cache, scale: 32**-0.5, mask: mask)
    attention.o_proj.call(out.transpose(0, 2, 1, 3).reshape(batch, length, 128))
  end

  def reference_mlp(mlp, x)
    gate = mlp.gate_proj.call(x)
    up = mlp.up_proj.call(x)
    mlp.down_proj.call(Models::Activations.swiglu(gate, up))
  end

  def reference_block(layer, x, mask = nil, cache = nil)
    h = x + reference_attention(layer.self_attn, layer.input_layernorm.call(x), mask, cache)
    h + reference_mlp(layer.mlp, layer.post_attention_layernorm.call(h))
  end

  def assert_same_tensor(expected, actual)
    assert_equal expected.dtype, actual.dtype
    assert MX.array_equal(expected, actual), -> { "Maximum error #{MX.abs(expected - actual).max.item}" }
  end
end

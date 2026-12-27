# frozen_string_literal: true

require "tmpdir"
require_relative "../test_helper"
require_relative "../../lib/mlx_lm/tuner/lora"

class ProjectionRowsTest < Minitest::Test
  MX = MLX::Core
  Shared = MlxLm::Models::Shared

  def test_dense_and_affine_files_retain_individual_parameter_layout_and_live_decode
    if ENV["MLX_REQUIRE_GPU"] == "1" && !ENV.key?("MLX_DISABLE_COMPILE")
      assert enabled?, "Metal tests require the GPU projection path"
    end
    [["llama", MX.bfloat16, false], ["llama", MX.float16, true], ["qwen3", MX.bfloat16, true]].each do |family, dtype, affine|
      pair(family, dtype: dtype, affine: affine) do |loaded, lazy|
        attention = loaded.layers.first.self_attn
        reference = lazy.layers.first.self_attn
        assert_nil rows(reference)
        if enabled?
          assert_equal affine ? 3 : 1, rows(attention).params.size
        else
          assert_nil rows(attention)
        end
        expected = MLX::Utils.tree_flatten(lazy.parameters).to_h
        actual = MLX::Utils.tree_flatten(loaded.parameters).to_h
        assert_equal expected.keys.sort, actual.keys.sort
        expected.each do |name, value|
          assert_equal value.dtype, actual.fetch(name).dtype
          assert MX.array_equal(value, actual.fetch(name)), name
        end

        caches = [loaded, lazy].map { |model| MlxLm::Cache.make_prompt_cache(model) }
        [[1, 2, 3], [4], [5]].each do |tokens|
          x = MX.array([tokens], dtype: MX.int32)
          assert_close lazy.call(x, cache: caches.last), loaded.call(x, cache: caches.first)
          caches.first.zip(caches.last) do |a, b|
            assert_equal a.offset, b.offset
            assert_close b.keys, a.keys
            assert_close b.values, a.values
          end
        end
        if enabled?
          first_plan = loaded.layers.first.instance_variable_get(:@_decode_plan)
          assert first_plan.instance_variable_get(:@graph).instance_variable_get(:@packed)
        end
      end
    end
  end

  def test_single_token_plan_is_dropped_when_batch_size_changes
    [false, true].each do |affine|
      pair(affine: affine) do |loaded, lazy|
        layer = loaded.layers.first
        check_step(loaded, lazy)
        assert layer.instance_variable_get(:@_decode_plan) if enabled?
        check_step(loaded, lazy, batch: 2)
        assert_nil layer.instance_variable_get(:@_decode_plan)
        check_step(loaded, lazy)
        assert layer.instance_variable_get(:@_decode_plan) if enabled?
      end
    end
  end

  def test_packed_rotary_shares_only_single_token_unnormalized_heads
    # Exercise the projection trace directly, including on CPU where the
    # loader leaves the individual weights in place. Identity rows ensure
    # both sides have exactly the same inputs to the rotary embedding.
    [
      [1, 1, nil, 16, false, MX.bfloat16, 0, 1],
      [1, 1, nil, 8, true, MX.float16, 127, 1],
      [1, 1, 1e-5, 16, false, MX.float32, 255, 2],
      [1, 3, nil, 16, false, MX.float32, 31, 2],
      [2, 1, nil, 16, false, MX.float32, 7, 2],
    ].each do |batch, length, eps, dims, traditional, dtype, position, expected_calls|
      rotary = [dims, traditional, 10_000.0, 0.5]
      graph = Shared::Projections.new(nil, nil, false, 4, 2, 16, eps, rotary)
      x = MX.arange(batch * length * 128).reshape(batch, length, 128).astype(dtype)
      weight = MX.eye(128).astype(dtype)
      args = eps ? [MX.ones([16], dtype), MX.ones([16], dtype) * 0.5] : []
      args << MX.array(position, dtype: MX.int32)
      separate = graph.send(:trace, x, *MX.split(weight, [64, 96], 0), *args)
      rotations = 0
      counter = TracePoint.new(:c_call) { |t| rotations += 1 if t.self.equal?(MX) && t.method_id == :rope }
      packed = counter.enable { graph.send(:trace, x, weight, *args) }
      assert_equal expected_calls, rotations
      separate.zip(packed) { |a, b| assert_close(a, b) }
    end
  end

  def test_packed_decode_reloads_rotation_and_reuses_trimmed_positions
    pair(dtype: MX.bfloat16) do |loaded, lazy|
      caches = [loaded, lazy].map { |model| MlxLm::Cache.make_prompt_cache(model) }
      layer = loaded.layers.first
      [3, 5, 7, 9, 11].each_with_index do |token, step|
        if step == 2
          old = layer.instance_variable_get(:@_decode_plan)
          [loaded, lazy].each do |model|
            rotation = MLX::NN::RoPE.new(16, traditional: true, scale: 0.5)
            rotation.eval
            model.layers.first.self_attn.rope = rotation
          end
        elsif step == 3
          caches.flatten.each { |cache| cache.trim(2) }
        end
        x = MX.array([[token]], dtype: MX.int32)
        assert_close lazy.call(x, cache: caches.last), loaded.call(x, cache: caches.first)
        caches.first.zip(caches.last) do |a, b|
          assert_equal b.offset, a.offset
          assert_close b.keys, a.keys
          assert_close b.values, a.values
        end
        if step == 2 && enabled?
          plan = layer.instance_variable_get(:@_decode_plan)
          refute_nil old
          refute_same old, plan
          assert plan.instance_variable_get(:@graph).instance_variable_get(:@packed)
        end
      end
    end
  end

  def test_narrow_mqa_weights_keep_the_original_metal_reduction
    # A 512-wide input with one 32-wide KV head is exactly at K == 16*N.
    pair(hidden_size: 512) do |loaded, lazy|
      layer = loaded.layers.first
      assert_nil rows(layer.self_attn)
      assert_nil Shared::ProjectionRows.find(layer.mlp.gate_proj, layer.mlp.up_proj)
      check_step(loaded, lazy)
    end
    pair(hidden_size: 480) do |loaded, lazy|
      assert rows(loaded.layers.first.self_attn) if enabled?
      check_step(loaded, lazy)
    end
    pair(intermediate_size: 1) do |loaded, lazy|
      assert_nil rows(loaded.layers.first.self_attn)
      check_step(loaded, lazy)
    end
  end

  def test_mutations_replacements_and_sharing_after_warmup
    pair do |loaded, lazy|
      check_step(loaded, lazy)
      [loaded, lazy].each do |model|
        attention = model.layers.first.self_attn
        attention.k_proj.weight[:ellipsis] = MX.zeros_like(attention.k_proj.weight)
      end
      check_step(loaded, lazy)
      assert_nil rows(loaded.layers.first.self_attn)
      [loaded, lazy].each do |model|
        mlp = model.layers.first.mlp
        mlp.up_proj.weight = mlp.gate_proj.weight
      end
      check_step(loaded, lazy)
      assert_same loaded.layers.first.mlp.gate_proj.weight, loaded.layers.first.mlp.up_proj.weight
    end

    pair("qwen3", affine: true) do |loaded, lazy|
      check_step(loaded, lazy)
      [loaded, lazy].each do |model|
        layer = model.layers.first
        layer.mlp.gate_proj.scales[:ellipsis] = layer.mlp.gate_proj.scales * 0.25
      end
      check_step(loaded, lazy)
      mlp = loaded.layers.first.mlp
      assert_nil Shared::ProjectionRows.find(mlp.gate_proj, mlp.up_proj)
      [loaded, lazy].each do |model|
        attention = model.layers.first.self_attn
        attention.v_proj.biases = attention.v_proj.biases + 0.1
      end
      check_step(loaded, lazy)
      assert_nil rows(loaded.layers.first.self_attn)
    end
  end

  def test_additive_bias_and_shared_checkpoint_tensors_are_not_packed
    pair(bias: true) do |loaded, lazy|
      assert_nil rows(loaded.layers.first.self_attn)
      check_step(loaded, lazy)
    end
    pair do |loaded, lazy|
      check_step(loaded, lazy)
      [loaded, lazy].each do |model|
        attention = model.layers.first.self_attn
        [attention.q_proj, attention.k_proj, attention.v_proj].each do |projection|
          projection.bias = MX.ones([projection.weight.shape[0]]) * 0.25
        end
      end
      check_step(loaded, lazy)
      assert_nil rows(loaded.layers.first.self_attn)
    end
    pair do |_, lazy|
      attention = lazy.layers.first.self_attn
      attention.v_proj.weight = attention.k_proj.weight
      weights = MLX::Utils.tree_flatten(lazy.parameters).to_h
      Shared::ProjectionRows.prepare(lazy, weights)
      assert_nil rows(attention)
      assert_same attention.v_proj.weight, attention.k_proj.weight
    end
  end

  def test_two_models_hot_reload_and_changed_attention
    pair do |first, lazy|
      check_step(first, lazy)
      pair(seed: 42) do |second, other|
        check_step(second, other)
        check_step(first, lazy)
        first.load_weights(MLX::Utils.tree_flatten(other.parameters))
        check_step(first, other)
        assert_nil rows(first.layers.first.self_attn)
        second.layers.first.self_attn = lazy.layers.first.self_attn
        other.layers.first.self_attn = lazy.layers.first.self_attn
        check_step(second, other)
      end
    end
  end

  def test_training_gradients_and_adapter_fall_back_to_individual_projections
    pair do |loaded, lazy|
      check_step(loaded, lazy)
      x = MX.ones([1, 1, 64], MX.float32)
      gradients = [loaded, lazy].map do |model|
        layer = model.layers.first
        MX.grad(->(input) { layer.call(input, cache: MlxLm::KVCache.new).sum }).call(x)
      end
      assert_close(*gradients)
      [loaded, lazy].each(&:train)
      check_step(loaded, lazy)
      assert_nil loaded.layers.first.instance_variable_get(:@_decode_plan)
      [loaded, lazy].each do |model|
        model.eval
        attention = model.layers.first.self_attn
        MX.random_seed(71)
        adapter = MlxLm::Tuner::LoRALinear.from_base(attention.v_proj, r: 2, scale: 1.0)
        adapter.lora_b = MX.ones_like(adapter.lora_b) * 0.125
        attention.v_proj = adapter
      end
      check_step(loaded, lazy)
      assert_nil loaded.layers.first.instance_variable_get(:@_decode_plan)
    end
  end

  private

  def pair(family = "llama", dtype: MX.float32, affine: false, seed: 22, bias: false,
           hidden_size: 64, intermediate_size: 128)
    config = {
      "model_type" => family, "hidden_size" => hidden_size, "num_hidden_layers" => 2,
      "intermediate_size" => intermediate_size,
      "num_attention_heads" => hidden_size / 32, "num_key_value_heads" => 1, "head_dim" => 32,
      "vocab_size" => 128, "rms_norm_eps" => 1e-5, "tie_word_embeddings" => true,
    }
    config["attention_bias"] = true if bias
    klass, args = MlxLm::Models.get_classes(config)
    MX.random_seed(seed)
    original = klass.new(args.from_dict(config))
    if affine
      config["quantization"] = {"bits" => 4, "group_size" => 64}
      MlxLm::Quantize.quantize_model(original, nil, bits: 4, group_size: 64)
    end
    original.set_dtype(dtype)
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "config.json"), JSON.generate(config))
      original.save_weights(File.join(dir, "model.safetensors"))
      yield MlxLm::LoadUtils.load_model(dir).first, MlxLm::LoadUtils.load_model(dir, lazy: true).first
    end
  end

  def rows(attention)
    Shared::ProjectionRows.find(attention.q_proj, attention.k_proj, attention.v_proj)
  end

  def enabled?
    MX.respond_to?(:capture_guard) && Shared::GPUTraceCache.key(MX.ones([1], MX.float32))
  end

  def check_step(loaded, lazy, batch: 1)
    result = [loaded, lazy].map do |model|
      model.call(MX.array([[3]] * batch, dtype: MX.int32), cache: MlxLm::Cache.make_prompt_cache(model))
    end
    assert_close(*result)
  end

  def assert_close(expected, actual)
    assert_equal expected.dtype, actual.dtype
    assert MX.array_equal(expected, actual), -> { "Maximum error #{MX.abs(expected - actual).max.item}" }
  end
end

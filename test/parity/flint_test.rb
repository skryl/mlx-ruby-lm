# frozen_string_literal: true

require_relative "../main_model_parity_helpers"

class FlintTest < Minitest::Test
  include MainModelParityHelpers

  def test_mixed_attention_routing_and_sharding
    model = assert_main_reference("flint")
    assert_equal [MlxLm::KVCache, MlxLm::RotatingKVCache], model.make_cache.map(&:class)
    assert_equal 4, model.make_cache.last.max_size
    assert_equal 50_000.0, model.args.rope_theta
    inputs = MLX::Core.array([[0, 1, 2, 3, 4, 5]])
    expected = model.call(inputs).to_a
    assert_raises(ArgumentError) { model.call(inputs, cache: []) }
    model.train
    assert_arrays_close expected, model.call(inputs).to_a, atol: 1e-5
    model.eval
    assert_arrays_close expected, model.call(nil, input_embeddings: model.model.embed(inputs)).to_a, atol: 1e-5
    model.shard(MLX::Core.init)
    assert_arrays_close expected, model.call(inputs).to_a, atol: 1e-5
  end

  def test_individual_expert_projections
    config = main_model_config("flint").merge("tie_word_embeddings" => true)
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    weights = {"lm_head.weight" => model.model.embed_tokens.weight}
    MLX::Utils.tree_flatten(model.parameters).each do |name, tensor|
      prefix, projection = name.split(".switch_mlp.")
      if projection
        model.args.num_experts.times { |i| weights["#{prefix}.experts.#{i}.#{projection}"] = tensor[i] }
      else
        weights[name] = tensor
      end
    end
    loaded = klass.new(model.args)
    loaded.load_weights(loaded.sanitize(weights), strict: true)
    inputs = MLX::Core.array([[0, 1, 2, 3, 4, 5]])
    assert_arrays_close model.call(inputs).to_a, loaded.call(inputs).to_a, atol: 1e-5
  end

  def test_packed_int4_checkpoint_with_8_bit_embeddings
    mx = MLX::Core
    config = main_model_config("flint").merge(
      "hidden_size" => 64, "head_dim" => 16, "intermediate_size" => 64,
      "moe_intermediate_size" => 64, "shared_expert_intermediate_size" => 64
    )
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    model.eval
    predicate = lambda do |path, layer|
      next false unless layer.respond_to?(:to_quantized) && model.quant_predicate.call(path, layer)

      {group_size: 64, bits: path == "model.embed_tokens" ? 8 : 4}
    end
    MLX::NN.quantize(model, class_predicate: predicate)
    inputs = mx.array([[0, 1, 2, 3, 4, 5]])
    expected = model.call(inputs).to_a

    # flint-int4 stores packed words as bytes and omits embedding precision.
    weights = MLX::Utils.tree_flatten(model.parameters).to_h.transform_values do |tensor|
      tensor.dtype == mx.uint32 ? tensor.view(mx.uint8) : tensor
    end
    config["quantization"] = {"group_size" => 64, "bits" => 4}
    Dir.mktmpdir do |dir|
      mx.save_safetensors(File.join(dir, "model.safetensors"), weights)
      File.write(File.join(dir, "config.json"), JSON.generate(config))
      loaded, = MlxLm::LoadUtils.load_model(dir, strict: true)
      assert_equal 8, loaded.model.embed_tokens.bits
      assert_equal 4, loaded.layers.last.mlp.switch_mlp.gate_proj.bits
      assert_instance_of MLX::NN::Linear, loaded.layers.last.mlp.gate
      assert_arrays_close expected, loaded.call(inputs).to_a, atol: 1e-5
    end
  end
end

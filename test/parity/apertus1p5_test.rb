# frozen_string_literal: true

require_relative "../main_model_parity_helpers"

class Apertus1p5Test < Minitest::Test
  include MainModelParityHelpers

  def test_multimodal_checkpoint_and_standalone_text_decoder
    model = assert_main_reference("apertus1p5")
    text = main_model_config("apertus1p5").fetch("text_config")
    assert_equal 4_000_000, model.args.text.rope_theta
    assert_equal text.fetch("rope_parameters"), model.args.text.rope_scaling
    assert_equal 48, model.model.language_model.embed_tokens.weight.shape.first

    # Image and audio codes are valid inputs. Only text tokens can be predicted.
    inputs = MLX::Core.array([[0, 1, 2, 47]])
    expected = model.call(inputs)
    assert_equal [1, 4, 32], expected.shape
    weights = MLX::Utils.tree_flatten(model.parameters).to_h
    checkpoint = weights.merge(
      "model.vision_tokenizer.quant_conv.weight" => MLX::Core.zeros([4, 4]),
      "model.audio_tokenizer.head.linear.weight" => MLX::Core.zeros([4, 4])
    )
    weights.each do |key, value|
      checkpoint[key] = value.reshape(1) if key.end_with?("alpha_p", "alpha_n")
    end
    sanitized = model.sanitize(checkpoint)
    assert_equal weights.keys.sort, sanitized.keys.sort
    assert_equal weights.size + 2, checkpoint.size
    model.load_weights(sanitized, strict: true)

    klass, args = MlxLm::Models.get_classes(text)
    assert_equal MlxLm::Models::Apertus::Model, klass
    flat = text.except("rope_parameters").merge("rope_theta" => 4_000_000, "rope_scaling" => text["rope_parameters"])
    decoder = klass.new(args.from_dict(flat))
    decoder.load_weights(sanitized.transform_keys { |key| key.sub("model.language_model.", "model.") }, strict: true)
    assert_arrays_close expected.to_a, decoder.call(inputs).to_a, atol: 1e-5
    assert_raises(ArgumentError) { args.from_dict(text.except("rope_parameters")) }
  end

  def test_nested_embedding_choice_overrides_checkpoint_default
    config = main_model_config("apertus1p5").merge("tie_word_embeddings" => true)
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    assert model.args.text.tie_word_embeddings
    assert_empty model.sanitize("lm_head.weight" => MLX::Core.zeros([48, 16]))
    inputs = MLX::Core.array([[47, 0]])
    decoder = model.model.language_model
    expected = decoder.embed_tokens.as_linear(decoder.call(inputs))[:ellipsis, 0...32]
    assert_arrays_close expected.to_a, model.call(inputs).to_a, atol: 1e-5
    config["text_config"]["tie_word_embeddings"] = false
    refute args.from_dict(config).text.tie_word_embeddings
  end
end

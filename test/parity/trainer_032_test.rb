# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class Trainer032Test < Minitest::Test
  include ParityTestHelpers

  MX = MLX::Core
  T = MlxLm::Tuner
  DATA = [[[1, 3, 5, 7], 2], [[2, 4, 6, 8], 1], [[4, 6, 8], 0], [[5, 8, 9, 2, 3], 0]].freeze

  class RecordingCallback < T::TrainingCallback
    attr_reader :training, :validation

    def initialize
      @training, @validation = [], []
    end

    def on_train_loss_report(info) = @training << info
    def on_val_loss_report(info) = @validation << info
  end

  def model
    klass, args = MlxLm::Models.get_classes("model_type" => "llama")
    klass.new(args.from_dict(
      "model_type" => "llama", "hidden_size" => 16, "vocab_size" => 16,
      "num_hidden_layers" => 1, "intermediate_size" => 24, "num_attention_heads" => 2,
      "num_key_value_heads" => 2, "rms_norm_eps" => 1e-6, "tie_word_embeddings" => true
    ))
  end

  def test_local_datasets_padding_truncation_and_worker_partitions
    tokenizer = MlxLm::LoadUtils.load_tokenizer(File.join(fixtures_dir, "gpt2_tokenizer"))
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "train.jsonl"), "{\"text\":\"Hello there\"}\n{\"text\":\"Hello\"}\n")
      File.write(File.join(dir, "valid.jsonl"), "{\"prompt\":\"a\",\"completion\":\"b\"}\n")
      train, valid, test = T.load_local_dataset(dir, tokenizer)
      assert_instance_of T::TextDataset, train
      assert_instance_of T::CompletionsDataset, valid
      assert_empty test
      assert_equal [2, 33], T.iterate_batches(train, batch_size: 2).first[0].shape
      assert_raises(ArgumentError) { T.create_dataset([{text: "a"}], tokenizer, mask_prompt: true) }
      assert_raises(ArgumentError) { T.create_dataset([{other: 1}], tokenizer) }
    end
    batch, lengths = T.iterate_batches(DATA, batch_size: 4, max_seq_length: 4).first
    assert_equal [[4, 6, 8, 0], [1, 3, 5, 7], [2, 4, 6, 8], [5, 8, 9, 2]], batch.to_a
    assert_equal [[0, 3], [2, 4], [1, 4], [0, 4]], lengths.to_a
    group = Struct.new(:rank, :size).new(1, 2)
    other, = T.iterate_batches(DATA, batch_size: 4, max_seq_length: 4, comm_group: group).first
    assert_equal [batch.to_a[1], batch.to_a[3]], other.to_a
    assert_raises(ArgumentError) { T.iterate_batches(DATA, batch_size: 3, comm_group: group) }
    assert_raises(ArgumentError) { T.iterate_batches(DATA, batch_size: 8) }
  end

  def test_masked_loss_and_evaluation_match_python
    net = model
    batch, lengths = T.iterate_batches(DATA, batch_size: 4, max_seq_length: 6).first
    logits = net.call(batch[:all, 0...-1]).to_a
    expected = python_eval(<<~PY)
      import json, mlx.core as mx
      from mlx_lm.tuner.trainer import default_loss
      scores = mx.array(#{logits.to_json})
      loss, count = default_loss(lambda x: scores, mx.array(#{batch.to_a.to_json}), mx.array(#{lengths.to_a.to_json}))
      print(json.dumps([loss.item(), count.item()]))
    PY
    score, count = T.default_loss(net, batch, lengths)
    assert_in_delta expected.first, score.item, 1e-5
    assert_equal expected.last, count.item
    calls = 0
    result = T.evaluate(net, DATA, batch_size: 2, max_seq_length: 6, progress_callback: -> { calls += 1 })
    assert_equal 2, calls
    assert_in_delta expected.first, result, 1e-5
  end

  def test_accumulation_validation_and_adapter_save_with_checkpointing
    Dir.mktmpdir do |dir|
      net = model
      net.freeze
      original = net.layers.first.method(:call)
      T.apply_lora_layers(net, num_layers: 1, config: {keys: ["self_attn.v_proj"], rank: 2, scale: 1.0})
      adapter = net.layers.first.self_attn.v_proj
      before = adapter.linear.weight.to_a
      optimizer = MLX::Optimizers::Adam.new(learning_rate: 0.01)
      callback = RecordingCallback.new
      file = File.join(dir, "adapters.safetensors")
      args = T::TrainingArgs.new(batch_size: 2, iters: 3, max_seq_length: 6, adapter_file: file,
                                 grad_accumulation_steps: 2, grad_checkpoint: true, val_batches: 1,
                                 steps_per_eval: 3, steps_per_save: 2, steps_per_report: 2)
      T.train(net, optimizer, DATA, val_dataset: DATA, args: args, seed: 10, training_callback: callback)
      assert_equal 2, optimizer.step
      assert_equal [2, 3], callback.training.map { |point| point.fetch(:iteration) }
      assert_equal [0, 2], callback.validation.map { |point| point.fetch(:iteration) }
      assert callback.training.all? { |point| point[:train_loss].finite? && point[:trained_tokens].positive? }
      assert File.file?(File.join(dir, "0000002_adapters.safetensors"))
      state = MX.load(file)
      assert_equal %w[model.layers.0.self_attn.v_proj.lora_a model.layers.0.self_attn.v_proj.lora_b], state.keys.sort
      assert_equal adapter.lora_b.to_a, state.values_at("model.layers.0.self_attn.v_proj.lora_b").first.to_a
      assert_operator MX.max(MX.abs(adapter.lora_b)).item, :>, 0
      assert_equal before, adapter.linear.weight.to_a
      assert_equal original.owner, net.layers.first.method(:call).owner
      assert_equal original.source_location, net.layers.first.method(:call).source_location
      refute_includes net.layers.first.singleton_methods(false), :call
      assert_raises(ArgumentError) do
        T.train(net, optimizer, DATA, args: T::TrainingArgs.new(grad_accumulation_steps: 0))
      end
    end
  end

  def test_schedule_and_warmup
    schedule = T.build_schedule(name: "cosine_decay", arguments: [0.5, 10, 0.1], warmup: 2)
    assert_arrays_close [0, 0.25, 0.5, 0.5, 0.1], [0, 1, 2, 3, 13].map { |step| schedule.call(step) }
    assert_in_delta 0.25, schedule.call(MX.array(1)).item, 1e-5
    assert_raises(ArgumentError) { T.build_schedule("name" => "unknown", "arguments" => []) }
  end
end

# frozen_string_literal: true

require "minitest/autorun"
require_relative "../benchmark/architectures"

class ArchitectureBenchmarkTest < Minitest::Test
  Suite = ArchitectureBenchmark
  Metrics = Suite::Metrics

  def test_options_distinguish_synchronized_and_grouped_workloads
    defaults = Suite.parse([])
    assert_equal "cpu", defaults.fetch(:device)
    assert_equal Suite::PROMPTS.size, defaults.fetch(:group_size)
    assert defaults.fetch(:rounds).even?
    assert_operator defaults.fetch(:warmup), :>=, Suite::PROMPTS.size
    refute defaults[:profile]
    assert Suite.parse(%w[--profile])[:profile]
    opts = Suite.parse(%w[--models llama,Klear --mode sync --device gpu --calls 5])
    assert_equal %w[llama Klear], opts.fetch(:models)
    assert_equal 1, opts.fetch(:group_size)
    assert_equal "gpu", opts.fetch(:device)
    assert_equal 5, opts.fetch(:calls)
    assert_raises(ArgumentError) { Suite.parse(%w[--warmup 0]) }
    assert_raises(ArgumentError) { Suite.parse(%w[--calls 1]) }
    assert_raises(ArgumentError) { Suite.parse(%w[--rounds 0]) }
    assert_raises(ArgumentError) { Suite::Runner.new(Suite.parse(%w[--models llama,llama])) }
    assert_raises(ArgumentError) { Suite::Runner.new(Suite.parse(%w[--models unknown])) }
  end

  def test_median_of_paired_speedups_precedes_aggregation
    pairs = [[2, 1], [10, 20], [100, 100]].map do |ruby, python|
      {ruby_ns: ruby * 1_000_000, python_ns: python * 1_000_000}
    end
    result = Metrics.measure(pairs, 2)
    assert_equal 5.0, result.fetch(:ruby_ms)
    assert_equal 10.0, result.fetch(:python_ms)
    # The ratio of independent medians would be 2. The paired median is 1.
    assert_equal 1.0, result.fetch(:speedup)
    assert_raises(ArgumentError) { Metrics.measure([{ruby_ns: 0, python_ns: 4}], 2) }
  end

  def test_every_model_has_equal_weight_and_both_trial_orders_are_preserved
    rows = [result("attention", 4, 2), result("attention_moe", 300, 600)]
    summary = Metrics.summary(rows)
    stats = summary.fetch(:speedup)
    assert_in_delta 1.0, stats.fetch(:geomean)
    assert_in_delta 1.25, stats.fetch(:mean)
    assert_equal 1, summary.fetch(:at_least_python)
    assert_equal 0.5, summary.dig(:families, "attention", :speedup, :median)
    assert_equal 2.0, summary.dig(:families, "attention_moe", :speedup, :median)
    interval = summary.fetch(:geomean_interval)
    assert_in_delta 1.0, interval.fetch(:low)
    assert_in_delta 1.0, interval.fetch(:high)

    # Two Ruby-first pairs and two Python-first pairs with opposite biases.
    # Resampling across the order groups would create spurious variation.
    rows.first[:pairs].each { |pair| pair[:python_ns] *= 3 if pair[:first] == :ruby }
    fixed = Metrics.geomean_interval(rows, draws: 100)
    assert_equal fixed.fetch(:low), fixed.fetch(:high)
    rows.first[:pairs][0][:python_ns] *= 5
    varied = Metrics.geomean_interval(rows, draws: 100)
    assert_operator varied.fetch(:high), :>, varied.fetch(:low)
    assert_equal varied, Metrics.geomean_interval(rows, draws: 100)
  end

  def test_an_incomplete_registry_has_no_speed_summary
    rows = [result("attention", 100, 200), {status: "failed"}, {status: "pending"}]
    assert_equal({requested: 3, passed: 1, failed: 1, pending: 1}, Metrics.summary(rows))
    rows.first[:pairs] = rows.first[:pairs].take(2)
    assert_nil Metrics.geomean_interval(rows.take(1))
  end

  def test_fixture_families_include_wrappers_and_implicit_experts
    fixtures = ModelCoverage.configs
    families = fixtures.transform_values { |config| Metrics.family(config) }
    assert_empty Metrics::HYBRID - fixtures.keys
    assert_equal "attention", families.fetch("llama4_text")
    %w[dbrx phixtral llama4].each { |name| assert_equal "attention_moe", families.fetch(name) }
    assert_equal "recurrent_or_hybrid", families.fetch("qwen3_5")
    assert_equal "recurrent_or_hybrid_moe", families.fetch("qwen4_exp")
  end

  def test_worker_propagates_its_device_and_errors
    script = <<~'RUBY'
      require "json"
      $stdout.sync = true
      $stdin.each_line do |line|
        case JSON.parse(line).fetch("op")
        when "device" then puts JSON.generate(device: ENV.fetch("MLX_DEFAULT_DEVICE"))
        when "fail" then puts JSON.generate(error: "bad logits")
        else exit! 17
        end
      end
    RUBY
    worker = Suite::Worker.new("fake", Suite.parse(%w[--device gpu]), RbConfig.ruby, "-e", script)
    assert_equal "gpu", worker.request("device").fetch(:device)
    assert_match(/bad logits/, assert_raises(RuntimeError) { worker.request("fail") }.message)
    assert_match(/exited/, assert_raises(RuntimeError) { worker.request("crash") }.message)
  ensure
    worker&.close
  end

  private

  def result(family, ruby_ns, python_ns)
    pairs = %i[ruby python ruby python].map { |first| {first: first, ruby_ns: ruby_ns, python_ns: python_ns} }
    {status: "passed", family: family, pairs: pairs, **Metrics.measure(pairs, 4)}
  end
end

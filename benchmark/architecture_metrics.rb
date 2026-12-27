# frozen_string_literal: true

module ArchitectureBenchmark
  module Metrics
    # Recurrent, state-space, linear attention and convolutional token mixers.
    # The other fixtures use attention, including sparse and latent attention.
    HYBRID = %w[
      bailing_hybrid bailing_moe_linear bailing_moe_v3 falcon_h1 gear
      granitemoehybrid jamba kimi_k3 kimi_linear lfm2 lfm2-vl lfm2_moe
      lfm3 mamba mamba2 nemotron_h olmo_hybrid plamo2 prism_hadamard_qwen35
      qwen3_5 qwen3_5_moe qwen3_next qwen4_exp recurrent_gemma rwkv7
    ].freeze

    module_function

    def family(config)
      name = config.fetch("model_type")
      text = config.fetch("text_config", config)
      mixer = HYBRID.include?(name) ? "recurrent_or_hybrid" : "attention"
      # DBRX nests its experts under ffn_config. Phixtral defaults to four.
      options = text.fetch("ffn_config", text)
      counts = options.values_at("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
      experts = name == "phixtral" || counts.compact.any? { |n| n > 1 }
      experts ? "#{mixer}_moe" : mixer
    end

    def percentile(values, fraction)
      sorted = values.sort
      index = (sorted.size - 1) * fraction
      lo = sorted.fetch(index.floor)
      lo + (sorted.fetch(index.ceil) - lo) * (index % 1)
    end

    def distribution(values)
      {
        mean: values.sum.fdiv(values.size),
        geomean: Math.exp(values.sum { |x| Math.log(x) }.fdiv(values.size)),
        min: values.min, p10: percentile(values, 0.1), median: percentile(values, 0.5),
        p90: percentile(values, 0.9), max: values.max,
      }
    end

    def speedup(pair)
      python, ruby = pair.fetch_values(:python_ns, :ruby_ns)
      raise ArgumentError, "nonpositive elapsed time" unless python.positive? && ruby.positive?

      python.fdiv(ruby)
    end

    def measure(pairs, calls)
      {
        ruby_ms: percentile(pairs.map { |p| p.fetch(:ruby_ns) }, 0.5) / (1e6 * calls),
        python_ms: percentile(pairs.map { |p| p.fetch(:python_ns) }, 0.5) / (1e6 * calls),
        speedup: percentile(pairs.map { |pair| speedup(pair) }, 0.5),
      }
    end

    # Resample paired rounds, preserving the number of Ruby-first and
    # Python-first trials per model. Every replicate covers the same registry.
    def geomean_interval(rows, draws: 2_000, seed: 19)
      rng = Random.new(seed)
      log_sums = Array.new(draws, 0.0)
      rows.each do |row|
        groups = row.fetch(:pairs).group_by { |pair| pair.fetch(:first) }.values
        return nil if groups.size != 2 || groups.any? { |group| group.size < 2 }

        strata = groups.map { |group| group.map { |pair| speedup(pair) } }
        draws.times do |i|
          sample = strata.flat_map { |values| Array.new(values.size) { values.sample(random: rng) } }
          log_sums[i] += Math.log(percentile(sample, 0.5))
        end
      end
      results = log_sums.map { |total| Math.exp(total / rows.size) }
      {
        draws: draws, seed: seed, level: 0.95,
        low: percentile(results, 0.025), high: percentile(results, 0.975),
      }
    end

    def summary(rows, bootstrap: true)
      counts = rows.map { |row| row.fetch(:status) }.tally
      result = {
        requested: rows.size, passed: counts.fetch("passed", 0),
        failed: counts.fetch("failed", 0), pending: counts.fetch("pending", 0),
      }
      # Never present survivor-only averages as a complete suite.
      return result if rows.empty? || result[:passed] != rows.size

      speeds = rows.map { |row| row.fetch(:speedup) }
      groups = rows.group_by { |row| row.fetch(:family) }
      result.merge!(
        speedup: distribution(speeds),
        ruby_over_python: distribution(speeds.map { |x| 1.0 / x }),
        at_least_python: speeds.count { |x| x >= 1 },
        ruby_ms: distribution(rows.map { |row| row.fetch(:ruby_ms) }),
        python_ms: distribution(rows.map { |row| row.fetch(:python_ms) }),
        families: groups.transform_values do |family|
          {count: family.size, speedup: distribution(family.map { |row| row.fetch(:speedup) })}
        end,
      )
      result[:geomean_interval] = geomean_interval(rows) if bootstrap
      result
    end
  end
end

# frozen_string_literal: true

require "digest"
require "fileutils"
require "json"
require "open3"
require "optparse"
require "rbconfig"
require "time"
require "tmpdir"
require_relative "../test/model_coverage"
require_relative "architecture_metrics"

# A measurement is a pair of completed workloads. Processes stay alive across
# models, but only one runtime evaluates at a time. No work is timed by IPC.
module ArchitectureBenchmark
  RELEASE_SHA = "93e6d4a6447b3080861985947f0820e76fcb957d"
  PROMPTS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12],
             [7, 3, 8, 4, 10, 5], [4, 10, 2, 8, 6, 1]].freeze

  class Worker
    def initialize(language, options, *command)
      @language = language
      @timeout = options.fetch(:timeout)
      device = options.fetch(:device)
      env = {"MLX_DEFAULT_DEVICE" => device, "DEVICE" => device, "HF_HUB_OFFLINE" => "1"}
      @input, @output, @process = Open3.popen2(env, *command)
    end

    def request(op, **data)
      @input.puts(JSON.generate(data.merge(op: op)))
      unless IO.select([@output], nil, nil, @timeout)
        raise "#{@language} #{op} timed out after #{@timeout}s"
      end
      line = @output.gets
      raise "#{@language} exited during #{op} (#{@process.value})" unless line

      result = JSON.parse(line, symbolize_names: true)
      raise "#{@language} #{op}: #{result[:error]}" if result[:error]

      result
    end

    def close
      @input.close
      unless @process.join(3)
        Process.kill("KILL", @process.pid)
        @process.join
      end
    rescue Errno::ESRCH
      # Already terminated.
    ensure
      @output.close
    end
  end

  class Runner
    def initialize(options)
      @options = options
      @configs = ModelCoverage.configs
      entries = ModelCoverage.entries
      selected = options[:models] || entries.keys
      unknown = selected - entries.keys
      raise ArgumentError, "Unknown model(s): #{unknown.join(', ')}" unless unknown.empty?
      raise ArgumentError, "Expected unique model names" if selected.empty? || selected.uniq != selected

      @rows = selected.sort.map do |name|
        entry = entries.fetch(name)
        {
          name: name, family: Metrics.family(@configs.fetch(name)),
          fixture: entry.fetch("fixture"), reference: entry.fetch("reference"),
          status: "pending", pairs: [],
        }
      end
      @report = {
        benchmark: "synthetic_forward", format_version: 1, started_at: Time.now.utc.iso8601,
        scope: selected.sort == entries.keys ? "registry" : "subset",
        settings: options.slice(:device, :mode, :group_size, :rounds, :calls, :warmup, :timeout, :profile),
        prompts: PROMPTS, environment: ENV.to_h.slice(
          "MLX_DISABLE_COMPILE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "RUBY_YJIT_ENABLE"
        ),
        references: {}, models: @rows,
      }
      @output = options.fetch(:output)
      @workers = {}
    end

    def run
      start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      FileUtils.mkdir_p(File.dirname(@output))
      save
      Dir.mktmpdir("mlx-lm-forward") do |tmp|
        @rows.group_by { |row| row[:reference] }.each do |reference, rows|
          run_group(reference, rows, tmp)
        end
      end
      @report[:elapsed_seconds] = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start
      save(final: true)
      summary = @report.fetch(:summary)
      puts "#{summary[:passed]}/#{summary[:requested]} models passed (#{@report[:scope]}). #{@output}"
      return false unless summary[:speedup]

      stats = summary.fetch(:speedup)
      puts format("Ruby speedup (Python ms / Ruby ms): geomean %.4fx, mean %.4fx, median %.4fx",
                  stats[:geomean], stats[:mean], stats[:median])
      if (interval = summary[:geomean_interval])
        puts format("95%% paired bootstrap interval %.4fx to %.4fx. %d models at least as fast as Python.",
                    interval[:low], interval[:high], summary[:at_least_python])
      end
      true
    end

    private

    # Snapshot both pinned revisions, including the upstream test math needed by
    # the Muse Spark CPU reference. Never change the submodule or fetch at runtime.
    def archive(reference, tmp)
      release = reference == ModelCoverage::RELEASE
      revision = release ? RELEASE_SHA : ModelCoverage::MAIN_SHA
      source = File.join(tmp, revision)
      Dir.mkdir(source)
      paths = ["mlx_lm"]
      paths << "tests/test_kernels.py" if release
      git = ["git", "-C", @options.fetch(:reference), "archive", revision, *paths]
      unless Open3.pipeline(git, ["tar", "-xf", "-", "-C", source]).all?(&:success?)
        raise "Missing Python source. Fetch #{revision} in #{@options.fetch(:reference)}"
      end
      # setuptools-scm generates this module only during installation.
      version = release ? reference : "0+git.#{revision}"
      File.write(File.join(source, "mlx_lm", "_version.py"), "__version__ = #{version.inspect}\n")
      @report[:references][reference] = revision
      source
    end

    def run_group(reference, rows, tmp)
      source = archive(reference, tmp)
      kind = reference == ModelCoverage::RELEASE ? "release" : "development"
      rows.each do |row|
        start_workers(source, kind) if @workers.empty?
        begin
          Dir.mktmpdir("model", tmp) { |dir| measure(row, dir) }
          puts format("%-26s Ruby %8.4f ms  Python %8.4f ms  %7.3fx  %s", row[:name],
                      row[:ruby_ms], row[:python_ms], row[:speedup], row[:notes].join(", "))
        rescue StandardError => e
          fail_row(row, e)
          # The next architecture must still run if a native worker exited.
          stop_workers
        end
        save
      end
    rescue StandardError => e
      warn e.full_message
      rows.each { |row| fail_row(row, e) if row[:status] == "pending" }
    ensure
      stop_workers
    end

    def start_workers(source, kind)
      ruby = @workers[:ruby] = Worker.new("Ruby", @options, RbConfig.ruby,
                                         File.join(__dir__, "architecture_worker.rb"))
      info = ruby.request("info")
      names = info.delete(:registry)
      raise "Model registry and fixtures differ" unless names == @configs.keys.sort

      @report[:ruby] = info
      python = @workers[:python] = Worker.new("Python", @options, ENV.fetch("PYTHON_BIN", "python3"),
                                             "-B", File.join(__dir__, "architecture_worker.py"), source, kind)
      @report[:python] = python.request("info")
      unless @report[:python][:device] == info[:device] &&
             @report[:python].dig(:device_info, :device_name) == info.dig(:device_info, :device_name)
        raise "Ruby and Python selected different devices"
      end
      unless @report[:python][:mlx] == "0.33.0" && info[:mlx].start_with?("0.33.")
        raise "Expected Python MLX 0.33.0 and Ruby MLX 0.33.x"
      end
    end

    def stop_workers
      @workers.each_value(&:close)
      @workers.clear
    end

    def measure(row, dir)
      name = row.fetch(:name)
      ruby, python = @workers.values_at(:ruby, :python)
      prompts = name == "olmo" ? PROMPTS.map { |p| p.take(1) } : PROMPTS
      data = {
        config: @configs.fetch(name), prompts: prompts, checkpoint: File.join(dir, "weights.safetensors"),
        logits: File.join(dir, "initial.safetensors"), group_size: @options.fetch(:group_size),
        calls: @options.fetch(:calls),
      }
      row[:input_shape] = [1, prompts.first.size]
      row[:atol] = %w[prism_hadamard_qwen35 muse_spark].include?(name) ? 1e-3 : 1e-4
      initial = python.request("prepare", **data)
      row[:initial_ns] = {
        python: initial.delete(:initial_ns),
        ruby: ruby.request("prepare", **data).fetch(:initial_ns),
      }
      row.merge!(initial)
      row[:checkpoint_sha256] = Digest::SHA256.file(data[:checkpoint]).hexdigest
      row[:initial_error] = python.request("check", logits: data[:logits], atol: row[:atol]).fetch(:max_abs_error)

      row[:warmup_ns] = @workers.transform_values do |worker|
        worker.request("warmup", warmup: @options.fetch(:warmup)).fetch(:elapsed_ns)
      end
      index = @rows.index(row)
      @options.fetch(:rounds).times do |round|
        order = (index + round).even? ? %i[ruby python] : %i[python ruby]
        elapsed = order.to_h { |lang| [lang, @workers.fetch(lang).request("measure").fetch(:elapsed_ns)] }
        row[:pairs] << {first: order.first, ruby_ns: elapsed[:ruby], python_ns: elapsed[:python]}
      end

      logits = File.join(dir, "timed.safetensors")
      ruby.request("save", logits: logits)
      row[:timed_error] = python.request("check", logits: logits, atol: row[:atol]).fetch(:max_abs_error)
      row.merge!(Metrics.measure(row.fetch(:pairs), data[:calls]))
      if @options[:profile]
        row[:profile] = @workers.transform_values { |worker| worker.request("profile") }
      end
      row[:status] = "passed"
    end

    def fail_row(row, exception)
      row.merge!(status: "failed", error: exception.message)
      warn "#{row[:name]}: #{exception.message}"
    end

    def save(final: false)
      @report[:summary] = Metrics.summary(@rows, bootstrap: final)
      temp = "#{@output}.#{$$}.tmp"
      File.write(temp, JSON.pretty_generate(@report) + "\n")
      File.rename(temp, @output)
    end
  end

  def self.parse(argv)
    options = {
      device: "cpu", mode: "sustained", rounds: 8, calls: 32, warmup: 8, timeout: 180,
      reference: File.join(ModelCoverage::ROOT, "mlx-lm"),
    }
    parser = OptionParser.new do |o|
      o.banner = "Usage: ruby benchmark/architectures.rb [options]"
      o.on("--device DEVICE", %w[cpu gpu], "cpu (default) or gpu (Metal required)") { |v| options[:device] = v }
      o.on("--mode MODE", %w[sustained sync], "sustained (default) or sync") { |v| options[:mode] = v }
      o.on("--models LIST", Array, "Comma-separated registry names (default all)") { |v| options[:models] = v }
      o.on("--rounds N", Integer, "Paired rounds per model (8)") { |v| options[:rounds] = v }
      o.on("--calls N", Integer, "Forward calls per round per runtime (32)") { |v| options[:calls] = v }
      o.on("--warmup N", Integer, "Untimed calls per runtime (8)") { |v| options[:warmup] = v }
      o.on("--profile", "Collect graph, evaluation and memory diagnostics after timing") { options[:profile] = true }
      o.on("--timeout N", Integer, "Seconds per worker command (180)") { |v| options[:timeout] = v }
      o.on("--reference PATH", "Local Python mlx-lm git repository") { |v| options[:reference] = v }
      o.on("--output PATH", "JSON report file") { |v| options[:output] = v }
    end
    parser.parse!(argv)
    raise ArgumentError, "Unexpected arguments: #{argv.join(' ')}" unless argv.empty?
    raise ArgumentError, "Timeout must be positive" unless options[:timeout].positive?
    %i[warmup rounds calls].each do |key|
      raise ArgumentError, "#{key} must be at least 2" if options[key] < 2
    end
    options[:group_size] = options[:mode] == "sync" ? 1 : PROMPTS.size
    options[:output] ||= File.join("tmp", "architectures-#{options[:device]}-#{options[:mode]}.json")
    options
  end
end

if $PROGRAM_NAME == __FILE__
  $stdout.sync = true
  begin
    options = ArchitectureBenchmark.parse(ARGV)
    exit ArchitectureBenchmark::Runner.new(options).run
  rescue OptionParser::ParseError, ArgumentError => e
    abort e.message
  end
end

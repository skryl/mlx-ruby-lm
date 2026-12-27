# frozen_string_literal: true

# Keep the worker alive across models. Only the loop inside measure is timed.
# Resolve both Ruby libraries from the caller's Bundler, GEM_PATH or RUBYLIB.
require "digest"
require "json"
require "mlx_lm"

class RubyForwards
  MX = MLX::Core

  def info
    raise "MLX native extension unavailable" unless MLX.native_available?

    name = ENV.fetch("MLX_DEFAULT_DEVICE")
    device = name == "gpu" ? MX.gpu : MX.cpu
    raise "Metal unavailable" if name == "gpu" && !MX.metal_is_available
    raise "MLX did not select #{name}" unless MX.is_available(device) && MX.default_device == device
    raise "MLX evaluation failed" unless MX.arange(4, stream: device).sum.item == 6

    libraries = $LOADED_FEATURES.grep(%r{/(?:mlx(?:_lm)?\.rb|mlx/native\.(?:so|bundle))\z})
    if (runtime = ENV["BENCHMARK_MLX_LIBRARY"])
      mapped = File.readlines("/proc/self/maps").map { |line| line.split.last }.uniq
      raise "Ruby is using a different MLX binary" unless mapped.include?(File.realpath(runtime))

      libraries << runtime
    end
    {
      ruby: RUBY_DESCRIPTION, mlx: MLX::VERSION, mlx_lm: MlxLm::VERSION,
      device: name, device_info: MX.device_info(device),
      inference_fusion: ENV["MLX_LM_FUSE_INFERENCE"],
      registry: MlxLm::Models::REGISTRY.keys.sort,
      libraries: libraries, cached_gem_sha256: cached_gem_hashes(libraries),
    }
  end

  # A source checkout may have no cached gem. Only associate a gem with a
  # worker if the runtime actually resolved one of its libraries from there.
  def cached_gem_hashes(libraries)
    return {} unless defined?(Gem.loaded_specs)

    %w[mlx mlx-ruby-lm].filter_map do |name|
      spec = Gem.loaded_specs[name]
      next unless spec && libraries.any? { |path| path.start_with?("#{spec.full_gem_path}/") }
      next unless spec.respond_to?(:cache_file) && File.file?(spec.cache_file)

      [spec.full_name, Digest::SHA256.file(spec.cache_file).hexdigest]
    end.to_h
  end

  def prepare(request)
    @model = @last = @batches = nil
    GC.start
    config = request.fetch("config")
    klass, args = MlxLm::Models.get_classes(config)
    @model = klass.new(args.from_dict(config))
    @model.load_weights(request.fetch("checkpoint"), strict: true)
    @model.eval
    @inputs = request.fetch("prompts").map { |ids| MX.array([ids], dtype: MX.int32) }
    MX.eval(*@inputs)
    @group_size = request.fetch("group_size")
    @batches = batches(request.fetch("calls"))
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
    @last = @inputs.map { |input| @model.call(input) }
    MX.eval(*@last)
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond) - start
    save(request.fetch("logits"))
    {initial_ns: elapsed}
  end

  def batches(count)
    @inputs.cycle.take(count).each_slice(@group_size).to_a
  end

  def measure(groups)
    model = @model
    outputs = nil
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
    groups.each do |group|
      outputs = group.map { |input| model.call(input) }
      MX.eval(*outputs)
    end
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond) - start
    @last = outputs
    {elapsed_ns: elapsed}
  end

  def save(path)
    MX.save_safetensors(path, @last.each_with_index.to_h { |output, i| [i.to_s, output] })
    {}
  end

  # An extra round with instrumentation. Leave the timed loop unchanged.
  def profile
    GC.start
    MX.reset_peak_memory
    start_bytes = MX.get_active_memory
    before = GC.stat
    graph = evaluation = 0
    @batches.each do |group|
      start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
      outputs = group.map { |input| @model.call(input) }
      built = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
      MX.eval(*outputs)
      graph += built - start
      evaluation += Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond) - built
    end
    after = GC.stat
    {
      graph_ns: graph, eval_ns: evaluation, start_bytes: start_bytes, end_bytes: MX.get_active_memory,
      peak_bytes: MX.get_peak_memory, objects: after[:total_allocated_objects] - before[:total_allocated_objects],
      collections: after[:count] - before[:count], gc_ms: after[:time] - before[:time],
    }
  end

  def execute(request)
    case request.fetch("op")
    when "info" then info
    when "prepare" then prepare(request)
    when "warmup" then measure(batches(request.fetch("warmup")))
    when "measure" then measure(@batches)
    when "profile" then profile
    when "save" then save(request.fetch("logits"))
    else raise ArgumentError, "unknown request"
    end
  end
end

if $PROGRAM_NAME == __FILE__
  # Keep diagnostics from model code off the JSON response stream.
  channel = $stdout
  $stdout = $stderr
  worker = RubyForwards.new
  $stdin.each_line do |line|
    result = begin
      worker.execute(JSON.parse(line))
    rescue StandardError, NotImplementedError => e
      warn e.full_message
      {error: "#{e.class}: #{e.message}"}
    end
    channel.puts(JSON.generate(result))
    channel.flush
  end
end

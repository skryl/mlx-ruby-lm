# frozen_string_literal: true
require "json"
require "mlx_lm"
$stdout.sync = true
path, name, device = ARGV
mx = MLX::Core
raise unless MLX::VERSION.start_with?("0.33.") && MlxLm::VERSION.start_with?("0.33.")
target = device == 'gpu' ? mx.gpu : mx.cpu
raise if device == 'gpu' && !mx.metal_is_available
raise unless mx.default_device == target
if (library = ENV["BENCHMARK_MLX_LIBRARY"])
  mapped = File.readlines("/proc/self/maps").map { |line| line.split.last }
  raise "Unexpected Ruby MLX runtime" unless mapped.include?(File.realpath(library))
end
model, = MlxLm.load(path)
specs = JSON.parse(File.read(File.join(__dir__, "models.json")))
prompt = mx.array(specs.fetch(name).fetch("prompt"), mx.int32)
mx.eval(prompt)
mx.synchronize
puts JSON.generate(
  ready: true, lang: "Ruby", language_version: RUBY_VERSION, mlx: MLX::VERSION,
  mlx_lm: MlxLm::VERSION, device: mx.device_info(target).fetch("device_name")
)

# Only the optional post-benchmark pass wraps the model. Keep the regular
# sampler, prompt cache and asynchronous generation pipeline intact.
def profile(model, prompt, steps)
  mx = MLX::Core
  cache = MlxLm::Cache.make_prompt_cache(model)
  forwards, emissions, ids = [], [], []
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond)
  clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC, :nanosecond) - start }
  measured = lambda do |*args, **kwargs|
    entered = clock.call
    result = model.call(*args, **kwargs)
    forwards << [entered, clock.call]
    result
  end
  generation = MlxLm::Generate.generate_step(prompt, measured, prompt_cache: cache, max_tokens: steps + 1)
  generation.each do |id, _|
    emissions << [clock.call, mx.get_active_memory, mx.get_cache_memory, GC.stat(:count)]
    ids << id
  end
  mx.synchronize
  {forwards: forwards, emissions: emissions, ids: ids}
end

STDIN.each_line do |line|
  n = Integer(line)
  break if n.zero?
  if n.negative?
    puts JSON.generate(profile(model, prompt, -n))
    next
  end
  tokens = []
  mx.reset_peak_memory
  active = mx.get_active_memory
  before = GC.stat
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  first = nil
  MlxLm::Generate.generate_step(prompt, model, max_tokens: n + 1).each do |id, _|
    first ||= Process.clock_gettime(Process::CLOCK_MONOTONIC)
    tokens << id
  end
  stop = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  mx.synchronize
  after = GC.stat
  raise unless tokens.size == n + 1
  puts JSON.generate(
    first_s: first - start, decode_s: stop - first, ids: tokens,
    start_bytes: active, end_bytes: mx.get_active_memory, peak_bytes: mx.get_peak_memory,
    cache_bytes: mx.get_cache_memory, collections: after[:count] - before[:count],
    objects: after[:total_allocated_objects] - before[:total_allocated_objects],
    gc_ms: after[:time] - before[:time]
  )
end

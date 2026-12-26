# frozen_string_literal: true

module MlxLm
  class BatchCounters
    FIELDS = %i[prompt_tokens prompt_time generation_tokens generation_steps decode_time].freeze
    attr_accessor(*FIELDS)

    def initialize(prompt_tokens: 0, prompt_time: 0.0, generation_tokens: 0, generation_steps: 0, decode_time: 0.0)
      @prompt_tokens, @prompt_time = prompt_tokens, prompt_time
      @generation_tokens, @generation_steps, @decode_time = generation_tokens, generation_steps, decode_time
    end

    def prompt_tps = @prompt_time.positive? ? @prompt_tokens.to_f / @prompt_time : 0.0
    def decode_tps = @decode_time.positive? ? @generation_tokens.to_f / @decode_time : 0.0
    def to_h = FIELDS.to_h { |field| [field, public_send(field)] }
    def snapshot = BatchCountersSnapshot.new(**to_h)
  end

  class BatchCountersSnapshot < BatchCounters
    attr_reader :measured_at, :peak_memory

    def initialize(measured_at: Generate.clock, peak_memory: MLX::Core.get_peak_memory / 1e9, **values)
      super(**values)
      @measured_at, @peak_memory = measured_at, peak_memory
    end

    def self.between(start, finish)
      counts = FIELDS.to_h { |name| [name, finish.public_send(name) - start.public_send(name)] }
      BatchStats.new(**counts, wall_time: finish.measured_at - start.measured_at,
                     peak_memory: [start.peak_memory, finish.peak_memory].max)
    end
  end

  class BatchStats < BatchCounters
    attr_accessor :wall_time, :peak_memory

    def initialize(wall_time: 0.0, peak_memory: 0.0, prompt_tps: nil, generation_tps: nil, **values)
      super(**values)
      @wall_time, @peak_memory = wall_time, peak_memory
      @prompt_time = @prompt_tokens.to_f / prompt_tps if prompt_tps&.positive?
      @wall_time = @prompt_time + @generation_tokens.to_f / generation_tps if generation_tps&.positive?
    end

    def generation_time = [0.0, @wall_time - @prompt_time].max
    def generation_tps = generation_time.positive? ? @generation_tokens.to_f / generation_time : 0.0
    def overhead_time = [0.0, generation_time - @decode_time].max
    def to_h = super.merge(wall_time: @wall_time, peak_memory: @peak_memory)

    def +(other)
      values = to_h.merge(other.to_h) { |name, a, b| name == :peak_memory ? [a, b].max : a + b }
      self.class.new(**values)
    end
  end
end

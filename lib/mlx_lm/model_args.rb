module MlxLm
  # Base class for model configuration arguments.
  # Mirrors Python's BaseModelArgs dataclass with from_dict filtering.
  class BaseModelArgs
    def self.fields
      @fields ||= {}
    end

    def self.field(name, default: :__required__)
      fields[name] = default

      attr_accessor name

      define_method(:"default_#{name}") { copy_config(default) } unless default == :__required__
    end

    def self.inherited(subclass)
      super
      # Copy parent fields into subclass
      subclass.instance_variable_set(:@fields, fields.dup)
    end

    def self.from_dict(params)
      known = {}
      fields.each_key do |name|
        if params.key?(name.to_s)
          known[name] = params[name.to_s]
        elsif params.key?(name)
          known[name] = params[name]
        end
      end
      new(**known)
    end

    def initialize(**kwargs)
      self.class.fields.each do |name, default|
        value = kwargs.fetch(name, default)
        next if value == :__required__

        instance_variable_set(:"@#{name}", copy_config(value))
      end
    end

    private

    # Each instance owns its defaults. Normalize nested Ruby keyword hashes to
    # the same string keys as JSON checkpoint metadata.
    def copy_config(value)
      case value
      when Hash
        value.to_h { |key, item| [key.is_a?(Symbol) ? key.to_s : key, copy_config(item)] }
      when Array
        value.map { |item| copy_config(item) }
      when String
        value.dup
      else
        value
      end
    end
  end
end

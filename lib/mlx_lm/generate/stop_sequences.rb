# frozen_string_literal: true

module MlxLm
  # Shared Aho-Corasick automaton for token patterns and decoded markers.
  # Each generation keeps its own cursor, so a compiled set of patterns can
  # be shared by all sequences in a batch.
  class SequenceTrie
    Node = Struct.new(:children, :failure, :match) do
      def advance(unit)
        node = self
        node = node.failure while node.failure && !node.children.key?(unit)
        node.children.fetch(unit, node)
      end
    end
    private_constant :Node

    attr_reader :root

    def initialize(sequences)
      @root = Node.new({})
      Array(sequences).each_with_index do |pattern, index|
        units = pattern.is_a?(String) ? pattern.chars : Array(pattern)
        next if units.empty?

        node = units.reduce(@root) { |parent, unit| parent.children[unit] ||= Node.new({}) }
        node.match = [units.length, index]
      end
      queue = @root.children.values
      queue.each { |node| node.failure = @root }
      until queue.empty?
        parent = queue.shift
        parent.children.each do |unit, node|
          node.failure = parent.failure.advance(unit)
          node.match ||= node.failure.match
          queue << node
        end
      end
    end
  end

  class StopSequences
    class Matcher
      def initialize(root)
        @node = root
      end

      def advance(token)
        @node = @node.advance(token)
        !@node.match.nil?
      end
    end

    def initialize(stop_sequences = nil)
      @trie = SequenceTrie.new(stop_sequences)
    end

    def matcher = Matcher.new(@trie.root)
  end

  class TextStateMachine
    def initialize(transitions = nil)
      @states = (transitions || {}).transform_values do |edges|
        [SequenceTrie.new(edges.map(&:first)).root, edges.map(&:last)]
      end
      @states.values.flat_map(&:last).compact.each { |name| state_for(name) }
    end

    def make_state(initial: "normal")
      [initial, state_for(initial).first, @states, ""]
    end

    def self.split(state, text)
      name, node, states, pending = state
      return [state, [[nil, ""]]] if name.nil?

      root = states.fetch(name).first
      buffer = pending + text
      segments = []
      start = consumed = 0
      text.each_char.with_index(pending.length) do |char, index|
        node = node.advance(char)
        if node.match
          length, edge = node.match
          segments << [name, buffer[start...(index + 1 - length)]]
          start = consumed = index + 1
          name = states[name].last[edge]
          if name.nil?
            segments << [nil, ""]
            return [[nil, nil, states, buffer[consumed..]], segments]
          end
          root = node = states.fetch(name).first
        elsif node.equal?(root)
          consumed = index + 1
        end
      end
      segments << [name, buffer[start...consumed]]
      [[name, node, states, buffer[consumed..]], segments]
    end

    def self.step(state, text)
      state, segments = split(state, text)
      [state, segments.map(&:last).join, state.first]
    end

    def self.flush(state)
      name, _, states, buffer = state
      [[name, states[name]&.first, states, ""], buffer, name]
    end

    def self.discard(state)
      fresh, _, name = flush(state)
      [fresh, name]
    end

    private

    def state_for(name)
      @states[name] ||= [SequenceTrie.new([]).root, []]
    end
  end

  module Generate
    module_function

    def make_stop_sequences(tokenizer, stop_words = nil)
      patterns = tokenizer.eos_token_ids.map { |id| [id] }
      Array(stop_words).each do |word|
        patterns << tokenizer.encode(word, add_special_tokens: false)
      end
      StopSequences.new(patterns)
    end

    def make_text_state_machine(tokenizer, stop_words = nil)
      transitions = {"normal" => []}
      if tokenizer.has_thinking
        transitions["normal"] << [tokenizer.think_start, "reasoning"]
        transitions["reasoning"] = [[tokenizer.think_end, "normal"]]
      end
      if tokenizer.has_tool_calling
        targets = tokenizer.response_transitions.values.flatten(1).map(&:last)
        transitions["normal"] << [tokenizer.tool_call_start, "tool"] unless targets.include?("tool")
        transitions["reasoning"] << [tokenizer.tool_call_start, "tool"] if tokenizer.has_thinking
        transitions["tool"] = tokenizer.tool_call_end ? [[tokenizer.tool_call_end, "normal"]] : []
      end
      Array(tokenizer.structural_markers).each { |marker| transitions["normal"] << [marker, "normal"] }
      tokenizer.response_transitions.each do |name, edges|
        (transitions[name] ||= []).concat(edges)
      end
      transitions.each do |name, edges|
        Array(stop_words).each { |word| edges << [word, name] }
      end
      TextStateMachine.new(transitions)
    end
  end
end

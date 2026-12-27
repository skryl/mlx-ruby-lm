# frozen_string_literal: true

module MlxLm
  module Models
    module Shared
      # These children are required on every instance of the corresponding
      # layer. Read their live entries without method_missing's argument array.
      # Keep dynamic lookup for non-module replacements and custom values.
      module LayerReaders
        module Attention
          def q_proj = @state.fetch("q_proj") { super }
          def k_proj = @state.fetch("k_proj") { super }
          def v_proj = @state.fetch("v_proj") { super }
          def o_proj = @state.fetch("o_proj") { super }
        end

        module QKNorm
          def q_norm = @state.fetch("q_norm") { super }
          def k_norm = @state.fetch("k_norm") { super }
        end

        module GatedMLP
          def gate_proj = @state.fetch("gate_proj") { super }
          def up_proj = @state.fetch("up_proj") { super }
          def down_proj = @state.fetch("down_proj") { super }
        end

        module PreNorm
          def input_layernorm = @state.fetch("input_layernorm") { super }
          def post_attention_layernorm = @state.fetch("post_attention_layernorm") { super }
          def mlp = @state.fetch("mlp") { super }
        end

        module DenseBlock
          include PreNorm

          def self_attn = @state.fetch("self_attn") { super }

          def train(mode = true)
            @_decode_plan = nil if @_decode_plan
            super
          end

          private

          def initialize_copy(other)
            super
            @_decode_plan = nil if @_decode_plan
          end
        end
      end
    end
  end
end

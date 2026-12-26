# frozen_string_literal: true

require_relative "llama"
require_relative "cache"

module MlxLm
  module Models
    module Nanbeige
      class ModelArgs < Llama::ModelArgs
        field :model_type, default: "nanbeige"
        field :tie_word_embeddings, default: false
        field :num_loops, default: 1
        field :loop_loss_weights, default: nil
        field :skip_loop_final_norm, default: false
        field :enable_double_loop_split, default: false
        field :loop_share_kv, default: false
        field :enable_depth_attention, default: false

        def initialize(**kwargs)
          super
          if @enable_double_loop_split || @loop_share_kv || @enable_depth_attention
            raise NotImplementedError, "Double-loop splits, shared KV loops and depth attention are unsupported"
          end
        end

        def effective_num_loops
          @loop_loss_weights && !@loop_loss_weights.empty? ? @loop_loss_weights.size + 1 : @num_loops
        end
      end

      # The stack shares weights between passes, but each pass has distinct key/value history.
      class NanbeigeModel < Llama::LlamaModel
        attr_reader :num_loops

        def initialize(args)
          super
          @num_loops = args.effective_num_loops
        end

        def call(inputs, cache: nil, input_embeddings: nil)
          h = input_embeddings || embed_tokens.call(inputs)
          mask = Models.create_attention_mask(h, cache&.first)
          @num_loops.times do |pass|
            layers.each_with_index do |layer, i|
              h = layer.call(h, mask: mask, cache: cache&.[](pass * layers.length + i))
            end
            h = norm.call(h) unless @args.skip_loop_final_norm
          end
          @args.skip_loop_final_norm ? norm.call(h) : h
        end
      end

      class Model < Llama::Model
        def initialize(args)
          super(args, decoder: NanbeigeModel.new(args))
        end

        def make_cache
          Array.new(model.num_loops * layers.size) { KVCache.new }
        end

        def sanitize(weights)
          weights.reject { |key, _| key.include?("self_attn.rotary_emb.inv_freq") }
        end
      end

      Models.register("nanbeige", Model, ModelArgs)
    end
  end
end

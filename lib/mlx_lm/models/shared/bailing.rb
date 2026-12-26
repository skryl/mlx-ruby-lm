# frozen_string_literal: true

require_relative "decoder"
require_relative "experts"
require_relative "latent_attention"

module MlxLm
  module Models
    module Shared
      module Bailing
        module_function

        # Every complete group ends with MLA. The remaining partial group
        # consists entirely of MLA layers.
        def linear_layer?(args, index)
          group = args.layer_group_size
          (index + 1) % group != 0 && index < (args.num_hidden_layers / group) * group
        end

        def sanitize(weights, args)
          result = weights.reject do |key, _|
            index = key[/\Amodel\.layers\.(\d+)\./, 1]
            (index && index.to_i >= args.num_hidden_layers) || (args.tie_word_embeddings && key == "lm_head.weight")
          end
          args.num_hidden_layers.times do |i|
            prefix = "model.layers.#{i}"
            Experts.stack!(result, "#{prefix}.mlp", args.num_experts) if args.num_experts
            LatentAttention.absorb_weights!(result, "#{prefix}.attention", args, quantized: false)
          end
          result
        end
      end
    end
  end
end

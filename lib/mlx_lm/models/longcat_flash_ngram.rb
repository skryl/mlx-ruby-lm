# frozen_string_literal: true

require_relative "longcat_flash"

module MlxLm
  module Models
    module LongcatFlashNgram
      class ModelArgs < LongcatFlash::ModelArgs
        field :model_type, default: "longcat_flash_ngram"
        field :ngram_vocab_size_ratio, default: 78
        field :emb_neighbor_num, default: 4
        field :emb_split_num, default: 4
      end

      class NgramEmbedding < MLX::NN::Module
        def initialize(args)
          super()
          @neighbors = args.emb_neighbor_num
          @splits = args.emb_split_num
          count = (@neighbors - 1) * @splits
          dim = args.hidden_size / count
          self.word_embeddings = MLX::NN::Embedding.new(args.vocab_size, args.hidden_size)
          @sizes = Array.new(count) { |i| (args.ngram_vocab_size_ratio * args.vocab_size + 2 * i + 1).to_i }
          self.embedders = @sizes.map { |size| MLX::NN::Embedding.new(size, dim) }
          self.post_projs = Array.new(count) { MLX::NN::Linear.new(dim, args.hidden_size, bias: false) }
          # The token IDs form digits in base vocab_size. Precompute the
          # positional coefficients modulo each embedding table's own size.
          @coefficients = @sizes.each_with_index.map do |size, i|
            power = 1
            Array.new(i / @splits + 1) { power = power * args.vocab_size % size }
          end
        end

        def call(inputs, cache: nil)
          mx = MLX::Core
          length = inputs.shape[1]
          ids = inputs.astype(mx.int64)
          previous = cache&.[](0)
          context = previous ? mx.concatenate([previous, ids], -1) : ids
          if cache
            keep = @neighbors - 1
            if cache.lengths
              pad = keep - (context.shape[1] - length)
              padded = mx.pad(context, [[0, 0], [pad, 0]])
              positions = mx.expand_dims(mx.clip(cache.lengths, 0, length), -1) + mx.arange(keep)
              cache[0] = mx.take_along_axis(padded, positions, 1)
            else
              cache[0] = context[:all, [0, context.shape[1] - keep].max..]
            end
            cache.advance(length)
          end

          x = word_embeddings.call(ids)
          shifted = Array.new(@neighbors - 1) do |i|
            padded = mx.pad(context, [[0, 0], [i + 1, 0]])
            padded[:all, (context.shape[1] - length)...context.shape[1]]
          end
          @coefficients.each_with_index do |powers, i|
            index = ids
            powers.each_with_index { |coefficient, j| index = index + shifted[j] * coefficient }
            x = x + post_projs[i].call(embedders[i].call(index % @sizes[i]))
          end
          x / (1 + @sizes.length)
        end
      end

      class LongcatFlashNgramModel < LongcatFlash::LongcatFlashModel
        def initialize(args)
          super(args, ngram: NgramEmbedding.new(args))
        end
      end

      class Model < LongcatFlash::Model
        def initialize(args)
          super(args, decoder: LongcatFlashNgramModel)
        end

        def sanitize(weights)
          result = super
          embeddings = result.delete("model.embed_tokens.weight")
          result["model.ngram_embeddings.word_embeddings.weight"] = embeddings if embeddings
          result
        end

        def make_cache
          [ArraysCache.new(1), *super]
        end
      end

      Models.register("longcat_flash_ngram", Model, ModelArgs)
    end
  end
end

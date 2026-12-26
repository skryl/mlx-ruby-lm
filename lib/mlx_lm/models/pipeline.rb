module MlxLm
  module Models
    module PipelineMixin
      attr_accessor :pipeline_rank, :pipeline_size, :start_idx, :end_idx

      def initialize(*args, **kwargs)
        super(*args, **kwargs)
        @pipeline_rank = 0
        @pipeline_size = 1
        @start_idx = 0
        @end_idx = nil
      end

      def pipeline_layers
        layers[@start_idx...@end_idx]
      end

      def pipeline(group, split: nil)
        base, extra = layers.length.divmod(group.size)
        split ||= Array.new(group.size) { |rank| rank < extra ? base + 1 : base }
        unless split.size == group.size && split.all? { |n| n.is_a?(Integer) && n > 0 } && split.sum == layers.length
          raise ArgumentError, "split must give a positive layer count for each rank and cover all layers"
        end

        # Rank 0 runs the last layers. Preserve their original checkpoint indices.
        @pipeline_rank = group.rank
        @pipeline_size = group.size
        @start_idx = split.drop(@pipeline_rank + 1).sum
        @end_idx = @start_idx + split.fetch(@pipeline_rank)
        self.layers = Array.new(@start_idx) + layers[@start_idx...@end_idx]
        self
      end
    end
  end
end

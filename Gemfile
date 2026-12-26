source "https://rubygems.org"

gemspec glob: "*.gemspec"

# Build the native extension with the same MLX sources as the binding branch.
gem "mlx", git: "https://github.com/skryl/mlx-ruby.git",
           branch: "update/mlx-0.33.0", submodules: true

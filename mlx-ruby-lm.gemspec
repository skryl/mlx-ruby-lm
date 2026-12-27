require_relative "lib/mlx_lm/version"

Gem::Specification.new do |s|
  s.name        = "mlx-ruby-lm"
  s.version     = MlxLm::VERSION
  s.summary     = "LLM inference and fine-tuning on MLX for Ruby"
  s.description = "Load and serve language models with native MLX arrays in Ruby. " \
                  "Stream or batch generation, cache prompts, convert safetensors " \
                  "checkpoints and fine-tune LoRA or DoRA adapters."
  s.authors     = ["Alex Skryl"]
  s.email       = ["rut216@gmail.com"]
  s.homepage    = "https://github.com/skryl/mlx-ruby-lm"
  s.license     = "MIT"
  s.required_ruby_version = ">= 3.4"

  s.metadata = {
    "homepage_uri" => s.homepage,
    "allowed_push_host" => "https://rubygems.org",
    "bug_tracker_uri" => "#{s.homepage}/issues",
    "documentation_uri" => "#{s.homepage}/blob/main/docs/index.md",
    "source_code_uri" => "https://github.com/skryl/mlx-ruby-lm/tree/main",
    "changelog_uri" => "https://github.com/skryl/mlx-ruby-lm/blob/main/CHANGELOG.md",
  }

  s.files = Dir.chdir(__dir__) do
    Dir["lib/**/*.rb", "exe/mlx_lm", "script/cargo-ruby41", "docs/**/*.md", "LICENSE.txt", "README.md", "CHANGELOG.md"].sort
  end
  s.bindir = "exe"
  s.executables = s.files.grep(%r{\Aexe/}) { |f| File.basename(f) }
  s.require_paths = ["lib"]

  s.add_dependency "mlx", "~> 0.33.0", ">= 0.33.0.1"
  s.add_dependency "tokenizers", "~> 0.6"
  s.add_dependency "webrick", "~> 1.9"

  s.add_development_dependency "minitest", "~> 5.20"
  s.add_development_dependency "ostruct", "~> 0.5"
  s.add_development_dependency "rake", "~> 13.0"
  s.add_development_dependency "safetensors", "~> 0.2"
end

# Local HTTP server

[Documentation index](index.md)

Serve a single checkpoint on localhost.

```bash
bundle exec mlx_lm server --model ./model --host 127.0.0.1 --port 8080
```

The WEBrick server offers a subset of the OpenAI API. It has no authentication or TLS by default. Keep it on a trusted interface. For remote use, configure access controls, TLS, request limits and timeouts on a reverse proxy. The request's `model` field labels the response. The server operator selects the actual checkpoint at startup.

## Endpoints

| Method and path | Request | Result |
| --- | --- | --- |
| `GET /v1/models` | No body | A one-entry list with the served model path. |
| `POST /v1/chat/completions` | A nonempty `messages` array with roles. | A choice containing an assistant message. |
| `POST /v1/completions` | One nonempty `prompt` string. | A choice containing generated text. |

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Name a moon of Saturn."}],"max_tokens":32}'
```

Responses include a finish reason and prompt, completion and total token usage. Invalid JSON or request fields produce a 400 response. Supported options include `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `logit_bias`, repetition, presence and frequency penalties, and `stop` as a string or list of strings. Defaults are 256 generated tokens and greedy decoding.

Set `logprobs` to true and `top_logprobs` to an integer between 0 and 20 for per-token probabilities in log space. Chat requests may include `tools` and `chat_template_kwargs`. The tokenizer and template determine whether the assistant returns separate `reasoning` and `tool_calls` fields. Applications decide which tool calls to execute.

## Stream a response

```bash
curl -N http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The road ahead","max_tokens":24,"stream":true,"stream_options":{"include_usage":true}}'
```

Each server-sent event shares a response ID and creation time. Chat updates appear in `choices[0].delta`, text updates in `choices[0].text`. With `include_usage` the last JSON event has empty choices and final usage. The stream then sends `data: [DONE]`.

## Embed in Ruby

```ruby
require "mlx_lm"

server = MlxLm::Server.build(model_path: "./model", host: "127.0.0.1", port: 8080)
trap("INT") { server.shutdown }
server.start
```

`Server.start` installs its own interrupt handler. `Server.build` returns a configured WEBrick instance and accepts `load_options:`, `model_provider:` and `prompt_cache:`. Generation runs under a mutex per response generator. The default cache reuses matching token prefixes where safe. Request processors that depend on complete token history disable reuse. Pass `prompt_cache: nil` for independent requests.

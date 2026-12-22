# Language models

| Controller | How it works |
|---|---|
| `llm` | one prompt per step, one command in reply |
| `llm_agents` | a diagnosis agent, then a recovery agent, with a memory of five steps |

| Backend | For |
|---|---|
| `mock` | tests: no model, no network |
| `openai` | any OpenAI-compatible endpoint, also a local one through `base_url` |
| `transformers` | a local model, optionally with a LoRA adapter |

```yaml
name: llm-trial
engine: {max_steps: 50}
seeds: {start: 0, count: 2}
controllers:
  - no_action
  - {spec: llm, id: small, params: {backend: openai, model: MODEL, timeout_s: 20, max_retries: 1}}
reference: no_action
```

The key is read from the environment variable in `api_key_env` (`OPENAI_API_KEY` by default). A manifest
that contains a key is refused. If `base_url` is not on your own computer, add it to the environment variable
`STRATOS_LLM_URLS` (separate several with commas). Otherwise a manifest from someone else could send your key to their
server.

Prompts contain telemetry and diagnosis reports only. A request has a timeout and a limited number of
retries. If it still fails, or the reply has no command, the action is `no_action` and the log records the
error and that the reply was not valid. The logs also record token counts and the model name.

The Qwen3 adapter trained for TITAN is private. It is not in this package and has no benchmark result here.

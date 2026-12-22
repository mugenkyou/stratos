# Installation

Python 3.10 or later on Linux, macOS or Windows. The package is not on PyPI yet; install it from the
repository:

```bash
git clone https://github.com/mugenkyou/stratos
cd stratos
pip install -e .
```

The core needs no GPU, Node.js or Docker. Extras add the rest, for example `pip install -e ".[rl,lab]"`:

| Extra | Adds |
|---|---|
| `rl` | PPO training and checkpoints (Stable-Baselines3, PyTorch) |
| `causal` | causal graph discovery (causal-learn) |
| `llm`, `llm-local` | OpenAI-compatible endpoints, local Transformers models |
| `openenv` | OpenEnv server and client |
| `lab` | STRATOS Lab and the live view |
| `panel` | the older Streamlit training panel |
| `all` | rl, causal, llm, openenv and lab |
| `dev`, `docs` | tools for tests, and for these pages |

For a CUDA build of PyTorch, install PyTorch first from <https://pytorch.org>.

## Browser pages

A release wheel contains the built pages. In a source checkout, build them once with Node.js 20.19, or 22.12 or later:

```bash
cd visualization/frontend && npm ci && npm run build
```

## Docker

```bash
docker build -t stratos .
docker run -p 7860:7860 stratos                                          # OpenEnv server
docker run -p 127.0.0.1:8000:8000 stratos stratos serve --host 0.0.0.0   # STRATOS Lab
```

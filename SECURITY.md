# Security

Report a problem in private through
[GitHub security advisories](https://github.com/mugenkyou/stratos/security/advisories/new), not in a public issue.
Say which version you used and how to repeat the problem. Only the latest version gets fixes.

## What is protected

STRATOS is meant for one user on their own computer. There has been no independent security audit.

| Risk | What STRATOS does |
|---|---|
| Untrusted checkpoints | PPO files and `.pkl` policies can run code when opened. Only open files you trust. New causal policies are JSON. |
| Plugins | They run with your permissions. `--plugin` is explicit, and the Lab cannot load one. |
| Web access | The server listens on 127.0.0.1, checks the Host and Origin headers, and has no login. Do not expose it to a network you do not trust. |
| Experiments from the browser | Controllers come from the operator's list. Episodes, steps, time and queue length are limited, and each run is a separate process. |
| File access | Run IDs and file names are checked, so requests cannot leave the runs directory. |
| Requests to other servers | Browsers cannot set a model endpoint. Only a manifest can, on the command line. |
| API keys | Read from environment variables, and only sent to a `base_url` that you listed in `STRATOS_LLM_URLS`. A manifest with a key is refused, and error messages of a provider are not logged. |
| Hidden state | The OpenEnv server and telemetry controllers receive public data only. |

`tests/test_lab.py`, `tests/test_dashboard.py` and `tests/test_integration.py` check the behaviour in this table
except the first two rows, which are advice.

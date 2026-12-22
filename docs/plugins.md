# Plugins

| Decorator or function | Adds |
|---|---|
| `st.register_controller(name, track)` | a controller |
| `st.register_fault(name)` | a fault |
| `st.register_preset(name, inherits, **coefficients)` | a physics preset |
| `st.register_metric(name)` | a metric, computed from the logs |
| `st.register_reward(version)` | a reward function |
| `st.register_mission(name, task, grader)` | a mission with a starting state and a score |

A plugin module must say which contract it was written for:

```python
STRATOS_CONTRACT = "obs_v1/action_v1"
```

STRATOS refuses a plugin for another contract, and undoes everything a plugin registered if it fails while
loading.

## Three ways to load one

- **One file:** `stratos compare mine --plugin my_plugin.py`
- **A module:** set `STRATOS_PLUGINS=my_module`
- **A package:** declare an entry point, and it loads whenever the package is installed:

```toml
[project.entry-points."stratos.plugins"]
example = "stratos_example_plugin"
```

`examples/stratos-example-plugin` is a complete package with every kind of extension. `stratos plugins` lists
what was found. Each run records the plugins and versions it used.

A plugin is ordinary Python code with your permissions. Only install plugins you trust.

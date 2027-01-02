---
name: install-digital-rivers
description: Check, install or upgrade digital-rivers, the Python package for elevation models, and its extra for plots. Use when the user wants to install or update digital-rivers, when `import digitalrivers` fails or a name in it is not found, or when a plot needs a missing package.
---

# Install or upgrade digital-rivers

- **Ask before you install, upgrade or create anything**, and name the command. Go on without asking only if the user
  already said that you may install what you need.
- Never install into the system Python. Never use `sudo`, `--user` or `--break-system-packages`.
- Do not calculate the result in another way because digital-rivers is missing.

## 1. Find the environment

Take the first one that the project has, and use the same one for every later command:

1. **A uv project:** it has `uv.lock`. Use `uv run --no-sync python ...` if there is a `.venv`. If there is none,
   digital-rivers is not installed. Do not look with `uv run`, because that creates a `.venv`, and without `--no-sync`
   it installs the whole project.
2. **A pixi project:** it has `pixi.toml`, or `[tool.pixi]` in `pyproject.toml`. Use `pixi run --as-is python ...`,
   which installs nothing.
3. **`.venv` or `venv`** in the project folder. Call its Python by its path: `.venv/bin/python`, or
   `.venv\Scripts\python.exe` on Windows.
4. **The active environment,** if `VIRTUAL_ENV` or `CONDA_PREFIX` is set. Do not use conda's `base`.

## 2. Check what is there

The package is `digital-rivers`, and the import is `digitalrivers`:

```python
import digitalrivers

print(digitalrivers.__version__, digitalrivers.__file__)
```

| Message | Meaning | What to do |
|---|---|---|
| `No module named 'digitalrivers'` | Not installed in this environment | Install it |
| `No module named 'digitalrivers.flow_direction'`, `.accumulation` or `.stream_raster` | An old import | Import the classes from `digitalrivers`, such as `from digitalrivers import FlowDirection` |
| A version older than the one in `${CLAUDE_PLUGIN_ROOT}/.claude-plugin/plugin.json` | The skills of this plugin may not fit | Tell the user, and offer to upgrade |
| A plot needs `cleopatra` or `pyramids-viz` | The extra for plots is missing | Install `"digital-rivers[viz]"` |

## 3. Check Python

digital-rivers needs Python 3.11 to 3.14: `python --version`. If there is none, or only another one, offer
[uv](https://docs.astral.sh/uv/getting-started/installation/), which brings its own Python, or link the
[Python downloads](https://www.python.org/downloads/). Let the user install either of them.

## 4. Ask, then install

Take the first row that fits:

| The project has | Command |
|---|---|
| `uv.lock` | `uv add digital-rivers` |
| `pixi.toml`, or `[tool.pixi]` in `pyproject.toml` | `pixi add --pypi digital-rivers`. If it has no Python yet, `pixi add "python=3.13"` first |
| `.venv`, `venv` or an active environment, with uv on this computer | `uv pip install --python .venv --upgrade digital-rivers` |
| The same, without uv | `.venv/bin/python -m pip install --upgrade digital-rivers` |
| No environment, or only conda's `base` | `uv venv --python 3.13`, or `python3 -m venv .venv`, and then as for `.venv` |

`.venv` stands for the folder of the environment: write `venv` or the path in `VIRTUAL_ENV` or `CONDA_PREFIX` where it
has another name.

- **Do not install into the `.venv` of a uv project directly.** The next `uv sync` removes it again.
- **Do not use `conda install`.** conda-forge has only an old version. In a conda environment, use pip as above.
- GDAL comes with the package. Do not install it separately.
- **To upgrade in a uv project:** `uv add --upgrade-package digital-rivers digital-rivers`. With pixi:
  `pixi upgrade digital-rivers`.
- It takes at least 600 MB on disk.

## 5. Check again

Repeat step 2. Then tell the user the version, and which environment has it. If this was part of another request, go on
with that request.

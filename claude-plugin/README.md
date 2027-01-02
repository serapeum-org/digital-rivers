# digital-rivers plugin for Claude Code

Describe what you want to know about an elevation model, and get checked files back. The plugin tells Claude how to
calculate slopes, and how to find rivers and basins, with
[digital-rivers](https://github.com/serapeum-org/digital-rivers).

## Requirements

- Claude Code
- Python 3.11 or newer, with a digital-rivers at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./claude-plugin
```

`pixi run` gives Claude the digital-rivers of the same checkout. The skills describe that one, and it can be ahead of
the last release. Copy `tests/data/coello/coello-dem-4000.tif` to an empty folder, and ask there, for example:

> How steep is the steepest place in coello-dem-4000.tif, in degrees?

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/digital-rivers:describe-terrain` | Slope, aspect, hill shade and roughness |
| `/digital-rivers:find-rivers` | Fills the model, and finds the flow and the rivers |
| `/digital-rivers:find-basin` | The area that drains to a point, such as a gauge |
| `/digital-rivers:install-digital-rivers` | Finds, installs or upgrades digital-rivers |

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  skills/                         one folder per skill, each with the instructions in SKILL.md
  evals/files/                    sample data: a model of the Coello basin and its gauge
  tests/                          pytest: the version, and the examples of the skills
```

The folder is not part of the Python package: neither the wheel nor the sdist has it.

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e dev pytest claude-plugin/tests
```

The tests run in their own workflow, `.github/workflows/claude-plugin.yml`, on Ubuntu and on Windows.

## Release

The plugin is released together with digital-rivers and has the same version number. Commitizen writes it into
`plugin.json`, see `version_files` in `pyproject.toml`. Never change it by hand.

## License

GPL-3.0-only, the same as digital-rivers.

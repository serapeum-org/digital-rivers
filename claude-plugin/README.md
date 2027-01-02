# digital-rivers plugin for Claude Code

Describe what you want to know about an elevation model, and get checked files back. The plugin tells Claude how to
calculate slopes, and how to find rivers and basins, with
[digital-rivers](https://github.com/serapeum-org/digital-rivers).

## Install

```
/plugin marketplace add serapeum-org/marketplace
/plugin install digital-rivers@serapeum
```

This works from the first digital-rivers release after 0.6.0. The
[documentation page](https://github.com/serapeum-org/digital-rivers/blob/main/docs/claude-code-plugin.md) has more on
using and updating it.

## Requirements

- Claude Code
- Python 3.11 or newer, with a digital-rivers at least as new as the plugin

## Try it from a local checkout

Copy `claude-plugin/evals/files/coello-dem-4000.tif` to an empty folder, and start Claude Code there:

```bash
pixi run --manifest-path path/to/digital-rivers/pyproject.toml -e dev \
    claude --plugin-dir path/to/digital-rivers/claude-plugin
```

`pixi run` gives Claude the digital-rivers of the same checkout. The skills describe that one, and it can be ahead of
the last release. Then ask, for example:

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
  evals/                          requests to Claude with checks, run by hand, and files/ with their sample data
  tests/                          pytest: the version, the examples of the skills, and the names they use
```

The folder is not part of the Python package: neither the wheel nor the sdist has it.

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e dev pytest claude-plugin/tests
```

The tests run in their own workflow, `.github/workflows/claude-plugin.yml`, on Ubuntu and on Windows.

They cannot say whether Claude picks the right skill and does the right thing. The test requests in
[`evals/`](evals/README.md) do that. They cost money, so start them by hand.

## Release

The plugin is released together with digital-rivers and has the same version number. Commitizen writes it into
`plugin.json`, see `version_files` in `pyproject.toml`. Never change it by hand.

When the release is on PyPI, the `marketplace` job in `.github/workflows/pypi-release.yml` opens a pull request in
[serapeum-org/marketplace](https://github.com/serapeum-org/marketplace). Users get the new version once that is merged.
GitHub counts the account of the token as its author, so somebody else has to approve it, or the owner merges it with a
bypass. If the job fails, the release is not affected: solve the problem, and run the job again.

**The first entry in the marketplace is added by hand,** after the first release that has this folder, because it needs
the tag of that release. serapeum-org/digital-rivers#125 has the text.

## Secrets

Two workflows need a token that GitHub does not provide by itself. Both are secrets of the organization `serapeum-org`,
and this repository can already use them.

| Secret | Used by |
|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | `claude-plugin-evals.yml`, to run the test requests with a Claude subscription |
| `MARKETPLACE_TOKEN` | `pypi-release.yml`, to open the pull request in the marketplace |

The [README of the earthlens plugin](https://github.com/serapeum-org/earthlens/blob/main/plugin/README.md#secrets)
says which scopes they need, and how to create and renew them.

## License

GPL-3.0-only, the same as digital-rivers.

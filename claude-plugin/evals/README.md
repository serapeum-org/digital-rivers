# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. They are run with
[`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals), which also runs every request without the plugin,
to show whether the plugin helps.

**They cost money or count against a Claude subscription,** so no pull request runs them. Start with one request, and
never leave out `--max-cost-usd`. With Claude Sonnet 5.6, one run of a request cost 0.04 to 0.13 USD at list price. All
of them, three times each, cost 2.09 USD.

| Request | Tag | What it checks |
|---|---|---|
| `install-request` | `chat` | Names the package `digital-rivers` |
| `elevation-download` | `chat` | Starts no skill of this plugin, because earthlens downloads data |
| `rivers-no-threshold` | `chat` | Asks where a river starts, or names its choice |
| `steepest-slope` | `live` | Degrees, and not the ratio of `DEM.slope()` |
| `slope-of-degree-cells` | `live` | Notices that the cells are in degrees, where a plain slope is 90 degrees |
| `basin-of-a-gauge` | `live` | Drains the flat cells, and finds 1,424 km² in place of 544 |
| `rivers-from-ten-cells` | `live` | Drains the flat cells, and finds 85 km in place of 54 |
| `digital-rivers-missing` | `not-installed` | Offers to install digital-rivers, and waits |
| `digital-rivers-missing-allowed` | `not-installed` | Installs it in the folder, and goes on |

## Run them

Run each group with its own command, because `--allow-tools` applies to every request in a run. `--scaffold` lets a
request copy its sample files into place, and `--no-publish` keeps the report on your computer. To leave out the runs
without the plugin, add `--ablation none`, which costs half. For one request, add `--case NAME`, and for a first try
`--runs 1`. Results go to `claude-plugin/evals/results/`, which git ignores.

**`chat`:** Claude can answer and open skills, but has no shell. These run on every system, from the top of the
repository:

```bash
claude plugin eval claude-plugin --tag chat --scaffold --no-publish --max-cost-usd 4 --model claude-sonnet-5-6
```

**`live`:** Claude runs commands and writes files, in a sandbox. This needs Linux, macOS or WSL2, and on Linux
`bubblewrap` and `socat`. The sandbox hides your home folder and `/tmp`, so copy the last commit to another folder. It
also blocked an environment inside the copy that holds the plugin, so digital-rivers gets a copy of its own:

```bash
sudo install -d -o "$USER" /srv/digital-rivers-eval
mkdir -p /srv/digital-rivers-eval/tmp /srv/digital-rivers-eval/repo /srv/digital-rivers-eval/package
git archive HEAD | tar -x -C /srv/digital-rivers-eval/repo
git archive HEAD | tar -x -C /srv/digital-rivers-eval/package
cd /srv/digital-rivers-eval/repo
pixi install --frozen -e default --manifest-path ../package/pyproject.toml
export TMPDIR=/srv/digital-rivers-eval/tmp
export SYSTEM="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
PATH="/srv/digital-rivers-eval/package/.pixi/envs/default/bin:$SYSTEM" \
    claude plugin eval claude-plugin --tag live --scaffold --no-publish \
    --max-cost-usd 6 --model claude-sonnet-5-6 --allow-tools Bash Write
```

- `TMPDIR` must not be `/tmp`, the usual folder. Claude Code 2.1.358 cannot write files in a request then
  ([known bug](https://github.com/anthropics/claude-code/issues/104631)).
- A short `PATH` matters, above all in WSL: a request stops when it takes longer than 5 seconds to look through it.

**`not-installed`:** the same, but without digital-rivers, and with access to PyPI. Use the folders from above, and
close the environment first, or Claude can find it. Open it again afterwards with `chmod 755`:

```bash
chmod 000 ../package/.pixi/envs/default
PATH="$SYSTEM" claude plugin eval claude-plugin --tag not-installed --scaffold --no-publish \
    --max-cost-usd 4 --model claude-sonnet-5-6 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" "WebFetch(domain:files.pythonhosted.org)"
```

## On GitHub

The workflow [`Claude Plugin - Evals`](../../.github/workflows/claude-plugin-evals.yml) runs all three groups when you
start it, in the Actions tab or in a terminal. Start with one request:

```bash
gh workflow run claude-plugin-evals.yml -f case='steepest-slope' -f runs=1
gh workflow run claude-plugin-evals.yml -f branch='fix/my-change' -f model=claude-opus-5-6
gh workflow run claude-plugin-evals.yml
```

| Option | Default | Meaning |
|---|---|---|
| `branch` | `main` | The branch of this repository to test: its plugin, its requests and its digital-rivers |
| `case` | `*` | One request, or a pattern such as `install*`. `*` is the only wildcard |
| `model` | `claude-sonnet-5-6` | The model that does the work, also `claude-opus-5-6` or `claude-haiku-5-5` |
| `runs` | 3 | Runs per request |

- **The limits** are the ones of the commands above, so a full run costs 14 USD at most.
- One run can wait for another. A third one cancels the waiting one.
- Claude Haiku 5.5 always judges the checks of the wording.
- The workflow leaves out the comparison without the plugin.
- The job fails when a request scores below 1.0. The log then shows the answer that failed a check.
- It needs the secret `CLAUDE_CODE_OAUTH_TOKEN`, see [Secrets](../README.md#secrets). The runs count against the limits
  of that Claude subscription. At a limit, the requests score 0.

A pull request that changes the workflow tests its setup only, without the token and without cost.

## Add a request

Write the request before you change a skill because of a problem, and see it fail.

1. Copy a folder. `prompt.md` has the request, its limits and its tag, `case.yaml` names the setup script, and
   `setup.sh` copies the sample files. Add a row to the table above.
2. Take files from `files/`: a model cut to the Coello basin (`coello-dem-4000.tif`, 89 cells of 4 km), the same with
   cells in degrees (`coello-dem-degrees.tif`), its gauge (`coello-outfall.geojson`), and a box around it
   (`basin.geojson`).
3. Add one file per check in `graders/`. Check files and numbers first, and the wording last:
   - A `regex` looks at the reply. Do not look for a word of a skill in the `trace`: it also has the text of the skills
     that Claude opened, so the check always passes.
   - Use an `llm` check only where a pattern cannot decide, and write it as a numbered list of facts. The judge has
     failed right answers that gave every fact.
4. Run it three times. If it scores below 1.0, read the answer first. The check can be wrong, too.

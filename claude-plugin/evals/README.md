# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. They are run with
[`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals), which also runs every request without the plugin,
to show whether the plugin helps.

**They cost money or count against a Claude subscription,** so no pull request runs them. Start with one request, and
never leave out `--max-cost-usd`. For the plugin of earthlens, one `chat` run with Claude Sonnet 5.6 cost 0.05 to 0.12
USD at list price, and the others cost more.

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
`bubblewrap` and `socat`. The sandbox hides your home folder and `/tmp`, so copy the last commit to another folder, and
install digital-rivers there:

```bash
sudo install -d -o "$USER" /srv/digital-rivers-eval
mkdir -p /srv/digital-rivers-eval/tmp /srv/digital-rivers-eval/repo
git archive HEAD | tar -x -C /srv/digital-rivers-eval/repo
cd /srv/digital-rivers-eval/repo
pixi install --frozen -e default
export TMPDIR=/srv/digital-rivers-eval/tmp
export SYSTEM="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
PATH="$PWD/.pixi/envs/default/bin:$SYSTEM" claude plugin eval claude-plugin --tag live --scaffold --no-publish \
    --max-cost-usd 6 --model claude-sonnet-5-6 --allow-tools Bash Write
```

- `TMPDIR` must not be `/tmp`, the usual folder. Claude Code 2.1.358 cannot write files in a request then
  ([known bug](https://github.com/anthropics/claude-code/issues/104631)).
- A short `PATH` matters, above all in WSL: a request stops when it takes longer than 5 seconds to look through it.

**`not-installed`:** the same, but without digital-rivers, and with access to PyPI. Use the folders from above, and
close the environment first, or Claude can find it. Open it again afterwards with `chmod 755`:

```bash
chmod 000 .pixi/envs/default
PATH="$SYSTEM" claude plugin eval claude-plugin --tag not-installed --scaffold --no-publish \
    --max-cost-usd 4 --model claude-sonnet-5-6 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" "WebFetch(domain:files.pythonhosted.org)"
```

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
   - Write an `llm` check as a numbered list of facts. With background information in the text, the judge can take it
     for a requirement.
4. Run it three times. If it scores below 1.0, read the answer first. The check can be wrong, too.

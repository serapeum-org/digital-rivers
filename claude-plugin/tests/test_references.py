"""Tests that the skills, the test requests and their README agree with each other."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_EVALS = _PLUGIN / "evals"
_WORKFLOWS = _PLUGIN.parent / ".github" / "workflows"
_SKILLS = {page.parent.name: page for page in _PLUGIN.glob("skills/*/SKILL.md")}
_CASES = {page.parent.name: page for page in _EVALS.glob("*/prompt.md")}
_SKILL_CHECK = re.compile(r"\[\\w-\]\+:\)\?(?:\(\?:)?([\w|-]+)")


def _text(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def _header(page: Path) -> dict:
    """Return the settings at the top of a page."""
    return yaml.safe_load(_text(page).split("---\n")[1])


def _checked_skills(case: str, grader: str) -> set[str]:
    """Return the skills that a check of a request names."""
    return set(_SKILL_CHECK.search(_text(_EVALS / case / grader))[1].split("|"))


def test_every_skill_has_a_request():
    """Each skill is started by at least one request, and the request that starts none knows them all."""
    started = [
        _checked_skills(case, "graders/skill-used.md")
        for case in _CASES
        if (_EVALS / case / "graders/skill-used.md").exists()
    ]
    assert set().union(*started) == set(_SKILLS)
    none = _checked_skills("elevation-download", "graders/no-skill-used.md")
    assert none == set(_SKILLS)


def test_the_skills_name_real_skills():
    """A skill that sends Claude to another one uses its right name."""
    named = [
        set(re.findall(r"`([\w-]+)` skill", _text(page))) for page in _SKILLS.values()
    ]
    assert set().union(*named) == {"install-digital-rivers"}


def test_shared_rules_are_the_same():
    """The two skills that route water give the same rules for the model, word for word."""
    for start in (
        "- **The cells have to be in metres.**",
        "- **If `no_data_value` is `(None,)`,**",
        "- **Always fill the model first,",
        "- **`barnes` needs the whole model in memory.**",
        "- **`cannot cache function ... no locator available`:**",
        "- **No cell inside the model may stop the water.**",
    ):
        rules = [
            re.search(rf"(?ms)^{re.escape(start)}.*?(?=^- |^$)", _text(_SKILLS[name]))[
                0
            ]
            for name in ("find-rivers", "find-basin")
        ]
        assert rules[0] == rules[1]
        if "no_data_value" in start:
            assert rules[0] in _text(_SKILLS["describe-terrain"])
    fills = [
        re.findall(r"(?m)^filled = .*$", _text(_SKILLS[name]))
        for name in ("find-rivers", "find-basin")
    ]
    assert fills[0] == fills[1] != []


def test_the_requests_are_complete():
    """Each request has checks, a tag of a group, a setup that finds its files, and a row in the README."""
    rows = dict(
        re.findall(
            r"(?m)^\| `([\w-]+)` \| `(chat|live|not-installed)` \|",
            _text(_EVALS / "README.md"),
        )
    )
    assert rows == {case: _header(page)["tags"][0] for case, page in _CASES.items()}
    assert set(rows.values()) == {"chat", "live", "not-installed"}
    for case, page in _CASES.items():
        assert list(page.parent.glob("graders/*.md")), case
        setup = page.parent / "setup.sh"
        assert setup.exists() == (page.parent / "case.yaml").exists()
        files = re.findall(r"files/([\w.-]+)", _text(setup)) if setup.exists() else []
        assert all((_EVALS / "files" / name).exists() for name in files), case
        # Without a sandbox, a request with a shell is refused. So the group that runs everywhere has none.
        has_shell = "Bash" in _header(page)["allowed_tools"]
        assert has_shell == (rows[case] != "chat"), case


def test_the_evals_workflow_is_documented():
    """The README has the options, the cost limits and the web addresses of the workflow."""
    readme = _text(_EVALS / "README.md")
    workflow = _text(_WORKFLOWS / "claude-plugin-evals.yml")
    documented = dict(re.findall(r"(?m)^\| `(\w+)` \| `?([^`|]+?)`? \|", readme))
    # YAML reads the key `on` as `True`.
    options = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    defaults = {
        name: str(option.get("default", "main")) for name, option in options.items()
    }
    assert defaults == documented
    assert all(f"`{model}`" in readme for model in options["model"]["options"])
    limits = [re.findall(r"--max-cost-usd (\d+)", text) for text in (workflow, readme)]
    assert limits[0] == limits[1] != []
    assert f"{sum(map(int, limits[0]))} USD at most" in readme
    addresses = [
        re.findall(r"WebFetch\(domain:(.+?)\)", text) for text in (workflow, readme)
    ]
    assert addresses[0] == addresses[1] != []


def test_the_secrets_are_safe_and_documented():
    """The README names every secret of the plugin's workflows, and a pull request never gets the one for Claude."""
    workflow = _text(_WORKFLOWS / "claude-plugin-evals.yml")
    release = yaml.safe_load(_text(_WORKFLOWS / "pypi-release.yml"))["jobs"]
    used = workflow + str(release["marketplace"])
    secrets = set(re.findall(r"secrets\.(\w+)", used))
    assert secrets == {"CLAUDE_CODE_OAUTH_TOKEN", "MARKETPLACE_TOKEN"}
    assert all(f"| `{name}` |" in _text(_PLUGIN / "README.md") for name in secrets)
    steps = yaml.safe_load(workflow)["jobs"]["evals"]["steps"]
    with_secret = [step for step in steps if "secrets." in str(step)]
    assert [step["if"] for step in with_secret] == [
        "github.event_name == 'workflow_dispatch'"
    ]
    # Only a branch of this repository, because its code runs with the token.
    assert (
        steps[0]["with"]["ref"]
        == "${{ inputs.branch && format('refs/heads/{0}', inputs.branch) }}"
    )

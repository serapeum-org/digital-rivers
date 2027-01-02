"""Tests that the examples in the skills of the Claude Code plugin run, and that every skill is described."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = sorted(_PLUGIN.glob("skills/*/SKILL.md"))
_PAGES = sorted(_PLUGIN.glob("skills/**/*.md"))
_BLOCK = re.compile(r"(?ms)^```python\n(.*?)^```$")


def _examples(page: Path) -> list[str]:
    """Return the Python examples of a page. Shell commands, such as pip, are left out."""
    return _BLOCK.findall(page.read_text(encoding="utf-8"))


def _run(page: Path, folder: Path) -> list[subprocess.CompletedProcess[str]]:
    """Run the examples of a page in order, in one folder with the sample files, up to the first that fails."""
    shutil.copytree(_PLUGIN / "evals" / "files", folder, dirs_exist_ok=True)
    done = []
    for code in _examples(page):
        command = [sys.executable, "-c", code]
        done.append(subprocess.run(command, cwd=folder, capture_output=True, text=True))
        if done[-1].returncode != 0:
            break
    return done


@pytest.fixture(scope="session")
def results(tmp_path_factory) -> dict[Path, list[subprocess.CompletedProcess[str]]]:
    """Run every page once, and the pages side by side, because each example starts a slow import."""
    folders = [tmp_path_factory.mktemp(page.parent.name) for page in _PAGES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(_PAGES, pool.map(_run, _PAGES, folders), strict=True))


def test_there_are_examples():
    """The test below would pass without any example, so make sure that each skill has one."""
    assert [skill.parent.name for skill in _SKILLS if not _examples(skill)] == []


@pytest.mark.parametrize(
    "page", _PAGES, ids=lambda page: f"{page.parent.name}-{page.stem}"
)
def test_the_examples_run(page, results):
    """All examples of a page run in order, like a user who follows the steps."""
    for done in results[page]:
        assert done.returncode == 0, f"{done.args[-1]}\n{done.stderr}"


def test_the_basin_is_complete(results):
    """The sample model is cut to the basin of its gauge, so the example has to find all 89 cells of 16 km².

    `fill_depressions()` without `epsilon` leaves flat cells that stop the water, and then finds 34.
    """
    printed = results[_PLUGIN / "skills" / "find-basin" / "SKILL.md"][-1].stdout
    assert "1424.0 km2" in printed
    assert "\n0 cells inside the model where the water stops" in printed


def test_every_skill_is_documented():
    """The README names every skill."""
    readme = (_PLUGIN / "README.md").read_text(encoding="utf-8")
    names = {skill.parent.name for skill in _SKILLS}
    assert names
    assert {
        name for name in names if f"`/digital-rivers:{name}`" not in readme
    } == set()


def test_the_descriptions_are_not_cut():
    """Claude Code cuts a description after 1,536 characters, and all skills of a user share a budget."""
    headers = [skill.read_text(encoding="utf-8").split("---\n")[1] for skill in _SKILLS]
    lengths = [len(yaml.safe_load(header)["description"]) for header in headers]
    assert max(lengths) <= 1536
    assert sum(lengths) <= 3000

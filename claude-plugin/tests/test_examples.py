"""Tests that the examples in the skills of the Claude Code plugin run, and that every skill is described."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml
from pyramids.dataset import Dataset, GeoReference

from digitalrivers import DEM

_PLUGIN = Path(__file__).resolve().parents[1]
_SKILLS = sorted(_PLUGIN.glob("skills/*/SKILL.md"))
_PAGES = sorted(_PLUGIN.glob("skills/**/*.md"))
_RIVERS = _PLUGIN / "skills" / "find-rivers" / "SKILL.md"
_BLOCK = re.compile(r"(?ms)^```python\n(.*?)^```$")


def _examples(page: Path) -> list[str]:
    """Return the Python examples of a page. Shell commands, such as pip, are left out."""
    return _BLOCK.findall(page.read_text(encoding="utf-8"))


def _run(
    page: Path, folder: Path, rough: bool = False
) -> list[subprocess.CompletedProcess[str]]:
    """Run the examples of a page in order, in one folder with the sample files, up to the first that fails.

    With `rough`, the sample model is replaced by a larger one with many steep pits.
    """
    shutil.copytree(_PLUGIN / "evals" / "files", folder, dirs_exist_ok=True)
    if rough:
        heights = np.random.default_rng(0).uniform(0, 50, (100, 100))
        model = Dataset.from_array(
            heights.astype("float32"),
            geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=30.0, epsg=32618),
            no_data_value=-9999.0,
        )
        (folder / "coello-dem-4000.tif").unlink()
        model.io.to_file(str(folder / "coello-dem-4000.tif"))
    done = []
    for code in _examples(page):
        command = [sys.executable, "-c", code]
        done.append(subprocess.run(command, cwd=folder, capture_output=True, text=True))
        if done[-1].returncode != 0:
            break
    return done


@pytest.fixture(scope="session")
def results(tmp_path_factory) -> dict[Path | str, list]:
    """Run every page once, and the pages side by side, because each example starts a slow import.

    The key `rough` has the run of `find-rivers` on a model with many steep pits.
    """
    runs = {page: (page, tmp_path_factory.mktemp("page")) for page in _PAGES}
    runs["rough"] = (_RIVERS, tmp_path_factory.mktemp("rough"), True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        started = {key: pool.submit(_run, *run) for key, run in runs.items()}
        return {key: run.result() for key, run in started.items()}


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


def test_the_slope_of_cells_in_degrees(results):
    """The sample in degrees has the slopes of the one in metres, 6.7 at most, and not 90."""
    printed = results[_PLUGIN / "skills" / "describe-terrain" / "SKILL.md"][1].stdout
    assert 6 < float(printed.split()[-2]) < 7


def test_no_pit_stops_the_water(results):
    """The sample is smooth, so this runs on a rough model. There, `epsilon` alone leaves cells that stop the water."""
    done = results["rough"][-1]
    assert done.returncode == 0, done.stderr
    assert "\n0 cells inside the model where the water stops" in done.stdout


@pytest.mark.parametrize("name", ["describe-terrain", "find-rivers", "find-basin"])
def test_missing_cells_can_be_declared(name, tmp_path):
    """The rule for a model that declares no value for missing cells, here with the height 0, leaves them out."""
    heights = np.full((10, 10), 5.0, dtype="float32")
    heights[0, :3] = 0
    path = str(tmp_path / "dem.tif")
    geo = GeoReference(top_left_corner=(0, 0), cell_size=30.0, epsg=32618)
    Dataset.from_array(heights, geo_ref=geo, no_data_value=None).io.to_file(path)
    opened = {"dem": DEM.read_file(path)}
    assert opened["dem"].no_data_value == (None,)
    skill = (_PLUGIN / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
    rule = re.search(r"`(dem = dem\.bands\.change_no_data_value\(.+?\))`", skill)
    exec(rule[1], opened)
    assert np.isnan(opened["dem"].values).sum() == 3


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

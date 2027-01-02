"""Pins the compute-backend dependency the whole tiled engine rests on.

Deliberately free of `pytest.importorskip("pyramids_lazy")`, unlike its sibling
`test_distributed.py`. These assertions exist to catch the plugin being dropped from the manifest,
and a module-level `importorskip` would skip them in exactly that situation: no plugin installed,
so no module, so no test, so no failure. A guard that disappears together with the thing it guards
is not a guard. Nothing here imports the plugin — one reads `pyproject.toml`, the others ask
`importlib.metadata` what is registered — so there is nothing to skip for.

The tiled engine resolves `backend.delayed` / `backend.compute` (`_outofcore/distributed.py`) and
`backend.block_store` (`_outofcore/fill.py`) through the `pyramids.compute_backend` entry point.
With no backend installed each raises `OptionalPackageDoesNotExist` rather than falling back, so
dropping the declaration breaks every tiled path at runtime while the rest of the suite stays
green (issues #88 and #95).
"""

from __future__ import annotations

import tomllib
from importlib.metadata import entry_points
from pathlib import Path

import pytest


#: Repo root, from `tests/_outofcore/test_dependency_contract.py`.
_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

#: The pyramids-lazy floor the manifest assertions below check for. One constant so raising the
#: floor is a one-line edit whose failure message names the version actually expected, rather than
#: three assertions reporting a stale version when the floor has moved on.
_LAZY_FLOOR = ">=0.7.6"


class TestComputeBackendDeclared:
    """The tiled engine resolves dask through the compute-backend seam, so the backend must exist.

    `_outofcore/distributed.py` fans out through `backend.delayed` / `backend.compute` and
    `_outofcore/fill.py` stores stage-1 arrays in `backend.block_store`; all three resolve the
    `pyramids.compute_backend` entry point. With no backend installed each raises
    `OptionalPackageDoesNotExist` rather than falling back, so dropping the declaration would break
    every tiled path at runtime while the rest of the suite stayed green. These two assertions are
    what would fail if that declaration were reverted (issues #88 and #95).
    """

    def test_a_compute_backend_is_registered(self):
        """A backend is installed in this environment, so the seam resolves at all."""
        assert list(entry_points().select(group="pyramids.compute_backend")), (
            "no pyramids.compute_backend entry point is registered; the tiled engine cannot "
            "reach backend.delayed / backend.compute / backend.block_store without one"
        )

    @pytest.mark.skipif(
        not _PYPROJECT.is_file(),
        reason="pyproject.toml is not shipped in an installed package",
    )
    def test_the_distribution_requires_the_backend_unconditionally(self):
        """The plugin is a base dependency, not an extra, and is floored at 0.7.6.

        It has to be unconditional because the tiled path is reachable without opting in:
        `engine="auto"` is the default and switches to tiled on a large DEM, and that serial
        path uses `backend.block_store` too. Behind an extra, a bare install would fail there
        with `OptionalPackageDoesNotExist`. The fan-out needs 0.5.0's `block_store` and
        0.6.0's `scheduler=` / `client=` on `compute` (serapeum-org/pyramids-lazy#102).
        0.7.6 is the version pyramids-core 0.92 is tested with, and 0.6.0 cannot write
        Zarr on that core.
        """
        cfg = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
        base = cfg["project"]["dependencies"]
        lazy = [r for r in base if "pyramids-lazy" in r]
        assert lazy, (
            "pyramids-lazy is not in [project.dependencies]; behind an extra, engine='auto' "
            "on a large DEM would fail on a dependency the caller never chose"
        )
        assert all(
            _LAZY_FLOOR in r for r in lazy
        ), f"pyramids-lazy is not floored at {_LAZY_FLOOR}: {lazy}"

    @pytest.mark.skipif(
        not _PYPROJECT.is_file(),
        reason="pyproject.toml is not shipped in an installed package",
    )
    def test_the_extra_and_group_do_not_contradict_the_base_floor(self):
        """The retained `distributed` extra and `tiled` group restate the base floor, not a new one.

        Both are redundant now the plugin is a base dependency and are kept only so the published
        extra keeps resolving and the pixi environments keep their feature reference. A different
        floor in either would be drift, not a second opinion.
        """
        cfg = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
        restated = {
            "distributed extra": cfg["project"]["optional-dependencies"]["distributed"],
            "tiled group": cfg["dependency-groups"]["tiled"],
        }
        for where, reqs in restated.items():
            lazy = [r for r in reqs if "pyramids-lazy" in r]
            assert lazy, f"{where} no longer names pyramids-lazy"
            assert all(
                _LAZY_FLOOR in r for r in lazy
            ), f"{where} floors pyramids-lazy somewhere other than {_LAZY_FLOOR}: {lazy}"

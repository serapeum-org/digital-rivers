"""Tests for the dask backend (B7): dask fill/accumulation == serial, bit-for-bit / allclose.

Also pins the dependency those tests rest on. The tiled path reaches dask through the
`pyramids.compute_backend` seam rather than importing dask itself, so what has to be installed is
the plugin that registers that entry point — see `TestComputeBackendDeclared`.
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

# The tiled fan-out resolves dask through the compute backend, so the plugin registering the
# `pyramids.compute_backend` entry point is what these tests need present -- not dask itself.
pytest.importorskip("pyramids_lazy")

from digitalrivers.dem._kernels.numba import (  # noqa: E402
    priority_flood_numba,
)
from digitalrivers.flow._kernels.numba import (  # noqa: E402
    kahn_accumulate_d8_numba,
)
from tests.helpers import d8_flow_direction_numba  # noqa: E402
from digitalrivers.core.directions import (  # noqa: E402
    DIR_DC_I32 as _DIR_DC_I32,
    DIR_DR_I32 as _DIR_DR_I32,
)
from digitalrivers._outofcore import distributed as _distributed  # noqa: E402
from digitalrivers._outofcore.accumulate import flow_accumulation_tiled  # noqa: E402
from digitalrivers._outofcore.fill import fill_depressions_tiled  # noqa: E402

NODATA = -9999.0
DR, DC = _DIR_DR_I32, _DIR_DC_I32

#: Repo root, from `tests/_outofcore/test_distributed.py`.
_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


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
        """The plugin is a base dependency, not an extra, and is floored at 0.6.0.

        It has to be unconditional because the tiled path is reachable without opting in:
        `engine="auto"` is the default and switches to tiled on a large DEM, and that serial
        path uses `backend.block_store` too. Behind an extra, a bare install would fail there
        with `OptionalPackageDoesNotExist`. The floor is 0.6.0 because 0.5.0 added
        `block_store` and 0.6.0 added `scheduler=` / `client=` on `compute`
        (serapeum-org/pyramids-lazy#102) — the fan-out needs both.
        """
        cfg = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
        base = cfg["project"]["dependencies"]
        lazy = [r for r in base if "pyramids-lazy" in r]
        assert lazy, (
            "pyramids-lazy is not in [project.dependencies]; behind an extra, engine='auto' "
            "on a large DEM would fail on a dependency the caller never chose"
        )
        assert all(
            ">=0.6.0" in r for r in lazy
        ), f"pyramids-lazy is not floored at 0.6.0: {lazy}"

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
                ">=0.6.0" in r for r in lazy
            ), f"{where} floors pyramids-lazy somewhere other than 0.6.0: {lazy}"


def _fill_baseline(arr):
    f = priority_flood_numba(arr.astype(np.float64), arr == NODATA, 0.0, DR, DC)
    return np.where(np.isnan(f), NODATA, f).astype(np.float32)


def _dem_array(seed=0, shape=(13, 17)):
    rng = np.random.default_rng(seed)
    arr = rng.uniform(0.0, 100.0, size=shape).astype(np.float32)
    arr[3:7, 3:7] = 2.0
    arr[5, 5] = 0.0
    return arr


def _fdir_array(seed=0, shape=(13, 17)):
    rng = np.random.default_rng(seed)
    dem = rng.uniform(0.0, 100.0, size=shape).astype(np.float64)
    filled = priority_flood_numba(dem, np.zeros(shape, dtype=bool), 0.0, DR, DC)
    return d8_flow_direction_numba(filled, 1.0, np.int32(-1), DR, DC)


class TestDaskFill:
    @pytest.mark.parametrize("scheduler", ["threads", "synchronous"])
    @pytest.mark.parametrize("tile", [(5, 5), (3, 3), (13, 17)])
    def test_dask_fill_matches_serial(self, scheduler, tile):
        arr = _dem_array()
        base = _fill_baseline(arr)
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                arr,
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "d.tif"),
            )
            out = fill_depressions_tiled(
                dem,
                os.path.join(tmp, "o.tif"),
                tile_rows=tile[0],
                tile_cols=tile[1],
                workers=4,
                scheduler=scheduler,
            )
            try:
                np.testing.assert_array_equal(
                    np.asarray(out.io.read_array()).astype(np.float32), base
                )
            finally:
                dem.close()
                out.close()

    def test_dask_fill_rejects_mem_source(self):
        arr = _dem_array()
        dem = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
        )  # MEM
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError):
                fill_depressions_tiled(
                    dem, os.path.join(tmp, "o.tif"), tile_rows=5, tile_cols=5, workers=2
                )


class TestBackendSeam:
    """The fan-out resolves `delayed` / `compute` from the compute backend, not from `dask` directly.

    Behaviourally a seam is invisible — routing through `backend.delayed` or calling `dask.delayed`
    produces the same numbers, which is why the equivalence tests above pass either way. What these
    two pin is that the seam is the path taken, and that the scheduler survives the trip. Both fail
    if `_outofcore/distributed.py` goes back to `import dask` (issue #88).
    """

    @staticmethod
    def _tiny_tiled_fill(tmp, **kwargs):
        """Run a 2-tile fill through the dask orchestrator and return nothing but its side effects."""
        arr = _dem_array(shape=(9, 9))
        dem = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
            no_data_value=NODATA,
            path=os.path.join(tmp, "seam-in.tif"),
        )
        try:
            out = fill_depressions_tiled(
                dem,
                os.path.join(tmp, "seam-out.tif"),
                tile_rows=5,
                tile_cols=5,
                workers=2,
                **kwargs,
            )
            out.close()
        finally:
            dem.close()

    def test_delayed_and_compute_come_from_the_backend(self, monkeypatch):
        """Both capabilities are requested through `require_backend_method`."""
        seen: list[str] = []
        real = _distributed.require_backend_method

        def spy(name, operation):
            seen.append(name)
            return real(name, operation)

        monkeypatch.setattr(_distributed, "require_backend_method", spy)
        with tempfile.TemporaryDirectory() as tmp:
            self._tiny_tiled_fill(tmp)

        assert "delayed" in seen, f"backend.delayed was never requested; saw {seen}"
        assert "compute" in seen, f"backend.compute was never requested; saw {seen}"

    def test_the_scheduler_reaches_the_backend(self, monkeypatch):
        """`scheduler=` is forwarded to `backend.compute`, not dropped on the way through.

        pyramids-lazy 0.6.0 added the keyword (serapeum-org/pyramids-lazy#102); the per-tile passes
        run numba kernels that release the GIL, so landing on threads rather than dask's default is
        the point of passing it.
        """
        captured: list[dict] = []
        real = _distributed.require_backend_method

        def spy(name, operation):
            fn = real(name, operation)
            if name != "compute":
                return fn

            def recording_compute(*args, **kwargs):
                captured.append(kwargs)
                return fn(*args, **kwargs)

            return recording_compute

        monkeypatch.setattr(_distributed, "require_backend_method", spy)
        with tempfile.TemporaryDirectory() as tmp:
            self._tiny_tiled_fill(tmp, scheduler="synchronous")

        assert captured, "backend.compute was never called"
        assert all(
            c.get("scheduler") == "synchronous" for c in captured
        ), f"scheduler was not forwarded to backend.compute: {captured}"


class TestDaskAccumulation:
    @pytest.mark.parametrize("scheduler", ["threads", "synchronous"])
    @pytest.mark.parametrize("tile", [(5, 5), (3, 3)])
    def test_dask_accum_matches_serial(self, scheduler, tile):
        fd = _fdir_array()
        base = kahn_accumulate_d8_numba(fd, np.ones(fd.shape), DR, DC)
        with tempfile.TemporaryDirectory() as tmp:
            fdds = Dataset.from_array(
                fd.astype(np.float32),
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=-1,
                path=os.path.join(tmp, "fd.tif"),
            )
            out = flow_accumulation_tiled(
                fdds,
                os.path.join(tmp, "a.tif"),
                tile_rows=tile[0],
                tile_cols=tile[1],
                workers=4,
                scheduler=scheduler,
            )
            try:
                np.testing.assert_allclose(
                    np.asarray(out.io.read_array()).astype(np.float64), base
                )
            finally:
                fdds.close()
                out.close()

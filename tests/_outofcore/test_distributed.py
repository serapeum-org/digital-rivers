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

pytest.importorskip("dask")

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
        not _PYPROJECT.is_file(), reason="pyproject.toml is not shipped in an installed package"
    )
    def test_the_distribution_declares_the_backend(self):
        """Both the `distributed` extra and the `tiled` group declare the plugin, floored at 0.6.0.

        0.5.0 added `backend.block_store` and 0.6.0 added `scheduler=` / `client=` on
        `backend.compute` (serapeum-org/pyramids-lazy#102); the fan-out needs both.
        """
        cfg = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
        declared = {
            "distributed extra": cfg["project"]["optional-dependencies"]["distributed"],
            "tiled group": cfg["dependency-groups"]["tiled"],
        }
        for where, reqs in declared.items():
            assert any("pyramids-lazy" in r for r in reqs), f"{where} does not declare pyramids-lazy"
            assert any(">=0.6.0" in r for r in reqs), f"{where} does not floor pyramids-lazy at 0.6.0"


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

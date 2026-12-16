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
from digitalrivers._outofcore.distributed import flow_accumulation_dask  # noqa: E402
from digitalrivers._outofcore.fill import fill_depressions_tiled  # noqa: E402

NODATA = -9999.0
DR, DC = _DIR_DR_I32, _DIR_DC_I32

#: Repo root, from `tests/_outofcore/test_distributed.py`.
_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

#: The pyramids-lazy floor the manifest assertions below check for. One constant so raising the
#: floor is a one-line edit whose failure message names the version actually expected, rather than
#: three assertions reporting "not floored at 0.6.0" when 0.6.0 is no longer the answer.
_LAZY_FLOOR = ">=0.6.0"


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


class TestComputeClientForwarding:
    """`_compute`'s `client=` branch, which this change delegated upstream (review M2).

    `client` is a documented keyword on both entry points and is threaded down to `_compute`, but the
    branch that consumes it was rewritten from in-repo `client.gather(client.compute(...))` into
    `backend.compute(..., client=client)`. Its sibling `scheduler=` got a test; this is the same pin
    for the keyword the 0.6.0 floor is newer for.

    Driven through `_compute` directly rather than an orchestrator: the orchestrators also call
    `pyramids.configure(client=...)`, which is a real-cluster concern and not what is under test.
    """

    class _StubClient:
        """Minimal `distributed.Client` stand-in -- upstream calls `compute()` then `gather()`."""

        def __init__(self):
            self.compute_calls = 0
            self.gather_calls = 0

        def compute(self, tasks):
            self.compute_calls += 1
            return tasks

        def gather(self, tasks):
            self.gather_calls += 1
            import dask

            return list(dask.compute(*tasks, scheduler="synchronous"))

    def _tasks(self):
        delayed = _distributed.require_backend_method("delayed", "test")
        return [delayed(lambda i: i * 3, i) for i in range(4)]

    def test_the_client_runs_the_tasks_and_outranks_the_scheduler(self):
        """A supplied client evaluates the tasks, and `scheduler` is ignored rather than also applied.

        `scheduler` is deliberately a name dask would reject, so the call only succeeds if the client
        branch is the one taken -- which is also what fails if `client=` stops being forwarded.
        """
        client = self._StubClient()

        got = _distributed._compute(self._tasks(), "no-such-scheduler", client)

        assert got == [0, 3, 6, 9]
        assert (
            client.compute_calls == 1
        ), "backend.compute did not route through the client"
        assert client.gather_calls == 1, "the client's results were never gathered"

    def test_without_a_client_the_scheduler_is_honoured(self):
        """The same call with `client=None` goes down the scheduler branch instead."""
        assert _distributed._compute(self._tasks(), "synchronous", None) == [0, 3, 6, 9]

    def test_a_bad_scheduler_is_rejected_when_no_client_is_given(self):
        """Proves the scheduler branch really forwards the name, rather than ignoring it.

        dask names the valid schedulers rather than echoing the bad one, hence the match text.
        """
        with pytest.raises(ValueError, match="Expected one of"):
            _distributed._compute(self._tasks(), "no-such-scheduler", None)


class TestSourceAndRoutingGuards:
    """The two refusals the dask orchestrator makes before it touches a worker.

    Both are cheap to reach and were uncovered, which mattered once `cache.py` (a fully covered
    module) was deleted: removing well-covered lines pulls the project average down even when the
    patch itself is fully covered. These cover guards in a module this change already edits.
    """

    class _FakeRaster:
        """Minimal stand-in: `_source_path` only ever asks for the description."""

        def __init__(self, description):
            self._description = description

        def GetDescription(self):
            return self._description

    class _FakeDataset:
        def __init__(self, description):
            self.raster = TestSourceAndRoutingGuards._FakeRaster(description)

    def test_a_path_that_is_neither_on_disk_nor_vsi_is_refused(self):
        """A description that names no readable source cannot be reopened on a worker."""
        with pytest.raises(ValueError, match="not an on-disk file or a GDAL /vsi"):
            _distributed._source_path(self._FakeDataset("not-a-real-file.tif"))

    def test_an_empty_description_is_refused_as_in_memory(self):
        """An empty description is a MEM dataset, which no worker can reopen."""
        with pytest.raises(ValueError, match="file-backed source"):
            _distributed._source_path(self._FakeDataset(""))

    def test_a_vsi_path_is_accepted_without_touching_the_filesystem(self):
        """`/vsi*` is a GDAL virtual path, so it passes without an `os.path.exists` check."""
        assert (
            _distributed._source_path(self._FakeDataset("/vsimem/x.tif"))
            == "/vsimem/x.tif"
        )

    def test_tiled_accumulation_refuses_routing_other_than_d8_or_rho8(self):
        """Only the single-receiver schemes tile; D-infinity and MFD split flow across tiles."""

        class _Dinf:
            routing = "dinf"

        with pytest.raises(NotImplementedError, match="D8/rho8 only"):
            flow_accumulation_dask(_Dinf(), "unused.tif")


class TestDaskAccumulation:
    def test_weighted_accumulation_matches_serial(self):
        """A weights raster reaches the workers by path and sums the same as the serial kernel.

        The weighted branch loads a second raster per tile (`_accum_load`), which the unweighted
        tests never touch, and it is the other caller of `_source_path` -- both reached here.
        """
        fd = _fdir_array()
        weights = np.linspace(0.5, 2.0, fd.size, dtype=np.float64).reshape(fd.shape)
        base = kahn_accumulate_d8_numba(fd, weights, DR, DC)
        with tempfile.TemporaryDirectory() as tmp:
            geo = GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326)
            fdds = Dataset.from_array(
                fd.astype(np.float32),
                geo_ref=geo,
                no_data_value=-1,
                path=os.path.join(tmp, "fd.tif"),
            )
            wds = Dataset.from_array(
                weights.astype(np.float64),
                geo_ref=geo,
                path=os.path.join(tmp, "w.tif"),
            )
            out = flow_accumulation_dask(
                fdds,
                os.path.join(tmp, "a.tif"),
                weights=wds,
                tile_rows=5,
                tile_cols=5,
            )
            try:
                np.testing.assert_allclose(
                    np.asarray(out.io.read_array()).astype(np.float64), base
                )
            finally:
                fdds.close()
                wds.close()
                out.close()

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

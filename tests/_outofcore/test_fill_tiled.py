"""Equivalence tests for tiled depression fill (B3): tiled == whole-array, bit-for-bit (epsilon=0)."""

from __future__ import annotations

import os
import pathlib
import tempfile

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalrivers.dem._kernels.numba import priority_flood_numba
from digitalrivers.core.directions import (
    DIR_DC_I32 as _DIR_DC_I32,
    DIR_DR_I32 as _DIR_DR_I32,
)
from digitalrivers._outofcore import fill as _fill
from digitalrivers._outofcore.fill import fill_depressions_tiled
from digitalrivers._outofcore.tiling import plan_tiles

NODATA = -9999.0

#: The Coello basin DEM the byte-identical check in `TestBlockStore` runs against.
_COELLO = (
    pathlib.Path(__file__).resolve().parents[1]
    / "data"
    / "coello"
    / "coello-dem-4000.tif"
)


def _baseline(arr: np.ndarray) -> np.ndarray:
    """Whole-array Priority-Flood (epsilon=0), nodata written back as the sentinel, float32."""
    filled = priority_flood_numba(
        arr.astype(np.float64), arr == NODATA, 0.0, _DIR_DR_I32, _DIR_DC_I32
    )
    return np.where(np.isnan(filled), NODATA, filled).astype(np.float32)


def _dem_with_seam_pit(seed: int, shape=(13, 17), nodata_patch=False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.uniform(0.0, 100.0, size=shape).astype(np.float32)
    arr[3:7, 3:7] = 2.0  # a depression that straddles small tile seams
    arr[5, 5] = 0.0
    if nodata_patch:
        arr[0, 0:3] = NODATA
    return arr


def _run_tiled(arr: np.ndarray, tile, cache="evict", scratch=None) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        dem = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
            no_data_value=NODATA,
            path=os.path.join(tmp, "dem.tif"),
        )
        out = fill_depressions_tiled(
            dem,
            os.path.join(tmp, "out.tif"),
            tile_rows=tile[0],
            tile_cols=tile[1],
            cache=cache,
            scratch_dir=(
                os.path.join(tmp, "scratch")
                if scratch is None and cache == "cache"
                else scratch
            ),
        )
        try:
            return np.asarray(out.io.read_array()).astype(np.float32)
        finally:
            dem.close()
            out.close()


class TestEquivalence:
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    @pytest.mark.parametrize("tile", [(13, 17), (5, 5), (3, 3), (4, 6), (7, 4)])
    def test_tiled_equals_whole_array(self, seed, tile):
        arr = _dem_with_seam_pit(seed)
        np.testing.assert_array_equal(_run_tiled(arr, tile), _baseline(arr))

    @pytest.mark.parametrize("tile", [(5, 5), (3, 3)])
    def test_with_nodata(self, tile):
        arr = _dem_with_seam_pit(7, nodata_patch=True)
        np.testing.assert_array_equal(_run_tiled(arr, tile), _baseline(arr))

    @pytest.mark.parametrize("cache", ["evict", "retain", "cache"])
    def test_memory_modes_agree(self, cache):
        arr = _dem_with_seam_pit(1)
        np.testing.assert_array_equal(
            _run_tiled(arr, (5, 5), cache=cache), _baseline(arr)
        )

    def test_larger_random_dem(self):
        rng = np.random.default_rng(99)
        arr = rng.uniform(0.0, 200.0, size=(40, 55)).astype(np.float32)
        arr[10:20, 10:20] = 1.0  # broad basin
        np.testing.assert_array_equal(_run_tiled(arr, (16, 16)), _baseline(arr))


class TestBlockStore:
    """The stage-1 -> stage-3 intermediates live in the backend's block store (issue #95).

    The local `TileStore` was a duplicate of upstream's `BlockStore` -- same three modes, same
    `put`/`get` shape -- so it was deleted and the store is now resolved through the
    compute-backend seam. `TestEquivalence.test_memory_modes_agree` already proves all three modes
    still produce the right answer; what these pin is that the store comes from the backend, that
    `cache` mode really spills to the scratch dir and reads it back, and the two contract details
    `fill.py` depends on.
    """

    def test_the_store_comes_from_the_backend(self, monkeypatch):
        """`block_store` is requested through `require_backend_method`, not constructed locally."""
        seen: list[str] = []
        real = _fill.require_backend_method

        def spy(name, operation):
            seen.append(name)
            return real(name, operation)

        monkeypatch.setattr(_fill, "require_backend_method", spy)
        _run_tiled(_dem_with_seam_pit(0), (5, 5), cache="retain")

        assert (
            "block_store" in seen
        ), f"backend.block_store was never requested; saw {seen}"

    def test_cache_mode_spills_npy_to_the_scratch_dir_and_reads_it_back(self):
        """`cache` mode writes one `.npy` per stored array and the finalize pass reloads them.

        The filenames are upstream's (`block_<id>_<name>.npy`); the retired local store wrote
        `tile_<tid>_<key>.npy`, so this also pins which implementation is in play.
        """
        arr = _dem_with_seam_pit(0)
        with tempfile.TemporaryDirectory() as tmp:
            scratch = os.path.join(tmp, "scratch")
            got = _run_tiled(arr, (5, 5), cache="cache", scratch=scratch)
            spilled = sorted(os.listdir(scratch))

        assert spilled, "cache mode wrote no .npy files into the scratch dir"
        assert all(f.endswith(".npy") for f in spilled), spilled
        assert all(
            f.startswith("block_") for f in spilled
        ), f"expected upstream BlockStore naming (block_<id>_<name>.npy), got {spilled[:4]}"
        # The reload has to be lossless, or the finalize pass raises tiles to the wrong levels.
        np.testing.assert_array_equal(got, _baseline(arr))

    def test_a_rejected_mode_leaves_no_output_file_behind(self):
        """The store is built before the output raster, so a bad mode writes nothing (review L1).

        Both raises at this point -- an unknown `cache` mode, and `OptionalPackageDoesNotExist` when
        no compute backend is installed -- used to happen after `allocate_tiled_output` had created
        and opened `out_path`, leaving the caller a zero-filled GeoTIFF plus an open GDAL handle that
        blocks deleting it on Windows.
        """
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "must-not-exist.tif")
            dem = Dataset.from_array(
                _dem_with_seam_pit(0),
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "dem.tif"),
            )
            try:
                with pytest.raises(ValueError):
                    fill_depressions_tiled(
                        dem, out_path, tile_rows=5, tile_cols=5, cache="bogus"
                    )
            finally:
                dem.close()

            assert not os.path.exists(out_path), (
                "the output raster was created before the store was validated, so a rejected "
                "mode leaves a half-written file behind"
            )

    def test_an_unknown_mode_is_rejected_naming_the_three(self):
        """A bad `cache` value fails with the three valid modes named, as it did before #95.

        Built inline rather than through `_run_tiled`: the raise happens before
        `fill_depressions_tiled` returns, so `_run_tiled` never reaches the `finally` that closes
        the *source* dataset, and its `TemporaryDirectory` cleanup then fails on Windows, masking
        the ValueError under a PermissionError.
        """
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                _dem_with_seam_pit(0),
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "dem.tif"),
            )
            try:
                with pytest.raises(ValueError, match="retain"):
                    fill_depressions_tiled(
                        dem,
                        os.path.join(tmp, "out.tif"),
                        tile_rows=5,
                        tile_cols=5,
                        cache="bogus",
                    )
            finally:
                dem.close()

    def test_a_block_that_was_never_stored_comes_back_empty(self):
        """`get` returns `{}`, not `None` -- the contract the stage-3 branch in fill.py rests on.

        `fill.py` treats a falsy `get` as "recompute this tile", which is how `evict` and a tile
        that was never stored collapse into one branch. If upstream went back to `None` the
        `if data:` test would still work, but a `KeyError`/`TypeError` split would reappear, so the
        shape is worth pinning where it is relied on.
        """
        store = _fill.require_backend_method("block_store", "test")(mode="retain")
        assert store.get(12345) == {}

    def test_coello_tiled_fill_is_unchanged_by_the_store_swap(self):
        """Tiled fill on the Coello DEM equals the whole-array baseline, in all three modes.

        Two things this test has to get right to mean anything, both of which an earlier version of
        it got wrong. The DEM is 13x14, so a 16x16 tile is a **single** tile and exercises no seam
        at all -- the tile size here must actually partition the raster. And the fixture is `int32`
        with `no_data_value=2147483647`, so reading it as elevation puts a 2.1e9 cell next to real
        terrain in half the grid; the sentinel is translated to this module's `NODATA` so both the
        baseline and the tiled run treat those cells as no-data.
        """
        dem = Dataset.read_file(str(_COELLO))
        try:
            raw = np.asarray(dem.io.read_array())
            sentinel = dem.no_data_value[0]
        finally:
            dem.close()

        arr = raw.astype(np.float32)
        arr[raw == sentinel] = NODATA
        assert (
            arr == NODATA
        ).any(), "the no-data translation found nothing to translate"

        tile = (5, 5)
        assert (
            len(plan_tiles(arr.shape[0], arr.shape[1], tile[0], tile[1])) > 1
        ), "tile size does not partition this DEM, so no seam is crossed"

        baseline = _baseline(arr)
        for mode in ("evict", "retain", "cache"):
            np.testing.assert_array_equal(
                _run_tiled(arr, tile, cache=mode),
                baseline,
                err_msg=f"cache={mode!r} diverged from the whole-array baseline",
            )


class TestDtypePreservation:
    def test_float64_dem_preserves_dtype_and_matches_in_memory(self):
        # M2: a float64 DEM must yield a float64 tiled fill, bit-for-bit with the whole-array fill.
        rng = np.random.default_rng(2)
        arr = rng.uniform(0.0, 100.0, size=(13, 17)).astype(np.float64)
        arr[3:7, 3:7] = 2.0
        arr[5, 5] = 0.0
        base = priority_flood_numba(arr, arr == NODATA, 0.0, _DIR_DR_I32, _DIR_DC_I32)
        base = np.where(np.isnan(base), NODATA, base)  # float64
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                arr,
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "d.tif"),
            )
            out = fill_depressions_tiled(
                dem, os.path.join(tmp, "o.tif"), tile_rows=5, tile_cols=5
            )
            try:
                got = np.asarray(out.io.read_array())
                assert got.dtype == np.float64
                np.testing.assert_array_equal(got, base)
            finally:
                dem.close()
                out.close()


class TestGuards:
    def test_epsilon_barnes_mode_raises(self):
        # epsilon>0 with eps_fill='barnes' (classic step-count) is not tileable -> NotImplementedError.
        arr = _dem_with_seam_pit(0)
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                arr,
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "d.tif"),
            )
            try:
                with pytest.raises(NotImplementedError):
                    fill_depressions_tiled(
                        dem,
                        os.path.join(tmp, "o.tif"),
                        tile_rows=5,
                        tile_cols=5,
                        epsilon=0.01,
                        eps_fill="barnes",
                    )
            finally:
                dem.close()

    def test_monotone_with_workers_warns(self):
        # L2: workers>1 is ignored for the serial monotone (epsilon>0) path -> a warning, not silence.
        arr = _dem_with_seam_pit(0)
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                arr,
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "d.tif"),
            )
            out_path = os.path.join(tmp, "o.tif")
            try:
                with pytest.warns(UserWarning):
                    out = fill_depressions_tiled(
                        dem,
                        out_path,
                        tile_rows=5,
                        tile_cols=5,
                        epsilon=0.001,
                        workers=4,
                    )
                out.close()
            finally:
                dem.close()

    def test_epsilon_monotone_mode_runs(self):
        # epsilon>0 with the default eps_fill='monotone' produces a result (does not raise).
        arr = _dem_with_seam_pit(0)
        with tempfile.TemporaryDirectory() as tmp:
            dem = Dataset.from_array(
                arr,
                geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                no_data_value=NODATA,
                path=os.path.join(tmp, "d.tif"),
            )
            out = fill_depressions_tiled(
                dem, os.path.join(tmp, "o.tif"), tile_rows=5, tile_cols=5, epsilon=0.001
            )
            try:
                assert np.asarray(out.io.read_array()).shape == arr.shape
            finally:
                dem.close()
                out.close()

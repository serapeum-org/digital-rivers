"""Pyramids inheritance-contract smoke test.

The typed result classes in P1 (`FlowDirection` / `Accumulation` /
`StreamRaster`) rely on three specific properties of the installed
`pyramids.dataset.Dataset`:

1. The three classmethods `read_file` / `from_array` /
   `dataset_like` exist and end with `cls(...)` (so subclass identity
   is preserved when called on a typed subclass).
2. The `meta_data` property has a setter and writes per-key via
   `SetMetadataItem` (the channel for `DR_ROUTING` etc.).
3. The same classmethods, when called from a subclass with a single-arg
   `__init__` (like `DEM`), return an instance of the subclass — not a
   plain `Dataset`. This is the regression guard for the
   `Dataset(...)`-returning paths inside pyramids; if any release routes
   `dataset_like` through one of those instead of `cls(...)`, this test
   fails first.

`DEM` is used rather than `FlowDirection` in test (3) because the typed
subclasses require a `routing` kwarg that pyramids' inner
`cls(dst, access="write")` cannot supply — they would raise `TypeError`
before we could inspect the returned type. `DEM` keeps a single-arg
`__init__`, so it isolates the regression we actually want to detect.
"""

from __future__ import annotations

import inspect

import numpy as np
from pyramids.dataset import Dataset, GeoReference

from digitalrivers import DEM


def test_dataset_has_classmethod_read_file():
    assert callable(getattr(Dataset, "read_file", None))
    assert inspect.ismethod(Dataset.read_file) or isinstance(
        inspect.getattr_static(Dataset, "read_file"), classmethod
    )


def test_dataset_has_classmethod_from_array():
    assert callable(getattr(Dataset, "from_array", None))
    assert isinstance(inspect.getattr_static(Dataset, "from_array"), classmethod)


def test_dataset_has_classmethod_dataset_like():
    assert callable(getattr(Dataset, "dataset_like", None))
    assert isinstance(inspect.getattr_static(Dataset, "dataset_like"), classmethod)


def test_dataset_has_metadata_setter():
    prop = inspect.getattr_static(Dataset, "metadata")
    assert isinstance(prop, property)
    assert prop.fset is not None, (
        "pyramids.Dataset.metadata must have a setter — that is the channel "
        "we use to write DR_ROUTING / DR_ENCODING / DR_THRESHOLD tags."
    )


def test_dem_dataset_like_preserves_subclass():
    """Regression guard for the pyramids `Dataset(...)`-returning paths.

    If a future pyramids release routes `dataset_like` through one of the
    four `return Dataset(...)` call sites instead of `cls(...)`, the
    returned object will be a plain `Dataset` rather than a `DEM` and
    this test fires before any of the typed-result tests do.
    """
    arr = np.array([[100.0, 200.0], [150.0, 250.0]], dtype=np.float32)
    src = Dataset.from_array(
        arr,
        geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999,
    )
    dem = DEM(src.raster)
    new_arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    out = DEM.dataset_like(dem, new_arr)
    assert type(out) is DEM, (
        f"DEM.dataset_like returned {type(out).__name__}; expected DEM. "
        f"This is the canary for pyramids losing the cls(...) contract — "
        f"the typed-result classes in P1 will silently degrade if this passes "
        f"silently."
    )


def test_dem_from_array_preserves_subclass():
    """Same regression guard, for `Dataset.from_array`."""
    arr = np.array([[1.0, 2.0]], dtype=np.float32)
    out = DEM.from_array(
        arr,
        geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999,
    )
    assert type(out) is DEM


def test_dem_round_trips_through_zarr(tmp_path):
    """The pinned `pyramids-lazy` can write a `DEM` to Zarr with the pinned pyramids-core.

    `pyramids-lazy` 0.6.0 called the flat `Dataset.read_array` that pyramids-core 0.90 removed, so
    `io.to_zarr` raised `AttributeError` while every other test stayed green.
    """
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    geo_ref = GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=32636)
    path = str(tmp_path / "dem.tif")
    Dataset.from_array(arr, geo_ref=geo_ref, no_data_value=-9999.0).io.to_file(path)
    dem = DEM.read_file(path)
    store = str(tmp_path / "dem.zarr")
    dem.io.to_zarr(store)
    back = Dataset.from_zarr(store)
    np.testing.assert_array_equal(back.io.read_array(band=0), arr)
    assert (back.epsg, back.geotransform) == (dem.epsg, dem.geotransform)

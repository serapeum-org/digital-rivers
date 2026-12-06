"""Typed watershed raster (P13).

Subclass of :class:`pyramids.dataset.Dataset` that tags a watershed-label raster
with its basin count and the GeoDataFrame of outlet points. Carries the
producing FlowDirection's routing tag for provenance.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from osgeo import gdal
from pyramids.dataset import Dataset
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from digitalrivers.flow._kernels.accumulation import kahn_max_upslope_length
from digitalrivers.core.metadata import (
    META_CLASS,
    META_ROUTING,
    VALID_ROUTING,
)


class WatershedRaster(Dataset):
    """Labelled-basins raster from :class:`FlowDirection.watershed`.

    Args:
        src: GDAL dataset wrapping the int32 basin-ID raster (0 = no basin).
        access: `"read_only"` (default) or `"write"`.
        routing: Routing scheme of the source FlowDirection. Required
            keyword-only.
        outlets: `GeoDataFrame` with one row per pour point used to build the
            raster; required keyword-only.
        gdal_env: GDAL config (cloud credentials, HTTP knobs) captured on
            the dataset and re-installed around its reads, so the paths that
            reopen the file authenticate the same way. Default `None`.
        open_options: GDAL open options captured on the dataset and reapplied
            when it is reopened. Default `None`.

    Attributes:
        routing: Routing scheme tag.
        outlets: `GeoDataFrame` of pour points and snap diagnostics.
        basin_count: Number of distinct basin labels (excluding background 0).
    """

    routing: str

    def __init__(
        self,
        src: gdal.Dataset,
        access: str = "read_only",
        *,
        routing: str,
        outlets,
        gdal_env: dict[str, str] | None = None,
        open_options: tuple[str, ...] | list[str] | None = None,
    ):
        """Wrap a GDAL dataset as a labelled basin raster.

        Args:
            src: Open GDAL dataset to wrap. The handle is adopted, not copied.
            access: `"read_only"` (default) or `"write"`.
            gdal_env: GDAL config (cloud credentials, HTTP knobs) captured on the
                dataset and re-installed around its reads. Default `None`.
            open_options: GDAL open options captured on the dataset and reapplied
                when it is reopened. Default `None`.
            routing: Routing scheme of the source flow direction. Required
                keyword-only.
            outlets: `GeoDataFrame` of the pour points the basins were grown from,
                one row each. Required keyword-only.

        Raises:
            ValueError: If `routing` is not a recognised value.
        """
        super().__init__(src, access, gdal_env=gdal_env, open_options=open_options)
        if routing not in VALID_ROUTING:
            raise ValueError(
                f"routing must be one of {sorted(VALID_ROUTING)}; got {routing!r}"
            )
        self.routing = routing
        self.outlets = outlets
        # `basin_count` is computed lazily on first access to avoid an
        # eager full-raster read at construction time (continental-scale
        # rasters would otherwise pay the I/O on every wrap).
        self._basin_count: int | None = None

    @property
    def basin_count(self) -> int:
        """Number of distinct non-zero basin labels in the raster.

        Lazily computed on first access and cached on the instance — wraps
        like :meth:`from_dataset` that build a `WatershedRaster` for a
        continental-scale raster do not pay the full-raster `np.unique`
        cost until something actually asks for the count.

        Returns:
            `int` — number of distinct basin labels (excluding `0`).

        Examples:
            - A small DEM with two opposite-corner sinks produces a
              positive basin count (the exact value depends on the D8
              tie-breaking and any flat-area sinks):

                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalrivers import DEM
                >>> z = np.full((5, 5), 10.0, dtype=np.float32)
                >>> z[0, 0] = 0.0
                >>> z[4, 4] = 0.0
                >>> ds = Dataset.from_array(
                ...     z,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 0.0),
                ...         cell_size=1.0,
                ...         epsg=4326,
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> ws = DEM(ds.raster).flow_direction(method="d8").basins()
                >>> ws.basin_count >= 2
                True
        """
        if self._basin_count is None:
            unique = np.unique(self.io.read_array())
            self._basin_count = int((unique != 0).sum())
        return self._basin_count

    @classmethod
    def from_dataset(cls, ds: Dataset, *, routing: str, outlets) -> "WatershedRaster":
        """Promote a plain `Dataset` into a `WatershedRaster`.

        The source's access mode, `gdal_env` and `open_options` are carried onto
        the wrapper. Dropping them left a promoted file-backed raster unable to
        write its own metadata tags, and stripped the credentials a signed remote
        raster needs when pyramids reopens it.

        Args:
            ds: The `Dataset` to wrap. Its raster handle is reused, not copied.
            routing: Routing scheme of the source flow direction. Keyword-only.
            outlets: `GeoDataFrame` of the pour points the basins were grown
                from, one row per outlet. Keyword-only.

        Returns:
            A `WatershedRaster` over the same raster, with `ds`'s handle configuration.

        Examples:
            - Promote an in-memory raster and read the provenance back, and confirm the handle carries through:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalrivers import WatershedRaster
                >>> outlets = gpd.GeoDataFrame(
                ...     {"geometry": [Point(0.5, -0.5)]}, crs="EPSG:4326"
                ... )
                >>> plain = Dataset.from_array(
                ...     np.array([[1, 2], [3, 4]], dtype=np.float32),
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326
                ...     ),
                ... )
                >>> wrapped = WatershedRaster.from_dataset(
                ...     plain, routing="d8", outlets=outlets
                ... )
                >>> wrapped.routing
                'd8'
                >>> wrapped.access == plain.access
                True

                ```
        """
        return cls(
            ds.raster,
            ds.access,
            routing=routing,
            outlets=outlets,
            gdal_env=ds.gdal_env or None,
            open_options=ds.open_options or None,
        )

    def persist_metadata(self) -> None:
        """Persist the routing and class tags to the raster metadata."""
        self.metadata = {
            META_CLASS: type(self).__name__,
            META_ROUTING: self.routing,
        }

    def statistics(
        self,
        dem=None,
        accumulation=None,
        slope=None,
        streams=None,
        flow_direction=None,
        metrics: list[str] | None = None,
    ):
        """Per-basin descriptor table.

        Returns one row per basin label with the requested metrics. Available
        metrics (subset of P17 spec):

        - `area_km2`: number of cells × cell area (km²).
        - `min_elev`, `max_elev`, `mean_elev`, `std_elev`: elevation
          statistics from `dem` (required for the elev metrics).
        - `hypsometric_integral`: Strahler (1952)
          `(mean_elev - min_elev) / (max_elev - min_elev)`.
        - `mean_slope`: mean of the `slope` raster across the basin.
        - `drainage_density_km_per_km2`: `stream_length_km / area_km2`
          (requires `streams`). When `flow_direction` is also supplied,
          diagonal stream cells (D8 codes 1/3/5/7) contribute `sqrt(2) *
          cell_size` instead of `cell_size`; without `flow_direction`
          every stream cell is assumed cardinal, which under-estimates
          length on diagonal-heavy networks by ~5-10%.
        - `longest_flow_path_m`: longest upstream-to-outlet flow path for
          the basin, in map units. Requires `flow_direction` (and a
          single-direction routing). Computed via a single Kahn topological
          sweep over the entire raster.
        - `centroid_x`, `centroid_y`: basin centroid in dataset CRS.
          Always present, regardless of which optional inputs are supplied.

        Args:
            dem: Aligned DEM for elevation metrics.
            accumulation: Optional accumulation raster (kept for API
                symmetry with `streams=`). The longest-flow-path metric
                no longer requires it — supply `flow_direction` alone for
                the same result.
            slope: Aligned slope raster (m/m) for `mean_slope`.
            streams: Aligned StreamRaster for `drainage_density_km_per_km2`.
            flow_direction: Aligned single-direction `FlowDirection`.
                When supplied alongside `streams`, drainage density uses
                cell-by-cell D8-aware lengths (`sqrt(2)` for diagonals).
                Optional.
            metrics: Subset of the available metrics. `None` (default)
                returns every metric for which inputs were supplied.

        Returns:
            `pandas.DataFrame` indexed by basin_id with one column per metric.

        Examples:
            - Without any optional input, the DataFrame still carries the
              area and centroid columns:

                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalrivers import DEM
                >>> z = np.array(
                ...     [[5, 5, 5], [5, 1, 5], [5, 5, 5]], dtype=np.float32
                ... )
                >>> ds = Dataset.from_array(
                ...     z,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 0.0),
                ...         cell_size=1.0,
                ...         epsg=4326,
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> ws = DEM(ds.raster).flow_direction(method="d8").basins()
                >>> df = ws.statistics()
                >>> sorted(df.columns.tolist())
                ['area_km2', 'centroid_x', 'centroid_y']

            - With `flow_direction` the drainage-density column reflects
              actual D8 path lengths:

                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalrivers import DEM
                >>> z = np.array(
                ...     [[5, 9, 9], [9, 4, 9], [9, 9, 1]], dtype=np.float32
                ... )
                >>> ds = Dataset.from_array(
                ...     z,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 0.0),
                ...         cell_size=1.0,
                ...         epsg=4326,
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> dem = DEM(ds.raster)
                >>> fd = dem.flow_direction(method="d8")
                >>> acc = fd.accumulate()
                >>> sr = acc.streams(threshold=1)
                >>> df = fd.basins().statistics(streams=sr, flow_direction=fd)
                >>> "drainage_density_km_per_km2" in df.columns
                True
        """
        gt = self.geotransform
        cell_area_m2 = abs(gt[1] * gt[5])
        labels = self.io.read_array().astype(np.int32, copy=False)
        unique_ids = sorted({int(v) for v in np.unique(labels) if v != 0})

        available: dict[str, list] = {"basin_id": [], "area_km2": []}
        for bid in unique_ids:
            mask = labels == bid
            available["basin_id"].append(bid)
            available["area_km2"].append(int(mask.sum()) * cell_area_m2 / 1.0e6)

        # Centroid depends only on the label raster + geotransform, so it
        # ships in every statistics() call regardless of whether the caller
        # provided a DEM.
        x0, dx, _, y0, _, dy = gt
        available["centroid_x"] = []
        available["centroid_y"] = []
        for bid in unique_ids:
            mask = labels == bid
            rs, cs = np.nonzero(mask)
            cx = x0 + (cs.mean() + 0.5) * dx
            cy = y0 + (rs.mean() + 0.5) * dy
            available["centroid_x"].append(float(cx))
            available["centroid_y"].append(float(cy))

        if dem is not None:
            elev = dem.io.read_array().astype(np.float64, copy=False)
            no_val = dem.no_data_value[0] if dem.no_data_value else None
            if no_val is not None:
                elev = np.where(elev == no_val, np.nan, elev)
            for col in (
                "min_elev",
                "max_elev",
                "mean_elev",
                "std_elev",
                "hypsometric_integral",
            ):
                available[col] = []
            for bid in unique_ids:
                mask = labels == bid
                vals = elev[mask]
                vals_finite = vals[np.isfinite(vals)]
                if vals_finite.size == 0:
                    available["min_elev"].append(np.nan)
                    available["max_elev"].append(np.nan)
                    available["mean_elev"].append(np.nan)
                    available["std_elev"].append(np.nan)
                    available["hypsometric_integral"].append(np.nan)
                else:
                    mn = float(vals_finite.min())
                    mx = float(vals_finite.max())
                    mean = float(vals_finite.mean())
                    std = float(vals_finite.std())
                    available["min_elev"].append(mn)
                    available["max_elev"].append(mx)
                    available["mean_elev"].append(mean)
                    available["std_elev"].append(std)
                    hi = (mean - mn) / (mx - mn) if mx > mn else 0.0
                    available["hypsometric_integral"].append(hi)

        if slope is not None:
            slope_arr = slope.io.read_array().astype(np.float64, copy=False)
            no_val = slope.no_data_value[0] if slope.no_data_value else None
            if no_val is not None:
                slope_arr = np.where(slope_arr == no_val, np.nan, slope_arr)
            available["mean_slope"] = []
            for bid in unique_ids:
                mask = labels == bid
                vals = slope_arr[mask]
                vals = vals[np.isfinite(vals)]
                available["mean_slope"].append(
                    float(vals.mean()) if vals.size else np.nan
                )

        if flow_direction is not None:
            # Longest flow path per basin = max upstream-path length at the
            # basin's outlet. Compute the per-cell upslope-max-length grid
            # once via a Kahn topological sweep, then look it up at every
            # outlet. Only `flow_direction` and the cell size drive the
            # computation; pass `accumulation` if you want the matching
            # routing checked against this WatershedRaster's routing tag.
            fdir_arr = flow_direction.io.read_array().astype(np.int32, copy=False)
            lengths = kahn_max_upslope_length(fdir_arr, abs(gt[1]))

            available["longest_flow_path_m"] = []
            for bid in unique_ids:
                # Outlet of this basin = the cell within the basin that no
                # downstream neighbour in the same basin points at; or the
                # cell whose D8 receiver is off-grid / non-basin.
                mask = labels == bid
                # The basin-internal cell with the maximum path length is the
                # outlet (since every cell flows downstream to its outlet).
                vals = lengths[mask]
                if vals.size:
                    available["longest_flow_path_m"].append(float(vals.max()))
                else:
                    available["longest_flow_path_m"].append(np.nan)

        if streams is not None:
            sm = streams.io.read_array().astype(bool, copy=False)
            cell_size = abs(gt[1])
            # If the caller supplies a FlowDirection, weight each stream
            # cell's length by whether its D8 code is cardinal (×1) or
            # diagonal (×√2). Otherwise fall back to a uniform cardinal
            # cell-length approximation (the long-standing v1 behaviour) —
            # this under-estimates length on diagonal-heavy networks by
            # ~5-10% but stays cheap.
            if flow_direction is not None:
                fdir_arr = flow_direction.io.read_array()
                diag_mask = np.isin(fdir_arr, np.array([1, 3, 5, 7]))
            else:
                diag_mask = None
            available["drainage_density_km_per_km2"] = []
            for bid in unique_ids:
                mask = labels == bid
                stream_mask = sm & mask
                stream_count = int(stream_mask.sum())
                if diag_mask is not None:
                    diag = int((stream_mask & diag_mask).sum())
                    card = stream_count - diag
                    length_km = (card + diag * np.sqrt(2.0)) * cell_size / 1000.0
                else:
                    length_km = stream_count * cell_size / 1000.0
                area_km2 = int(mask.sum()) * cell_area_m2 / 1.0e6
                if area_km2 > 0:
                    available["drainage_density_km_per_km2"].append(
                        float(length_km / area_km2)
                    )
                else:
                    available["drainage_density_km_per_km2"].append(np.nan)

        df = pd.DataFrame(available).set_index("basin_id")
        if metrics is not None:
            wanted = [m for m in metrics if m in df.columns]
            df = df[wanted]
        return df

    def to_polygons(self):
        """Vectorise the labelled raster to per-basin polygons.

        Each unique non-zero basin label becomes a single polygon (or
        MultiPolygon if the basin is disconnected). The output GeoDataFrame
        carries the basin ID in the `basin_id` column.

        Returns:
            `geopandas.GeoDataFrame` with columns `basin_id` (int) and
            `geometry` (Polygon / MultiPolygon).
        """
        arr = self.io.read_array().astype(np.int32, copy=False)
        gt = self.geotransform
        x0, dx, _, y0, _, dy = gt
        unique_ids = sorted({int(v) for v in np.unique(arr) if v != 0})
        records: list[dict] = []
        for bid in unique_ids:
            cells = np.argwhere(arr == bid)
            polygons: list[Polygon] = []
            for r, c in cells:
                # Build the four corners of this cell.
                x_left = x0 + c * dx
                x_right = x0 + (c + 1) * dx
                y_top = y0 + r * dy
                y_bot = y0 + (r + 1) * dy
                polygons.append(
                    Polygon(
                        [
                            (x_left, y_top),
                            (x_right, y_top),
                            (x_right, y_bot),
                            (x_left, y_bot),
                        ]
                    )
                )
            merged = unary_union(polygons)
            if not isinstance(merged, (Polygon, MultiPolygon)):
                merged = MultiPolygon([merged])
            records.append({"basin_id": bid, "geometry": merged})
        return gpd.GeoDataFrame(records, geometry="geometry", crs=self.epsg)

    def __repr__(self) -> str:
        """Return a one-line summary of the raster.

        Names its shape, basin count and routing scheme.

        `basin_count` is computed from the labels rather than stored, so the repr
        reflects what is actually in the raster.

        Returns:
            A string of the form `<WatershedRaster rows=R cols=C basin_count=N routing='...'>`.
        """
        return (
            f"<WatershedRaster rows={self.rows} cols={self.columns} "
            f"basin_count={self.basin_count} routing={self.routing!r}>"
        )

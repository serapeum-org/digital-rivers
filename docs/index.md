# digital-rivers

A GIS utility library for **DEM-hydrology** and **terrain analysis**, built
on GDAL and the [`pyramids`](https://github.com/serapeum-org/pyramids) raster wrapper.

## What it does

**Hydrology** — full DEM-to-streams pipeline:

- **Depression handling** — Wang-Liu / Planchon-Darboux / Priority-Flood fill, Lindsay 2016 breach
  (least-cost / hybrid / single-cell), fill-burn (Lindsay 2018), AGREE, topological breach.
- **Flow routing** — D8, D∞, MFD-Quinn, MFD-Holmgren, Rho8.
- **Flow accumulation** — single Kahn-sort kernel for all five routings.
- **Stream extraction** — accumulation threshold or area-slope criterion (Montgomery &
  Foufoula-Georgiou 1993).
- **Stream ordering** — Strahler, Shreve, Horton, **Hack**, **Topological**.
- **Watersheds** — pour-point delineation, terminal-outlet basins, link-based sub-basins,
  multi-level Pfafstetter coding, **equal-area Isobasin** partitioning.
- **Hydro indices** — HAND (D8 + Euclidean variants), **TWI**, **SPI**, **STI**.

**Terrain analysis** — single-band raster attribute family:

- **Slope / aspect / hillshade / color-relief** (via GDAL `DEMProcessing` on `Terrain`, plus
  `DEM.slope`).
- **Focal-window indices** — **TPI**, **deviation-from-mean elevation**, **elevation SD**,
  **ruggedness index** (Riley et al. 1999).
- **Surface geometry** — **Zevenbergen-Thorne curvature family** (plan / profile / total / mean /
  gaussian), **normal-vector angular deviation**.
- **Visibility** — **topographic openness** (Yokoyama 2002), **sky-view factor** (Zakšek et al.
  2011) — shared horizon-walk kernel.

**Composite / utilities**:

- **`DEM.full_hydro_pipeline(...)`** — one-call fill → flow_direction → accumulate (+ optional
  streams).
- **`topobathy_fusion`** — blend a topographic DEM with a bathymetric DEM (4 modes).
- **`cloud_io`** — `tile_windows` iterator and Cloud-Optimized GeoTIFF (COG) writer.

Every typed class subclasses `pyramids.dataset.Dataset`, so the pyramids operations (`dem.spatial.crop`,
`dem.spatial.to_crs`, `dem.analysis.stats`, `dem.plot`, …) are available alongside the digital-rivers
additions.

## Quick start

```python
from digitalrivers import DEM, Terrain

dem = DEM.read_file("dem.tif")

# One-call hydro pipeline.
out = dem.full_hydro_pipeline(stream_threshold_cells=500)
filled = out["filled_dem"]
fdir = out["flow_direction"]
accumulation = out["accumulation"]
streams = out["streams"]

# Stream-network analysis.
ordered = streams.order(method="hack", flow_direction=fdir)
links = streams.to_vector(fdir, dem=filled)  # GeoDataFrame with sinuosity, length_m, drop_m
main_stem = streams.main_stem(fdir)           # binary mask along the longest path

# Watershed metrics.
basins = fdir.basins()
metrics = basins.statistics(dem=filled, flow_direction=fdir, streams=streams)
# columns: area_km2, centroid_x, centroid_y, min_elev, max_elev, mean_elev, std_elev,
#          hypsometric_integral, longest_flow_path_m, drainage_density_km_per_km2

# Terrain indices.
tpi = dem.tpi(window=5)
curvature = dem.curvature(kind="profile")
svf = dem.sky_view_factor(search_radius=10)

# Visualisation.
terrain = Terrain.read_file("dem.tif")
hill_shade = terrain.hill_shade()
```

## Where to next

- [Installation](installation.md) — pip, Pixi and conda instructions.
- [Claude Code plugin](claude-code-plugin.md) — ask for slopes, rivers and basins in plain words.

**Guides** (concept overviews):

- [Hydrology pipeline](guides/hydrology-pipeline.md) — fill → flow → accumulate → streams →
  ordering → HAND.
- [Watershed analytics](guides/watershed-analytics.md) — the five partitioning APIs and per-basin
  metrics.
- [Terrain indices](guides/terrain-indices.md) — TPI / curvature / openness / sky-view factor.

**Reference** (per-module API):

- [DEM](reference/dem.md), [FlowDirection](reference/flow_direction.md),
  [Accumulation](reference/accumulation.md), [StreamRaster](reference/stream_raster.md),
  [WatershedRaster](reference/watershed_raster.md).
- [Terrain](reference/terrain.md), [Cloud I/O](reference/cloud_io.md),
  [Topobathy fusion](reference/fusion.md).

**Other**:

- [Change log](change-log.md)
- [Architecture Decision Records](adr/index.md)

## Status

The current release is on [PyPI](https://pypi.org/project/digital-rivers/). conda-forge stops at `0.4.0`.
Supported Python: **3.11–3.14**.

Source: <https://github.com/serapeum-org/digital-rivers>

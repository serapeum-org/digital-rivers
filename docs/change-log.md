## 0.7.0 (2027-01-02)

### BREAKING CHANGE

- digitalrivers._outofcore.TileStore is removed; the
package is internal and documents itself as not part of the public API,
so no supported import is affected. digital-rivers now also requires
pyramids-lazy >=0.6.0 at install time, so a bare install pulls the
dask/zarr/s3fs stack it brings; previously that arrived only via the
distributed extra.
- the seven deprecated module paths left by the package
restructure are removed. Import from the new locations instead:
digitalrivers.flow.direction, digitalrivers.flow.accumulation,
digitalrivers.streams.raster, digitalrivers.watershed.raster,
digitalrivers.interop.mesh, digitalrivers.interop.cloud_io and
digitalrivers.dem.fusion. The names re-exported from the package root
are unchanged.
- digitalrivers.lidar is removed. Install and import
pointclouds (>=0.3.0) directly. Migration: read_las / write_las ->
PointCloud.read_file / .to_file; LasPoints -> PointCloud;
filter_classes / clip / merge -> PointCloud.filter / .clip / .merge;
grid_lidar_points -> PointCloud.to_grid (or .to_dataset for a pyramids
Dataset); classify_ground -> pointclouds.classify_ground;
detect_trees -> pointclouds.detect_trees.
- requires pyramids-gis >= 0.60.0 and conda gdal >=
3.13.3, < 3.13.4. cloud_io.tile_windows yields a pyramids.dataset.Window
instead of a 4-tuple, and the order is x-first — callers unpacking the
four values must read them as col_off, row_off, cols, rows. Code that
passed the old tuple to read_array was reading the wrong region and is
fixed by the change.

### Feat

- **fill**: byte-identical tiled epsilon fill via shared exit-distance ramp (#71)
- out-of-core (tiled, larger-than-RAM) DEM hydrology — fill, accumulation, local ops, dask, ε-fill (B0–B7) (#60)
- **terrain**: add ruggedness and viewshed analysis, refactor imports, fix CI (#51)

### Fix

- **ci**: deselect the mesh-extra tests in the bare wheel job (#130)
- **release**: surface a failed release-PR create instead of swallowing it (#129)
- **release**: let cz bump write the change log (#111)

### Refactor

- **interop**: drop Mesh and hand .geo output to pyramids-mesh (#116)
- **_outofcore**: route the tiled engine through the backend seam (#114)
- remove the seven restructure deprecation shims (#110)
- remove the lidar subpackage, delegate point clouds to pointclouds (#102)
- restructure the flat package root into domain subpackages (#82)

## 0.1.0 (2026-05-18)

### Feat

- deliver Phase 1, 2, 3, and 4 of the digital-rivers roadmap (#13)

### Refactor

- **dem,terrain**: overhaul DEM/Terrain modules with bug fixes, tests, and CI (#2)

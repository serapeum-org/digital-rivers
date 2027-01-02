---
name: find-basin
description: Find the basin, catchment or watershed of a point, which is the area that drains to it, from a digital elevation model. Use when the user has a DEM or DTM raster and a gauge, outlet, dam, bridge or other point, as a file or as coordinates, and asks for its basin, its drainage area in km², or what lies upstream. Also for dividing a whole model into basins. Not for the rivers themselves, and not for downloading basins or elevation data.
---

# Find the basin of a point

If `import digitalrivers` fails, use the `install-digital-rivers` skill first.

## 1. Look at the files

```python
import geopandas as gpd
from digitalrivers import DEM

dem = DEM.read_file("coello-dem-4000.tif")
print(dem.epsg, dem.cell_size, dem.no_data_value, dem.total_bounds)
point = gpd.read_file("coello-outfall.geojson")
print(point.crs, point.to_crs(dem.epsg).geometry)
```

- **If `no_data_value` is `(None,)`,** the model does not say which cells have no data. Rivers and basins then stop with
  a `TypeError`, and `to_crs` adds cells with the height 0, which look like cliffs. Look at the lowest height,
  `dem.io.read_array().min()`. If it is 0 or far below the others, ask the user whether it means that there is no data.
  Then declare it, each time after you open the file and before anything else:
  `dem = dem.bands.change_no_data_value(-9999.0, 0.0)`, where `0.0` is the height of the missing cells. If no cell is
  missing, leave out the second value.
- **The cells have to be in metres.** If they are in degrees (EPSG 4326, or a `cell_size` such as 0.0008), reproject
  with `dem = dem.spatial.to_crs(EPSG, method="bilinear")`, for example to the UTM zone of the area, and tell the user.
- **The point needs a CRS, and has to be inside the model.** Otherwise the basin is empty, without an error. For
  coordinates: `gpd.GeoDataFrame(geometry=gpd.points_from_xy([LON], [LAT]), crs=4326)`.

If there is no point, ask for one. Do not take the lowest cell without saying so.

## 2. Calculate

```python
import geopandas as gpd
import numpy as np
from digitalrivers import DEM
from pyramids.dataset import Dataset

dem = DEM.read_file("coello-dem-4000.tif")
point = gpd.read_file("coello-outfall.geojson")

filled = dem.fill_depressions(epsilon=0.01, eps_fill="barnes")
flow = filled.flow_direction()
cells = flow.accumulate()
snapped = cells.snap_pour_points(point, radius_cells=2)
print(snapped[["snap_distance_m", "snap_acc"]])

basin = flow.watershed(snapped)
outline = Dataset(basin.raster).vector.to_polygons().dissolve()
outline.to_file("basin.gpkg")
print(basin.statistics(dem=dem).area_km2.item(), "km2")

data = np.pad(~np.isnan(filled.values), 1)
whole = np.lib.stride_tricks.sliding_window_view(data, (3, 3)).all(axis=(2, 3))
inside = basin.io.read_array() > 0
print((inside & ~whole).sum(), "of", inside.sum(), "cells touch the edge of the model")
stops = whole & (flow.io.read_array() == flow.no_data_value[0])
print(stops.sum(), "cells inside the model where the water stops")
```

- **Always fill the model first, and always with both options.** `epsilon` is a small slope, in the unit of the heights.
  Without it, flat cells stay flat, the water stops there without a warning, and everything upstream is lost. Without
  `eps_fill="barnes"`, that still happens in steep terrain, and a larger `epsilon` makes it worse. `resolve_flats()` and
  `full_hydro_pipeline()` do not solve this.
- **`barnes` needs the whole model in memory.** If the model is too large for that, cut it to the area first.
- **The point is moved to the cell with the most water within `radius_cells`,** because a point beside the river has
  almost no basin. Keep this small: a large radius moves a point on a side river to the main river.
- `snap_distance_m` is empty if the point was not moved. `snap_acc` is the number of cells upstream.
- **Several points** give one basin each, numbered 1, 2, 3 in the raster. Then use `.dissolve("Band_1")`, and print the
  whole table of `statistics` in place of `.item()`. A basin inside another one is cut out of it.
- **All basins of the model:** `flow.basins()`, which needs no point.
- Save the raster, if it is wanted, with `Dataset(basin.raster).io.to_file("basin.tif")`. `basin.io.to_file` fails with
  a `TypeError`.
- **`cannot cache function ... no locator available`:** numba may not write to its folder, for example in a sandbox. Set
  the variable `NUMBA_CACHE_DIR` to a folder in the project, and run the script again.
- Saving overwrites without asking. Ask before you replace a file that you did not make.

## 3. Check and report

- **No cell inside the model may stop the water.** If the last line is not 0, say so, and do not call the result
  complete.
- **The area in km².** Ask for the published drainage area of the gauge, or compare with it. If they differ by more
  than about 10%, say so: the point is probably on the wrong river.
- **Whether the basin touches the edge of the model.** Its outlet may. If more of it does, a part can lie outside, and a
  larger model is needed, unless this one was cut to the basin.
- **How far the point was moved,** or that it was not.
- Where the files are.

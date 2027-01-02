---
name: find-rivers
description: Find the rivers or streams in a digital elevation model, and how water flows over it. Use for a DEM or DTM raster, such as a GeoTIFF, when the user asks where water flows or collects, or wants a river network, stream order, flow direction, flow accumulation, or a model without sinks or pits. Not for the area that drains to a point, and not for downloading rivers or elevation data.
---

# Find the rivers

If `import digitalrivers` fails, use the `install-digital-rivers` skill first.

## 1. Look at the elevation model

```python
import numpy as np
from digitalrivers import DEM

dem = DEM.read_file("coello-dem-4000.tif")
print(dem.epsg, dem.cell_size, dem.no_data_value)
if dem.no_data_value != (None,):
    print((~np.isnan(dem.values)).sum(), "cells with data")
```

- **If `no_data_value` is `(None,)`,** the model does not say which cells have no data. Rivers and basins then stop with a
  `TypeError`, and `to_crs` adds cells with the height 0, which look like cliffs. Look at the lowest height,
  `dem.io.read_array().min()`. If it is 0 or far below the others, ask the user whether it means that there is no data.
  Then declare it, each time after you open the file and before anything else:
  `dem = dem.bands.change_no_data_value(-9999.0, 0.0)`, where `0.0` is the height of the missing cells. If no cell is
  missing, leave out the second value.
- **The cells have to be in metres.** If they are in degrees (EPSG 4326, or a `cell_size` such as 0.0008), reproject
  with `dem = dem.spatial.to_crs(EPSG, method="bilinear")`, for example to the UTM zone of the area, and tell the user.

## 2. Settle where a river starts

A river starts where enough cells drain to one cell. That number is a choice: a smaller one gives more and longer
rivers. **If the user did not name it, ask before you calculate.** Suggest a start, such as 1% of the cells with data,
and give its area in km². If they leave it to you, take that one.

## 3. Calculate

```python
import numpy as np
from digitalrivers import DEM
from pyramids.dataset import Dataset

dem = DEM.read_file("coello-dem-4000.tif")
filled = dem.fill_depressions(epsilon=0.01, eps_fill="barnes")
flow = filled.flow_direction()
cells = flow.accumulate()
rivers = cells.streams(threshold=10)

lines = rivers.to_vector(flow, dem=dem)
lines.to_file("rivers.gpkg")
Dataset(cells.raster).io.to_file("accumulation.tif")
print(len(lines), "parts,", lines.length_m.sum() / 1000, "km")

data = np.pad(~np.isnan(filled.values), 1)
whole = np.lib.stride_tricks.sliding_window_view(data, (3, 3)).all(axis=(2, 3))
stops = whole & (flow.io.read_array() == flow.no_data_value[0])
print(stops.sum(), "cells inside the model where the water stops")
```

- **Always fill the model first, and always with both options.** `epsilon` is a small slope, in the unit of the heights.
  Without it, flat cells stay flat, the water stops there without a warning, and everything upstream is lost. Without
  `eps_fill="barnes"`, that still happens in steep terrain, and a larger `epsilon` makes it worse. `resolve_flats()` and
  `full_hydro_pipeline()` do not solve this.
- **`barnes` needs the whole model in memory.** If the model is too large for that, cut it to the area first.
- **Save a raster result as `Dataset(result.raster).io.to_file(path)`.** `cells.io.to_file(path)` fails with a
  `TypeError`, and so do the other results of the flow.
- For an area in place of a number of cells: `cells.streams(threshold=5, units="km2")`.
- For the stream order: `rivers.order("strahler", flow_direction=flow)`.
- **`cannot cache function ... no locator available`:** numba may not write to its folder, for example in a sandbox. Set
  the variable `NUMBA_CACHE_DIR` to a folder in the project, and run the script again.
- Saving overwrites without asking. Ask before you replace a file that you did not make.

## 4. Check and report

- **No cell inside the model may stop the water.** If the last line is not 0, say so, and do not call the result
  complete.
- Tell the user where the files are, how many cells make a river and the area of that, and the total length.
- Say that the model decides the rivers: in flat land, and behind bridges and dams, they can run beside the real ones.
  Suggest a comparison with a map.

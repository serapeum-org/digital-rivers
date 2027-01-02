---
name: describe-terrain
description: Calculate slope, aspect, hill shade or roughness from a digital elevation model. Use for a DEM or DTM raster, such as a GeoTIFF, when the user asks how steep or rough an area is, which way it faces, or wants a shaded relief. Not for rivers and basins, and not for downloading elevation data.
---

# Describe the terrain

If `import digitalrivers` fails, use the `install-digital-rivers` skill first.

## 1. Look at the elevation model

```python
from digitalrivers import DEM

dem = DEM.read_file("coello-dem-4000.tif")
print(dem.epsg, dem.cell_size, dem.rows, dem.columns, dem.no_data_value)
```

The package is `digital-rivers`, and the import is `digitalrivers`. Two things make every result wrong without an
error, so settle them first.

- **If `no_data_value` is `(None,)`,** the model does not say which cells have no data. Rivers and basins then stop with a
  `TypeError`, and `to_crs` adds cells with the height 0, which look like cliffs. Look at the lowest height,
  `dem.io.read_array().min()`. If it is 0 or far below the others, ask the user whether it means that there is no data.
  Then declare it, each time after you open the file and before anything else:
  `dem = dem.bands.change_no_data_value(-9999.0, 0.0)`, where `0.0` is the height of the missing cells. If no cell is
  missing, leave out the second value.
- **If the cells are in degrees** (EPSG 4326, or a `cell_size` such as 0.0008) and the heights in metres, a slope is
  close to 90 degrees everywhere. Reproject first, for example to the UTM zone of the area, and tell the user. If you
  have to declare the missing cells, do that before, with `terrain.bands`.

```python
from digitalrivers import Terrain

terrain = Terrain.read_file("coello-dem-degrees.tif")
terrain = terrain.spatial.to_crs(32618, method="bilinear")
print(terrain.cell_size, terrain.slope().io.read_array(masked=True).max(), "degrees")
```

Do not pass `scale=111120` instead. Away from the equator, a cell is narrower than it is high, and slopes to the east
and west come out too small: 7 degrees in place of 10 at 45° north.

## 2. Calculate

```python
from digitalrivers import Terrain

terrain = Terrain.read_file("coello-dem-4000.tif")
slope = terrain.slope()
slope.io.to_file("slope.tif")
print(slope.io.read_array(masked=True).max(), "degrees")
```

| Method | Result |
|---|---|
| `slope()` | Degrees, or percent with `slope_format="percent"` |
| `aspect()` | The direction it faces, in degrees clockwise from north. Flat cells have no value |
| `hill_shade(azimuth=315, altitude=45)` | Brightness from 0 to 255, for a map |
| `roughness()` | The highest minus the lowest height of a cell and its eight neighbours |

- **There are two slopes.** `DEM.slope()` is another one: the drop to the steepest neighbour as a ratio, for flow
  calculations. For questions about steepness, use `Terrain.slope()`.
- **Cells at the edge, and next to missing data, have no value.** On a small model that can be most of them. To fill
  them from the neighbours that are there, pass `computeEdges=True`, or `compute_edges=True` to `roughness`.
- `to_file` overwrites without asking. Ask before you replace a file that you did not make.

## 3. Check and report

- Are the values possible? Slopes are between 0 and 90 degrees, and above 60 is rare.
- Name the file, the unit and the cell size. **On large cells, slopes are much smaller than in the field,** because a
  cell holds one height. With cells over about 100 m, say that the real slopes are steeper.

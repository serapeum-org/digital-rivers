[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![codecov](https://codecov.io/gh/serapeum-org/digital-rivers/branch/main/graph/badge.svg)](https://codecov.io/gh/serapeum-org/digital-rivers)
[![conda-forge version](https://img.shields.io/conda/vn/conda-forge/digital-rivers.svg)](https://anaconda.org/conda-forge/digital-rivers)
[![conda-forge downloads](https://img.shields.io/conda/dn/conda-forge/digital-rivers.svg)](https://anaconda.org/conda-forge/digital-rivers)
[![conda-forge platforms](https://img.shields.io/conda/pn/conda-forge/digital-rivers.svg)](https://anaconda.org/conda-forge/digital-rivers)
[![conda-forge feedstock](https://img.shields.io/badge/conda--forge-feedstock-blue?logo=conda-forge)](https://github.com/conda-forge/digital-rivers-feedstock)

# digital-rivers

**digital-rivers** is a small GIS utility library for Digital Elevation Model (DEM) processing and terrain analysis. It builds on [GDAL](https://gdal.org) and the [`pyramids`](https://github.com/serapeum-org/pyramids) raster wrapper to provide:

- **DEM processing** — sink filling, D8 flow direction, flow accumulation, slope (stack-based DFS, no recursion-limit hacks).
- **Terrain visualisation** — color relief, hill shade, slope, and aspect via GDAL's `DEMProcessing`.

The package exposes two classes: `DEM` and `Terrain`. Both subclass `pyramids.dataset.Dataset`, so any pyramids method works on them.

> **Naming note** — the distribution name on PyPI is `digital-rivers` (with hyphen), the Python import name is `digitalrivers` (no separator).

## Installation

### With pip or uv (recommended)

[PyPI](https://pypi.org/project/digital-rivers/) has the current release. GDAL comes with it, inside the wheel of
`pyramids-core`, so there is nothing else to install:

```bash
pip install digital-rivers
# or, in a uv project:
uv add digital-rivers
```

### With conda / mamba (an older version)

[conda-forge](https://anaconda.org/conda-forge/digital-rivers) stops at `0.4.0`, and cannot get a newer one yet, see
below (feedstock: [`conda-forge/digital-rivers-feedstock`](https://github.com/conda-forge/digital-rivers-feedstock)):

```bash
mamba install -c conda-forge digital-rivers
```

### With Pixi (for development from source)

```bash
git clone https://github.com/serapeum-org/digital-rivers.git
cd digital-rivers
pixi install -e dev      # creates the dev environment
pixi shell -e dev
```

### Optional features

One extra matters now: `viz` adds plotting (`cleopatra`). The compute backend the
out-of-core path runs on, `pyramids-lazy` (and with it dask, distributed, fsspec, zarr,
s3fs, kerchunk, h5py), is a base dependency rather than an extra — see below. The
`distributed` extra is still published and still resolves, but a base install already
satisfies it.

```bash
pip install "digital-rivers[viz]"
```

> **The next conda-forge release is blocked.** `pyramids-lazy` has no conda-forge package — there
> is no feedstock for it, and the `0.72.0`–`0.79.0` builds on that channel are the old outputs of
> `pyramids-feedstock`, which stopped producing them when the backend became its own distribution
> at pyramids 0.80.0. Because it is a base dependency from this release on, the conda-forge recipe
> cannot be updated until a feedstock exists; conda-forge stays at `0.4.0`. Install from PyPI or
> from source for the tiled engine.

The `dev` environment installs the extras too, so the tests run against the same set an
installed user gets.

The tiled engine reaches dask through the `pyramids.compute_backend` seam rather than
importing it — `backend.delayed` / `backend.compute` for the per-tile fan-out, and
`backend.block_store` for the intermediates a multi-pass run keeps between stages. That is
why `pyramids-lazy` is a base dependency and not an extra: `fill_depressions` defaults to
`engine="auto"`, which switches to the tiled engine on a DEM too large for memory, and the
serial tiled path (`workers=1`) uses the block store as well. Behind an extra, a large DEM
would fail on a dependency the caller never chose.

Supported Python: **3.11–3.14**.

## Quick start

### DEM processing

```python
from digitalrivers.dem import DEM

dem = DEM.read_file("path/to/dem.tif")

filled = dem.fill_depressions()            # priority-flood depression fill
slope = dem.slope()                        # max downhill slope (D8)
fd = dem.flow_direction()                  # 0–7 D8 codes
acc = dem.flow_accumulation(fd)            # upstream cell counts
```

You can pin the basin outfall direction via `flow_direction(forced_direction=gdf)` where `gdf` is a `GeoDataFrame` with `geometry` (point) and `direction` (int 0–7) columns.

### Terrain visualisation

```python
import pandas as pd
from digitalrivers.terrain import Terrain

terrain = Terrain.read_file("path/to/dem.tif")

# Hill shade
hs = terrain.hill_shade(azimuth=315, altitude=45)

# Color relief from a hex palette
palette = pd.DataFrame({
    "values": [0, 500, 1500, 3000],
    "color":  ["#3a7d44", "#f2cb05", "#bc4b51", "#8c8c8c"],
})
relief = terrain.color_relief(band=0, color_table=palette)

# GDAL-based slope and aspect
slope = terrain.slope(slope_format="degree", algorithm="Horn")
aspect = terrain.aspect(zero_flat_surface=True)
```

## Claude Code plugin

With the [plugin for Claude Code](docs/claude-code-plugin.md), you can ask for slopes, rivers and basins in plain words.

## Project layout

```
src/digitalrivers/
  dem.py        — DEM class (hydrological analysis)
  terrain.py    — Terrain class (color relief, hill shade, slope, aspect)
tests/          — pytest suite + Coello river basin fixtures
examples/       — runnable scripts and notebooks
docs/           — MkDocs sources (MkDocs Material + mkdocstrings)
```

## Documentation

Full API reference is built with MkDocs Material:

- Live site: <https://serapeum-org.github.io/digital-rivers/latest/>
- Local preview: `pixi run -e docs mkdocs serve`

## Development

This repository uses [Pixi](https://pixi.sh/) for environment management.

```bash
pixi run main          # run main test suite (excludes plot tests)
pixi run plot          # run plot/visualization tests
pixi run notebooks     # validate example notebooks
pre-commit run --all-files
```

See [`CLAUDE.md`](./CLAUDE.md) for more development notes.

## License

GNU General Public License v3 — see [`LICENSE.md`](./LICENSE.md).

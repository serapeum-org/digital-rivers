"""Tiled, out-of-core depression fill — Barnes 2016 master-graph method (B3).

Two MapReduce passes over a larger-than-RAM DEM:

1. **map** — flood each tile independently with the watershed-labelled Priority-Flood (B2), treating the tile's
   own edges as local outlets.
2. **reduce** — stitch tile perimeters into one :class:`~digitalrivers._outofcore.spillgraph.GlobalSpillGraph`
   (intra-tile saddles, cross-seam saddles, and outlet connections for true domain-edge / no-data-adjacent
   cells), then solve it for each watershed's global drainage elevation.
3. **map** — raise every cell to `max(local_filled, drain[label])` and write the tile core to disk.

For `epsilon = 0` this is bit-for-bit identical to a whole-array Priority-Flood, because the fill is always a
selection among the original elevations and the master graph assigns one consistent spill level per watershed.
`epsilon > 0` does **not** compose across seams and is rejected (see the out-of-core plan §2.3 / B6).
"""

from __future__ import annotations

import warnings

import numpy as np
from pyramids.base._compute_backend import require_backend_method

from digitalrivers._outofcore.spillgraph import (
    GlobalSpillGraph,
    solve_drain_levels,
    stitch_seams,
)
from digitalrivers._outofcore.tiling import (
    TileSpec,
    allocate_tiled_output,
    read_tile,
    require_single_band,
    write_core,
)

#: The operation `require_backend_method` names when no compute backend is installed, or the
#: installed one is too old. Names the user-facing entry point rather than the capability.
_TILED_OP = 'the tiled engine (engine="tiled", or engine="auto" on a large DEM)'


def _nodata_mask(elev: np.ndarray, nodata: float | None) -> np.ndarray:
    """Boolean no-data mask: NaN cells, plus cells equal to `nodata` if a sentinel is given."""
    mask = np.isnan(elev)
    if nodata is not None and not np.isnan(nodata):
        mask = mask | (elev == nodata)
    return mask


def out_dtype(dem) -> str:
    """Band-0 dtype string of `dem` (e.g. `"float32"` / `"float64"`), defaulting to `"float32"`.

    The tiled fill preserves the source dtype so it stays bit-for-bit with the in-memory fill (which casts back
    to the input dtype) for float64 DEMs, not just float32.

    Examples:
        - A pyramids `Dataset` reports its band dtypes as a list; the band-0 dtype is used:
            ```python
            >>> import types
            >>> from digitalrivers._outofcore.fill import out_dtype
            >>> out_dtype(types.SimpleNamespace(dtype=["float64"]))
            'float64'

            ```
        - Falls back to `"float32"` when no dtype is available:
            ```python
            >>> import types
            >>> from digitalrivers._outofcore.fill import out_dtype
            >>> out_dtype(types.SimpleNamespace(dtype=None))
            'float32'

            ```
    """
    dt = getattr(dem, "dtype", None)
    if not dt:
        return "float32"
    return str(dt[0]) if isinstance(dt, (list, tuple)) else str(dt)


def _flood_tile(
    dem, spec: TileSpec, full_rows: int, full_cols: int, nodata, offset: int
):
    """Run the labelled flood on one tile's core; return `(filled, glabels, halo_arr, core)`."""
    # Lazy import keeps `import digitalrivers` numba-free (CLAUDE.md rule).
    from digitalrivers.dem._kernels.numba import (  # noqa: PLC0415
        priority_flood_labels_numba,
    )
    from digitalrivers.core.directions import (  # noqa: PLC0415
        DIR_DC_I32 as _DIR_DC_I32,
        DIR_DR_I32 as _DIR_DR_I32,
    )

    halo_arr, core = read_tile(dem, spec, full_rows, full_cols)
    core_elev = np.ascontiguousarray(halo_arr[core], dtype=np.float64)
    mask = _nodata_mask(core_elev, nodata)
    filled, llabels = priority_flood_labels_numba(
        core_elev, mask, _DIR_DR_I32, _DIR_DC_I32
    )
    n_local = int(llabels.max()) if llabels.size else 0
    glabels = np.where(llabels >= 1, llabels.astype(np.int64) + offset, 0)
    return filled, glabels, n_local, halo_arr, core


def _dilate8(mask: np.ndarray) -> np.ndarray:
    """8-connected binary dilation by one cell (vectorised, no scipy dependency)."""
    out = mask.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rows, cols = mask.shape
            r0d, r1d = max(0, dr), rows + min(0, dr)
            c0d, c1d = max(0, dc), cols + min(0, dc)
            out[r0d:r1d, c0d:c1d] |= mask[r0d - dr : r1d - dr, c0d - dc : c1d - dc]
    return out


def collect_outlet_edges(
    spec, glabels, filled, halo_arr, core, nodata, full_rows, full_cols
) -> list[tuple[int, float]]:
    """Return `(label, elevation)` outlet edges for true-outlet cells (domain edge or no-data-adjacent).

    Vectorised: an outlet cell is a labelled core cell that is on the domain boundary or 8-adjacent to no-data.
    Shared by the serial orchestrator and the dask backend (B7); the latter ships the list back from a worker
    rather than mutating a producer-side graph. (Order is irrelevant — the graph keeps the min spill per label.)
    """
    halo_nodata = _nodata_mask(np.asarray(halo_arr, dtype=np.float64), nodata)
    rsl, csl = core
    nodata_adj = _dilate8(halo_nodata)[
        rsl, csl
    ]  # core-shaped: any 8-neighbour is no-data
    n_rows, n_cols = glabels.shape
    gr = spec.row_off + np.arange(n_rows)[:, None]
    gc = spec.col_off + np.arange(n_cols)[None, :]
    edge = (gr == 0) | (gr == full_rows - 1) | (gc == 0) | (gc == full_cols - 1)
    outlet = (edge | nodata_adj) & (glabels >= 1)
    labels = glabels[outlet].astype(np.int64).tolist()
    elevs = filled[outlet].astype(np.float64).tolist()
    return list(zip(labels, elevs))


def _add_outlet_edges(
    graph, spec, glabels, filled, halo_arr, core, nodata, full_rows, full_cols
):
    """Connect true-outlet cells to the OUTLET node at their filled elevation (serial path)."""
    for lab, elev in collect_outlet_edges(
        spec, glabels, filled, halo_arr, core, nodata, full_rows, full_cols
    ):
        graph.add_outlet(lab, elev)


def _edge_strips(
    glabels: np.ndarray, filled: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The four 1-cell-thick border strips (labels, filled) used to stitch adjacent tiles."""
    return {
        "top": (glabels[0, :].copy(), filled[0, :].copy()),
        "bottom": (glabels[-1, :].copy(), filled[-1, :].copy()),
        "left": (glabels[:, 0].copy(), filled[:, 0].copy()),
        "right": (glabels[:, -1].copy(), filled[:, -1].copy()),
    }


def fill_depressions_tiled(
    dem,
    out_path: str,
    *,
    tile_rows: int = 2048,
    tile_cols: int = 2048,
    epsilon: float = 0.0,
    cache: str = "evict",
    workers: int = 1,
    scratch_dir: str | None = None,
    scheduler: str = "threads",
    client=None,
    eps_fill: str = "exact",
    dtype: str | None = None,
):
    """Out-of-core depression fill (Barnes 2016 master-graph).

    Args:
        dem: Source `pyramids` `Dataset` (or `DEM`) to fill.
        out_path: Path of the GeoTIFF to create and stream the filled result into.
        tile_rows: Core tile height in cells. Defaults to 2048.
        tile_cols: Core tile width in cells. Defaults to 2048.
        epsilon: Per-step lift. `0.0` (default) is exact / bit-for-bit. For `epsilon > 0` see `eps_fill`.
        cache: Block-store mode — `"evict"` (default), `"retain"`, or `"cache"`. Resolved
            through the compute backend; see `backend.block_store`.
        workers: `> 1` (or a non-None `client`) runs the per-tile passes through the dask backend (B7).
            Only the `epsilon = 0` path is dask-parallelised; `epsilon > 0` runs serially.
        scratch_dir: Scratch directory for `cache` mode.
        scheduler: dask scheduler for the dask backend (`"threads"` default) when no `client` is given.
        client: Optional `distributed.Client`; when given, the dask backend is used and
            `pyramids.configure(client=...)` replays GDAL config on every worker.
        eps_fill: Strategy for `epsilon > 0` (ignored for `epsilon = 0`). `"exact"` (default, alias
            `"monotone"`) produces the exit-distance ramp (`fill_0 + epsilon * exit_distance`) — the *same*
            definition the in-memory engine uses, so the tiled result is **byte-for-byte identical** to
            `engine="in_memory"` (flat-free for small epsilon). `"barnes"` (the classic Priority-Flood
            step-count) is in-memory only and raises here: it depends on the global traversal order and is not
            tileable (see issue #69 / `docs/eps-fill-exact-feasibility.md`).
        dtype: Optional output dtype override (e.g. `"float64"`). `None` (default) uses the source band
            dtype. The `epsilon>0` ramp path requests `"float64"` for its intermediate `fill_0` so the
            `fill_0 + epsilon * g` arithmetic matches the in-memory engine bit-for-bit on `float32` sources.

    Returns:
        The filled `pyramids` `Dataset` opened on `out_path`.

    Raises:
        NotImplementedError: If `epsilon != 0` and `eps_fill="barnes"` (not tileable).
        ValueError: If `eps_fill` is not `"exact"`, `"monotone"` or `"barnes"`, or `dem` is multi-band.
            Use a sane tile size (e.g. `>= 512`): the global label count / drain vector scale with total tile
            perimeter.
    """
    require_single_band(dem)
    if epsilon != 0.0:
        if eps_fill == "barnes":
            raise NotImplementedError(
                "eps_fill='barnes' (the classic Priority-Flood step-count) is not tileable: it depends on the "
                "global traversal order, which a per-tile + perimeter-graph reconstruction cannot reproduce (see "
                "issue #69 / docs/eps-fill-exact-feasibility.md). Use eps_fill='exact' for a byte-identical tiled "
                "fill, or engine='in_memory' for the classic step-count."
            )
        if eps_fill not in ("exact", "monotone"):
            raise ValueError(
                f"eps_fill must be 'exact', 'monotone', or 'barnes', got {eps_fill!r}"
            )
        if workers > 1 or client is not None:
            warnings.warn(
                "the epsilon>0 tiled fill (exit-distance ramp) runs serially; the dask backend (workers>1 / "
                "client) is only used for epsilon=0 and is ignored here.",
                stacklevel=2,
            )
        from digitalrivers._outofcore.fill_ramp import (  # noqa: PLC0415
            fill_depressions_ramp_tiled,
        )

        return fill_depressions_ramp_tiled(
            dem,
            out_path,
            epsilon=epsilon,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            cache=cache,
        )
    if client is not None or workers > 1:
        from digitalrivers._outofcore.distributed import (
            fill_depressions_dask,
        )  # noqa: PLC0415

        return fill_depressions_dask(
            dem,
            out_path,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            scheduler=scheduler,
            client=client,
            dtype=dtype,
        )
    rows, cols = dem.rows, dem.columns
    # Before `allocate_tiled_output`, which creates and opens `out_path`: resolving the store can
    # raise OptionalPackageDoesNotExist (no backend) or ValueError (unknown mode), and neither
    # should leave the caller a zero-filled GeoTIFF with an open handle on it. Nothing the store
    # needs comes from the output.
    store = require_backend_method("block_store", _TILED_OP)(
        mode=cache, scratch_dir=scratch_dir
    )
    out, specs, nodata = allocate_tiled_output(
        dem,
        out_path,
        dtype=dtype or out_dtype(dem),
        tile_rows=tile_rows,
        tile_cols=tile_cols,
    )
    by_grid = {(s.row, s.col): s for s in specs}
    graph = GlobalSpillGraph()
    strips: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    offsets: dict[int, int] = {}

    # --- stage 1: map (per-tile labelled flood + local graph contributions) ---
    label_offset = 0
    for s in specs:
        offsets[s.tid] = label_offset
        filled, glabels, n_local, halo_arr, core = _flood_tile(
            dem, s, rows, cols, nodata, label_offset
        )
        label_offset += n_local
        graph.add_adjacency(glabels, filled)
        _add_outlet_edges(graph, s, glabels, filled, halo_arr, core, nodata, rows, cols)
        strips[s.tid] = _edge_strips(glabels, filled)
        # A no-op under "evict", which is what makes the stage-3 branch below a single test.
        store.put(s.tid, filled=filled, glabels=glabels)

    # --- stage 2: reduce (stitch seams + global solve) ---
    stitch_seams(specs, by_grid, strips, graph)
    drainvec = solve_drain_levels(graph, label_offset)

    # --- stage 3: map (raise + write) ---
    for s in specs:
        # "evict" and a tile that was never stored both come back empty, so one test covers
        # both: nothing kept means recompute the stage-1 flood for this tile.
        data = store.get(s.tid)
        if data:
            filled, glabels = data["filled"], data["glabels"]
        else:
            filled, glabels, _, _, _ = _flood_tile(
                dem, s, rows, cols, nodata, offsets[s.tid]
            )
        clipped = np.clip(glabels, 0, label_offset)
        levels = drainvec[clipped]
        raised = np.where(glabels >= 1, np.maximum(filled, levels), filled)
        out_nodata = -9999.0 if nodata is None else nodata
        raised = np.where(np.isnan(raised), out_nodata, raised).astype(dtype)
        write_core(out, s, raised)
    return out

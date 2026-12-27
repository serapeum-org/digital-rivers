# Mesh

Triangle-mesh container with Laplacian smoothing and aspect-ratio quality metrics. Introduced as
Phase-4 backfill P33 to support mesh-output workflows (TIN exports, gmsh `.geo` round-trips, FEM
preprocessing).

!!! warning "Deprecated — removed in 0.8.0"

    `digitalrivers.interop.Mesh` is now a thin adapter over pyramids-core's `Mesh2d`
    (`pyramids.netcdf.ugrid`) and emits a `DeprecationWarning` on construction. Build a mesh with
    `MeshDataset.from_arrays(node_x, node_y, face_node_connectivity).mesh` and call
    `laplacian_smooth` / `aspect_ratios` / `boundary_vertex_mask` / `neighbour_lists` on the
    `Mesh2d` directly. Note `Mesh2d` is a 2-D (x/y) topology, so smoothing moves only x/y — a
    node's elevation is a data value, not a smoothed coordinate. See
    [serapeum-org/digital-rivers#112](https://github.com/serapeum-org/digital-rivers/issues/112).

Top-level surface:

* **`boundary_vertex_mask`** — bool mask flagging boundary vertices (used as fixed anchors in
  smoothing).
* **`neighbour_lists`** — per-vertex adjacency from the triangle index list.
* **`laplacian_smooth(n_iterations=..., relaxation=..., hold_boundary=True)`** — Persson & Strang
  2004 Laplacian smoothing; boundary vertices are pinned by default.
* **`aspect_ratios()`** — per-triangle aspect-ratio quality metric.

::: digitalrivers.interop.mesh.Mesh
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source

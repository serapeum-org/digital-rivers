"""Deprecated triangle-mesh container — use pyramids-core's `Mesh2d` instead.

`digitalrivers.interop.Mesh` used to own a `(vertices, triangles)` container plus four mesh
operations: Laplacian smoothing, per-triangle aspect ratios, a boundary-vertex mask and the
1-ring neighbour lists. Those operations now live upstream on pyramids-core's `Mesh2d`
(`pyramids.netcdf.ugrid`), and construction is covered by `MeshDataset.from_arrays`, so this local
type is pure duplication and is **deprecated** (serapeum-org/digital-rivers#112). Build and operate
on the mesh upstream instead:

    >>> import numpy as np
    >>> from pyramids.netcdf.ugrid import MeshDataset
    >>> mesh2d = MeshDataset.from_arrays(
    ...     node_x=np.array([0.0, 2.0, 2.0, 0.0, 1.5]),
    ...     node_y=np.array([0.0, 0.0, 2.0, 2.0, 1.5]),
    ...     face_node_connectivity=np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
    ... ).mesh
    >>> [round(float(c), 6) for c in mesh2d.laplacian_smooth(n_iterations=20, relaxation=1.0).node_x]
    [0.0, 2.0, 2.0, 0.0, 1.0]

`Mesh` is kept for one release as a thin adapter that delegates every operation to `Mesh2d` and
emits a `DeprecationWarning` on construction. It will be removed in digital-rivers 0.7.0.

Note on Z. `Mesh2d` is a 2-D (x/y) topology; a node's elevation is a data value, not a smoothed
coordinate. The old `Mesh` moved a 3-D vertex array's Z column through `laplacian_smooth`,
flattening elevations toward their neighbourhood mean — the hazard the upstream op is explicitly
designed to avoid. The adapter smooths only x/y and carries any Z column through unchanged.
"""

from __future__ import annotations

import warnings

import numpy as np

_REMOVAL_VERSION = "0.7.0"
_REPLACEMENT = (
    "pyramids.netcdf.ugrid.Mesh2d (build one with "
    "MeshDataset.from_arrays(node_x, node_y, face_node_connectivity).mesh); it provides "
    "laplacian_smooth, aspect_ratios, boundary_vertex_mask and neighbour_lists directly"
)


class Mesh:
    """Deprecated triangle-mesh adapter over pyramids-core's `Mesh2d`.

    Retained for one release so existing callers keep working; every operation delegates to the
    upstream `Mesh2d`, and constructing a `Mesh` emits a `DeprecationWarning`. Removal is slated
    for digital-rivers 0.7.0 (serapeum-org/digital-rivers#112). Prefer
    `pyramids.netcdf.ugrid.Mesh2d` (via `MeshDataset.from_arrays`) directly.

    Args:
        vertices: `(N, 2)` or `(N, 3)` float64 array of vertex coordinates. A 3-D input stays 3-D;
            its Z column is treated as a per-node data value — carried through `laplacian_smooth`
            unchanged, not smoothed (see the module docstring's note on Z).
        triangles: `(M, 3)` int array of vertex indices, counter-clockwise.

    Attributes:
        vertices: `(N, 2 or 3)` float64.
        triangles: `(M, 3)` int64.
        n_vertices, n_triangles: counts.

    Examples:
        - Build a two-triangle quad and inspect its size:

            >>> import numpy as np
            >>> import warnings
            >>> from digitalrivers.interop.mesh import Mesh
            >>> verts = np.array(
            ...     [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
            ... )
            >>> tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            >>> with warnings.catch_warnings():
            ...     warnings.simplefilter("ignore", DeprecationWarning)
            ...     mesh = Mesh(verts, tris)
            >>> mesh.n_vertices, mesh.n_triangles
            (4, 2)

        - 3-D input keeps its Z column:

            >>> v = np.array(
            ...     [[0.0, 0.0, 10.0], [1.0, 0.0, 11.0], [0.0, 1.0, 12.0]], dtype=np.float64
            ... )
            >>> t = np.array([[0, 1, 2]], dtype=np.int64)
            >>> with warnings.catch_warnings():
            ...     warnings.simplefilter("ignore", DeprecationWarning)
            ...     Mesh(v, t).vertices.shape
            (3, 3)

    See Also:
        pyramids.netcdf.ugrid.Mesh2d: the upstream mesh model and operations this delegates to.
    """

    def __init__(
        self, vertices: np.ndarray, triangles: np.ndarray, *, _warn: bool = True
    ):
        """Build a mesh from vertex coordinates and triangle indices.

        Vertices become `float64` and triangles `int64`. The shape rules are unchanged from the
        pre-deprecation class, so existing callers and their error handling keep working.

        Args:
            vertices: `(N, 2)` or `(N, 3)` array of vertex coordinates.
            triangles: `(M, 3)` array of vertex indices, counter-clockwise.
            _warn: Internal. When False, suppress the `DeprecationWarning` — used when the adapter
                builds a result mesh for its own `laplacian_smooth`, so a user's single call does
                not warn twice. Not part of the public contract.

        Raises:
            ValueError: If `vertices` is not 2-D with 2 or 3 columns, or `triangles` is not 2-D
                with exactly 3 columns. The shape is named in the message.

        Examples:
            - A quad of vertices is not a triangle array:

                >>> import numpy as np
                >>> import warnings
                >>> from digitalrivers.interop.mesh import Mesh
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     Mesh(np.zeros((4, 2)), np.array([[0, 1, 2, 3]]))
                Traceback (most recent call last):
                    ...
                ValueError: triangles must be (M, 3); got (1, 4)
        """
        if _warn:
            warnings.warn(
                f"digitalrivers.interop.Mesh is deprecated and will be removed in "
                f"digital-rivers {_REMOVAL_VERSION}; use {_REPLACEMENT}.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] not in (2, 3):
            raise ValueError(
                f"vertices must be (N, 2) or (N, 3); got {self.vertices.shape}"
            )
        if self.triangles.ndim != 2 or self.triangles.shape[1] != 3:
            raise ValueError(f"triangles must be (M, 3); got {self.triangles.shape}")
        self.n_vertices = int(self.vertices.shape[0])
        self.n_triangles = int(self.triangles.shape[0])
        self._mesh2d = (
            None  # the backing pyramids-core Mesh2d, built lazily on first operation
        )

    def _as_mesh2d(self):
        """Build (once) and return the backing pyramids-core `Mesh2d`.

        The 2-D topology is `(node_x, node_y)` = the x/y columns of `vertices`, with the triangle
        index array as the face-node connectivity. Any Z column is deliberately not passed —
        `Mesh2d` is a 2-D topology (see the module docstring's note on Z).

        Returns:
            pyramids.netcdf.ugrid.Mesh2d: The upstream mesh the operations delegate to.
        """
        if self._mesh2d is None:
            # Lazy, optional import: the mesh model lives in a pyramids-core submodule only needed
            # when a mesh operation is actually called, so importing this module stays cheap.
            from pyramids.netcdf.ugrid import MeshDataset

            self._mesh2d = MeshDataset.from_arrays(
                node_x=self.vertices[:, 0],
                node_y=self.vertices[:, 1],
                face_node_connectivity=self.triangles,
            ).mesh
        return self._mesh2d

    def boundary_vertex_mask(self) -> np.ndarray:
        """Boolean `(n_vertices,)` mask of boundary vertices.

        Delegates to `Mesh2d.boundary_vertex_mask`: a vertex is on the boundary when an incident
        edge belongs to only one triangle.

        Returns:
            np.ndarray: Boolean array of shape `(n_vertices,)`.

        Examples:
            - Fanning a square from a centre node leaves only the four corners on the boundary:

                >>> import numpy as np
                >>> import warnings
                >>> from digitalrivers.interop.mesh import Mesh
                >>> v = np.array(
                ...     [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]],
                ...     dtype=np.float64,
                ... )
                >>> t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     Mesh(v, t).boundary_vertex_mask().tolist()
                [True, True, True, True, False]
        """
        return self._as_mesh2d().boundary_vertex_mask()

    def neighbour_lists(self) -> list[list[int]]:
        """Per-vertex list of neighbour vertex indices (1-ring).

        Delegates to `Mesh2d.neighbour_lists`. A vertex referenced by no triangle gets an empty
        list.

        Returns:
            list[list[int]]: One ascending neighbour-index list per vertex, length `n_vertices`.

        Examples:
            - Inspect the shared diagonal of a two-triangle quad:

                >>> import numpy as np
                >>> import warnings
                >>> from digitalrivers.interop.mesh import Mesh
                >>> v = np.array(
                ...     [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
                ... )
                >>> t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     adj = Mesh(v, t).neighbour_lists()
                >>> adj[0]
                [1, 2, 3]
                >>> adj[1]
                [0, 2]
        """
        return self._as_mesh2d().neighbour_lists()

    def laplacian_smooth(
        self,
        n_iterations: int = 10,
        relaxation: float = 0.5,
        hold_boundary: bool = True,
    ) -> "Mesh":
        """Iterative Laplacian smoothing of the x/y positions.

        Delegates to `Mesh2d.laplacian_smooth`: each pass moves every non-boundary vertex a
        `relaxation` fraction toward the centroid of its 1-ring neighbours. Only x/y move; a Z
        column, if present, is carried through unchanged (it is a per-node data value, not a
        coordinate to smooth — see the module docstring's note on Z).

        Args:
            n_iterations: Number of smoothing passes.
            relaxation: Step size in `[0, 1]`. `1.0` snaps every vertex onto its neighbour centroid
                each pass; smaller values relax more gradually.
            hold_boundary: If True (default), boundary vertices are fixed. Set False only when the
                mesh is closed (no boundary).

        Returns:
            Mesh: A new mesh with smoothed x/y positions and the same triangle connectivity.

        Raises:
            ValueError: If `relaxation` is not in `[0, 1]`.

        Examples:
            - Smooth an off-centre interior vertex toward the centroid of its four corner
              neighbours; the corners stay pinned:

                >>> import numpy as np
                >>> import warnings
                >>> from digitalrivers.interop.mesh import Mesh
                >>> v = np.array(
                ...     [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.5, 1.5]],
                ...     dtype=np.float64,
                ... )
                >>> t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int64)
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     smoothed = Mesh(v, t).laplacian_smooth(n_iterations=20, relaxation=1.0)
                >>> [round(float(c), 6) for c in smoothed.vertices[4]]
                [1.0, 1.0]
                >>> smoothed.vertices[0].tolist()
                [0.0, 0.0]
        """
        smoothed = self._as_mesh2d().laplacian_smooth(
            n_iterations=n_iterations,
            relaxation=relaxation,
            hold_boundary=hold_boundary,
        )
        xy = np.column_stack(
            [
                np.asarray(smoothed.node_x, dtype=np.float64),
                np.asarray(smoothed.node_y, dtype=np.float64),
            ]
        )
        if self.vertices.shape[1] == 3:
            # Z is a per-node data value, not a smoothed coordinate: carry it through unchanged.
            new_vertices = np.column_stack([xy, self.vertices[:, 2]])
        else:
            new_vertices = xy
        return Mesh(new_vertices, self.triangles, _warn=False)

    def aspect_ratios(self) -> np.ndarray:
        """Per-triangle aspect ratio `circumradius / (2 * inradius)`.

        Delegates to `Mesh2d.aspect_ratios`. Equilateral triangles score 1.0 (the optimum); worse
        shapes score higher; a degenerate (zero-area) triangle scores `+inf`.

        Returns:
            np.ndarray: `(n_triangles,)` float64 array.

        Examples:
            - An equilateral triangle scores 1.0; three collinear points score `inf`:

                >>> import numpy as np
                >>> import warnings
                >>> from digitalrivers.interop.mesh import Mesh
                >>> h = np.sqrt(3.0) / 2.0
                >>> good = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, h]], dtype=np.float64)
                >>> flat = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
                >>> t = np.array([[0, 1, 2]], dtype=np.int64)
                >>> with warnings.catch_warnings():
                ...     warnings.simplefilter("ignore", DeprecationWarning)
                ...     round(float(Mesh(good, t).aspect_ratios()[0]), 6), float(Mesh(flat, t).aspect_ratios()[0])
                (1.0, inf)
        """
        return self._as_mesh2d().aspect_ratios()

    def __repr__(self) -> str:
        """Return a one-line summary naming the mesh's size.

        Returns:
            A string of the form `<Mesh vertices=N triangles=M>`.
        """
        return f"<Mesh vertices={self.n_vertices} triangles={self.n_triangles}>"

"""PyVista actors for the HiRISE mesh and the live trajectories."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyvista as pv

from viewer.session import COMPARE_COLORS, ViewerSession, PathResult, fortran_order

LAYER_COLORS = {
    "elevation": "terrain",
    "slope": "viridis",
    "roughness": "magma",
    "risk": "inferno",
    "obstacles": "Reds",
}
LAYER_TITLES = {
    "ortho": "Orthophoto",
    "elevation": "Elevation (m)",
    "slope": "Slope (deg)",
    "roughness": "Roughness (m)",
    "risk": "Terrain risk",
    "obstacles": "Obstacle mask",
}


def _segments_to_polydata(points: np.ndarray, mask: np.ndarray) -> pv.PolyData:
    chosen = np.flatnonzero(mask)
    if chosen.size == 0:
        return pv.PolyData()
    vertices = np.empty((chosen.size * 2, 3), dtype=np.float64)
    cells = np.empty(chosen.size * 3, dtype=np.int64)
    for slot, index in enumerate(chosen):
        vertices[2 * slot] = points[index]
        vertices[2 * slot + 1] = points[index + 1]
        cells[3 * slot : 3 * slot + 3] = (2, 2 * slot, 2 * slot + 1)
    return pv.PolyData(vertices, lines=cells)


def _as_tube(mesh: pv.PolyData, radius: float) -> pv.PolyData:
    if mesh.n_points < 2:
        return mesh
    try:
        tubed = mesh.tube(radius=radius, n_sides=8)
    except Exception:
        return mesh
    return tubed if tubed.n_points else mesh


def _tube(points: np.ndarray, invalid: np.ndarray, radius: float) -> list[tuple[pv.PolyData, str]]:
    if points.shape[0] < 2:
        return []
    pieces = []
    valid = _segments_to_polydata(points, ~invalid)
    blocked = _segments_to_polydata(points, invalid)
    if valid.n_points:
        pieces.append((_as_tube(valid, radius), "valid"))
    if blocked.n_points:
        pieces.append((_as_tube(blocked, radius * 1.15), "#ff2a2a"))
    return pieces


class SceneView:
    """Updates actors in an existing plotter. Terrain connectivity is built once per patch."""

    def __init__(self, plotter: pv.Plotter, session: ViewerSession) -> None:
        self.plotter = plotter
        self.session = session
        self.grid: pv.StructuredGrid | None = None
        self.texture: pv.Texture | None = None
        self.base_z: np.ndarray | None = None
        self._camera_ready = False

    def show_patch(self, reset_camera: bool) -> None:
        patch = self.session.patch
        if patch is None:
            return
        east, north, elevation = patch.grid_axes()
        self.base_z = elevation.ravel(order="F").copy()
        displayed = patch.display_elevation(elevation, self.session.exaggeration)
        grid = pv.StructuredGrid(east, north, displayed)
        gray = np.clip(np.rint(patch.ortho), 0, 255).astype(np.uint8)
        image = np.stack([gray, gray, gray], axis=-1)
        columns = (np.arange(patch.width, dtype=np.float64) / float(patch.width - 1))[None, :]
        rows = (1.0 - np.arange(patch.height, dtype=np.float64) / float(patch.height - 1))[:, None]
        texture_u = np.broadcast_to(columns, elevation.shape).ravel(order="F")
        texture_v = np.broadcast_to(rows, elevation.shape).ravel(order="F")
        grid.point_data.active_texture_coordinates = np.column_stack([texture_u, texture_v])
        self.grid = grid
        self.texture = pv.numpy_to_texture(image)
        self._paint_layer(reset_camera=reset_camera)
        self.show_markers()
        self.show_paths()
        self.plotter.render()

    def set_exaggeration(self, value: float) -> None:
        self.session.exaggeration = float(value)
        if self.grid is None or self.base_z is None or self.session.patch is None:
            return
        camera = self.plotter.camera_position
        displayed = self.session.patch.display_elevation(self.base_z, self.session.exaggeration)
        points = self.grid.points.copy()
        points[:, 2] = displayed
        self.grid.points = points
        self.plotter.camera_position = camera
        self.show_markers()
        self.show_paths()

    def set_layer(self, layer: str) -> None:
        self.session.layer = layer
        self._paint_layer(reset_camera=False)

    def _paint_layer(self, reset_camera: bool) -> None:
        patch = self.session.patch
        grid = self.grid
        if patch is None or grid is None:
            return
        camera = None if reset_camera or not self._camera_ready else self.plotter.camera_position
        self.plotter.remove_actor("terrain", reset_camera=False)
        if self.session.layer == "ortho" and self.texture is not None:
            self.plotter.add_mesh(
                grid,
                name="terrain",
                texture=self.texture,
                lighting=True,
                smooth_shading=True,
                show_scalar_bar=False,
                reset_camera=False,
            )
        else:
            values = {
                "elevation": patch.elevation,
                "slope": patch.slope,
                "roughness": patch.roughness,
                "risk": patch.risk,
                "obstacles": patch.obstacle.astype(np.float64),
            }[self.session.layer]
            grid.point_data["layer"] = fortran_order(values)
            self.plotter.add_mesh(
                grid,
                name="terrain",
                scalars="layer",
                cmap=LAYER_COLORS[self.session.layer],
                lighting=True,
                smooth_shading=True,
                scalar_bar_args={"title": LAYER_TITLES[self.session.layer], "color": "#d0d7de"},
                reset_camera=False,
            )
        if camera is None:
            self._frame_camera()
            self._camera_ready = True
        else:
            self.plotter.camera_position = camera

    def _frame_camera(self) -> None:
        if self.grid is None:
            return
        xmin, xmax, ymin, ymax, zmin, zmax = self.grid.bounds
        center_x = 0.5 * (xmin + xmax)
        center_y = 0.5 * (ymin + ymax)
        span = max(xmax - xmin, ymax - ymin, 1.0)
        self.plotter.camera_position = [
            (center_x + 0.2 * span, center_y - 1.2 * span, zmax + 0.75 * span),
            (center_x, center_y, 0.5 * (zmin + zmax)),
            (0.0, 0.0, 1.0),
        ]
        self.plotter.reset_camera_clipping_range()

    def reset_camera(self) -> None:
        self._frame_camera()
        self._camera_ready = True

    def show_markers(self) -> None:
        self._marker("start-marker", self.session.start, "#43D9A3", "START")
        self._marker("goal-marker", self.session.goal, "#FF6B6B", "GOAL")

    def _marker(self, name: str, endpoint: Any, color: str, label: str) -> None:
        for actor_name in (name, f"{name}-core", f"{name}-label"):
            self.plotter.remove_actor(actor_name, reset_camera=False)
        patch = self.session.patch
        if endpoint is None or patch is None or self.grid is None:
            return
        east, north = endpoint.east, endpoint.north
        displayed = float(patch.display_elevation(np.array([endpoint.elevation + 0.35]), self.session.exaggeration)[0])
        ring = pv.Disc(
            center=(east, north, displayed),
            inner=1.05,
            outer=1.40,
            normal=(0.0, 0.0, 1.0),
            r_res=1,
            c_res=64,
        )
        core = pv.Disc(
            center=(east, north, displayed),
            inner=0.0,
            outer=0.22,
            normal=(0.0, 0.0, 1.0),
            r_res=1,
            c_res=32,
        )
        flat = dict(
            lighting=False,
            smooth_shading=False,
            pickable=False,
            reset_camera=False,
            ambient=1.0,
            diffuse=0.0,
            specular=0.0,
        )
        self.plotter.add_mesh(ring, name=name, color=color, **flat)
        self.plotter.add_mesh(core, name=f"{name}-core", color="#F4F7FB", **flat)
        self.plotter.add_point_labels(
            [(east, north + 3.6, displayed)],
            [label],
            name=f"{name}-label",
            font_size=13,
            font_family="arial",
            text_color=color,
            bold=False,
            italic=False,
            shadow=False,
            show_points=False,
            point_size=1,
            shape=None,
            fill_shape=False,
            shape_opacity=0.0,
            pickable=False,
            always_visible=True,
            reset_camera=False,
            render=False,
        )

    def _clear_paths(self) -> None:
        names = [
            name
            for name in list(self.plotter.actors)
            if str(name).startswith("path") or str(name).startswith("compare")
        ]
        for name in names:
            self.plotter.remove_actor(name, reset_camera=False)

    def show_paths(self) -> None:
        self._clear_paths()
        patch = self.session.patch
        if patch is None:
            return
        if self.session.compare:
            for item in self.session.compare:
                self._add_result(item, COMPARE_COLORS.get(float(item.beta), "#ffd60a"), f"compare-{item.beta:.0f}", 0.7)
            return
        result = self.session.result
        if result is None:
            return
        frame = result.frames[min(self.session.flow_index, len(result.frames) - 1)]
        self._add_frame(frame, "#ffd60a", "path", 1.15)

    def show_flow_frame(self) -> None:
        result = self.session.result
        patch = self.session.patch
        if result is None or patch is None or self.session.compare:
            return
        self._clear_paths()
        index = min(max(self.session.flow_index, 0), len(result.frames) - 1)
        self._add_frame(result.frames[index], "#ffd60a", "path", 1.15)

    def _add_result(self, result: PathResult, color: str, name: str, radius: float) -> None:
        assert self.session.patch is not None
        points = self.session.patch.path_xyz(result.trajectory, self.session.exaggeration)
        self._add_pieces(points, result.invalid_segments, color, name, radius)

    def _add_frame(self, trajectory: np.ndarray, color: str, name: str, radius: float) -> None:
        assert self.session.patch is not None
        points = self.session.patch.path_xyz(trajectory, self.session.exaggeration)
        invalid = self.session.patch.invalid_segments(trajectory)
        self._add_pieces(points, invalid, color, name, radius)

    def _add_pieces(self, points: np.ndarray, invalid: np.ndarray, color: str, name: str, radius: float) -> None:
        pieces = _tube(points, invalid, radius)
        if not pieces:
            return
        valid_mesh = next((mesh for mesh, piece_color in pieces if piece_color != "#ff2a2a"), None)
        invalid_mesh = next((mesh for mesh, piece_color in pieces if piece_color == "#ff2a2a"), None)
        if valid_mesh is not None:
            self.plotter.add_mesh(valid_mesh, name=f"{name}-valid", color=color, smooth_shading=True, reset_camera=False)
        if invalid_mesh is not None:
            self.plotter.add_mesh(invalid_mesh, name=f"{name}-invalid", color="#ff2a2a", smooth_shading=True, reset_camera=False)

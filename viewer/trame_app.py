"""Browser dashboard. The plotter stays server-side so picks land on the HiRISE mesh."""

from __future__ import annotations

import asyncio
from typing import Any

import pyvista as pv
from trame.app import get_server
from vtkmodules.vtkRenderingCore import vtkCellPicker
from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import html, vuetify3 as v3
from trame_pyvista.ui import plotter_ui

from viewer.session import ViewerSession
from viewer.view import SceneView

THEME = {
    "theme": {
        "defaultTheme": "dark",
        "themes": {
            "dark": {
                "dark": True,
                "colors": {
                    "background": "#0b0e14",
                    "surface": "#141922",
                    "primary": "#ffb703",
                    "secondary": "#8b949e",
                    "error": "#ff4d4d",
                    "success": "#3DDC97",
                },
            }
        },
    }
}


def serve(session: ViewerSession, port: int = 8080) -> None:
    server = get_server(client_type="vue3")
    state, ctrl = server.state, server.controller
    plotter = pv.Plotter(off_screen=True, window_size=(1280, 800))
    plotter.set_background("#0b0e14")
    view = SceneView(plotter, session)
    state.playing = False

    def refresh(status: str | None = None) -> None:
        metrics = session.metrics_text()
        state.length = metrics["length"]
        state.accumulated = metrics["accumulated"]
        state.mean_risk = metrics["mean_risk"]
        state.objective = metrics["objective"]
        state.clearance = metrics["clearance"]
        state.free_status = metrics["status"]
        state.runtime = metrics["runtime"]
        state.beta_label = metrics["beta"]
        state.seed_label = metrics["seed"]
        state.detail = metrics["detail"]
        rows = session.compare_rows()
        if rows:
            lines = [
                "<table style='width:100%;border-collapse:collapse;color:#d0d7de;font-size:12px'>",
                "<tr style='color:#8b949e'><td>Beta</td><td>Status</td><td>Length</td><td>Cost</td><td>Clearance</td></tr>",
            ]
            for row in rows:
                lines.append(
                    "<tr>"
                    f"<td style='color:{row['color']}'>{row['beta']}</td>"
                    f"<td>{row['status']}</td><td>{row['length']}</td>"
                    f"<td>{row['cost']}</td><td>{row['clearance']}</td>"
                    "</tr>"
                )
            lines.append("</table>")
            state.compare_html = "".join(lines)
        else:
            state.compare_html = "<span style='color:#8b949e'>One beta is drawn in yellow. Compare draws 0, 5, 10, 20, and 30 with the same noise.</span>"
        state.start_label = _endpoint_label(session.start)
        state.goal_label = _endpoint_label(session.goal)
        if session.result is not None:
            state.flow_max = max(len(session.result.frames) - 1, 0)
            state.flow_frame = int(session.flow_index)
            count = max(len(session.result.frames) - 1, 1)
            state.flow_time = f"{session.flow_index / count:.2f}"
        if status is not None:
            state.status = status
        _publish_scene()

    gesture = {"drag": False, "press": None}

    def _event_position(event) -> tuple[float, float, tuple[float, float] | None] | None:
        if not isinstance(event, dict):
            return None
        position = event.get("position", event)
        if not isinstance(position, dict) or "x" not in position or "y" not in position:
            return None
        size = event.get("size")
        extent = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) and len(size) >= 2 else None
        return float(position["x"]), float(position["y"]), extent

    def _place_display_point(x: float, y: float, size: tuple[float, float] | None) -> None:
        if session.patch is None or view.grid is None:
            return
        width, height = plotter.render_window.GetSize()
        if size and size[0] > 1 and size[1] > 1 and (abs(size[0] - width) > 2 or abs(size[1] - height) > 2):
            x = x * width / size[0]
            y = y * height / size[1]
        picker = vtkCellPicker()
        picker.SetTolerance(0.01)
        picker.Pick(float(x), float(y), 0.0, plotter.renderer)
        if picker.GetCellId() < 0:
            refresh("That click missed the terrain. Click the mesh itself.")
            return
        east, north, _height = picker.GetPickPosition()
        message = session.set_endpoint(str(state.pick_mode), float(east), float(north))
        if message.startswith("Start set"):
            state.pick_mode = "goal"
            state.armed = True
            message = f"{message} Click the terrain to place the goal."
        elif message.startswith("Goal set"):
            state.armed = False
        view.show_markers()
        view.show_paths()
        refresh(message)

    def on_left_press(event) -> None:
        gesture["press"] = _event_position(event)
        gesture["drag"] = False

    def on_left_release(event) -> None:
        start = gesture["press"]
        end = _event_position(event)
        gesture["press"] = None
        if start is None or end is None:
            return
        if abs(end[0] - start[0]) + abs(end[1] - start[1]) > 12:
            gesture["drag"] = True

    def on_view_click(event) -> None:
        if gesture["drag"]:
            gesture["drag"] = False
            return
        if not state.armed:
            refresh("Press Select Start or Select Goal, then click the terrain.")
            return
        located = _event_position(event)
        if located is None:
            refresh("The terrain click did not include a position.")
            return
        _place_display_point(*located)

    @ctrl.add("arm_start")
    def arm_start() -> None:
        state.pick_mode = "start"
        state.armed = True
        state.status = "Click the terrain to place the start. Drag to rotate."

    @ctrl.add("arm_goal")
    def arm_goal() -> None:
        state.pick_mode = "goal"
        state.armed = True
        state.status = "Click the terrain to place the goal. Drag to rotate."

    @ctrl.add("generate")
    def generate() -> None:
        state.playing = False
        state.status = "Running the flow matcher…"
        state.flush()
        message = session.generate()
        view.show_paths()
        refresh(message or f"Generated β {session.beta:.1f} with seed {int(session.seed)}.")

    @ctrl.add("compare")
    def compare() -> None:
        state.playing = False
        state.status = "Comparing five preferences with one shared noise draw…"
        state.flush()
        message = session.compare_preferences()
        view.show_paths()
        refresh(message or f"Compared betas 0, 5, 10, 20, and 30 at seed {int(session.seed)}.")

    @ctrl.add("reset_camera")
    def reset_camera() -> None:
        view.reset_camera()
        _publish_scene()

    def _later(delay: float, callback) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        loop.call_later(delay, callback)

    @ctrl.add("toggle_play")
    def toggle_play() -> None:
        state.playing = not bool(state.playing)
        if state.playing:
            _later(0.12, advance_flow)

    def advance_flow() -> None:
        if not state.playing or session.result is None or session.compare:
            state.playing = False
            return
        count = len(session.result.frames)
        state.flow_frame = (int(state.flow_frame) + 1) % count
        _later(0.12, advance_flow)

    guard = {"preset": False, "patch": False}
    origin = {"preset": False}

    def _showing_preset(index: int) -> bool:
        preset = session.presets[index]
        return bool(
            session.patch is not None
            and session.patch.patch_id == preset["patch_id"]
            and session.start is not None
            and session.goal is not None
            and session.start.rc == preset["start_rc"]
            and session.goal.rc == preset["goal_rc"]
        )

    def _as_preset_index(raw: Any) -> int | None:
        if isinstance(raw, dict):
            raw = raw.get("id", raw.get("value"))
        if raw is None or raw == "":
            return None
        text = str(raw).strip()
        if text.isdigit():
            index = int(text)
            return index if 0 <= index < len(session.presets) else None
        for index, preset in enumerate(session.presets):
            if text == preset["label"]:
                return index
        return None

    def _as_patch_id(raw: Any) -> str | None:
        if isinstance(raw, dict):
            raw = raw.get("id", raw.get("value", raw.get("title")))
        if raw is None:
            return None
        text = str(raw).strip()
        if text in session.by_id:
            return text
        token = text.split("·")[0].strip().split()[0] if text else ""
        return token if token in session.by_id else None

    def _activate_preset(raw: Any) -> None:
        if guard["preset"]:
            return
        index = _as_preset_index(raw)
        if index is None or _showing_preset(index):
            return
        guard["preset"] = True
        origin["preset"] = True
        try:
            preset = session.apply_preset(index)
            state.patch_id = preset["patch_id"]
            state.preset_index = str(index)
            state.armed = False
            view.show_patch(reset_camera=True)
            refresh(f"Loaded {preset['label']}. Press Select Start or Select Goal, then click the terrain.")
        finally:
            guard["preset"] = False

    def _activate_patch(raw: Any) -> None:
        if guard["patch"] or guard["preset"]:
            return
        patch_id = _as_patch_id(raw)
        echoed = origin["preset"]
        if echoed:
            origin["preset"] = False
        if patch_id is None:
            if raw not in (None, ""):
                refresh("That terrain patch is not in the training or validation list.")
            return
        if echoed and session.patch is not None and patch_id == session.patch.patch_id:
            return
        guard["patch"] = True
        try:
            if session.patch is None or session.patch.patch_id != patch_id:
                session.load_patch(patch_id)
                state.preset_index = None
            state.patch_id = patch_id
            state.armed = False
            view.show_patch(reset_camera=True)
            refresh(f"Loaded {patch_id}. Press Select Start or Select Goal, then click the terrain.")
        finally:
            guard["patch"] = False

    def _publish_scene() -> None:
        window = plotter.render_window
        interactor = window.GetInteractor()
        if interactor is not None:
            interactor.EnableRenderOn()
        window.Render()
        updater = getattr(ctrl, "view_update", None)
        if updater is not None:
            updater()

    @ctrl.add("choose_preset")
    def choose_preset(preset_index=None) -> None:
        _activate_preset(preset_index)

    @ctrl.add("choose_patch")
    def choose_patch(patch_id=None) -> None:
        _activate_patch(patch_id)

    @state.change("preset_index")
    def on_preset(preset_index, **_kwargs) -> None:
        _activate_preset(preset_index)

    @state.change("patch_id")
    def on_patch(patch_id, **_kwargs) -> None:
        _activate_patch(patch_id)

    @state.change("beta")
    def on_beta(beta, **_kwargs) -> None:
        session.beta = float(beta)
        state.beta_label = f"{session.beta:.1f}"

    @state.change("seed_value")
    def on_seed(seed_value, **_kwargs) -> None:
        try:
            session.seed = int(seed_value)
        except (TypeError, ValueError):
            return
        state.seed_label = str(session.seed)

    @state.change("flow_frame")
    def on_flow(flow_frame, **_kwargs) -> None:
        if session.result is None:
            return
        session.flow_index = int(flow_frame)
        count = max(len(session.result.frames) - 1, 1)
        state.flow_time = f"{session.flow_index / count:.2f}"
        view.show_flow_frame()
        _publish_scene()

    state.patch_items = [
        {
            "title": f"{record['patch_id']} · {record['split']} · {str(record.get('difficulty_class', '')).replace('_', ' ')}",
            "id": record["patch_id"],
        }
        for record in session.records
    ]
    state.preset_items = [{"title": preset["label"], "id": str(index)} for index, preset in enumerate(session.presets)]
    state.trame__title = "GO WITH THE FLOW ON MARS"
    state.status = f"Checkpoint loaded on {session.device_name}. Select a preset, then Generate Path."
    state.pick_mode = "start"
    state.armed = False
    state.start_label = "not set"
    state.goal_label = "not set"
    state.device_name = session.device_name

    with SinglePageWithDrawerLayout(server, width=420, vuetify_config=THEME) as layout:
        layout.title.set_text("GO WITH THE FLOW ON MARS")
        layout.footer.hide()
        with layout.drawer:
            with v3.VContainer(fluid=True, classes="pa-4"):
                v3.VCardSubtitle("Geometry-aware conditional flow matching")
                html.Div(
                    "Press Select Start or Select Goal, then click the terrain. Drag rotates. Scroll zooms.",
                    style="color:#8b949e;font-size:12px;margin-bottom:12px;",
                )
                v3.VSelect(
                    label="Preset scenario",
                    items=("preset_items",),
                    v_model=("preset_index", "0"),
                    item_title="title",
                    item_value="id",
                    return_object=False,
                    update_modelValue=(ctrl.choose_preset, "[$event]"),
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                )
                v3.VAutocomplete(
                    label="Terrain patch",
                    items=("patch_items",),
                    v_model=("patch_id", ""),
                    item_title="title",
                    item_value="id",
                    return_object=False,
                    update_modelValue=(ctrl.choose_patch, "[$event]"),
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    classes="mt-3",
                )
                with v3.VBtnToggle(v_model=("pick_mode", "start"), mandatory=True, divided=True, density="compact", classes="mt-4", color="primary"):
                    v3.VBtn("Select Start", value="start", click=ctrl.arm_start)
                    v3.VBtn("Select Goal", value="goal", click=ctrl.arm_goal)
                html.Div("Start  {{ start_label }}", style="color:#43D9A3;font-size:13px;margin-top:8px;")
                html.Div("Goal   {{ goal_label }}", style="color:#FF6B6B;font-size:13px;margin-top:2px;")
                v3.VSlider(
                    v_model=("beta", 10),
                    min=0,
                    max=30,
                    step=0.1,
                    label="Beta",
                    thumb_label="always",
                    color="primary",
                    hide_details=True,
                    classes="mt-4",
                )
                v3.VTextField(
                    v_model=("seed_value", 42),
                    label="Noise seed",
                    type="number",
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    classes="mt-2",
                )
                with v3.VRow(classes="mt-3", dense=True):
                    with v3.VCol(cols=6):
                        v3.VBtn("Generate Path", click=ctrl.generate, color="primary", block=True)
                    with v3.VCol(cols=6):
                        v3.VBtn("Compare Preferences", click=ctrl.compare, variant="outlined", block=True)
                html.Div("Interpolation time {{ flow_time }}", style="color:#8b949e;font-size:12px;margin-top:12px;")
                v3.VSlider(
                    v_model=("flow_frame", 0),
                    min=0,
                    max=("flow_max", 20),
                    step=1,
                    hide_details=True,
                    color="primary",
                )
                with v3.VRow(dense=True):
                    with v3.VCol(cols=6):
                        v3.VBtn("Play flow", click=ctrl.toggle_play, variant="outlined", block=True)
                    with v3.VCol(cols=6):
                        v3.VBtn("Reset camera", click=ctrl.reset_camera, variant="text", block=True)
                v3.VAlert(text=("status", ""), type="info", variant="tonal", density="compact", classes="mt-4")
                with v3.VCard(variant="outlined", classes="mt-4 pa-3"):
                    v3.VCardTitle("Path metrics", classes="text-subtitle-1 pa-0")
                    html.Div("{{ detail }}", style="color:#8b949e;font-size:12px;margin:6px 0 10px;")
                    _metric("Length", "length")
                    _metric("Accumulated risk", "accumulated")
                    _metric("Mean terrain risk", "mean_risk")
                    _metric("Objective cost", "objective")
                    _metric("Minimum clearance", "clearance")
                    _metric("Collision check", "free_status")
                    _metric("Inference time", "runtime")
                    _metric("Beta", "beta_label")
                    _metric("Random seed", "seed_label")
                    html.Div(v_html=("compare_html", ""), classes="mt-3")
                    html.Div(
                        "Device {{ device_name }}. Euler 20 steps. Correlated prior from the checkpoint.",
                        style="color:#8b949e;font-size:11px;margin-top:10px;",
                    )
        with layout.content:
            plotter_view = plotter_ui(
                plotter,
                mode="server",
                default_server_rendering=True,
                add_menu=False,
                picking_modes=("terrain_picking_modes", ["click"]),
                interactor_events=(
                    "terrain_interactor_events",
                    ["EndAnimation", "LeftButtonPress", "LeftButtonRelease"],
                ),
                click=(on_view_click, "[$event]"),
                LeftButtonPress=(on_left_press, "[$event]"),
                LeftButtonRelease=(on_left_release, "[$event]"),
            )
            ctrl.view_update = plotter_view.update

    state.flow_time = "1.00"
    state.flow_max = 20
    state.length = state.accumulated = state.mean_risk = state.objective = "—"
    state.clearance = state.runtime = state.free_status = "—"
    state.beta_label = f"{session.beta:.1f}"
    state.seed_label = str(session.seed)
    state.detail = "Generate a path to score the live model output."
    state.compare_html = ""
    if session.presets:
        origin["preset"] = True
        preset = session.apply_preset(0)
        state.patch_id = preset["patch_id"]
        state.preset_index = "0"
        view.show_patch(reset_camera=True)
        refresh(f"Loaded {preset['label']}. Press Select Start or Select Goal, then click the terrain.")
    server.start(port=port, open_browser=True)


def _endpoint_label(endpoint) -> str:
    if endpoint is None:
        return "not set — click the terrain after selecting it"
    return f"row {endpoint.row}, column {endpoint.col}"


def _metric(label: str, key: str) -> None:
    with html.Div(style="display:flex;justify-content:space-between;gap:12px;margin-top:4px;"):
        html.Span(label, style="color:#8b949e;font-size:13px;")
        html.Span("{{ " + key + " }}", style="color:#f0f3f6;font-size:14px;font-weight:600;")

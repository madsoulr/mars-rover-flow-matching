"""PyVista window used when the Trame server cannot start."""

from __future__ import annotations

import pyvista as pv

from viewer.session import ViewerSession
from viewer.view import SceneView


def serve(session: ViewerSession) -> None:
    plotter = pv.Plotter(window_size=(1400, 900), title="GO WITH THE FLOW ON MARS")
    plotter.set_background("#0b0e14")
    view = SceneView(plotter, session)
    mode = {"which": "start"}
    playing = {"on": False}

    def hud(message: str) -> None:
        metrics = session.metrics_text()
        text = "\n".join(
            [
                "GO WITH THE FLOW ON MARS",
                message,
                f"Patch {session.patch.patch_id if session.patch else '—'}",
                f"Mode {mode['which']}   right-click places the point",
                f"Length {metrics['length']}    risk {metrics['accumulated']}    mean {metrics['mean_risk']}",
                f"Cost {metrics['objective']}    clearance {metrics['clearance']}    {metrics['status']}",
                f"Inference {metrics['runtime']}    beta {metrics['beta']}    seed {metrics['seed']}",
                "Keys: 1 start, 2 goal, g generate, c compare, space flow, r camera",
                "Left-drag rotates. Scroll zooms.",
            ]
        )
        plotter.add_text(text, name="hud", position="upper_left", font_size=10, color="#f0f3f6", viewport=True)
        plotter.render()

    def picked(point) -> None:
        if point is None or view.grid is None:
            return
        east, north = float(point[0]), float(point[1])
        bounds = view.grid.bounds
        if not (bounds[0] - 20 <= east <= bounds[1] + 20 and bounds[2] - 20 <= north <= bounds[3] + 20):
            return
        message = session.set_endpoint(mode["which"], east, north)
        if message.startswith("Start set"):
            mode["which"] = "goal"
        view.show_markers()
        hud(message)

    def generate() -> None:
        playing["on"] = False
        hud("Running the flow matcher…")
        message = session.generate()
        view.show_paths()
        hud(message or f"Generated beta {session.beta:.1f}.")

    def compare() -> None:
        playing["on"] = False
        hud("Comparing five preferences…")
        message = session.compare_preferences()
        view.show_paths()
        hud(message or "Compared betas 0, 5, 10, 20, and 30.")

    def advance(_obj=None, _event=None) -> None:
        if not playing["on"] or session.result is None or session.compare:
            return
        count = len(session.result.frames)
        session.flow_index = (session.flow_index + 1) % count
        view.show_flow_frame()
        plotter.render()

    def arm(which: str, message: str):
        mode["which"] = which
        hud(message)

    plotter.track_click_position(callback=picked, side="right")
    plotter.add_key_event("1", lambda: arm("start", "Placing the start."))
    plotter.add_key_event("2", lambda: arm("goal", "Placing the goal."))
    plotter.add_key_event("g", generate)
    plotter.add_key_event("c", compare)
    plotter.add_key_event("r", lambda: (view.reset_camera(), hud("Camera reset.")))
    plotter.add_key_event("space", lambda: playing.update(on=not playing["on"]) or hud("Flow animation toggled."))
    plotter.add_slider_widget(
        lambda value: setattr(session, "beta", float(value)) or hud(f"Beta set to {float(value):.1f}. Generate to apply it."),
        rng=[0.0, 30.0],
        value=session.beta,
        title="Beta",
        pointa=(0.02, 0.08),
        pointb=(0.28, 0.08),
    )
    if session.presets:
        session.apply_preset(0)
        view.show_patch(reset_camera=True)
        hud(f"Loaded {session.presets[0]['label']}.")
    plotter.iren.create_timer(120)
    plotter.iren.add_observer("TimerEvent", advance)
    plotter.show()

"""Launch the local Mars planning viewer.

    python -m viewer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

from viewer.session import CHECKPOINT, ViewerSession


def _check(session: ViewerSession) -> None:
    if not session.presets:
        raise RuntimeError("no preset scenarios were found")
    preset = session.apply_preset(0)
    if preset["pair_id"] != "p17" or preset["patch_id"] != "r07040_c05248":
        raise RuntimeError(f"the first preset is {preset['patch_id']} / {preset['pair_id']}")
    message = session.generate()
    if message:
        raise RuntimeError(message)
    result = session.result
    if result is None or result.trajectory.shape != (256, 2):
        raise RuntimeError("the model did not return a 256-waypoint trajectory")
    assert session.start is not None and session.goal is not None and session.patch is not None
    start = session.patch.normalized_xy(session.start.row, session.start.col)
    goal = session.patch.normalized_xy(session.goal.row, session.goal.col)
    if float(np.max(np.abs(result.trajectory[0] - start))) > 1e-4:
        raise RuntimeError("the generated path left the selected start")
    if float(np.max(np.abs(result.trajectory[-1] - goal))) > 1e-4:
        raise RuntimeError("the generated path left the selected goal")
    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=(1100, 720))
    plotter.set_background("#0b0e14")
    from viewer.view import SceneView

    view = SceneView(plotter, session)
    view.show_patch(reset_camera=True)
    destination = Path("/tmp/mars_viewer_check.png")
    plotter.screenshot(str(destination))
    plotter.close()
    print(
        {
            "device": session.device_name,
            "preset": preset["label"],
            "waypoints": int(result.trajectory.shape[0]),
            "frames": len(result.frames),
            "collision_free": result.collision_free,
            "length_m": result.length_m,
            "accumulated_risk": result.accumulated_risk,
            "mean_risk": result.mean_risk,
            "objective": result.objective,
            "min_clearance_m": result.min_clearance_m,
            "runtime_s": result.runtime_s,
            "reasons": result.reasons,
            "screenshot": str(destination),
        },
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="GO WITH THE FLOW ON MARS")
    parser.add_argument("--desktop", action="store_true", help="Open the PyVista window instead of the browser.")
    parser.add_argument("--check", action="store_true", help="Run one live inference and write a screenshot.")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Trained checkpoint is missing: {CHECKPOINT}")
    print(f"Loading {CHECKPOINT}", flush=True)
    session = ViewerSession(CHECKPOINT)
    print(f"Model ready on {session.device_name}", flush=True)
    if args.check:
        _check(session)
        return
    if args.desktop:
        from viewer.desktop import serve

        serve(session)
        return
    try:
        from viewer.trame_app import serve

        serve(session, port=args.port)
    except Exception as exc:
        print(f"Trame backend failed ({exc}). Opening the PyVista window.", flush=True)
        from viewer.desktop import serve

        serve(session)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

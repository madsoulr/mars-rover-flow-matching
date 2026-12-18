# GO WITH THE FLOW ON MARS

Interactive viewer for the trained geometry-aware conditional flow matcher.
The app loads `outputs/geometry_aware/best.pt` once, renders real HiRISE terrain
with PyVista, and runs the checkpoint through `MarsPathGenerator`.

Every **Generate Path** click is a live 20-step Euler integration with the
correlated prior stored in the checkpoint. Expert trajectories are not drawn
as the result, and invalid paths are not repaired.

## Launch

From the repository root, after the packages below are installed:

```bash
python -m viewer
```

That opens the browser dashboard. If the Trame server cannot start, the same
scene opens in a PyVista window. Force that window with:

```bash
python -m viewer --desktop
```

The viewer uses the Apple Silicon GPU when PyTorch reports MPS, and otherwise
the CPU. No network connection is required after installation.

## Install

```bash
pip install -r viewer/requirements.txt
```

PyTorch stays the build already installed for this project.

## Controls

- Choose a labeled preset or any training or validation patch. The test split is not listed.
- **Select Start** or **Select Goal**, then left-click the terrain. Blocked and invalid cells are rejected, and the status line says why. Dragging still rotates the view.
- Scroll zooms. **Reset camera** restores the oblique view. The desktop window uses a right-click instead, because the left button orbits the camera.
- **Beta** runs from 0 to 30. **Generate Path** uses the current beta and the noise seed.
- **Compare Preferences** draws betas 0, 5, 10, 20, and 30 from one shared noise seed.
- The interpolation slider and **Play flow** step through the integrator snapshots at t = 0, 0.25, 0.5, 0.75, and 1 from that 20-step solve.

In the desktop window the keys are `1` start, `2` goal, `g` generate, `c` compare, `space` play, and `r` reset camera.

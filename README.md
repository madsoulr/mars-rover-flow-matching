# Mars rover path planning with Flow Matching

This project trains a preference-conditioned path planner on real HiRISE terrain from the Spirit landing site in Gusev Crater. Given a terrain patch, a start, a goal, and a risk preference `beta`, the model returns a 256-waypoint path. A* is used only to build the expert dataset. Inference runs the trained network.

The released checkpoint is `outputs/geometry_aware/best.pt`. On the fixed validation subset it is collision-free on 96.0% of queries. The test split was not used for that score.

## What has to be on disk

Git does not store the large rasters, the patch archive, or the trajectory archive. A clone is not enough to train or to open the viewer. These paths must exist:

| Path | Role |
| --- | --- |
| `data/patches/v1/` | Frozen terrain patches. Training, evaluation, and the viewer read this. |
| `data/trajectories/v1/` | Frozen A* expert curves. Training, evaluation, and the viewer read this. The sample index is stored as `index.jsonl.gz`. |
| `outputs/geometry_aware/best.pt` | Trained planner. |
| `outputs/flow_matching/normalization.json` | Slope and roughness scales. Training reads this and does not refit it. |
| `outputs/flow_matching/pilot/selection.json` | Fixed validation patches used to choose `best.pt`. |

The raw HiRISE files and `data/processed/` are needed only to rebuild the terrain products. The viewer does not open them.

After cloning, restore the trajectory index before training or evaluation:

```bash
gzip -dk data/trajectories/v1/index.jsonl.gz
```

`data/patches/v1/` is not in the Git repository. Rebuild it with the commands in **Rebuild the data**, or copy the local archive into that directory.

## Setup

Python 3.12 is the version used here. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-preprocess.txt
python -m pip install -r viewer/requirements.txt
```

`requirements-preprocess.txt` installs the training and terrain dependencies, including PyTorch. On a fresh Linux GPU machine, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first, then install the requirement files. On Colab, keep the CUDA PyTorch that the runtime already provides.

Rasterio needs GDAL with JPEG2000 support. The macOS and Windows wheels include it. On Debian or Ubuntu the system packages are `gdal-bin`, `libgdal-dev`, and `libopenjp2-7`.

## View a path

With the checkpoint and both datasets in place:

```bash
python -m viewer
```

The browser dashboard opens on port 8080. If that server cannot start, the same scene opens in a PyVista window. To force the window:

```bash
python -m viewer --desktop
```

Choose a preset or a training or validation patch. Press **Select Start** or **Select Goal**, then left-click the terrain. **Generate Path** runs the checkpoint for the current `beta` and noise seed. **Compare Preferences** draws `beta` 0, 5, 10, 20, and 30 from that same seed. A yellow segment is free. A red segment crosses an obstacle. The viewer does not repair a colliding path. More controls are in `viewer/README.md`.

The viewer uses CUDA when it is available, then Apple MPS, then the CPU.

## Evaluate the checkpoint

```bash
python -m evaluation.evaluate_fm \
  --config configs/flow_matching_geometry_aware.yaml \
  --checkpoint outputs/geometry_aware/best.pt
```

This scores the validation patches stored in the checkpoint. It does not read the test split.

## Train

Full training needs the two frozen datasets, `outputs/flow_matching/normalization.json`, and `outputs/flow_matching/pilot/selection.json`. The config also expects an initial checkpoint at `outputs/geometry/best.pt`. That file is not in this tree. Pass the checkpoint you want to start from:

```bash
python -m training.train \
  --config configs/flow_matching_geometry_aware.yaml \
  --stage full \
  --init outputs/geometry_aware/best.pt \
  --run-name geometry_aware \
  --output-dir outputs
```

The run writes `outputs/geometry_aware/`. Use a new `--run-name` or `--output-dir` if `outputs/geometry_aware/` should stay unchanged. Full training uses all 223,430 training curves and 1,596 training patches, for three epochs. It stops if those counts do not match, and it refuses the test split.

A short CPU or GPU check can start without an initial checkpoint:

```bash
python -m training.train \
  --config configs/flow_matching_geometry_aware.yaml \
  --stage full \
  --max-steps 2 \
  --run-name smoke \
  --output-dir outputs
```

## Rebuild the data

Skip this section when `data/patches/v1/` and `data/trajectories/v1/` are already present. Rebuilding changes the frozen fingerprints, and the training config will refuse a dataset that does not match them.

Download the HiRISE products into `data/raw/`:

```bash
BASE=https://hirise-pds.lpl.arizona.edu/PDS/DTM/PSP/ORB_001500_001599/PSP_001513_1655_PSP_001777_1650
curl -L -o data/raw/DTEEC_001513_1655_001777_1650_U01.IMG "$BASE/DTEEC_001513_1655_001777_1650_U01.IMG"
curl -L -o data/raw/PSP_001777_1650_RED_A_01_ORTHO.JP2 "$BASE/PSP_001777_1650_RED_A_01_ORTHO.JP2"
curl -L -o data/raw/PSP_001777_1650_RED_A_01_ORTHO.LBL "$BASE/PSP_001777_1650_RED_A_01_ORTHO.LBL"
```

Then build the rasters, the patches, and the expert curves, in that order:

```bash
python preprocessing/inspect_data.py
python preprocessing/preprocess_terrain.py --config configs/terrain.yaml --mode all
python preprocessing/generate_patches.py --config configs/patches.yaml --mode write
python -m planning.generate_expert_dataset \
  --config configs/expert_dataset.yaml \
  --stage full --workers 4 --approve-full-dataset
python -m planning.finalize_trajectory_dataset \
  --config configs/expert_dataset.yaml --workers 4
```

`preprocess_terrain.py --mode features` writes elevation, aligned ortho, slope, roughness, and masks. `--mode costs` writes risk, obstacles, traversability, and base cost from those rasters. `--mode all` does both.

Patches are 256 by 256 pixels with a stride of 128. The approved archive has 1,596 training patches, 316 validation patches, and 238 test patches. Each patch targets 20 start-goal pairs, and each pair is planned at `beta` 0, 1, 2.5, 5, 10, 20, and 30. The path cost is length plus `beta` times accumulated risk.

## Tests

These tests use synthetic terrain. They do not need the HiRISE files.

```bash
python -m unittest \
  tests.test_terrain_preprocess \
  tests.test_patches \
  tests.test_astar \
  tests.test_planning \
  tests.test_trajectory_processing \
  tests.test_expert_dataset \
  tests.test_flow_matching \
  tests.test_geometry_aware \
  tests.test_checkpoint_selection \
  tests.test_colab_package \
  -q
```

## Layout

| Path | Contents |
| --- | --- |
| `configs/` | Terrain, patches, planner, expert dataset, and training settings |
| `preprocessing/` | HiRISE inspection, raster products, and patch extraction |
| `planning/` | A* expert paths and the trajectory dataset |
| `models/` | Terrain encoder and the flow-matching network |
| `training/` | Dataset loader and the training loop |
| `inference/generate_path.py` | Load a checkpoint and generate one path |
| `evaluation/` | Path metrics, figures, and checkpoint evaluation |
| `viewer/` | Interactive 3D viewer |
| `outputs/geometry_aware/` | Released checkpoint, metrics, and figures |

Coordinates inside a patch are normalized with positive y toward the north:

```text
x = 2 * col / (W - 1) - 1
y = 1 - 2 * row / (H - 1)
```

The obstacle mask decides whether a pixel is blocked. Risk is a slope and roughness score in `[0, 1]`. It is not a probability of rover failure.

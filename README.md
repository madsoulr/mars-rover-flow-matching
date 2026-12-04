# Mars rover preference-conditioned trajectory planning — data inspection

Research project scaffolding for preference-conditioned trajectory planning on Mars
rovers, using real HiRISE terrain (Spirit landing site, Gusev Crater), A* expert
trajectories, and Conditional Flow Matching.

**This repository currently implements only the raw-data inspection stage.**

## Raw products

Place the original HiRISE stereo DTM products under `data/raw/` (do not rename or
modify them):

| File | Role |
|------|------|
| `DTEEC_001513_1655_001777_1650_U01.IMG` | HiRISE DTM (PDS IMG + embedded label) |
| `PSP_001777_1650_RED_A_01_ORTHO.JP2` | Orthorectified RED image (JPEG2000) |
| `PSP_001777_1650_RED_A_01_ORTHO.LBL` | Detached PDS label for the ORTHO |

Public archive (University of Arizona HiRISE PDS):

```text
https://hirise-pds.lpl.arizona.edu/PDS/DTM/PSP/ORB_001500_001599/PSP_001513_1655_PSP_001777_1650/
```

Official map scale is about **1.01 m/pixel** for the DTM; the inspection script
reads the actual resolution from raster / PDS metadata.

## Setup

```bash
# System GDAL with JPEG2000 (Ubuntu/Debian example)
sudo apt-get install -y gdal-bin libgdal-dev python3-gdal libopenjp2-7

python3 -m pip install -r requirements.txt
```

## Run data inspection

From the repository root:

```bash
python3 preprocessing/inspect_data.py \
  --dtm data/raw/DTEEC_001513_1655_001777_1650_U01.IMG \
  --ortho data/raw/PSP_001777_1650_RED_A_01_ORTHO.JP2 \
  --ortho-label data/raw/PSP_001777_1650_RED_A_01_ORTHO.LBL
```

Defaults already point at `data/raw/` and `outputs/`, so this is equivalent:

```bash
python3 preprocessing/inspect_data.py
```

Outputs:

- `outputs/reports/data_inspection.json`
- `outputs/reports/data_inspection.txt`
- `outputs/figures/raw_data_overview.png`

## What this stage does / does not do

**Does:** read PDS/JP2 metadata, report CRS and Mars projection parameters, compute
windowed elevation/DN statistics with HiRISE NoData handling, compare DTM vs ORTHO
alignment, and write a downsampled overview figure.

**Does not:** invent Earth WGS84 georeferencing, treat negative Mars elevations as
invalid, modify raw files, or generate slope/roughness/risk maps, patches, A*
paths, or ML training data.

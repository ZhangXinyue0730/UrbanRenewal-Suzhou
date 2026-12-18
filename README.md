# UrbanRenewal-Suzhou

Local Python workflows for studying land-use conversion and development intensification in Gusu District, Suzhou, China. The study uses historical land-use maps, GHSL built surface and volume rasters, and spatial features on a grid aligned to the GHSL raster.

**Study** — Zhang, X., Liang, Y., & Yang, T. *Long-term forecasting of functional restructuring and spatial upgrading within built-up areas: A case study of Gusu District, Suzhou.* Urban Development Studies, accepted for publication.

## Experiments

A window counts historical map snapshots. Their calendar intervals are unequal.

| Window | Historical inputs → target | Script |
|---|---|---|
| 1 | 1985 → 1995, 1995 → 2004, 2004 → 2017, 2017 → 2024 | [Source](workflows/window_1.py) |
| 2 | 1985 + 1995 → 2004, 1995 + 2004 → 2017, 2004 + 2017 → 2024 | [Source](workflows/window_2.py) |
| 3 | 1985 + 1995 + 2004 → 2017, 1995 + 2004 + 2017 → 2024, then a 2035 scenario | [Source](workflows/window_3.py) |

The workflows construct neighbourhood graphs, learn spatial embeddings with a multi-task GCN, and use boosted trees for renewal potential and subsequent classification. They include building-intensity estimates, feature contributions, maps and cost–benefit tables. The 2035 scenario has no observed target.

Historical input windows and evaluation splits answer different questions. Some training stages split labelled cells within the same target year and use held-out metrics for checkpoint selection. Do not interpret these scores as independent future-year tests.

## Grid and dates

The nominal 100 m description should be distinguished from the projected cell size. The study rasters used here report 87.97290264900668 m spacing in EPSG:32651, matching the saved notebooks. The scripts derive cell area from the actual resolution. Do not resample to 100 m to reproduce these grids. GHSL reference years 2005, 2015 and 2025 pair with land-use observations for 2004, 2017 and 2024 respectively.

## Run locally

Use Python 3.11. No Google Drive mount or notebook runtime is required. From the repository root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For the exact macOS ARM64 package versions used during local checks, install requirements-macos-arm64.txt instead. On macOS, XGBoost may require an OpenMP runtime.

Obtain the original GIS files independently. [inputs.json](inputs.json) lists filenames per window and the SHA-256 digest of each original publication script. Keep the files flat in one directory. Renaming unrelated layers to match these names will not reproduce the analysis.

```sh
DATA="/path/to/GIS"
python run.py --window 1 --data "$DATA" --mode check
python run.py --window 1 --data "$DATA" --mode graph
python run.py --window 1 --data "$DATA" --mode train
```

Replace 1 with 2 or 3 for the other workflows.

- **check** uses only the standard library. It checks filenames, GeoPackage feature metadata and TIFF headers. It cannot verify provenance or column semantics.
- **graph** prepares the first target year, builds its graph and runs one untrained forward pass, checking tensor shapes, split masks and finite outputs. No accuracy is reported.
- **train** runs the original sequential experiment, including later target years, exports and plots. Budget time and disk space for the entire window.

Graph and training runs copy input files into a fresh private subdirectory of runs/ or the directory supplied with --output. The scripts write their caches and results there. Do not publish run directories. Non-interactive plotting uses the Agg backend.

## Source and scope

The three scripts preserve the publication scripts’ cell ordering and model settings. The local adaptation removes installer cells and cloud mounting, redirects paths, replaces notebook display with terminal output, and adds a graph checkpoint. Original notebook outputs and third-party GIS files are excluded. End-to-end numerical replication has not been verified.

## Verification

Run `python tests/check_booster.py` for an independent dependency check on synthetic data. It verifies that feature contributions plus the bias term sum to the raw XGBoost margin.

If you have the publication scripts, run `python tests/compare_publication.py /path/to/original/scripts`. This checks their hashes and compares parsed statements after normalising cloud paths, dependency installation, notebook display and the graph checkpoint. This is a source comparison, not a guarantee of identical numerical results.

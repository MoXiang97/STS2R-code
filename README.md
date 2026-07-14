# STS2R

Code accompanying **A multimodal synthetic 3D point cloud dataset of shoe uppers for robotic processing boundary segmentation**.

STS2R contains 3,000 synthetic shoe-upper point clouds and 67 real structured-light scans. The dataset is distributed through Zenodo; this repository contains the synthetic-data generation modules and the reproducible synthetic-to-real technical-validation pipeline used in the revised manuscript.

## What this release reproduces

The public workflow implements:

1. generation of the four 1,000-sample diagnostic variants used in Table 4;
2. deterministic local color-contrast (LCC) candidate generation;
3. PointNet, PointNet++, and PointMLP training with synthetic shoe-style holdout validation;
4. mapping candidate predictions back to the original point cloud for full-space evaluation; and
5. result summaries and provenance records for the values reported in Table 4.

The real scans are reserved for final testing. They are not used for training, validation, LCC-threshold calibration, checkpoint selection, or hyperparameter selection.

## Repository structure

```text
STS2R-code/
|-- assets/                 # placement instructions for Zenodo data and assets
|-- modules/                # reusable generation and augmentation modules
|-- scripts/
|   |-- 01_generate_diagnostic_variants.py
|   |-- 02_generate_lcc_candidates.py
|   |-- 03_run_diagnostic_validation.py
|   `-- 04_verify_reported_results.py
|-- src/models/             # point-cloud segmentation backbones
|-- paper_results/          # Table 4 values and run provenance
|-- requirements.txt
`-- README.md
```

## Dataset

Download the dataset and generation assets from Zenodo:

https://doi.org/10.5281/zenodo.19528228

The full dataset is not duplicated in this GitHub repository. See [assets/README.md](assets/README.md) for the expected local layout.

## Installation

Python 3.9 was used for the recorded paper experiments. Install PyTorch for the CUDA version available on your machine, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

A tested package snapshot is listed in [environment_reference.txt](environment_reference.txt).

All commands below are run from the repository root.

## Reproduce the diagnostic variants

The paper uses four variants, each containing 1,000 samples:

| Code | Manuscript name | Included factors |
|---|---|---|
| `D01_Base1000` | Base | base processing, boundary marking, and general point perturbation |
| `D02_App1000` | Base + App | D01 plus panel, texture, and logo/decal appearance variation |
| `D03_AppGeo1000` | Base + App + Geo | D02 plus size/shape and boundary-line geometric variation |
| `D04_AppGeoPhys1000` | Base + App + Geo + Phys | D03 plus scan-like physical degradation |

Generate all four variants with the paper defaults:

```bash
python scripts/01_generate_diagnostic_variants.py --overwrite
```

The default is 100 samples for each of 10 source shoe styles, producing 1,000 samples per variant. The number can be changed for application-specific generation:

```bash
python scripts/01_generate_diagnostic_variants.py --target-per-style 50 --overwrite
```

The variant names describe factor inclusion, not the literal execution order of every low-level operation. The script is the authoritative implementation of the generation order used to create the Table 4 datasets.

## Generate LCC candidates

LCC uses 256 nearest neighbors in XYZ space. A single threshold is calibrated from positive boundary points in the complete released synthetic branch at a target synthetic candidate recall of 0.98. The calibrated threshold is then frozen and applied unchanged to the diagnostic variants and all real test scans.

Place the released 3,000-sample synthetic branch at `outputs/Generated_ablation_data/04_STS2R/`, the generated diagnostic variants at `outputs/Generated_diagnostic_1000/`, and the real scans as described in `assets/README.md`. Then run:

```bash
python scripts/02_generate_lcc_candidates.py \
  --lcc-k 256 \
  --target-synthetic-recall 0.98 \
  --calibration-subset 04_STS2R \
  --subsets D01_Base1000 D02_App1000 D03_AppGeo1000 D04_AppGeoPhys1000 shoe_a shoe_b shoe_c \
  --overwrite
```

Each output `.npz` stores `orig_index`, `raw_label`, and `raw_num_points`. These fields allow candidate predictions to be mapped back to the original full point cloud. Boundary points omitted by LCC are therefore counted as false negatives during final evaluation.

LCC is a transparent reference preprocessing option for the technical validation, not a mandatory part of the dataset. Users may train on the full-resolution point clouds or replace LCC with another sampling or candidate-generation method.

## Run the paper validation

The recorded configuration is:

- 800 synthetic training samples and 200 held-out synthetic validation samples per variant;
- held-out shoe styles: `TeBu` and `XBL`;
- 4,096 candidate points per training sample;
- batch size 8;
- at most 100 epochs with early-stopping patience 15;
- Adam optimizer, initial learning rate `5e-4`;
- cosine-annealing learning-rate schedule over the configured training horizon;
- cross-entropy plus Dice loss, with positive-class weight 2.0;
- weight decay `1e-4` for PointNet and PointNet++, and `2e-4` for PointMLP;
- random seed 42; and
- checkpoint selected by the highest full-space IoU on the held-out synthetic validation subset.

Run one model and variant as follows:

```bash
python scripts/03_run_diagnostic_validation.py \
  --mode D01_Base1000 \
  --model pointnet \
  --epochs 100 \
  --patience 15 \
  --sample-points 4096 \
  --num-workers 8 \
  --run-tag paper_reproduction
```

Valid paper models are `pointnet`, `pointnet2`, and `pointmlp`. Repeat the command for all four diagnostic modes and all three models. Use `--diagnostic-test-every-epoch` only when reproducing convergence curves; real-test measurements recorded during training are diagnostic and never control checkpoint selection.

The validation engine retains some internal identifiers beginning with `STAGE2_` for compatibility with the exact experiment code used to produce the paper results. These identifiers do not denote a hidden trained frontend. Candidate generation is the deterministic LCC procedure in `02_generate_lcc_candidates.py`.

## Reported results

The exact Table 4 values are provided in [paper_results/table4_results.csv](paper_results/table4_results.csv). The corresponding configuration and final summary from each selected run are archived under `paper_results/provenance/`.

Verify all 12 reported model-variant entries against the archived summaries with:

```bash
python scripts/04_verify_reported_results.py
```

These are single-run diagnostic results. They characterize dataset usability and synthetic-to-real transfer under the released protocol; they are not a ranking of general-purpose segmentation architectures and should not be interpreted as trajectory-ready robotic output.

## Runtime logging

Generation, LCC preprocessing, training, and evaluation scripts write timing or run-summary information to their output directories. Runtime is hardware-dependent and should be measured on the user's own system.

## License and citation

Code is released under the license in [LICENSE](LICENSE). Dataset use is governed by the terms of the Zenodo record. Citation metadata will be updated with the final paper DOI after publication.

## Scope of this revision

Older repository versions included exploratory Real-only, mixed real/synthetic, and checkpoint-based candidate-generation experiments. Those experiments are not part of the revised manuscript protocol and are intentionally excluded from the recommended workflow above.

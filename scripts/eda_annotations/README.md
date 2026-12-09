# HOT2026 Exploratory Data Analysis

## Overview

This module provides annotation-level exploratory data
analysis, reproducible train/validation splitting, and
dataset preparation for HSI tracking model training.

## Installation

Run from the repository root:

```bash
python3 -m venv .venv-eda
source .venv-eda/bin/activate
pip install -r scripts/eda_annotations/requirements.txt
```

Place the training annotations in:

```text
data/2026training.csv
```

## 1. Exploratory Data Analysis

```bash
python scripts/eda_annotations/run_eda.py
```

The analysis includes:

- Frame and sequence statistics per sensor
- Bounding box area, dimensions and aspect ratio
- Invalid annotations and duplicate IDs
- Sequence length distribution
- Object motion between consecutive annotated frames
- Cross-sensor sequence overlap
- Gaps in annotation frame numbering

Results are saved to `results/eda_annotations/`.

## 2. Train/Validation Split

```bash
python scripts/eda_annotations/create_split.py
```

The default split uses:

- 80% training / 20% validation
- Random seed: 42
- 500 candidate group-level splits
- Balanced sensor and frame distributions
- Shared sequence names grouped across sensors

### Split results

| Metric | Train | Validation |
|---|---:|---:|
| Frames | 135884 | 33606 |
| Sequences | 326 | 79 |
| Unique groups | 268 | 68 |
| Frame share | 80.17% | 19.83% |

Group overlap: 0.

Split manifests and annotations are saved to
`results/eda_annotations/splits/`.

## 3. Prepare Training Data

The original HSI training sequences must be available
locally with groundtruth_rect.txt files.

Verify the dataset structure:

```bash
python scripts/eda_annotations/prepare_training_data.py \
    --source data/raw/HOT2026/training \
    --dry-run
```

Create the split directories:

```bash
python scripts/eda_annotations/prepare_training_data.py \
    --source data/raw/HOT2026/training
```

Output structure:

```text
data/processed/eda_split/
├── train/
│   ├── HSI-VIS/
│   ├── HSI-NIR/
│   └── HSI-RedNIR/
└── val/
    ├── HSI-VIS/
    ├── HSI-NIR/
    └── HSI-RedNIR/
```

Symbolic links are used to avoid duplicating raw data.

## 4. Training Example

```bash
python scripts/cnn-adapter/train_hsi_adapters.py \
    --data data/processed/eda_split/train/HSI-VIS \
    --sensor VIS \
    --base-checkpoint third_party/ViPT/models/ViPT_deep_rgbt.pth \
    --epochs 5 \
    --device auto \
    --output-dir results/eda_training/vis
```

The existing trainer does not calculate validation
metrics during training. Held-out sequences should
be evaluated separately using labeled inference.

## Limitations

- EDA is based on CSV annotations, not spectral images.
- Invalid bounding boxes are flagged, not removed.
- Frame numbering gaps do not necessarily indicate
  missing image files.
- Grouping by sequence name reduces potential leakage
  but does not guarantee scene-level independence.
- Dataset preparation has passed syntax and CLI checks
  but still requires testing on the complete HSI dataset.
- Actual sequence names and frame-to-annotation alignment
  must be verified before training.

Raw data and generated annotations must not be committed
to Git.
# HOT2026 EDA Report

## Dataset Overview

The analysis covers all three hyperspectral sensors:
VIS, NIR and RedNIR.

- Total annotated frames: 169,490
- Total sequences: 405
- Unique sequence names: 336
- Missing annotation values: 0
- Duplicate IDs: 0
- Invalid bounding boxes: 823 (0.49%)
- Shared sequence names across sensors: 69

## Sensor Comparison

| Metric | NIR | RedNIR | VIS |
|---|---:|---:|---:|
| Sequences | 125 | 73 | 207 |
| Frames | 40940 | 32062 | 96488 |
| Median sequence length | 160 | 400 | 406 |
| Median sequence bbox area | 832 | 1428 | 918 |
| Median mean motion (px) | 2.6317 | 1.8799 | 1.7370 |
| Median relative motion | 0.0619 | 0.0457 | 0.0503 |
| Median scale change | 0.0349 | 0.0223 | 0.0373 |
| Median scale variation | 33.9572 | 2.5385 | 3.5393 |
| Median aspect change | 0.0228 | 0.0230 | 0.0317 |

## Key Findings

1. Dataset imbalance

VIS accounts for approximately 56.9% of all annotated
frames. Sensor imbalance should be considered when
designing joint training and evaluation.

2. Object motion

NIR sequences exhibit higher typical absolute and
relative object motion than VIS and RedNIR sequences.

3. Scale variation

NIR has substantially higher within-sequence bounding
box area variation. Scale augmentation may be useful,
although extreme annotations should also be inspected.

4. Object size

RedNIR sequences have the largest typical bounding
box area in annotation coordinates. Direct comparisons
may depend on sensor image resolution.

5. Aspect ratio changes

VIS exhibits the highest typical frame-to-frame
aspect ratio change.

6. Annotation quality

The dataset contains no missing annotation values
or duplicate IDs. However, 823 bounding boxes have
invalid dimensions and 398 annotations have negative
position coordinates.

There are 73,386 gaps in frame numbering. These do not
necessarily represent missing image files.

## Potentially Challenging Sequences

Examples identified using a within-sensor difficulty
proxy based on relative motion, scale changes,
aspect ratio changes and invalid annotation rates:

- NIR: pingpong, ball, basketball3
- RedNIR: football6, football2, rainystreet16
- VIS: rainystreet16, football2, basketball2

These rankings are heuristic indicators rather than
measured tracking performance.

## Train/Validation Split

| Metric | Train | Validation |
|---|---:|---:|
| Frames | 135884 | 33606 |
| Sequences | 326 | 79 |
| Unique groups | 268 | 68 |
| Frame share | 80.17% | 19.83% |

Random seed: 42.
Cross-split group overlap: 0.

Shared sequence names across sensors are assigned
to the same split.

## Training Recommendations

- Preserve complete video sequences when splitting data.
- Consider sensor-balanced sampling for joint training.
- Investigate scale augmentation, especially for NIR.
- Consider motion-aware search regions.
- Handle invalid bounding boxes before training.
- Report tracking performance separately for each sensor.
- Evaluate challenging sequences independently.

## Limitations

The analysis uses ground truth annotations rather
than raw hyperspectral image pixels.

Motion and temporal changes are calculated only
between consecutive valid annotated frames.

Spectral channel statistics, image quality and actual
frame-to-annotation alignment are not evaluated.

The annotation version has not been reconciled with
the organizer's update directory.

## Reproduction

Run from the repository root:

    python scripts/eda_annotations/run_eda.py
    python scripts/eda_annotations/video_analysis.py
    python scripts/eda_annotations/create_split.py

All tables and plots are generated automatically
under results/eda_annotations/.
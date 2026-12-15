# Experiments

This file records measured local runs. HOT2026 data, checkpoints, and generated videos remain local and are not committed. The saved adapter history does not include training sequence names, so the two-sequence provenance below comes from experiment notes rather than the JSON artifact.

## HSI-VIS adapter training

- Sensor: VIS, 16 spectral channels.
- Training data: two complete HSI-VIS sequences; names were not retained in `training_history.json`.
- Valid adjacent frame pairs per epoch: 1,428; batch size: 1; 5 epochs; 1,428 optimizer updates per epoch.
- Trainable parameters: 538,056 of 93,896,217 total (0.573%); ViPT weights are frozen.
- Mean train loss by epoch: 0.21862, 0.15469, 0.13451, 0.12110, 0.11305.
- No validation loop, cross-validation, best-epoch selection, or held-out split manifest is included.

## Held-out HSI-VIS sequence: automobile4

`automobile4` (201 frames) was run with and without trained adapters on CPU. The experiment notes say this sequence was not among the two training sequences.

| Metric | Untrained adapter | Trained adapter |
|---|---:|---:|
| AUC | 0.03771 | 0.07025 |
| DP@20 | 0.03483 | 0.06965 |
| Mean IoU | 0.03354 | 0.06681 |
| Mean center error | 215.60 px | 155.61 px |
| Tracking speed | 3.29 FPS | 3.18 FPS |

Metrics improve, but absolute accuracy remains low and the tracker can drift onto a distractor. This is one sequence, not a benchmark-wide result.

## RGB/false-color ViPT smoke test

The `ball` run duplicates ordinary RGB into ViPT's two three-channel inputs; it is not HSI inference. Recorded metrics are AUC 0.68963 and DP@20 0.9552 over 625 frames. `doll3` is a 370-frame initialization-only validation run without full ground truth, so it has no accuracy metrics.

## Universal multi-sensor model (VIS + NIR + RedNIR)

Only runs that were actually performed and measured are listed. Figures: `python scripts/cnn-adapter/plot_universal_results.py` (reads `outputs/train_universal/universal_run/training_history.json` and `val_eval/metrics.json`).

### EDA-derived data parameters

EDA of raw HSI cubes (`results/eda/`) found saturated `65535` pixels. They are excluded, and inputs are scaled by the `p99.5` of the non-saturated values. Targets are small, and the median crop side hits the 320 px cap. Motion speed differs by sensor. `results/eda/recommended_params.json`:

| Sensor | Channels | `max_frame_gap` | `frame_stride` |
|---|---:|---:|---:|
| VIS | 16 | 23 | 4 |
| NIR | 25 | 11 | 2 |
| RedNIR | 15 | 22 | 6 |

### Training subset

Raw archives are large and Google Drive enforces download quotas, so the subset samples 4-frame windows per video spaced by `frame_stride`. The budget is 4 GB per sensor (`results/subset/plan_report.md`). Planned training data:
- VIS: 163 videos, 1,268 frames.
- NIR: 92 videos, 508 frames.
- RedNIR: 55 videos, 1,160 frames.

That is 2–5% of each video's frames on average. Validation uses the first 60 frames of 47 videos (VIS 23, NIR 14, RedNIR 10). Few frames per video is the main data bottleneck.

### Training setup

- Training ran one shared model for all three sensors. ViPT is frozen; only the spectral projector and CNN prompt adapter train. No per-sensor models were trained, so there is no universal vs. per-sensor ablation.
- Loss is $2\,\mathcal{L}_{\text{GIoU}} + 5\,\mathcal{L}_{1} + 1\,\mathcal{L}_{\text{focal}}$, so the score map receives gradients.
- Prompt heads on all 12 ViT layers are zero-initialized.
- Center/scale jitter is 3.0/0.25, with scale 0.3 for NIR.
- Batches are grouped by sensor and balanced across sensors.
- Frame pairs are limited by the EDA `max_frame_gap`.
- 15 epochs × 357 steps, batch 8, AdamW lr 1e-4. `best.pt` is the epoch with the best overall validation AUC.

### Results

`best.pt` (epoch 9) on the validation clips:

| Sensor | Frames | AUC | DP@20 | Mean IoU |
|---|---:|---:|---:|---:|
| VIS | 1,380 | 0.8051 | 0.9543 | 0.8050 |
| NIR | 840 | 0.7688 | 0.9405 | 0.7685 |
| RedNIR | 584 | 0.8304 | 0.9366 | 0.8301 |
| Overall | 2,804 | 0.7995 | 0.9465 | 0.7993 |

- Mean train loss: 0.8829 (epoch 1) → 0.5840 (epoch 15).
- Overall AUC at epoch 15 is 0.7842. Choosing epoch 9 gives +0.0153 overall AUC and +0.0408 NIR AUC (0.7688 vs 0.7280).

![Universal model training curves](../photos_for_readme/universal_training_curves.png)

![Universal model per-sensor metrics](../photos_for_readme/universal_per_sensor_metrics.png)

### Limitations

1. Validation clips are 60 frames from the start of each video, while competition videos have 92–764 frames (median 306). Sparse 4-frame training windows do not teach recovery from drift, so quality on full videos is expected to be lower.
2. Unseen objects, scenes, and occlusions also lower quality outside the internal validation.

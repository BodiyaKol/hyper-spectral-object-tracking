# HOT2026 HSI subset plan

Budget 4.0 GB per sensor; train windows of 4 frames spaced `frame_stride` apart, first window at frame 0; val: first 60 frames; test excluded. Sizes are estimated as frames x archive bytes / frame.

## CHECKS

- PASS: VIS within budget: 4.00 of 4.00 GB
- PASS: VIS every train video has >= 1 window
- PASS: VIS every val video has min(val_frames, n_frames) frames
- PASS: VIS test videos not included
- PASS: VIS window span 12 <= max_frame_gap 23
- PASS: NIR within budget: 4.00 of 4.00 GB
- PASS: NIR every train video has >= 1 window
- PASS: NIR every val video has min(val_frames, n_frames) frames
- PASS: NIR test videos not included
- PASS: NIR window span 6 <= max_frame_gap 11
- PASS: RedNIR within budget: 4.00 of 4.00 GB
- PASS: RedNIR every train video has >= 1 window
- PASS: RedNIR every val video has min(val_frames, n_frames) frames
- PASS: RedNIR test videos not included
- PASS: RedNIR window span 18 <= max_frame_gap 22

## Per sensor and split

`frame_fraction`: mean share of a video's frames kept; `span_coverage`: mean share of the video between the first and last kept frame; `gap_*`: real frame gaps inside windows.

| sensor | split | videos | frames | gb | frames_min | frames_median | frames_max | frame_fraction | span_coverage | windows_median | gap_min | gap_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VIS | train | 163 | 1268 | 1.895 | 4 | 8 | 12 | 0.02235 | 0.9343 | 2 | 4 | 4 |
| VIS | val | 23 | 1380 | 2.105 | 60 | 60 | 60 | 0.1863 | 0.1863 | 1 | 1 | 1 |
| NIR | train | 92 | 508 | 1.502 | 4 | 4 | 8 | 0.02896 | 0.4108 | 1 | 2 | 2 |
| NIR | val | 14 | 840 | 2.497 | 60 | 60 | 60 | 0.4203 | 0.4203 | 1 | 1 | 1 |
| RedNIR | train | 55 | 1160 | 2.585 | 20 | 20 | 28 | 0.05116 | 0.9998 | 5 | 6 | 6 |
| RedNIR | val | 10 | 600 | 1.414 | 60 | 60 | 60 | 0.1955 | 0.1955 | 1 | 1 | 1 |

## Sensor settings

| sensor | stride | window_span | max_frame_gap | estimated_gb |
|---|---|---|---|---|
| VIS | 4 | 12 | 23 | 4 |
| NIR | 2 | 6 | 11 | 3.999 |
| RedNIR | 6 | 18 | 22 | 3.999 |

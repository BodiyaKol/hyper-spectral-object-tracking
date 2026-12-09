# HOT2026 HSI subset plan

Budget 16.0 GB per sensor; train windows of 4 frames spaced `frame_stride` apart, first window at frame 0; val: first 100 frames; test excluded. Sizes are estimated as frames x archive bytes / frame.

## CHECKS

- PASS: VIS within budget: 16.00 of 16.00 GB
- PASS: VIS every train video has >= 1 window
- PASS: VIS every val video has min(val_frames, n_frames) frames
- PASS: VIS test videos not included
- PASS: VIS window span 12 <= max_frame_gap 23
- PASS: NIR within budget: 16.00 of 16.00 GB
- PASS: NIR every train video has >= 1 window
- PASS: NIR every val video has min(val_frames, n_frames) frames
- PASS: NIR test videos not included
- PASS: NIR window span 6 <= max_frame_gap 11
- PASS: RedNIR within budget: 13.74 of 16.00 GB
- PASS: RedNIR every train video has >= 1 window
- PASS: RedNIR every val video has min(val_frames, n_frames) frames
- PASS: RedNIR test videos not included
- PASS: RedNIR window span 18 <= max_frame_gap 22

## Per sensor and split

`frame_fraction`: mean share of a video's frames kept; `span_coverage`: mean share of the video between the first and last kept frame; `gap_*`: real frame gaps inside windows.

| sensor | split | videos | frames | gb | frames_min | frames_median | frames_max | frame_fraction | span_coverage | windows_median | gap_min | gap_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VIS | train | 163 | 8180 | 12.49 | 16 | 52 | 56 | 0.1372 | 0.9999 | 13 | 4 | 4 |
| VIS | val | 23 | 2300 | 3.508 | 100 | 100 | 100 | 0.3104 | 0.3104 | 1 | 1 | 1 |
| NIR | train | 92 | 3956 | 12.14 | 40 | 44 | 44 | 0.2471 | 1 | 11 | 2 | 2 |
| NIR | val | 14 | 1303 | 3.854 | 63 | 100 | 100 | 0.603 | 0.603 | 1 | 1 | 1 |
| RedNIR | train | 55 | 5132 | 11.39 | 52 | 84 | 184 | 0.2042 | 0.9998 | 21 | 6 | 6 |
| RedNIR | val | 10 | 1000 | 2.357 | 100 | 100 | 100 | 0.3259 | 0.3259 | 1 | 1 | 1 |

## Sensor settings

| sensor | stride | window_span | max_frame_gap | estimated_gb |
|---|---|---|---|---|
| VIS | 4 | 12 | 23 | 16 |
| NIR | 2 | 6 | 11 | 16 |
| RedNIR | 6 | 18 | 22 | 13.74 |

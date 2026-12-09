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
- PASS: NIR window span 9 <= max_frame_gap 16
- PASS: RedNIR within budget: 12.88 of 16.00 GB
- PASS: RedNIR every train video has >= 1 window
- PASS: RedNIR every val video has min(val_frames, n_frames) frames
- PASS: RedNIR test videos not included
- PASS: RedNIR window span 18 <= max_frame_gap 22

## Per sensor and split

`frame_fraction`: mean share of a video's frames kept; `span_coverage`: mean share of the video between the first and last kept frame; `gap_*`: real frame gaps inside windows.

| sensor | split | videos | frames | gb | frames_min | frames_median | frames_max | frame_fraction | span_coverage | windows_median | gap_min | gap_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VIS | train | 158 | 8096 | 12.76 | 16 | 52 | 56 | 0.1349 | 0.9999 | 13 | 4 | 4 |
| VIS | val | 25 | 2500 | 3.244 | 100 | 100 | 100 | 0.3158 | 0.3158 | 1 | 1 | 1 |
| NIR | train | 73 | 3836 | 12.31 | 32 | 56 | 60 | 0.3353 | 1 | 14 | 3 | 3 |
| NIR | val | 12 | 1116 | 3.69 | 63 | 100 | 100 | 0.7182 | 0.7182 | 1 | 1 | 1 |
| RedNIR | train | 56 | 5016 | 11.32 | 52 | 84 | 160 | 0.2041 | 0.9998 | 21 | 6 | 6 |
| RedNIR | val | 8 | 800 | 1.557 | 100 | 100 | 100 | 0.2738 | 0.2738 | 1 | 1 | 1 |

## Sensor settings

| sensor | stride | window_span | max_frame_gap | estimated_gb |
|---|---|---|---|---|
| VIS | 4 | 12 | 23 | 16 |
| NIR | 3 | 9 | 16 | 16 |
| RedNIR | 6 | 18 | 22 | 12.88 |

# HOT2026 data inventory

`scripts/data_inventory/inventory_hot2026.py` describes the HOT2026 dataset: how many videos each split and sensor has, frame format, and bounding-box statistics. It works from the Google Drive folder through [rclone](https://rclone.org), or from a local copy.

Source folder: <https://drive.google.com/drive/folders/1heJqpBgq42GpbH8y5TFF5IreE5lceqiW> (folder ID `1heJqpBgq42GpbH8y5TFF5IreE5lceqiW`, the default for `--root-folder-id`).

**Why not inspect everything remotely.** HSI archives are 1–1.5 GB each (≈386 GB of HSI zips). Remote inspection reads only a few MB per archive, but every read is a separate rclone call. A trial run took about 9 minutes per archive, so the full HSI set would take about 10 hours. The false-color archives should carry the same boxes and frame count (the summary checks this per sequence) and are far smaller. The recommended path is therefore:

1. `list`: Drive metadata, a few minutes.
2. `download`: copy only the false-color folders.
3. `inspect --local-root`: GT and bbox statistics from the local copy, fast.
4. `inspect --per-sensor 2 --decode-frame`: a few HSI archives remotely, to check HSI frame size, bit depth and the real value range (`effective_bits`).
5. `inspect --only-missing-gt`: remote HSI reads only for sequences that still have no GT (e.g. the ~185 VIS videos without a false-color twin).
6. `summary`: merges HSI and false-color rows per sequence, applies update versions and readme origins.

Remote reads use one long-running `rclone serve http` process by default (`--backend http`). The old `--backend cat` starts a new rclone process for every read; that is what made the trial run slow.

## 1. Install and configure rclone

Install rclone (Linux/macOS):

```bash
sudo -v ; curl https://rclone.org/install.sh | sudo bash
# or: conda install -c conda-forge rclone   /   brew install rclone
rclone version
```

Create a read-only Google Drive remote named `gdrive`:

```bash
rclone config
```

1. `n` (new remote), name: `gdrive`.
2. Storage: `drive` (Google Drive).
3. `client_id` / `client_secret`: leave empty, or use your own Google Cloud OAuth client to avoid shared-quota rate limits.
4. Scope: `drive.readonly` (option 2). The scripts never write to Drive.
5. `service_account_file`: empty. Advanced config: `n`. Auto config: `y` (a browser opens for Google sign-in; on a headless machine answer `n` and follow the `rclone authorize` instructions).
6. Shared Drive (team drive): `n`. Confirm with `y`.

The account you sign in with must be able to open the HOT2026 folder link. Check access:

```bash
rclone lsf --drive-root-folder-id 1heJqpBgq42GpbH8y5TFF5IreE5lceqiW gdrive:
# expected: ranking/ training/ validation/
```

The script always passes `--drive-root-folder-id`, so remote paths are relative to the HOT2026 folder. It does not use `--drive-shared-with-me`.

## 2. Commands

Run from the repository root in the main project environment (`pip install -r requirements.txt`). Every command accepts `--remote` (default `gdrive`), `--root-folder-id` and `--out-dir` (default `results/inventory`). These global options go before the subcommand.

### Recommended workflow

```bash
# 1. Metadata only (names, sizes, dates); a few minutes, no file content.
python scripts/data_inventory/inventory_hot2026.py list

# 2. See what would be copied and how big it is, then copy it.
python scripts/data_inventory/inventory_hot2026.py download --dry-run
python scripts/data_inventory/inventory_hot2026.py download

# 3. Inspect the local copy (no rclone; false-color videos are included automatically).
python scripts/data_inventory/inventory_hot2026.py inspect --local-root data/raw/HOT2026 --workers 8

# 4. HSI format check: first 2 HSI archives per split/sensor folder, remotely.
python scripts/data_inventory/inventory_hot2026.py inspect --per-sensor 2 --decode-frame

# 5. GT for sequences that still have none (HSI only, update versions first).
python scripts/data_inventory/inventory_hot2026.py inspect --only-missing-gt --workers 8

# 6. Aggregate (also reads readme.txt origins from the local copy).
python scripts/data_inventory/inventory_hot2026.py summary --local-root data/raw/HOT2026
```

### `download`

A thin wrapper over `rclone copy gdrive:<folder> <dest>/<folder> --drive-root-folder-id <ID> --transfers 16 --checkers 16 -P`, run once per sensor folder. The folders come from `listing.json` (running `list` first if needed), not from hard-coded names, so the local tree mirrors Drive.

| Option | Default | Meaning |
|---|---|---|
| `--splits` | `training,update` | splits to copy (`validation` and `ranking` must be asked for) |
| `--sensors` | `VIS,NIR,RedNIR` | sensors to copy |
| `--false-color-only` / `--no-false-color-only` | on | copy only `*-FalseColor` folders; the `--no-` form also copies the large HSI folders |
| `--dest` | `data/raw/HOT2026` | local root (ignored by Git) |
| `--transfers`, `--checkers` | 16, 16 | rclone parallelism |
| `--dry-run` | off | print the plan (videos and GB per folder) and the rclone commands only |

rclone skips files that are already copied and unchanged, so an interrupted download is resumed by running the same command again. Check free disk space against the `--dry-run` total first.

### `inspect`

| Option | Meaning |
|---|---|
| `--local-root PATH` | read zips and unpacked video folders under `PATH` instead of Drive. Paths are taken relative to `PATH`, so a `download` copy gets the same keys as the Drive listing. False-color videos are included automatically. |
| `--per-sensor N` | only the first N videos (by path) of each split/sensor folder. A rerun with the same N inspects nothing new. |
| `--splits`, `--sensors` | filters (default: training, update, validation; all sensors) |
| `--include-false-color` | also inspect false-color videos remotely |
| `--limit N` | inspect at most N videos in this run |
| `--workers` | parallel videos (default 8) |
| `--decode-frame` (alias `--sample-values`) | fully decode each first HSI frame: `value_min`, `value_max`, `value_p99`, `effective_bits`. Skipped for false color; remotely costs one full frame per video. |
| `--only-missing-gt` | only HSI videos of effective sequences (update wins over training) that have no GT yet from the HSI or the false-color video |
| `--backend http\|cat` | `http` (default): one `rclone serve http` process on `127.0.0.1`, HTTP Range requests with kept-alive connections, stopped at the end. `cat`: one `rclone cat` process per read (slow; fallback). |

Each finished video is appended to `inventory.csv` at once. A rerun skips videos already recorded without an error and retries the failed ones, so an interrupted run can simply be restarted. An `inventory.csv` written by an older version is upgraded to the current columns automatically.

Dangling Drive shortcuts (e.g. `training/HSI-RedNIR/backpack3.zip`; the working copy is in `update/`) are listed by rclone as files with unknown size. When a read fails with 404, "shortcut" or "object not found", the video is marked `broken=True` with no `error`. It is not retried and does not count as a failed run.

Remote reads fetch the last 1 MB of each zip in one request (end record and central directory), then 1 MB blocks as needed. A zip should then need only a few rclone calls instead of one per 256 KB. The per-video `rclone_calls` and `bytes_read` are printed and stored.

A video is either a `.zip` archive or an unpacked folder that directly holds frame images. On Drive, `validation/HSI-NIR` and `validation/HSI-RedNIR` are unpacked folders. Locally, a folder also needs a bbox file to count. An unpacked folder with the same name as a zip in the same sensor folder is treated as a duplicate and skipped.

rclone calls have timeouts and up to 3 attempts with exponential backoff. If you see Drive `rateLimitExceeded` errors, lower `--workers` or configure your own OAuth client ID.

## 3. Outputs (`results/inventory/`)

| File | Content | In Git |
|---|---|---|
| `listing.json` | raw `rclone lsjson` entries: `Path`, `Size`, `ModTime` | no |
| `listing.csv` | parsed listing, one row per video or other file | yes |
| `inventory.csv` | one row per inspected video (fields below) | no |
| `gt/<split>/<sensor_folder>/<sequence>.txt` | raw bbox file of each video | no |
| `sequences.csv` | one row per (split, sensor, sequence), HSI and false color merged | no |
| `summary.json` | aggregates (below) | yes |

Dataset content (frames, boxes) stays out of Git under the challenge's distribution terms.

### Listing fields

| Field | Meaning |
|---|---|
| `kind` | `zip` (archive), `folder` (unpacked video folder) or `file` (anything else) |
| `split` | `training`, `update` (any path containing an `update` folder), `validation`, `ranking`, or `other` |
| `sensor_folder` | nearest folder whose name mentions VIS/NIR/RedNIR, e.g. `HSI-VIS-FalseColor` |
| `sensor` | `VIS`, `NIR` or `RedNIR` (case-insensitive; RedNIR is checked before NIR) |
| `is_false_color` | the sensor folder name contains `FalseColor` |
| `sequence` | zip name without `.zip`, or the video folder's name; empty for other files |
| `remote_path` | path relative to the HOT2026 root (or to `--local-root`) |
| `archive_bytes`, `mod_time` | size (sum of files for a folder) and modification time |
| `is_zip` | `kind == zip` |

### Inspection fields

| Field | Meaning |
|---|---|
| `source` | `remote` (Drive) or `local` (`--local-root`) |
| `inspected` | the row comes from an inspection, not only the listing |
| `broken` | the remote file is a dangling shortcut / missing (see above) |
| `rclone_calls`, `bytes_read` | remote reads made for this video (empty for local) |
| `n_frames` | image files (`.png/.jpg/.jpeg/.tif/.tiff/.bmp`) in the frame folder |
| `frame_ext` | most common frame extension |
| `inner_prefix` | folder inside the zip or video folder holding the most frames (`""` = archive root) |
| `has_groundtruth` / `has_init_rect` | `groundtruth_rect.txt` (all frames) / `init_rect.txt` (first frame) present |
| `frame_width`, `frame_height` | first-frame size in pixels (the raw mosaic for HSI) |
| `frame_mode` | PIL mode of the first frame (`L`, `I;16`, `RGB`, ...) |
| `frame_bit_depth` | bits per sample; read from the PNG header for PNG files, otherwise from the PIL mode |
| `value_min`, `value_max`, `value_p99` | first-frame minimum, maximum and 99th percentile (only with `--decode-frame`, HSI only) |
| `effective_bits` | `ceil(log2(value_max + 1))`: bits really used, e.g. 10 for a 10-bit sensor stored in a 16-bit PNG |
| `cube_width`, `cube_height` | frame size in bbox coordinates: mosaic size / block size (4 for VIS/RedNIR, 5 for NIR) for HSI; frame size for false color |
| `gt_sha1` | SHA-1 of the raw bbox file, used to detect GT changes in `update` |
| `error` | problems found (missing frames or bbox file, unparsable line, unreadable frame, bad zip); empty if none |

A 16-bit `frame_bit_depth` with a small `value_max` means a lower bit depth stored in a 16-bit PNG. In that case dividing by 255 or 65535 gives the wrong input scale; see `--input-scale auto` in `scripts/cnn-adapter/README.md`.

### Bounding-box statistics

Computed from the archive's bbox file in cube coordinates. Invalid boxes (`w <= 0`, `h <= 0` or NaN, e.g. the target is out of view) are counted and excluded from everything else.

| Field | Meaning |
|---|---|
| `n_gt`, `n_invalid` | number of boxes / invalid boxes |
| `n_out_of_frame` | valid boxes reaching more than 1 px outside `cube_width × cube_height`; non-zero values suggest boxes are not in cube coordinates |
| `mean_w`, `mean_h`, `median_w`, `median_h` | box size in pixels |
| `area_ratio_median/min/max` | box area / frame area |
| `aspect_median` | median `w / h` |
| `shift_px_gap{1,10,50}_{median,p90}` | center shift in pixels between frames 1, 10 and 50 apart (both boxes valid) |
| `shift_rel_gap{…}_{median,p90}` | the same shift in units of the earlier box's `sqrt(w·h)`. ViPT's search crop is 4 such units wide, so values near 2 mean the target leaves the crop. |
| `scale_gap{…}_{median,p90}` | size change `max(r, 1/r)` for `r = sqrt(w₂h₂ / w₁h₁)` |

These statistics are what `--center-jitter`, `--scale-jitter` and `--max-frame-gap` of the adapter training should be checked against.

### `summary.json` and `sequences.csv`

| Key | Meaning |
|---|---|
| `groups` | per `split/sensor_folder`: `videos` (`zips` + `folders`), `inspected`, `errors`, `frames` (known from inspection, or from the listing for unpacked folders), `gb`, videos with GT / init rect, `bit_depths` and `frame_sizes` counts |
| `update` | each update video with `status` = `replaces` (training has the same sensor folder and name) or `new`, plus `gt_changed` (bbox SHA-1 differs; `null` if either side was not inspected) and both frame counts |
| `gt_source_counts` | how many sequences got GT and bbox statistics from `hsi`, from `false_color`, or from neither (`None`) |
| `frame_count_mismatches` | sequences whose HSI and false-color frame counts are both known and differ |
| `cross_sensor_scenes` | sequence names that appear for more than one sensor, with `same_n_frames` (`null` until all are known) |
| `scene_groups` | sequences grouped by name without trailing digits (`automobile1..4 → automobile`), largest first, with their sensors and splits. Use this to keep a scene's videos in one fold when splitting train/validation. |
| `superseded` | training sequences replaced by an update version of the same sensor and name |
| `origin_counts` | effective training/update sequences per origin (see below) |
| `origin_fuzzy_matches` | sequences whose origin came from a near-identical readme name (typos), for checking |
| `broken` | dangling shortcuts found during inspection |
| `extra_files` | files that are neither videos nor inside video folders, e.g. an annotation CSV |

`sequences.csv` (also returned as `sequences` by the summary function, but left out of `summary.json` to keep it small) has one row per `(split, sensor, sequence)`. It joins the HSI video and its false-color twin. `gt_source` is `hsi` when the HSI video was inspected, otherwise `false_color`. The GT fields and all bounding-box statistics come from that source. `n_frames_hsi`, `n_frames_false_color` and `frames_match` compare the two.

Further `sequences.csv` columns:

| Column | Meaning |
|---|---|
| `version` | the sequence's own split (`training`, `update`, `validation`, ...) |
| `effective_version` | `update` when an update version exists for this sensor and name (for both the training and the update row), otherwise the split |
| `is_effective` | False for a training sequence superseded by its update version. Use only effective rows; GT then comes from the update version. |
| `origin` | `whispers2023_train`, `whispers2023_val`, `whispers2024` (listed in the sensor's `readme.txt`), `hot2026` (not listed), `unknown` (the sensor has no readme, e.g. VIS), empty for validation/ranking |

### Origins from `readme.txt`

Some sensor folders contain a `readme.txt` that lists which videos come from the WHISPERS 2023 challenge (Training / Validation subsections) and WHISPERS 2024. `list` saves every readme to `results/inventory/readme/<same path>`, and `summary --local-root` also reads them from a local copy. A false-color folder's readme is used for its sensor, otherwise the HSI folder's readme. Names are matched case-insensitively. When there is no exact match, the closest readme name with the same trailing number is used if its `difflib` ratio is at least 0.85; this catches typos like `basketaball3`. Such matches are listed in `origin_fuzzy_matches`. Use `origin` to stratify train/validation/test splits; the former WHISPERS 2023 validation videos are a natural held-out candidate.

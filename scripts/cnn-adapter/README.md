# CNN Adapter Experiments

These scripts patch the ignored upstream ViPT checkout for CPU + external HSI prompts, train the spectral projector/CNN prompt adapter, and run HSI inference.

## One-time setup

Run from the project root with the dedicated Python 3.7 `vipt` Conda environment active:

```bash
python scripts/cnn-adapter/patch_vipt_hsi.py
```

The patcher first applies CPU compatibility fixes, then adds `external_prompts` to the ViPT forward path. In HSI mode the projected 3-channel template/search go through the RGB patch embedding; a prompt tensor is added before every transformer block. Candidate elimination is disabled for this mode to preserve prompt/token alignment. The patcher is idempotent. The base checkpoint is expected at `third_party/ViPT/models/ViPT_deep_rgbt.pth`.

## CPU and Colab GPU

Both training and inference accept `--device auto|cpu|cuda`; `auto` selects CUDA when `torch.cuda.is_available()` is true, otherwise CPU. The local `requirements-vipt-cpu.txt` installs CPU-only Torch and must **not** be used in a GPU Colab runtime.

In Colab, first select **Runtime → Change runtime type → GPU**, clone this project and ViPT, mount Drive, then install the other dependencies without replacing Colab's Torch:

```bash
!pip install -r requirements-vipt-colab.txt
!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
!python scripts/cnn-adapter/patch_vipt_hsi.py
```

The GPU check must print `True` before training. Keep the dataset on mounted Drive or copy a working subset into `/content`; set `--data` to a folder containing sequence subfolders with HSI mosaics and `groundtruth_rect.txt`. Put the ViPT checkpoint at `third_party/ViPT/models/ViPT_deep_rgbt.pth`.

Example Colab smoke training (change `--data` to the actual Drive folder):

```bash
!python scripts/cnn-adapter/train_hsi_adapters.py \
  --data /content/drive/MyDrive/HOT2026/train/VIS \
  --sensor VIS --epochs 1 --max-steps 10 --device auto \
  --output-dir /content/drive/MyDrive/hsi-results/automobile4_VIS/training_smoke
```

The training CLI and model automatically move tensors and weights to the selected device. CUDA execution is supported by the current code path, but has not yet been validated on an actual Colab GPU; the upstream ViPT code and its older `timm` dependency may need compatibility fixes in Colab's current runtime. The 10-step example verifies execution only, not tracking quality.

## Training

Each sequence folder must contain HSI mosaic frames and `groundtruth_rect.txt` with one `x y width height` box per frame. Start with a one-step pipeline check:

```bash
python scripts/cnn-adapter/train_hsi_adapters.py \
  --data data/automobile4 \
  --sensor VIS \
  --epochs 1 \
  --max-steps 1 \
  --output-dir results/full-model/automobile4_VIS/training_smoke
```

This performs only one optimizer step; it does **not** train a useful tracker. For an actual experiment, remove `--max-steps 1`, choose a suitable `--epochs` value, and train on the training split. Adapter weights and `training_history.json` are saved to the output directory. Defaults use batch size 1, learning rate `1e-4` and `--input-scale auto`. The auto scale is the 99.5th percentile of raw mosaic values in the training frames. HOT2026 PNGs are 16-bit containers whose values are far below 65535, so a fixed `255` is wrong for some sensors. The scale is saved in the adapter checkpoint and reused at inference. CPU is intended for smoke tests; full training will be very slow.

Training pairs a labeled template frame with a labeled search frame up to `--max-frame-gap` frames later (default 1). As in ViPT, the search crop is centered on a jittered copy of the search box (`--center-jitter 3`, `--scale-jitter 0.25`), so the target is not always in the middle of the crop. Set both to `0` to center the crop on the template box instead.

The tracker backbone and prediction head stay frozen; only projector and prompt-adapter parameters are optimized. The loss matches ViPT: `2·GIoU + 5·L1` on the box plus `1·focal` on the center score map (`--giou-weight`, `--l1-weight`, `--focal-weight`). The focal term is required: the head picks the box cell by `argmax` over the score map, so box losses alone never teach the model where the target is.

Prompt heads are zero-initialized, so before training the model is exactly frozen ViPT on the initial band projection. The adapter can only add to that starting point. The adapter emits 12 prompt maps of `B×N×768` for ViT-Base, one before each transformer block.

## Universal multi-sensor model

`train_universal.py` trains one projector/adapter model across the supplied VIS, NIR and RedNIR sequence roots. Batches contain one sensor at a time; each video's first mosaic supplies its p99.5 input scale, excluding saturated 65535 values. If a sensor root contains both `train/` and `val/`, these splits are discovered automatically. Explicit `--val-vis-dir`, `--val-nir-dir` and `--val-rednir-dir` override validation discovery.

```bash
python scripts/cnn-adapter/train_universal.py \
  --vis-dir /data/vis --nir-dir /data/nir --rednir-dir /data/rednir \
  --base-checkpoint third_party/ViPT/models/ViPT_deep_rgbt.pth \
  --epochs 5 --batch-size 1 --max-hours 8 --device auto \
  --output-dir results/universal
```

`latest.pt` contains adapter and optimizer state for `--resume`; `best.pt` is selected by validation AUC, or training loss when no validation split is provided. Validation runs after complete epochs, so `best.pt` is not available until the first validation has completed. `--max-steps` is a total step limit, including steps restored by `--resume`.

```bash
python scripts/cnn-adapter/predict_universal.py \
  --checkpoint results/universal/best.pt \
  --base-checkpoint third_party/ViPT/models/ViPT_deep_rgbt.pth \
  --vis-dir /data/vis/val --sample-submission data/sample_submission.csv \
  --allow-partial --output-dir results/universal-predictions
```

Prediction accepts GT or initialization rectangles. Labeled sequences produce per-sensor and overall metrics; a partial submission is for local checks only. Point each sensor option at HSI mosaic data for that sensor.

## Inference

Run with the saved adapter checkpoint. For labeled test data, the first GT box initializes tracking; later boxes are only used for metrics:

```bash
python scripts/cnn-adapter/run_hsi_vipt.py \
  --data data/automobile4 \
  --sensor VIS \
  --test-data \
  --adapter-checkpoint results/full-model/automobile4_VIS/training_smoke/adapter_latest.pth \
  --output-dir results/full-model/automobile4_VIS/test_smoke
```

By default, training saves to `results/full-model/<sequence>_<sensor>/training/`; inference saves to `results/full-model/<sequence>_<sensor>/<mode>/`. Outputs include `tracking.mp4`, `predictions.csv`, `metrics.json`, and test-mode plots. `--allow-untrained` runs without adapter weights. With zero-initialized prompts this is the no-adapter baseline (frozen ViPT on the initial pseudo-RGB projection). Baseline numbers recorded before this change came from random prompt heads and should be recomputed. Generated full-model artifacts are ignored by Git.

## Current limitation

Upstream ViPT is pretrained for RGB plus a second 3-channel modality. The HSI path is an experimental adaptation: the cube is projected to pseudo-RGB and CNN-generated prompts are injected into the frozen transformer. There is no official upstream HSI checkpoint. Until the adapters are trained and validated, predictions are not meaningful HSI results. CPU training is only suitable for tiny smoke tests.
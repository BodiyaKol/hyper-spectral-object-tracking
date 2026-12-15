# Model Checkpoints

- `universal/universal_adapters_best.pt` (2.1 MB, in Git): spectral projectors and CNN prompt adapter of the universal VIS + NIR + RedNIR model, epoch 9 (`best.pt` of the Kaggle run `hot2026-train-universal`, overall validation AUC 0.7995). Only adapter weights; no optimizer state.
- `hsi_adapters/` (local, ignored): the early VIS-only adapter run from before the midterm.

The frozen ViPT backbone and head come from the upstream RGB-T checkpoint `third_party/ViPT/models/ViPT_deep_rgbt.pth` (download it as described in the root README). It is not an HSI-trained checkpoint; review the upstream license before redistributing it.

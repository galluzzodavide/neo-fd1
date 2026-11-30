<<<<<<< HEAD
# tinygfm

Knowledge-distillation scaffold for *Tiny Multi-Task CNN for On-Board EO AI*  
(MSc thesis — Davide Galluzzo, 2026)

## Research question

At equal model size (≤ 100 KB INT8), under which conditions does a student distilled
from a Geospatial Foundation Model (GFM) outperform the same student trained
conventionally? Conditions varied: student size, label fraction, task, spectral bands.

## Hardware target

STM32 Nucleo-L476RG — Arm Cortex-M4F, 80 MHz, 128 KB SRAM, ~100 KB flash for weights.

## Install

```bash
pip install -r requirements.txt
```

PyTorch is required for training; numpy + pyyaml suffice for config and seeding tests.

## Run an experiment

```bash
cd code/
python3 -m tinygfm.train.run --config configs/default.yaml
```

## Run tests

```bash
python3 -m pytest tests/ -q
```

All tests use synthetic data only — no real dataset download required.

## Package layout

```
tinygfm/
  config.py          # YAML → validated dataclasses
  utils/
    seed.py          # deterministic seeding (random, numpy, torch)
    logging.py       # structured logger → stdout + file
  data/              # synthetic generator + optional real-data adapters
  models/            # student CNN architectures (tiny / micro / nano)
  distill/           # KD losses: feature_mse, feature_cosine, logit_kl
  train/             # training loop
  eval/              # accuracy, F1, IoU, flash/RAM estimator
  deploy/            # INT8 quantization wrapper
configs/
  default.yaml       # reference experiment configuration
tests/               # pytest suite (no network, no real data)
results/             # experiment outputs (gitignored)
scripts/             # helper scripts (sweep, profile MCU)
```
=======
## Documents

- **`Tinygfm.pdf`**: draft of the thesis methodology (6 pages). It defines the scope and the research question, and describes the datasets (SSL4EO-S12, CloudSEN12, Sen1Floods11, THRawS), the conversion from pixel masks and boxes to patch labels, group-level splits and leakage checks, and the evaluation metrics. It also compares the teacher models (Copernicus-FM and Prithvi-EO-2.0) and sets out the distillation objective: cosine vs MSE loss, multi-task fine-tuning, and the size budget with INT8 quantisation. Chapters 4–10 are placeholders still to be written.
- **`code-testing.ipynb`**: a small end-to-end test of the NEO-FD1 pipeline on real data. It loads Sen1Floods11 and CloudSEN12 chips, cuts them into 16×16 patches with patch labels, applies group splits and training-only normalisation, and extracts teacher features with Copernicus-FM. It then distils a tiny CNN student with cosine and MSE losses (Phase 1), fine-tunes two task heads (Phase 2), and compares FP32, INT8 and INT4 quantisation in size and PR-AUC. It is a functional test, not thesis results.
>>>>>>> ba5149551c8b3864392dd5dc6d1c3ee00fc5bfb0

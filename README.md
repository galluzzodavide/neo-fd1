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

<p align="center">
  <img src="assets/banner.jpg" alt="NEO-FD1 — Next Earth Observation Feature Detector 1" width="100%">
  <br><sub>Satellite image: ESA</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Data-Sentinel--2-0b1f3a" alt="Sentinel-2">
  <img src="https://img.shields.io/badge/Model-%E2%89%A4%20100%20KB%20INT8-257de0" alt="≤ 100 KB INT8">
  <img src="https://img.shields.io/badge/Target-STM32%20Cortex--M4F-03234B?logo=stmicroelectronics&logoColor=white" alt="STM32 Cortex-M4F">
  <img src="https://img.shields.io/badge/Status-MSc%20thesis%20in%20progress-f2a600" alt="Status">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#experimental-design">Experiments</a> ·
  <a href="#student-models">Models</a> ·
  <a href="#data">Data</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#documents">Documents</a> ·
  <a href="#pilot-runs">Pilot runs</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

---

<a id="overview"></a>

## Overview

**NEO-FD1** (*Next Earth Observation Feature Detector 1*) is a tiny multi-task CNN for **on-board Earth observation AI**. It learns from a large **geospatial foundation model (GFM)** on the ground and then runs on a microcontroller on board a small satellite, where the whole model must fit in about **100 KB** of memory.

From each 16 × 16 Sentinel-2 patch, NEO-FD1 detects three things that matter for time-critical response:

| | Task | Why on board |
|:-:|---|---|
| ☁️ | **Cloud** | discard cloudy data before downlink |
| 🌊 | **Water / flood** | flag floods within minutes of acquisition |
| 🔥 | **Fire hotspots** | early warning for wildfires and eruptions |

This repository contains the code of the MSc thesis *Tiny Multi-Task CNN for On-Board EO AI* (Politecnico di Milano). The Python package is called `tinygfm`.

> [!NOTE]
> **Research question.** At equal model size (≤ 100 KB INT8), under which conditions does a student distilled from a geospatial foundation model outperform the same student trained conventionally? The conditions we vary are student size, label fraction, task and spectral bands.

---

<a id="pipeline"></a>

## Pipeline

<p align="center">
  <img src="src/pipeline.svg" alt="NEO-FD1 pipeline: feature distillation, multi-task fine-tuning, INT8 quantisation, deployment on STM32" width="100%">
</p>

| Phase | What happens | Labels |
|---|---|:-:|
| **1 · Feature distillation** | A frozen teacher (Copernicus-FM or Prithvi-EO-2.0) extracts one embedding per 16 × 16 patch. The student CNN learns to match it through a projection head. We compare a **cosine** and an **MSE** feature loss. | ✗ |
| **2 · Multi-task fine-tuning** | The distilled encoder gets three lightweight heads (cloud, water, fire), trained with class-weighted losses on the labelled datasets. | ✓ |
| **3 · INT8 quantisation** | Per-channel post-training quantisation with batch-norm folding. The full model file must stay within the on-board budget. | ✗ |
| **Deploy** | The INT8 model runs on an STM32 Nucleo-L476RG and returns one cloud / water / fire label per patch. | — |

---

<a id="experimental-design"></a>

## Experimental design

<p align="center">
  <img src="src/experiments.png" alt="Experimental design: student size, label fraction, task and spectral bands are varied; the distilled student is compared with a baseline of the same size" width="100%">
</p>

Every distilled student is compared with a **baseline of the same architecture**, trained only on labelled data. Both share the same size and the same INT8 budget, so any difference comes from the teacher's knowledge. Splits are made at group level, with leakage checks, so that test areas are never seen during distillation.

---

<a id="student-models"></a>

## Student models

Three student sizes are studied. Sizes below are the **INT8 model file**: weights plus per-channel scales and biases.

| Variant | 13 bands | 3 bands | Fits 100 KB? |
|---|--:|--:|:-:|
| **Tiny** | 13,056 B · 12.8 KB | 11,616 B · 11.3 KB | ✅ |
| **Micro** | 26,240 B · 25.6 KB | 24,800 B · 24.2 KB | ✅ |
| **Nano** | 106,832 B · 104.3 KB | 103,952 B · 101.5 KB | ❌ |

<p align="center">
  <img src="assets/size_budget.png" alt="Bar chart of INT8 model size for Tiny, Micro and Nano with 13 and 3 bands against the 100 KB budget" width="85%">
</p>

> [!IMPORTANT]
> The on-board budget is 100 KB = 102,400 bytes and must also hold the activation buffers. Nano is already over budget before activations are counted, so it is kept as an upper reference rather than a deployable model.

### Hardware target

| | STM32 Nucleo-L476RG |
|---|---|
| CPU | Arm Cortex-M4F, 80 MHz |
| SRAM | 128 KB |
| Weight budget | ~100 KB |
| Numerics | INT8 (CMSIS-NN / TFLite Micro style kernels) |

---

<a id="data"></a>

## Data

| Dataset | Role | Task |
|---|---|---|
| [SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12) | unlabelled pool for Phase 1 distillation | — |
| [CloudSEN12](https://cloudsen12.github.io) | labelled fine-tuning and test | ☁️ cloud |
| [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) | labelled fine-tuning and test | 🌊 water / flood |
| [THRawS](https://arxiv.org/abs/2305.11891) | labelled fine-tuning and test (raw Sentinel-2) | 🔥 fire hotspots |

Pixel masks and bounding boxes are converted to **patch labels** on the 16 × 16 grid (160 m × 160 m at 10 m resolution).

**Teachers** (frozen, never fine-tuned): [Copernicus-FM](https://github.com/zhu-xlab/Copernicus-FM) and [Prithvi-EO-2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0).

---

<a id="quick-start"></a>

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. run an experiment (from the repository root)
python3 -m tinygfm.train.run --config configs/default.yaml

# 3. run the tests
python3 -m pytest tests/ -q
```

PyTorch is required for training. `numpy` and `pyyaml` are enough for the config and seeding tests. All tests use **synthetic data only**, so no dataset download is needed.

### Repository layout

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
assets/              # README images: banner, size-budget chart
src/                 # README figure sources: pipeline, experiments, banner
```

---

<a id="documents"></a>

## Documents

- **`Tinygfm.pdf`** — draft of the thesis methodology (6 pages). It defines the scope and the research question, and describes the datasets (SSL4EO-S12, CloudSEN12, Sen1Floods11, THRawS), the conversion from pixel masks and boxes to patch labels, group-level splits and leakage checks, and the evaluation metrics. It also compares the teacher models (Copernicus-FM and Prithvi-EO-2.0) and sets out the distillation objective: cosine vs MSE loss, multi-task fine-tuning, and the size budget with INT8 quantisation. Chapters 4–10 are placeholders still to be written.
- **`code-testing.ipynb`** — a small end-to-end test of the NEO-FD1 pipeline on real data. It loads Sen1Floods11 and CloudSEN12 chips, cuts them into 16 × 16 patches with patch labels, applies group splits and training-only normalisation, and extracts teacher features with Copernicus-FM. It then distils a tiny CNN student with cosine and MSE losses (Phase 1), fine-tunes two task heads (Phase 2), and compares FP32, INT8 and INT4 quantisation in size and PR-AUC. *It is a functional test, not thesis results.*

---

<a id="pilot-runs"></a>

## Pilot runs

Two pilot runs check that the training pipeline works end to end, from distillation to evaluation, and that it is reproducible across seeds.

| Pilot | Student | Input bands | Task setup | Label fractions | Seeds | Test samples |
|---|---|:-:|---|:-:|:-:|:-:|
| A | Tiny CNN · 11,010 params | 3 | multi-task | 1.0 | 2 | 16 |
| B | Micro CNN · 23,970 params | 4 | single task | 0.1 · 0.5 · 1.0 | 3 | 200 |

Both pilots train without errors and early stopping triggers as expected. Accuracy, macro-F1 and Cohen's κ reach 1.0 in every run because the pilot sets are small, so these numbers validate the pipeline, not the research question. Results comparing distilled and baseline students will be added here.

---

<a id="roadmap"></a>

## Roadmap

- [x] Methodology draft (`Tinygfm.pdf`)
- [x] Package scaffold with synthetic-data test suite
- [x] End-to-end functional test on real data (`code-testing.ipynb`)
- [x] Pilot runs: Tiny multi-task and Micro single-task with three label fractions
- [ ] Phase 1 distillation on the full SSL4EO-S12 pool
- [ ] Label-fraction and spectral-band sweeps
- [ ] Fire-hotspot head on THRawS
- [ ] On-device profiling on the STM32 Nucleo-L476RG
- [ ] Thesis results and write-up

---

<a id="citation"></a>

## Citation

If you use this work, please cite:

```bibtex
@mastersthesis{galluzzo2027neofd1,
  author = {Galluzzo, Davide},
  title  = {Tiny Multi-Task CNN for On-Board EO AI:
            Distilling Geospatial Foundation Models into a 100 KB Student},
  school = {Politecnico di Milano},
  year   = {2027},
  note   = {In preparation}
}
```

## Acknowledgements

MSc thesis in Geoinformatics Engineering at **Politecnico di Milano**, supervised by Prof. Yordanov. NEO-FD1 builds on the open work of the Copernicus-FM and Prithvi-EO-2.0 teams and on the SSL4EO-S12, CloudSEN12, Sen1Floods11 and THRawS datasets.

## Contact

**Davide Galluzzo** — [LinkedIn](https://www.linkedin.com/in/davide-galluzzo-91a0b5205/) · [GitHub](https://github.com/galluzzodavide)
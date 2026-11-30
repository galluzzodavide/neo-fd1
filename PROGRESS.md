# Tinygfm — Progress

Comando canonico per i test: `python3 -m pytest tests/ -q`

## Milestones

- [x] 00-scaffold — package skeleton, config, logging, seed utils, synthetic data generator; 78 tests passano (1 skipped: torch assente)
- [x] 01-data-pipeline — tinygfm/data/: SentinelDataset, SyntheticDataset (label_fraction), download_sentinel CLI; 103 test passano, 4 skipped attesi (rasterio/SENTINEL_ROOT)
- [x] 01-models — student CNN architectures (tiny_cnn, micro_cnn, nano_cnn); param-count check; export to ONNX skeleton
- [x] 02-student-models — SyntheticDataset + TinyCNN/MicroCNN/NanoCNN/MiniCNN verified; 529 passed, 8 skipped (all test_synthetic + test_models)
- [x] 02-teacher — teacher adapter con clara failure message quando il modello non è scaricato; forward hook per feature extraction
- [x] 03-distill — loss functions: feature_mse, feature_cosine, logit_kl, combined; projector MLP
- [x] 04-distill-loop — distill_epoch: feature-level distillation per epoch, mean loss return
- [x] 05-train — training loop (optimizer, scheduler, grad clip, early stopping); checkpoint save/load
- [x] 05-eval — metriche: accuracy, F1-macro, OA, Cohen's kappa; confusion matrix; risultati su val split
- [x] 06-deploy — INT8 post-training quantization helper; flash/RAM budget checker; C-array exporter skeleton
- [x] 07-teacher-cache — `extract_features(teacher, dataset, cache_dir, device)`: forward pass in mini-batch, salva `.npy`, cache-hit evita ricalcolo; 12 nuovi test; 401 test totali passano
- [x] 08-experiments — experiment runner; multi-seed sweep; RQ1–RQ4 ablation grid; 21 test passano (TestStudentFeatureDim + TestRunSingle + TestRunSweep)
- [x] 09-results — aggregazione risultati, plot curva compressione e curva label-fraction; 19 test passano (TestLoadResults + TestSummaryTable + TestPlots); 441 test totali
- [x] 10-ssl-baseline — CA-DSSL baseline (c): EMATeacher, SSLHead, ca_dssl_loss, ssl_distill_epoch; ssl_mode + ema_momentum in DistillConfig; 37 nuovi test passano; 478 test totali
- [x] 11-ssl-runner — integrazione CA-DSSL in runner.py: `run_single` riconosce `ssl_mode="ca_dssl"` e usa `ssl_distill_epoch` saltando il GFM teacher; 7 nuovi test in `TestRunSingleSSL` (all columns, accuracy range, loss finita, loss in [−1,1], no build_teacher, micro_cnn, metadata); 485 test totali
- [x] 12-mini-cnn — `MiniCNN` (≈522 K param, Conv(C→4b)→…→Conv(32b→64b,1×1)→GAP→Linear(64b,K)); aggiunto a `StudentConfig._VALID_ARCHS`, `_ARCH_FEAT_MULT["mini_cnn"]=64`, default `run_sweep`; `TestMiniCNN` (7 test: shape, param count ≈500 K, logits finiti, ONNX skeleton, >NanoCNN, build_student dispatch, non-square input); fixture `any_student` aggiornata a 4 arch; 504 passed, 8 skipped
- [x] 13-domain-metrics — `tinygfm/eval/domain.py`: `maximum_mean_discrepancy` (unbiased U-statistic, rbf/linear kernel), `expected_calibration_error` (bin-weighted gap |acc−conf|), `corruption_accuracy` (clean baseline + N corruttori, torch, skip label=-1); `tests/test_domain.py`: 22 test (8×MMD, 7×ECE, 7×corruption_accuracy); 526 passed, 8 skipped
- [x] 14-baseline-modes — `baseline_mode: str = "distill"` (`"distill"` / `"scratch"` / `"ca_dssl"`) aggiunto a `run_single` e `run_sweep` in `tinygfm/experiments/runner.py`; `"scratch"` salta teacher e distillazione (solo `fit` con CE); `"ca_dssl"` usa EMA SSL; `run_sweep` accetta `baseline_modes: list[str]` e include colonna `baseline_mode` nel CSV; 3 nuovi test in `TestBaselineMode` (scratch no build_teacher, ca_dssl no build_teacher, sweep 3×modes N×3 righe); 529 passed, 8 skipped
- [x] 15-multitask — `MultiTaskStudent` (shared encoder + N task heads), `build_multitask_student`, `multitask_fit` (AdamW, cosine/step, early stopping, checkpoint), `multitask_evaluate` via `_SingleTaskWrapper`; integrazione `task_mode` in `run_single`/`run_sweep`; 38 test in `test_multitask.py` (TestMultiTaskStudent 9, TestBuildMultitaskStudent 4, TestMultitaskFit 9, TestMultitaskEvaluate 5, TestRunSingleMultitask 7, TestRunSweepMultitask 4); 567 passed, 8 skipped
- [x] 16-band-mask — `tinygfm/data/band_mask.py`: `BandMaskDataset` wrapper su qualsiasi dataset (C×H×W, label) che azzera bande SWIR configurabili (default canali 11-12 su 13 Sentinel-2); compatibile con `extract_features`; 20 test in `test_band_mask.py` (TestBandMaskCore 14, TestBandMaskIntegration 3, TestBandMaskExtractFeatures 3); 587 passed, 8 skipped
- [x] 03-teacher-features — milestone consolidato: copre 02-teacher (TeacherAdapter, hook multi-livello), 07-teacher-cache (extract_features + cache .npy), 01-data-pipeline (SyntheticDataset, SentinelDataset, get_dataset), 16-band-mask (BandMaskDataset per RQ3); tutti i deliverable presenti e 587 test passano
- [x] 04-distillation-loss — milestone pipeline end-to-end: `band_mask_channels: Optional[List[int]]` in `DataConfig`; `get_dataset` wrappa automaticamente in `BandMaskDataset` quando non vuoto; `run_single` propaga `band_mask_channels` via `train_data_cfg`/`val_data_cfg`; `run_sweep` accetta `band_mask_channels_list` e scrive colonna `band_mask` nel CSV; `TestGetDatasetBandMask` (6), `TestRunSingleBandMask` (4), `TestRunSweepBandMask` (3), `TestRunSingleLossType` (6) aggiornati; 620 passed, 8 skipped
- [x] 17-band-mask-pipeline — integrazione `BandMaskDataset` nella pipeline sperimentale completa; tutti i deliverable del Focus chiamata 4 presenti e testati; 620 test passano (587→620, +33)
- [x] 05-training-loop — `UnifiedTrainer` dispatcher minimale (mode="supervised"|"distill") in `tinygfm/train/unified.py`; delega a `fit`/`distill_fit` senza duplicare logica; ValueError su kwargs distill mancanti; 24 test in `test_unified_trainer.py` (TestUnifiedTrainerInit 5, TestUnifiedTrainerSupervised 8, TestUnifiedTrainerDistill 7, TestUnifiedTrainerMissingArgs 4); 644 passed, 8 skipped
- [x] 18-rq-analysis — `tinygfm/results/analysis.py`: `rq1_compression_table`, `rq2_label_fraction_table`, `rq3_swir_ablation_table`, `rq4_multitask_table` + `plot_compression_curve` + `plot_label_fraction_curve` con filtri per baseline_mode/band_mask/task_mode; 27 test in `test_analysis.py` (TestRQ1 8, TestRQ2 4, TestRQ3 5, TestRQ4 5, TestAnalysisPlots 5); 671 passed, 8 skipped

### Fatto

Chiamata 6 (2026-10-30) — milestone 18-rq-analysis completato + 05-training-loop spuntato.

- `tinygfm/results/analysis.py` — nuovo file. Contiene 4 funzioni di analisi
  RQ-specifiche + 2 funzioni di plot:
  - `rq1_compression_table(df, baseline_mode)` — aggrega per (arch, lf), filtri
    baseline_mode/band_mask/task_mode, ordinamento arch-order→lf.
  - `rq2_label_fraction_table(df, baseline_mode)` — stessi filtri, ordinamento
    lf→arch per evidenziare effetto supervisione.
  - `rq3_swir_ablation_table(df, baseline_mode)` — aggrega per (arch, band_mask),
    include tutti i valori di band_mask; n_runs = 2 lf × 2 seed = 4 per gruppo.
  - `rq4_multitask_table(df)` — aggrega per (arch, task_mode, lf), filtra
    band_mask=""; aggrega su tutti i seed e baseline_mode.
  - `plot_compression_curve` e `plot_label_fraction_curve` — errorbar PNG/PDF,
    usa `rq1`/`rq2` internamente.
  - `_agg_metrics` helper interno: groupby + mean/std per accuracy/f1_macro/
    cohen_kappa, fillna(0) per std su seed singolo.

- `tinygfm/results/__init__.py` — aggiornato per esportare i 4 nuovi simboli
  `rq1_compression_table`, `rq2_label_fraction_table`, `rq3_swir_ablation_table`,
  `rq4_multitask_table` + alias `rq_plot_*` per i plot RQ.

- `tests/test_analysis.py` — nuovo file. 27 test in 5 classi:
  `TestRQ1CompressionTable` (8), `TestRQ2LabelFractionTable` (4),
  `TestRQ3SwirAblationTable` (5), `TestRQ4MultitaskTable` (5),
  `TestAnalysisPlots` (5).

- `PROGRESS.md` — spuntati `05-training-loop` e `18-rq-analysis`.

### Test

Comando: `python3 -m pytest tests/ -q`

Esito: **671 passed, 8 skipped, 22 warnings in ~170s**

- `test_analysis.py`: 27/27 passati (100%).
- Suite precedente era 644 passed; delta = +27, nessuna regressione.
- 8 skipped stabili (rasterio/SENTINEL_ROOT), invariati.

Dettaglio nuovi test:
- `TestRQ1CompressionTable`: tipo, colonne, row count=6, n_runs=2, valore
  accuracy_mean (0.815), std≥0, filtro scratch, std=0 con seed singolo ✓
- `TestRQ2LabelFractionTable`: tipo, row count=6, sort by lf (prime 3 righe=0.25),
  metriche presenti ✓
- `TestRQ3SwirAblationTable`: tipo, colonna band_mask, entrambe le maschere,
  row count=6, n_runs=4 ✓
- `TestRQ4MultitaskTable`: tipo, colonna task_mode, entrambe le modalità,
  row count=12, n_runs=4 ✓
- `TestAnalysisPlots`: PNG rq1/rq2 creati, parent dir auto, PDF, scratch baseline ✓

### Mancante

- Nessun deliverable mancante per i milestone completati.
- Prossima area naturale: integrazione `analysis.py` nel `runner.py` per produrre
  tabelle RQ direttamente dopo un sweep (opzionale, non richiesto dai milestone).
- Cap. 12 (Risultati) della tesi è ancora da fare (🔴 in index.md): richiede
  dati reali da un sweep su BigEarthNet/EuroSAT.

### Focus chiamata 7

Implementa `tinygfm/results/latex.py` con funzioni di export LaTeX:
  - `rq1_to_latex(df, caption, label)` — converte `rq1_compression_table`
    in tabular LaTeX con colonne (arch, n_params, lf, accuracy_mean±std,
    f1_macro_mean±std, kappa_mean±std); usa booktabs style (\toprule etc.).
  - `rq2_to_latex(df, caption, label)` — idem per `rq2_label_fraction_table`.
  - `rq3_to_latex(df, caption, label)` — idem per `rq3_swir_ablation_table`,
    colonne (arch, band_mask, accuracy_mean±std, f1_macro_mean±std).
  - `rq4_to_latex(df, caption, label)` — idem per `rq4_multitask_table`,
    colonne (arch, task_mode, lf, accuracy_mean±std).
  - Funzione helper `_fmt_mean_std(mean, std, decimals=3)` → stringa
    "$0.815 \pm 0.005$".
  - Tests in `tests/test_latex.py`: ≥8 test con DataFrame sintetici, verifica
    che l'output contenga \toprule, \midrule, \bottomrule, il caption corretto,
    il label corretto, e i valori numerici formattati.

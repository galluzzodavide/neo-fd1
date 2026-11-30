"""Result aggregation and plotting for tinygfm experiment sweeps.

Public API
----------
load_results(csv_path) -> pd.DataFrame
summary_table(df) -> pd.DataFrame
plot_compression_curve(df, output_path)
plot_label_fraction_curve(df, output_path)

rq1_compression_table(df, baseline_mode) -> pd.DataFrame
rq2_label_fraction_table(df, baseline_mode) -> pd.DataFrame
rq3_swir_ablation_table(df, baseline_mode) -> pd.DataFrame
rq4_multitask_table(df) -> pd.DataFrame
"""

from tinygfm.results.aggregator import (
    load_results,
    plot_compression_curve,
    plot_label_fraction_curve,
    summary_table,
)
from tinygfm.results.analysis import (
    plot_compression_curve as rq_plot_compression_curve,
    plot_label_fraction_curve as rq_plot_label_fraction_curve,
    rq1_compression_table,
    rq2_label_fraction_table,
    rq3_swir_ablation_table,
    rq4_multitask_table,
)

__all__ = [
    "load_results",
    "summary_table",
    "plot_compression_curve",
    "plot_label_fraction_curve",
    "rq1_compression_table",
    "rq2_label_fraction_table",
    "rq3_swir_ablation_table",
    "rq4_multitask_table",
    "rq_plot_compression_curve",
    "rq_plot_label_fraction_curve",
]

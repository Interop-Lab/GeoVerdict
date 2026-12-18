# Analysis And Reproduction Scripts

This directory contains helper scripts used to regenerate paper-facing metrics,
tables, figures, and audit summaries from benchmark execution artifacts. The
shared metric convention is Acc@`1`, `25`, `200`, `750`, and `2500` km, with
missing predictions kept in the declared denominator.

## Paper Map

- `recompute_paper_metrics.py`: main paper Main Results and Ablation Study
  tables; supplementary Additional Results tables for region budgets and
  transfer evaluation.
- `plot_accuracy_curves.py`: supplementary Additional Results figure for
  continuous accuracy curves.
- `plot_geoverdict_analysis_figures.py`: main paper Analysis discussion and
  supplementary Additional Results figures for paired error migration,
  reasoning-process statistics, and the case-study trace.
- `build_dispatch_ablation_manifests.py`: supplementary Additional Results
  table for dispatch-layer ablations.
- `summarize_mapbench_predictions.py`: main paper Analysis transfer paragraph
  and supplementary Additional Results MAPBench-V2 table.
- `compute_paired_significance.py`: main paper paired-comparison claims and
  supplementary Experimental Reproduction Details statistical-test table.
- `recompute_administrative_levels.py`: supplementary Accuracy by
  Administrative Level table.
- `analyze_termination_modes.py`: supplementary Additional Results termination
  mode table.
- `audit_round_accounting.py`: supplementary Additional Results
  reasoning-process accounting notes.
- `analyze_cross_province_conflicts.py` and `audit_query_leakage.py`:
  supplementary Dataset Documentation and reproducibility-audit evidence.

# Reported results

These CSVs contain aggregate values transcribed from the VISTA manuscript and supplementary tables, not fresh inference runs.

- `full_metrics.csv`: 258 records, comprising 218 main results (Tables XIV, XV, XVII, XVIII) and 40 three-candidate control results (Tables XVI, XIX). Main VISTA rows are intentionally repeated in control tables. `main_results.csv` and `candidate_count_controls.csv` are disjoint subsets by table.
- `Avg_from_displayed_metrics`: arithmetic mean of the four two-decimal displayed metrics, rounded half up. COMET and XCOMET are scaled by 100. Values may differ from the reported Avg computed at full precision. No historical Avg is silently substituted.
- `closed_source_results.csv`, `evidence_validity.csv`, `retrieval_sources.csv`, `component_ablation.csv`, `gate_feature_ablation.csv`, `budget_matched.csv`, `selector_decoupling.csv`, `retrieval_alignment.csv`, `gate_transfer.csv`: Tables III–XI respectively, with numeric cells transcribed at displayed precision. Percent values retain `%`.
- `vg_dev_thresholds_displayed.csv`, `gate_stats_by_language.csv`, `ambiguity_audit.csv`: Tables XIII, XX, XXI. Displayed thresholds are rounded diagnostic values, not the original full-precision calibration file.

The VG-hi Image-RAG-3+QE row yields Avg 49.05 from the displayed metrics; the reported 49.01 is not independently verified. No per-example scores or historical p-values are included. Do not infer statistical significance from aggregate tables.

`k_tuning_transcribed.csv` contains the Fig. 7 plotting values transcribed from the original appendix figure. `scripts/plotting/plot_k_tuning.py` redraws the figure; these are figure-derived values, not original run logs. The plotting script uses Matplotlib (included in `requirements.txt`).

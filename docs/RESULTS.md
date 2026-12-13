# Reported results from the manuscript

The following tables retain the reported Avg values from the supplied manuscript. The separate CSV tables in [`results/`](../results/) contain metric-level transcriptions and computed averages at displayed precision. Ten non-VISTA cells differ by 0.01 between the supplied manuscript tables and the computed CSV averages; both representations are preserved.

## Table I. Core low-resource benchmarks

| Method | VG-bn | VG-hi | VG-ml | VG-ha | LoResMT-ha | LoResMT-kr | LoResMT-ti | UMMT-uy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 57.79 | 61.73 | 51.65 | 32.91 | 29.63 | 19.58 | 25.35 | 29.63 |
| CoD | 57.36 | 60.68 | 51.72 | 33.19 | 29.93 | 19.74 | 26.27 | 29.69 |
| MAPS | 58.85 | 62.27 | 55.20 | 34.91 | 31.33 | 22.39 | 27.63 | 33.97 |
| CompTra | 57.37 | 60.70 | 51.69 | 33.12 | 29.92 | 24.65 | 26.09 | 29.69 |
| Qwen3-VL-8B-Instruct | 55.60 | 57.27 | 46.09 | 32.28 | 28.26 | 19.54 | 17.11 | 22.65 |
| Qwen3-VL-32B-Instruct | 59.20 | 60.77 | 50.76 | 32.86 | 26.63 | 18.11 | 19.17 | 27.97 |
| InternVL3.5-38B-Instruct | 55.94 | 62.11 | 48.33 | 31.41 | 26.63 | 18.63 | 16.84 | 18.45 |
| Fusion-ICL | 63.15 | 62.82 | 58.86 | 43.85 | 33.31 | 21.16 | 25.34 | 36.70 |
| DeDiT-style Prompting | 55.01 | 61.41 | 47.49 | 32.72 | 27.04 | 20.85 | 18.17 | 18.16 |
| VSG-TT2T | 52.33 | 56.50 | 47.44 | 28.09 | 27.26 | 18.25 | 23.14 | 26.70 |
| EAMT26-VCP | 54.69 | 56.31 | 46.23 | 29.74 | 25.16 | 15.40 | 16.52 | 21.32 |
| ICML26-MPS | 15.82 | 17.93 | 18.92 | 14.05 | 14.25 | 13.78 | 11.91 | 10.30 |
| Text-RAG | 62.16 | 62.50 | 58.30 | 43.96 | 33.19 | 24.05 | 27.48 | 37.72 |
| Fusion-RAG | 62.11 | 62.64 | 58.11 | 43.81 | 33.20 | 24.03 | 27.26 | 37.66 |
| **VISTA** | **63.36**† | **63.81**† | **59.75**† | **44.32**† | **34.07**† | **25.13** | **28.21**† | **39.92**† |

## Table II. VG Challenge and Multi30K

| Method | VG-bn | VG-hi | VG-ml | VG-ha | M30K-de | M30K-fr | M30K-cs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 58.50 | 61.34 | 50.06 | 31.12 | 71.37 | 74.79 | 62.53 |
| CoD | 58.20 | 60.48 | 52.19 | 31.06 | 71.51 | 74.36 | 62.66 |
| MAPS | 59.85 | 62.72 | 55.85 | 32.37 | 72.39 | 75.05 | 64.51 |
| CompTra | 58.18 | 60.69 | 52.05 | 31.04 | 71.13 | 74.30 | 62.54 |
| Qwen3-VL-8B-Instruct | 56.66 | 58.44 | 45.79 | 29.65 | 71.74 | 74.65 | 63.66 |
| Qwen3-VL-32B-Instruct | 60.39 | 61.11 | 49.38 | 29.01 | **74.06** | **76.77** | **67.14** |
| InternVL3.5-38B-Instruct | 58.80 | 63.42 | 48.51 | 28.76 | 71.64 | 74.36 | 61.32 |
| DeDiT-style Prompting | 43.91 | 48.61 | 35.73 | 26.05 | 71.86 | 74.51 | 61.08 |
| VSG-TT2T | 52.20 | 56.38 | 46.84 | 25.34 | 70.69 | 73.43 | 62.55 |
| EAMT26-VCP | 55.75 | 58.81 | 47.06 | 26.98 | 71.02 | 74.35 | 63.94 |
| ICML26-MPS | 16.39 | 18.21 | 20.56 | 14.48 | 50.04 | 49.89 | 18.85 |
| Text-RAG | 60.81 | 61.98 | 54.84 | 37.02 | 71.49 | 75.61 | 63.07 |
| Fusion-RAG | 60.75 | 61.98 | 54.76 | 37.13 | 71.46 | 75.57 | 63.43 |
| **VISTA** | **62.04**† | **64.00** | **56.59** | **37.51**† | 72.18 | 75.93 | 64.60 |

**Notation:** Avg is the unweighted mean of BLEU, chrF++, COMET × 100 and XCOMET × 100. Bold indicates the highest displayed Avg. † denotes the manuscript-reported paired significance on all four metrics against the strongest non-VISTA baseline (p < 0.01); historical p-values are not bundled.

## Further results

- [Closed-source models (Table III)](../results/closed_source_results.csv)
- [Evidence validity (Table IV)](../results/evidence_validity.csv)
- [Retrieval sources (Table V)](../results/retrieval_sources.csv)
- [Component ablation (Table VI)](../results/component_ablation.csv)
- [Gate feature ablation (Table VII)](../results/gate_feature_ablation.csv)
- [Budget-matched controls (Table VIII)](../results/budget_matched.csv)
- [Selector decoupling (Table IX)](../results/selector_decoupling.csv)
- [Retrieval alignment (Table X)](../results/retrieval_alignment.csv)
- [Gate transfer (Table XI)](../results/gate_transfer.csv)
- [Full metric-level results (supplementary tables)](../results/full_metrics.csv)
- [Visual ambiguity audit](../results/ambiguity_audit.csv)

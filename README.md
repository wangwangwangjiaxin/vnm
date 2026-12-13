# VISTA: Visual Information Selection through Trust Assessment

<p align="center">
  <strong>Visual Information Selection through Trust Assessment for Low-Resource Vision-Grounded Language Generation</strong>
</p>
<p align="center">
  Jiaxin Wang · Mieradilijiang Maimaiti · Zhexin Li · Shuoshuo Hou · Shibo Zhang · Yi Chen · Zhibin Lan · Yang Liu · Wushouer Silamu
</p>
<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg">
  <img alt="Training-free" src="https://img.shields.io/badge/Method-Training--free-609463.svg">
</p>
<p align="center">
  <a href="#motivation">Motivation</a> · <a href="#method">Method</a> · <a href="#main-results">Results</a> · <a href="#installation">Installation</a> · <a href="#inference-and-evaluation">Inference</a> · <a href="#citation">Citation</a>
</p>

This repository provides the reference implementation of **VISTA**, a training-free framework for reliable visual information selection in vision-grounded language generation, evaluated on multimodal machine translation (MMT). VISTA refines text retrieval with visual similarity, constructs copy-constrained lexical evidence, and uses a multi-feature trust assessment to control whether a non-visual fallback remains available for final quality-aware selection.

## Motivation

Visual information can resolve ambiguity, but lexical similarity does not guarantee that retrieved examples share the intended visual referent. Unreliable visual cues may introduce content unsupported by the source text, especially in low-resource translation. VISTA selectively uses visual evidence rather than treating it as uniformly beneficial.

<p align="center"><img src="figures/fig1_motivation.png" width="660" alt="Bat ambiguity: textual retrieval mixes animal and sports senses, while VISTA retrieves image-aligned baseball-bat examples."></p>
<p align="center"><em>Figure 1. Image-aligned neighbors support the intended meaning of an ambiguous source word.</em></p>

## Method

<p align="center"><img src="figures/fig2_framework.png" width="960" alt="VISTA framework: offline visual neighbor memory and online retrieval, evidence construction, three candidates, trust assessment, and COMET-QE selection."></p>
<p align="center"><em>Figure 2. Overview of VISTA.</em></p>

VISTA consists of three stages:

1. **Text-dominant visual evidence retrieval.** A frozen OpenCLIP ViT-H/14 encoder constructs a bilingual visual memory. Text similarity anchors retrieval, while image similarity refines the ranking; leakage-aware filtering removes same-image, identical-caption and near-duplicate matches.
2. **Constrained evidence construction.** Retrieved translations are distilled into copy-constrained lexical hints. Local visual keywords complement the retrieved evidence. Three evidence-conditioned translations are generated: text retrieval, fusion retrieval, and fusion retrieval plus local visual keywords.
3. **Trust assessment and selective fallback.** Margin, entropy, tail score, source overlap and inter-neighbor agreement jointly determine whether the text-only fallback is excluded. COMET-QE selects the final translation from the eligible candidate pool. Thresholds are calibrated on VG development data and reused across datasets without test-time recalibration.

VISTA does not update translation-model parameters. The internal Python namespace `vnm` is retained for compatibility with the original implementation.

## Main results

### Core low-resource benchmarks

Selected results from Table I (Avg; higher is better). Language codes are prefixed with their benchmark to distinguish the two Hausa directions.

| Method | VG-bn | VG-hi | VG-ml | VG-ha | LoResMT-ha | LoResMT-kr | LoResMT-ti | UMMT-uy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 57.79 | 61.73 | 51.65 | 32.91 | 29.63 | 19.58 | 25.35 | 29.63 |
| MAPS | 58.85 | 62.27 | 55.20 | 34.91 | 31.33 | 22.39 | 27.63 | 33.97 |
| Qwen3-VL-32B-Instruct | 59.20 | 60.77 | 50.76 | 32.86 | 26.63 | 18.11 | 19.17 | 27.97 |
| Fusion-ICL | 63.15 | 62.82 | 58.86 | 43.85 | 33.31 | 21.16 | 25.34 | 36.70 |
| Text-RAG | 62.16 | 62.50 | 58.30 | 43.96 | 33.19 | 24.05 | 27.48 | 37.72 |
| Fusion-RAG | 62.11 | 62.64 | 58.11 | 43.81 | 33.20 | 24.03 | 27.26 | 37.66 |
| **VISTA** | **63.36**† | **63.81**† | **59.75**† | **44.32**† | **34.07**† | **25.13** | **28.21**† | **39.92**† |

VISTA achieves the highest reported Avg across all eight core low-resource directions. † denotes reported significance against the strongest non-VISTA baseline on all four metrics under paired testing (p < 0.01). Avg is a descriptive, unweighted mean of BLEU, chrF++, COMET × 100 and XCOMET × 100, not a separate evaluation metric.

### VG Challenge and Multi30K

| Method | VG-bn | VG-hi | VG-ml | VG-ha | M30K-de | M30K-fr | M30K-cs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 58.50 | 61.34 | 50.06 | 31.12 | 71.37 | 74.79 | 62.53 |
| MAPS | 59.85 | 62.72 | 55.85 | 32.37 | 72.39 | 75.05 | 64.51 |
| Qwen3-VL-32B-Instruct | 60.39 | 61.11 | 49.38 | 29.01 | **74.06** | **76.77** | **67.14** |
| Text-RAG | 60.81 | 61.98 | 54.84 | 37.02 | 71.49 | 75.61 | 63.07 |
| Fusion-RAG | 60.75 | 61.98 | 54.76 | 37.13 | 71.46 | 75.57 | 63.43 |
| **VISTA** | **62.04**† | **64.00** | **56.59** | **37.51**† | 72.18 | 75.93 | 64.60 |

VISTA leads on the four VG Challenge directions, while direct Qwen3-VL-32B is stronger on the cleaner, higher-resource Multi30K setting. This identifies a boundary of the approach rather than a uniform advantage across all benchmarks.

See [all main result tables](docs/RESULTS.md) and [full per-metric results](results/full_metrics.csv) for all compared methods and supplementary results. These tables are transcribed reported results, not fresh model runs.

### Cross-backbone evaluation

<p align="center"><img src="figures/fig3_cross_backbone.png" width="520" alt="Cross-backbone VISTA results with Qwen3-8B and Gemma-3-4B."></p>
<p align="center"><em>Figure 3. Evaluation with Qwen3-8B and Gemma-3-4B on VG, LoResMT and UMMT.</em></p>

VISTA achieves the highest Avg in five of six open-weight backbone–dataset settings, and improves over the direct baseline in all ten reported closed-source model–language settings. See [closed-source results](results/closed_source_results.csv).

## Additional analyses

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/fig4_gate_strictness.png" width="430" alt="Gate strictness and fallback exclusion rate"><br><em>Figure 4. Gate strictness on VG dev.</em></td>
    <td align="center" width="50%"><img src="figures/fig5_fusion_sensitivity.png" width="430" alt="Sensitivity to text-dominant fusion weight"><br><em>Figure 5. Fusion-weight sensitivity.</em></td>
  </tr>
</table>

<p align="center"><img src="figures/fig6_visual_ambiguity.png" width="560" alt="Translation results on a GPT-judged visual ambiguity subset."></p>
<p align="center"><em>Figure 6. Results on the GPT-judged 100-example ambiguity subset.</em></p>

Additional controlled analyses cover evidence validity, retrieval sources, feature ablations, computational controls, selector decoupling, cross-domain gate transfer and a separate human/GPT ambiguity audit. See [results](results/README.md) and [control protocols](docs/ADDITIONAL_CONTROLS.md).

## Repository structure

```text
.
├── configs/           # Paper and evaluation settings
├── docs/              # Data, results, pipeline, and reproducibility guides
├── examples/minimal/  # Synthetic CPU smoke-test inputs
├── figures/           # Six paper figures for the README
├── results/           # Reported aggregate and per-metric tables
├── scripts/
│   ├── data/          # Dataset preparation
│   ├── retrieval/     # OpenCLIP memory, retrieval, leakage filtering
│   ├── evidence/      # Prior distillation, descriptions, keywords
│   ├── generation/    # Evidence-conditioned translation
│   ├── selection/     # Gate calibration and COMET-QE selection
│   ├── evaluation/    # BLEU, chrF++, COMET, XCOMET and paired tests
│   ├── baselines/     # Baselines and randomized retrieval controls
│   ├── revised_controls/ # Additional reference controls
│   ├── analysis/      # Gate statistics and oracle analysis
│   └── plotting/      # Supplementary neighbor-size plot
├── tests/             # Core and control unit tests
├── tools/             # Aggregate result checks
├── vnm/               # Core Python implementation (legacy namespace)
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── run_smoke_test.sh
```

## Installation

Python 3.10 or newer is required. Install a PyTorch build compatible with your CUDA environment for full inference.

```bash
python -m venv ../vista-env
source ../vista-env/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

For a lightweight CPU-only check (no model downloads or original datasets):

```bash
bash run_smoke_test.sh
```

## Data and pretrained models

| Benchmark | Target languages | Data source |
| :--- | :--- | :--- |
| WMT24 Visual Genome | Bengali, Hindi, Malayalam, Hausa | [Data preparation guide](docs/DATA.md#wmt24-visual-genome) |
| LoResMT | Hausa, Kanuri, Tigrinya | [Dataset](https://huggingface.co/datasets/qianstats/multimodal_low_resource_language_translation) |
| UMMT | Uyghur | [MMT datasets](https://github.com/Turghuns/MMT-datasets/tree/main/multi30k/uyghur) |
| Multi30K | German, French, Czech | [Multi30K](https://github.com/multi30k/dataset) |

The core pipeline uses Qwen3-32B for translation and prior construction, Qwen3-VL-8B-Instruct for image descriptions, OpenCLIP ViT-H/14 for retrieval, and COMET-QE for selection. See [checkpoint families](docs/REPRODUCIBILITY.md#expected-checkpoints) and [paper configuration](configs/paper.json). Obtain datasets and model weights from their original providers and follow their licenses and access terms. Original benchmark corpora, checkpoints and per-example predictions are not bundled.

## Inference and evaluation

The complete commands, normalized data schema and experiment stages are in **[the end-to-end pipeline guide](docs/PIPELINE.md)**. Run commands from the repository root.

| Stage | Entry point |
| :--- | :--- |
| Build visual neighbor memory | [`build_clip_index.py`](scripts/retrieval/build_clip_index.py) |
| Retrieve and filter neighbors | [`retrieve_neighbors.py`](scripts/retrieval/retrieve_neighbors.py), [`filter_leakage.py`](scripts/retrieval/filter_leakage.py) |
| Distill lexical evidence | [`distill_prior.py`](scripts/evidence/distill_prior.py) |
| Construct local visual cues | [`add_image_description.py`](scripts/evidence/add_image_description.py), [`build_local_keywords.py`](scripts/evidence/build_local_keywords.py) |
| Merge evidence and generate translations | [`merge_evidence.py`](scripts/evidence/merge_evidence.py), [`translate_candidates.py`](scripts/generation/translate_candidates.py) |
| Calibrate and apply the trust gate | [`fit_gate_thresholds.py`](scripts/selection/fit_gate_thresholds.py), [`apply_gate.py`](scripts/selection/apply_gate.py) |
| Select final translations | [`select_with_cometqe.py`](scripts/selection/select_with_cometqe.py) |
| Evaluate and test significance | [`evaluate_metrics.py`](scripts/evaluation/evaluate_metrics.py), [`paired_significance.py`](scripts/evaluation/paired_significance.py), [`paired_segment_test.py`](scripts/evaluation/paired_segment_test.py) |

Paper settings include final neighbor size `k=4`, text-dominant fusion weight `alpha=0.90`, and gate strictness `lambda=0.20`. See [reproducibility notes](docs/REPRODUCIBILITY.md) for checkpoint details and limitations. The repository provides the core method, reference controls, and reported aggregate results; historical execution records for every baseline or control are not included.

## Citation

If you use this code, please cite the accompanying VISTA manuscript:

```bibtex
@unpublished{wang2026vista,
  title  = {VISTA: Visual Information Selection through Trust Assessment for Low-Resource Vision-Grounded Language Generation},
  author = {Wang, Jiaxin and Maimaiti, Mieradilijiang and Li, Zhexin and Hou, Shuoshuo and Zhang, Shibo and Chen, Yi and Lan, Zhibin and Liu, Yang and Silamu, Wushouer},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

The source code is provided under the [MIT License](LICENSE). Third-party datasets, pretrained models and image content remain subject to their respective terms; the license does not grant additional rights to third-party materials.

# End-to-end inference and evaluation

Run all commands from the repository root. See the [README](../README.md) for the paper overview, [data preparation](DATA.md), and [reproducibility notes](REPRODUCIBILITY.md).

## 1. Environment

Python 3.10 or newer is required.

```bash
python -m venv ../vista-env
source ../vista-env/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

For an offline cluster:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

Use hardware appropriate for the selected model checkpoints. For indexing and metric evaluation, adjust batch sizes to available memory.

## 2. Normalized data schema

All datasets are converted to one JSONL schema:

```json
{
  "id": "uy:test:17",
  "lang": "uy",
  "split": "test",
  "sample_index": 17,
  "image_id": "12345",
  "image": "data/images/12345.jpg",
  "src_en": "an English source sentence",
  "target": "a target-language reference"
}
```

Supported paper language codes are:

```text
VG:       bn hi ml ha
LoResMT:  ha kr ti
UMMT:     uy
Multi30K: de fr cs
```

The historical internal alias `ma` is accepted and normalized to the paper code `ml`. `uy` denotes Uyghur; Ukrainian scripts and the code `uk` are not part of this release.

Data preparation examples are in [docs/DATA.md](DATA.md). LoResMT and UMMT use the same normalized adapter:

```bash
python scripts/data/prepare_loresmt.py \
  --input raw/ummt_test.jsonl \
  --lang uy --split test \
  --images-root data/ummt/images \
  --output data/ummt/uy_test.jsonl
```

## 3. Paper configuration

The default paper settings are recorded in [configs/paper.json](../configs/paper.json):

```text
OpenCLIP: ViT-H-14, laion2b_s32b_b79k
fusion alpha: 0.90
retrieval pool: 200
final neighbor k: 4
character-trigram duplicate threshold: 0.85
gate strictness: 0.20
entropy temperature tau: 0.02
translation: greedy, temperature 0, top-p 1
randomized controls: seed 42
```

A larger initial retrieval pool is used so the anti-leakage filter can refill the final set. The method exposed to prior distillation and gate computation uses the final `k=4` neighbors.

## 4. End-to-end VISTA pipeline

The commands below operate on normalized JSONL files. Replace checkpoint and data paths with local paths.

### 4.1 Build the bilingual visual memory

```bash
python scripts/retrieval/build_clip_index.py \
  --train-jsonl data/vg/bn_train.jsonl \
  --output-dir outputs/index/bn \
  --model-name ViT-H-14 \
  --pretrained laion2b_s32b_b79k \
  --device cuda:0
```

### 4.2 Retrieve text and fusion branches

```bash
python scripts/retrieval/retrieve_neighbors.py \
  --query-jsonl data/vg/bn_test.jsonl \
  --index-dir outputs/index/bn \
  --mode text --pool-size 200 \
  --output outputs/retrieval/bn_test_text_pool200.jsonl

python scripts/retrieval/retrieve_neighbors.py \
  --query-jsonl data/vg/bn_test.jsonl \
  --index-dir outputs/index/bn \
  --mode fusion --alpha 0.90 --pool-size 200 \
  --output outputs/retrieval/bn_test_fusion_pool200.jsonl
```

Apply the same leakage-aware refill rule to each branch:

```bash
python scripts/retrieval/filter_leakage.py \
  --input outputs/retrieval/bn_test_text_pool200.jsonl \
  --output outputs/retrieval/bn_test_text_k4.jsonl \
  --final-k 4 --duplicate-threshold 0.85

python scripts/retrieval/filter_leakage.py \
  --input outputs/retrieval/bn_test_fusion_pool200.jsonl \
  --output outputs/retrieval/bn_test_fusion_k4.jsonl \
  --final-k 4 --duplicate-threshold 0.85
```

### 4.3 Construct evidence

Distill text and fusion priors separately. Every model-produced target candidate is checked after decoding and removed unless it is a contiguous phrase copied from a retrieved target sentence.

```bash
python scripts/evidence/distill_prior.py \
  --input outputs/retrieval/bn_test_text_k4.jsonl \
  --output outputs/evidence/bn_test_text_prior.jsonl \
  --model-path models/Qwen3-32B --neighbor-k 4

python scripts/evidence/distill_prior.py \
  --input outputs/retrieval/bn_test_fusion_k4.jsonl \
  --output outputs/evidence/bn_test_fusion_prior.jsonl \
  --model-path models/Qwen3-32B --neighbor-k 4
```

Generate the local image description and deterministic keyword hint:

```bash
python scripts/evidence/add_image_description.py \
  --input data/vg/bn_test.jsonl \
  --output outputs/evidence/bn_test_description.jsonl \
  --model-path models/Qwen3-VL-8B-Instruct

python scripts/evidence/build_local_keywords.py \
  --input outputs/evidence/bn_test_description.jsonl \
  --output outputs/evidence/bn_test_keywords.jsonl
```

Merge evidence by stable record id:

```bash
python scripts/evidence/merge_evidence.py \
  --base data/vg/bn_test.jsonl \
  --text-prior outputs/evidence/bn_test_text_prior.jsonl \
  --fusion-prior outputs/evidence/bn_test_fusion_prior.jsonl \
  --keywords outputs/evidence/bn_test_keywords.jsonl \
  --output outputs/evidence/bn_test_merged.jsonl
```

### 4.4 Generate three candidates

```bash
python scripts/generation/translate_candidates.py \
  --input outputs/evidence/bn_test_merged.jsonl \
  --output-dir outputs/candidates/bn_test \
  --model-path models/Qwen3-32B \
  --lang bn
```

This produces:

```text
text.txt
fusion.txt
fusion_kw.txt
candidates.jsonl
```

### 4.5 Calibrate and apply the reliability gate

Repeat the indexing/retrieval/filtering stages for each of the four VG development directions (`bn`, `hi`, `ml`, `ha`) using the corresponding training memory and development queries. Fit one global threshold set from all four filtered VG-development fusion files only:

```bash
python scripts/selection/fit_gate_thresholds.py \
  --inputs \
    outputs/retrieval/bn_dev_fusion_k4.jsonl \
    outputs/retrieval/hi_dev_fusion_k4.jsonl \
    outputs/retrieval/ml_dev_fusion_k4.jsonl \
    outputs/retrieval/ha_dev_fusion_k4.jsonl \
  --k 4 --tau 0.02 --strictness 0.20 \
  --output outputs/gate/vg_dev_global.json
```

No test or challenge data is used for tuning. Apply the same file without recalibration to VG test/challenge, LoResMT, UMMT, and Multi30K:

```bash
python scripts/selection/apply_gate.py \
  --input outputs/retrieval/bn_test_fusion_k4.jsonl \
  --thresholds outputs/gate/vg_dev_global.json \
  --output outputs/gate/bn_test.jsonl
```

### 4.6 Reliability-controlled COMET-QE selection

```bash
python scripts/selection/select_with_cometqe.py \
  --source-jsonl data/vg/bn_test.jsonl \
  --gate-log outputs/gate/bn_test.jsonl \
  --text outputs/candidates/bn_test/text.txt \
  --fusion outputs/candidates/bn_test/fusion.txt \
  --fusion-keyword outputs/candidates/bn_test/fusion_kw.txt \
  --qe-checkpoint models/wmt21-comet-qe-da/checkpoints/model.local.ckpt \
  --output outputs/final/bn_test.txt \
  --detail-output outputs/final/bn_test.detail.jsonl \
  --use-gpu
```

When `gate_on=true`, the pool is `{fusion, fusion_kw}`. Otherwise it is `{text, fusion, fusion_kw}`. The gate never directly picks the final translation.

## 5. Evaluation and statistical testing

Export aligned source and reference text files from the normalized records before evaluation:

```bash
python scripts/data/export_text_fields.py --input data/vg/bn_test.jsonl \
  --source-output data/vg/bn_test.src.txt \
  --reference-output data/vg/bn_test.ref.txt
```

```bash
python scripts/evaluation/evaluate_metrics.py \
  --system outputs/final/bn_test.txt \
  --reference data/vg/bn_test.ref.txt \
  --source data/vg/bn_test.src.txt \
  --comet-checkpoint models/wmt22-comet-da \
  --xcomet-checkpoint models/XCOMET-XL \
  --output outputs/metrics/bn_test.json \
  --use-gpu
```

Paired approximate randomization recomputes corpus BLEU or chrF++ after sentence-level swaps:

```bash
python scripts/evaluation/paired_significance.py \
  --baseline outputs/baselines/bn_test.txt \
  --system outputs/final/bn_test.txt \
  --reference data/vg/bn_test.ref.txt \
  --metric chrf --trials 100000 --seed 42
```

For COMET/XCOMET, first save segment scores with `evaluate_metrics.py`, then run `paired_segment_test.py`.

## 6. Controls and analyses

- Random retrieval with identical leakage filtering and final evidence budget:
  `scripts/baselines/random_neighbors.py`
- Shuffled retrieved lists preserving score-list distributions:
  `scripts/baselines/shuffle_neighbors.py`
- Direct multimodal LLM baseline:
  `scripts/baselines/direct_multimodal.py`
- Candidate-count-matched `Direct-3+QE` and `Text-RAG-3+QE` controls:
  `scripts/baselines/candidate_count_control.py`
- Gate-on rate and selected-candidate statistics:
  `scripts/analysis/analyze_gate_stats.py`
- Analysis-only visual chrF oracle:
  `scripts/analysis/oracle_visual_rate.py`
- Analysis-only oracle between gate-on and gate-off candidate pools:
  `scripts/analysis/oracle_gate.py`

The NoTail gate, XCOMET-based arbitration, Ukrainian (`uk`) scripts, internal experiment records, and server-specific launch commands were deliberately excluded because they do not implement the final paper method or are outside the scope of this reference release.


For additional controls, see [ADDITIONAL_CONTROLS.md](ADDITIONAL_CONTROLS.md).

# Additional reference controls for the revised manuscript

The scripts in `scripts/revised_controls/` are newly organized reference utilities, not the original historical experiment launch scripts. They are designed to operate on the inherited pipeline formats without modifying the original method. From the archive root, set `PYTHONPATH` as in the README.

## Input-image shuffle (Table IV)

```bash
python scripts/revised_controls/shuffle_input_images.py --input data/vg/bn_test.jsonl --output outputs/bn_image_shuffle.jsonl --seed 42
```

Permutes images within each language/split while preserving source sentences, IDs and targets; distinct image IDs are required. Rerun both image-dependent retrieval and local description/keyword stages on the altered input, followed by the same VISTA inference pipeline. Keep the training memory and VG-dev calibration fixed. This implements the stated intervention, not an authenticated historical permutation.

## Feature and policy controls (Table VII)

```bash
python scripts/revised_controls/gate_variants.py --input outputs/gate/bn_test.jsonl --output outputs/gate/bn_omit_margin.jsonl --mode leave-one-out --feature margin
python scripts/revised_controls/gate_variants.py --input outputs/gate/bn_test.jsonl --output outputs/gate/bn_entropy_only.jsonl --mode single --feature entropy
python scripts/revised_controls/gate_variants.py --input outputs/gate/bn_test.jsonl --output outputs/gate/bn_random42.jsonl --mode random --seed 42
```

Use `always-keep` or `always-remove` for fixed policies. Keep candidate files and scores unchanged. The random policy matches the full-gate exclusion count exactly within the input file. Run separately for the desired matching stratum; specify and record ten seeds for a new ten-seed experiment. Historical seed lists and matching strata are not included. Leave-one-out and single-feature controls reuse the frozen thresholds and retain the sufficient-neighbor requirement. Reuse `select_with_cometqe.py` with each gate log. Do not equate the historical `w/o gate` result with the fixed-candidate Always-Keep result without verifying its provenance.

## Selector controls (Table IX)

```bash
python scripts/revised_controls/select_alternative.py --gate-log outputs/gate/bn_test.jsonl --text outputs/candidates/bn_test/text.txt --fusion outputs/candidates/bn_test/fusion.txt --fusion-kw outputs/candidates/bn_test/fusion_kw.txt --mode random --seed 42 --output outputs/random.txt --detail-output outputs/random.jsonl
```

Use `fixed-fusion` or `fixed-fusion_kw` for the two fixed visual selectors. `external` accepts aligned JSONL with `id`, `text`, `fusion`, `fusion_kw` scores (higher is better) from an independently implemented selector. It does not calculate NLLB likelihoods itself; no historical NLLB implementation or scores are included. Evaluate the selected translations using the same reference metrics.

## QE scoring cost

The inherited selector defaults to `--qe-scope all` (three scores per example before candidate filtering). The added `--qe-scope eligible` scores only two or three eligible candidates. This is a prospective implementation of the paper's eligible-pool scoring description, not evidence of historical timing. Precomputed scores are accepted for deterministic selection checks. Report actual model calls and measured time for any new run.

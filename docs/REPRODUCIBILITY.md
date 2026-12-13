# Reproducibility notes

## Determinism and runs

- Main candidate generation uses greedy decoding (`temperature=0`, `top_p=1`).
- The retrieval encoder and gate operate in evaluation mode.
- Random and Shuffle controls default to seed 42.
- Approximate-randomization tests default to seed 42 and 100,000 trials.
- COMET-QE is used only for reference-free selection from the surviving candidate pool.
- COMET and XCOMET evaluation use references and are not used by the deployed VISTA gate.

Reported deterministic system scores correspond to one complete inference run per configuration. Statistical tests operate on aligned evaluation instances, not on multiple independently trained models; VISTA is training-free.

## Calibration

- Neighbor size, fusion weight, and gate strictness are selected on VG development data.
- The gate thresholds are fitted once by pooling all four VG-development directions.
- The fixed thresholds are transferred without dataset-specific recalibration to VG test/challenge, LoResMT, UMMT, and Multi30K.
- No test or challenge references are used for tuning.

## Expected checkpoints

- Translation and prior construction: Qwen3-32B
- Image description: Qwen3-VL-8B-Instruct
- Retrieval: OpenCLIP `ViT-H-14`, pretrained tag `laion2b_s32b_b79k`
- Selection: `wmt21-comet-qe-da` (reported checkpoint family; supply local checkpoint)
- Evaluation: `wmt22-comet-da` and `XCOMET-XL` (reported checkpoint families; supply local checkpoints)

Checkpoint weights are not redistributed. Record the exact local checkpoint revision or checksum when reproducing a table.

## Hardware

Full inference requires hardware sufficient for the chosen checkpoints. Memory requirements depend on model precision and the local PyTorch and Transformers environment. Reduce batch sizes for retrieval and metric evaluation when necessary.

## Reproducibility scope

The repository implements the core VISTA pipeline and reference controls. Run `bash run_smoke_test.sh` for model-independent unit tests and a synthetic gate-and-selection check. Full GPU inference and dependency installation have not been independently validated in the release environment.

- Exact historical model revisions, full-precision gate thresholds, per-example predictions, and paired-test records are not included. Refit thresholds on VG dev using the pipeline guide; rounded thresholds in the results are for reference only.
- Historical Fusion-ICL, computation-matched Text-RAG-CM, closed-source API runs, NLLB likelihood scoring and individual ambiguity annotations are not included as executable artifacts. The additional reference controls implement prospective reruns, not the original historical launch scripts.
- The default QE implementation scores all three candidates before applying eligibility. With fixed scores this gives the same selection as eligible-only scoring. The `--qe-scope eligible` option supports prospective eligible-only runs; historical timing cannot be verified from this repository alone.
- The reported `w/o gate` ablation and Always-Keep control have different scores. The supplied fixed-gate helper isolates candidate availability; it does not establish equivalence of the two historical protocols.
- Paired-test scripts calculate two-sided p-values; establishing an improvement also requires checking the direction of the effect. Closed-model deployment IDs are not independently verified.
- Result CSVs are transcribed aggregate values, not raw inference logs. See [reported results](../results/README.md) for their scope.

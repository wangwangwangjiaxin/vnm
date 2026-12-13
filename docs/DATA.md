# Dataset preparation

Datasets and images are not redistributed because of size and licensing. Download each resource from its official source, then convert it to the normalized JSONL schema described in [the pipeline guide](PIPELINE.md#2-normalized-data-schema).

## WMT24 Visual Genome

Official task releases:

- Bengali: https://hdl.handle.net/11234/1-3722
- Hindi: https://hdl.handle.net/11234/1-3267
- Malayalam: https://hdl.handle.net/11234/1-3533
- Hausa: https://hdl.handle.net/11234/1-4749
- Visual Genome images: https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip and https://cs.stanford.edu/people/rak248/VG_100K_2/images2.zip

Use `scripts/data/prepare_vg_csv.py` and specify the actual CSV column names. The paper code is `ml`; the historical alias `ma` is normalized automatically.

## LoResMT

Official dataset: https://huggingface.co/datasets/qianstats/multimodal_low_resource_language_translation

The paper evaluates English to Hausa, Kanuri, and Tigrinya after reversing the released bilingual pairs where necessary. Use `scripts/data/prepare_loresmt.py` after constructing records with source English, target translation, and image path fields.

## UMMT (Uyghur)

Official resource: https://github.com/Turghuns/MMT-datasets/tree/main/multi30k/uyghur

Uyghur uses code `uy` and the same normalized adapter as LoResMT. It is not Ukrainian and does not use the code `uk`.

## Multi30K

Official release: https://github.com/multi30k/dataset

Use `scripts/data/prepare_parallel_jsonl.py` with the official English source, target-language reference, image-name, and id files for German, French, or Czech.

## Data integrity

Before a full run, verify:

1. source, target, image, and id arrays have equal lengths;
2. every image path exists;
3. training memory and evaluation queries use stable image identifiers;
4. VG development data alone is used for tuning `k`, `alpha`, and gate strictness;
5. test and challenge references are not used by retrieval, prior construction, gating, COMET-QE selection, or prompt generation.

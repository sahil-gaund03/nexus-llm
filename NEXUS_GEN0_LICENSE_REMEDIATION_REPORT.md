# NEXUS Gen-0 v0.1 — Phase 3.3.2 License Remediation Preparation Report

**Date:** 2026-12-24  
**Scope:** Provenance archival & draft attribution preparation for Phase 3.3.1 audit findings *(not formal legal advice)*.  
**Updated Classification:** **`UNVERIFIED`** *(unchanged from Phase 3.3.1 — no confirmed restrictive blocker, but `stem_v3_main_manifest.json` is unavailable locally, training-time HF revisions remain unpinned, and the Meta Llama 3.1 naming-clause question requires explicit review before public upload).*

---

## 1. Training Manifest Availability & Hash Verification

| Manifest | Local Availability | Expected Hash (from logs/audit) | Observed Verification | Archive Prepared |
| --- | :---: | --- | --- | --- |
| `exp1b_curated_sft_manifest.json` | **FOUND** (outside Git: `scratch/closure_audit/exp1b/manifest.json`) | `corpus_manifest_hash = abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3` | **EXACT MATCH** (`tokenizer_sha256 = ae748482…`; raw manifest file SHA-256 = `0ba1b9ba264264c55d4bb8af0d0e6ea3ad13a609c992adf1bf9180b0753a318c`). All 3 sources show `"revision": null`. | `experiments/manifests/exp1b_curated_sft_manifest.metadata.json` *(sample question strings & raw rows omitted; metadata only)* |
| `stem_v3_main_manifest.json` | **NOT AVAILABLE LOCALLY** *(stored on Google Drive `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_manifest.json`)* | `35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a` (from `experiments/logs/nexus_20m_stem_main_report.json`) | **UNABLE TO VERIFY FILE** (only summary run log exists locally; no fabrication performed). | None created (retrieve from Drive before claiming archival completeness). |

*Note:* Historical Hugging Face commit SHAs at `2026-12-06` (Stage-1) and `2026-12-13` (Exp-1b) are **NOT verified** because `revision` was `null` in all streaming calls.

---

## 2. Draft Attribution Notices (Ready for Future Model Card / `THIRD_PARTY_NOTICES`)

> **Draft only — existing `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `README.md`, and website files were NOT modified in this phase.**

### 2.1 Cosmopedia (`Apache-2.0`)
```text
Cosmopedia (HuggingFaceTB/cosmopedia — subsets: openstax [excluding
young_children], khanacademy, auto_math_text)
Source: https://huggingface.co/datasets/HuggingFaceTB/cosmopedia
License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
Note: Synthetic educational corpus generated using Mixtral-8x7B-Instruct-v0.1.
Seed prompt outlines reference OpenStax, Khan Academy, and AutoMathText.
Training access date: 2026-12-06 (exact HF revision SHA unpinned).
```

### 2.2 FineWeb-Edu (`ODC-By-1.0` + Common Crawl Terms of Use)
```text
Contains information from FineWeb-Edu (HuggingFaceFW/fineweb-edu, config:
sample-10BT, filtered to score >= 3.5), which is made available under the
Open Data Commons Attribution License (ODC-By) v1.0:
https://opendatacommons.org/licenses/by/1.0/
Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
Notice (ODC-By 1.0 Section 4.3): Derived from Common Crawl web archives and
subject to Common Crawl Terms of Use (https://commoncrawl.org/terms-of-use).
Underlying web pages remain subject to third-party copyrights.
Training access date: 2026-12-06 (exact HF revision SHA unpinned).
```

### 2.3 SmolTalk `smol-magpie-ultra` (`Apache-2.0` + Llama 3.1 Origin Disclosure)
```text
SmolTalk — smol-magpie-ultra subset (HuggingFaceTB/smoltalk, curated to
information-seeking, reasoning, and math; <=50% supervised train tokens)
Source: https://huggingface.co/datasets/HuggingFaceTB/smoltalk
License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
Origin Disclosure: Synthetically generated using Meta Llama-3.1-405B-Instruct.
Built with Llama. See Meta Llama 3.1 Community License Agreement for upstream
model terms (https://www.llama.com/llama3_1/license/).
Training access date: 2026-12-13 (exact HF revision SHA unpinned).
```

### 2.4 GSM8K (`MIT License`)
```text
GSM8K (openai/gsm8k, config: main; train split for SFT, test split for
decontamination and evaluation)
Source: https://huggingface.co/datasets/openai/gsm8k
Upstream: https://github.com/openai/grade-school-math
License: MIT License (https://opensource.org/license/mit)
Training/eval access date: 2026-12-13 (exact HF revision SHA unpinned).
```

---

## 3. Meta Llama 3.1 Community License Verification Notes

Reviewed against Meta's Llama 3.1 Community License Agreement (authoritative published terms):
- **Synthetic data / training other models:** Permitted. Unlike Llama 2 Section `1.b.v`, Meta lifted the ban on using outputs to train or improve other language models in Llama 3.1 (subject to Acceptable Use Policy and `< 700M` monthly active users threshold).
- **Attribution obligation (Section `1.b.i`):** If distributing Llama Materials, derivative works, or products/services incorporating them, display **`"Built with Llama"`** prominently on the website/UI/docs/about page and provide a copy of the Llama 3.1 Community License Agreement.
- **Unresolved naming-clause nuance:** Section `1.b.i` states that if you use Llama 3.1 materials/outputs to train or improve an AI model that you distribute, *"Llama"* should appear at the beginning of the model's name. **Open legal question:** Whether that naming obligation propagates transitively to a model trained on a *third-party `Apache-2.0` synthetic dataset* (`HuggingFaceTB/smoltalk:smol-magpie-ultra`). Notably, Hugging Face's own `SmolLM2` series trained on `smoltalk` does not carry a `Llama-` prefix; nonetheless, legal/institutional review is recommended rather than assuming exemption.

---

## 4. Remaining Unresolved Questions

1. **Missing `stem_v3_main_manifest.json`:** Needs retrieval from Google Drive and SHA-256 verification against `35c29a21…`.
2. **Unpinned historical HF commit SHAs:** Cannot be retroactively proven from `revision: null` logs; must be disclosed transparently as unpinned Gen-0 provenance.
3. **Transitive Llama 3.1 naming clause (`1.b.i`)** for models trained on `smol-magpie-ultra` (`Apache-2.0` dataset generated by `Llama-3.1-405B-Instruct`).
4. **Common Crawl third-party web-page copyright treatment** under local jurisdiction/institutional policy for college showcase hosting.

---

## 5. Exact Actions Needed Before Public Release

1. Retrieve `stem_v3_main_manifest.json` from Google Drive, verify its hash (`35c29a21…`), and archive a metadata-only copy in `experiments/manifests/`.
2. Confirm with your college/faculty advisor whether publishing `NEXUS Gen-0 v0.1` (`Exp-1b`) as an experimental non-commercial showcase with the draft notices above (including `"Built with Llama"` and a link/copy of the Llama 3.1 Community License) satisfies institutional policy — and decide whether any naming adjustment is desired.
3. After approval, apply the draft notices to `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, the website `/docs/` & `/research/` pages, and the Hugging Face model card before Gate 3 upload.
4. For **Gen-1** (future training), pin exact 40-character HF commit SHAs in `source.py` and `sft.py` so provenance is cryptographically reproducible.

---

## 6. Updated Assessment: **`UNVERIFIED`**

- **Not `BLOCKED`:** No confirmed non-commercial, share-alike (`CC-BY-SA`), or prohibited-training clause (`Llama 2 1.b.v` lifted in Llama 3.1) blocks a non-commercial educational showcase.
- **Not `CLEAR`:** `stem_v3_main_manifest.json` is missing locally, training-time HF revisions were unpinned (`null`), and final institutional/legal sign-off on the `Llama 3.1` naming-clause nuance & notices has not occurred.

**Status:** STOP GATE active. Zero edits to existing production docs, website code, model weights, ONNX artifacts, datasets, or Git history.

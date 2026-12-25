# NEXUS Gen-0 — Phase 3.3.4: Attribution & Licensing Closure Audit

**Date:** 2026-12-24
**Scope:** Closure audit of dataset provenance, third-party licenses, Meta Llama 3.1 Section `1.b.i`, FineWeb-Edu / Common Crawl Terms of Use, draft attribution notices, and Track A vs Track B public college showcase feasibility for **NEXUS Gen-0 v0.1 (`Exp-1b`, `17,465,088` parameters)**.
**Disclaimer:** This is a technical provenance and license-documentation audit, **not formal legal advice**.
**Overall Model-Weight Redistribution Status:** **`UNVERIFIED`** *(retained until legal/institutional sign-off, naming decision, notice application, and hosting approval are completed).*

> **Status Vocabulary Used:** `VERIFIED` · `PARTIALLY VERIFIED` · `UNVERIFIED` · `REQUIRES LEGAL REVIEW` · `BLOCKED` · `READY`

---

## 1. Executive Summary

| Area | Status | Key Finding |
| --- | :---: | --- |
| **Dataset usage provenance (`Stage-1` + `Exp-1b`)** | **`VERIFIED`** | Both metadata manifests recovered and hash-matched (`35c29a21…` Stage-1, `abec0b28…` Exp-1b); **`0` Simple English Wikipedia (`CC-BY-SA-3.0 / GFDL`)** rows in Gen-0. |
| **Historical HF dataset revision SHAs** | **`UNVERIFIED`** | All 4 upstream HF dataset streams recorded `"revision": null`; exact 40-char commit SHAs at `2026-12-06` and `2026-12-13` cannot be retroactively proven. |
| **Published dataset-level licenses** | **`VERIFIED`** | Cosmopedia (`Apache-2.0`), FineWeb-Edu (`ODC-By-1.0` + Common Crawl ToU), SmolTalk `smol-magpie-ultra` (`Apache-2.0` + Llama 3.1 origin), GSM8K (`MIT`). |
| **Meta Llama 3.1 Sec `1.b.i` (naming & `"Built with Llama"`)** | **`REQUIRES LEGAL REVIEW`** | Verbatim July 23, 2024 license text fetched from `llama.com`. Explicit sentence 2 covers models trained on `"outputs or results"`; transitive applicability via third-party `Apache-2.0` dataset (`smol-magpie-ultra`) is unresolved. |
| **FineWeb-Edu / Common Crawl third-party copyrights** | **`REQUIRES LEGAL REVIEW`** | `ODC-By-1.0` is attribution-only (not share-alike), but neither `ODC-By-1.0` nor Common Crawl ToU clears underlying webpage copyrights; CC ToU Sec 9 includes broad AI/ML indemnification. |
| **Draft attribution notices** | **`READY`** | Copy-paste drafts prepared for `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, website docs, and future HF model card (not yet applied to repo/site files). |
| **Track A — Website code & research docs only** | **`READY`** *(after notices + clean rebuild)* | Static UI, MIT repo code, and benchmark reports contain no model weights. |
| **Track A — Public live browser demo serving ONNX** | **`UNVERIFIED`** *(and `REQUIRES LEGAL REVIEW`)* | Serving `model_kv_fp32_exp.onnx` (`78.40 MiB`) publicly to visitor browsers **counts as distributing/making available model weights**; requires same license clearance as Track B plus off-Pages hosting (`> 25 MiB` Cloudflare Pages limit). |
| **Track B — Public model weight downloads** | **`UNVERIFIED`** | PyTorch `.pt`, KV ONNX, and stateless ONNX all carry identical training-data obligations. `tokenizer.json` and YAML/JSON config have separate lighter exposure *(confirm before standalone upload)*. |

**Core conclusion:** No confirmed copyleft/share-alike (`CC-BY-SA`, `GPL`) or non-commercial-only restriction exists in NEXUS Gen-0 `Exp-1b`. The remaining barriers are **non-trivial attribution/upstream-terms questions** (`Llama 3.1` Sec `1.b.i` transitive naming + Common Crawl Sec 9 indemnification/third-party web copyrights), **unpinned historical HF SHAs** (disclose honestly; unrecoverable), and **applying draft notices + obtaining institutional/advisor sign-off**.

---

## 2. Evidence Inspected

### 2.1 Repository Files & Archived Manifests
1. [NEXUS_GEN0_DATASET_LICENSE_AUDIT.md](DATASET_LICENSE_AUDIT_3_3_1.md) — Phase 3.3.1 audit.
2. [NEXUS_GEN0_LICENSE_REMEDIATION_REPORT.md](LICENSE_REMEDIATION_3_3_2.md) — Phase 3.3.2 remediation prep.
3. [NEXUS_GEN0_PHASE3_3_3_PROVENANCE_RECOVERY.md](PROVENANCE_RECOVERY_3_3_3.md) — Phase 3.3.3 Drive recovery report.
4. [experiments/manifests/stem_v3_main_manifest.metadata.json](../../experiments/manifests/stem_v3_main_manifest.metadata.json) — Stage-1 archive (`corpus_manifest_hash = 35c29a21…`, raw file SHA-256 `2daeed72…`, `created_utc = 2026-12-06T12:17:10.696517+00:00`).
5. [experiments/manifests/exp1b_curated_sft_manifest.metadata.json](../../experiments/manifests/exp1b_curated_sft_manifest.metadata.json) — Exp-1b archive (`corpus_manifest_hash = abec0b28…`, raw file SHA-256 `0ba1b9ba…`, `created_utc = 2026-12-13T09:56:42.688652+00:00`).
6. [experiments/logs/nexus_20m_stem_main_report.json](../../experiments/logs/nexus_20m_stem_main_report.json) — Stage-1 training UTC (`2026-12-06T12:17:15.163034+00:00` to `2026-12-06T14:18:28.419750+00:00`).
7. [NEXUS_EXPERIMENT_COMPARISON_REPORT.md](../experiments/EXPERIMENT_COMPARISON.md) — Verified checkpoint SHA-256s (`Stage-1`: `13af876a…`, `Exp-1b`: `a6eb2e76…`, `tokenizer.json`: `ae748482…`).
8. [docs/DATA_CARD.md](../DATA_CARD.md) — Note: **currently outdated**; documents legacy 5M `main_v2` (with `wikimedia/wikipedia`), not Gen-0 `Exp-1b`.
9. [docs/THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) — Frontend npm lockfile licenses complete; Section 3 datasets marked pending verification.
10. [README.md](../../README.md), [LICENSE](../../LICENSE) (`MIT License`, `Copyright (c) 2026 NEXUS-LLM Contributors`), [docs/GEN0_RELEASE_CHECKLIST.md](../GEN0_RELEASE_CHECKLIST.md), [web/src/config/releaseArtifacts.ts](../../web/src/config/releaseArtifacts.ts), [web/public/_headers](../../web/public/_headers).

### 2.2 Authoritative Primary External Sources Fetched (2026-12-24)
- Meta Llama 3.1 Community License Agreement (July 23, 2024): `https://www.llama.com/llama3_1/license/` (full text fetched)
- Common Crawl Terms of Use: `https://commoncrawl.org/terms-of-use` (excerpts fetched)
- Open Data Commons Attribution License v1.0 (Sec 4.3 notice): `https://opendatacommons.org/licenses/by/1.0/` (search excerpt verified)
- HuggingFaceTB/cosmopedia card: `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia`
- HuggingFaceFW/fineweb-edu card: `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (`doi:10.57967/hf/2497`)
- HuggingFaceTB/smoltalk card: `https://huggingface.co/datasets/HuggingFaceTB/smoltalk` (`arXiv:2502.02737`)
- `openai/grade-school-math` LICENSE (`MIT`, `Copyright (c) 2021 OpenAI`): `https://github.com/openai/grade-school-math`
- Cloudflare Pages static asset limits (`25 MiB` hard per-file cap): `developers.cloudflare.com`

---

## 3. Dataset-Wise Audit Findings

### Summary Matrix

| Dataset | Config / Subset Used | Manifest Usage | Published License | Generator / Upstream Origin | Historical HF SHA | Status |
| --- | --- | --- | --- | --- | :---: | :---: |
| **`HuggingFaceTB/cosmopedia`** | `openstax` (excl. `young_children`), `khanacademy`, `auto_math_text` | Stage-1: `10k + 12k + 8k = 30k` of `55k` raw kept (`54.55%` pre-filter docs); feeds portion of `1,200` `Exp-1b` `stem_replay` rows | **`Apache-2.0`** | Synthetic via `Mixtral-8x7B-Instruct-v0.1`; seeded from OpenStax, Khan Academy & AutoMathText outlines | `null` | **`PARTIALLY VERIFIED`** *(permissive license confirmed; SHA unpinned)* |
| **`HuggingFaceFW/fineweb-edu`** | `sample-10BT`, `score >= 3.5` | Stage-1: `25k` of `55k` raw kept (`45.45%` pre-filter docs); feeds portion of `1,200` `Exp-1b` `stem_replay` rows | **`ODC-By-1.0`** + **Common Crawl ToU** | Filtered Common Crawl web archives (2013–2024 dumps) | `null` | **`REQUIRES LEGAL REVIEW`** *(third-party webpage copyright + CC ToU Sec 9 + SHA unpinned)* |
| **`HuggingFaceTB/smoltalk`** | `smol-magpie-ultra` (curated: `information-seeking`, `reasoning`, `math`) | `Exp-1b` SFT: `3,566` train rows (`767,419` sup. tok = `49.65%`); `196` val rows (`41,728` sup. tok = `60.86%`) | **`Apache-2.0`** *(dataset)* | Synthetic Magpie pipeline via Meta **`Llama-3.1-405B-Instruct`** | `null` | **`REQUIRES LEGAL REVIEW`** *(Llama 3.1 Sec `1.b.i` transitive naming & notice + SHA unpinned)* |
| **`openai/gsm8k`** | `main` (`train` SFT; `test` decontam & eval) | `Exp-1b` SFT: `6,563` train rows (`562,804` sup. tok = `36.41%`); `319` val rows (`26,838` sup. tok = `39.14%`); `test[:100]` eval | **`MIT License`** (`Copyright (c) 2021 OpenAI`) | Human-authored grade-school math word problems | `null` | **`PARTIALLY VERIFIED`** *(permissive license confirmed; SHA unpinned)* |

*Note on Stage-1 token breakdown:* `stem_v3_main_manifest.metadata.json` records `max_kept_records` per source (`10k`, `12k`, `8k`, `25k`) and aggregate totals (`54,755` kept total, `52,012` train docs / `54,104,334` tokens, `2,743` val docs / `2,750,819` tokens), **not** per-source post-filter document or token shares. Exact per-source Stage-1 token percentages are therefore **unavailable / not fabricated**. Similarly, `Exp-1b` `stem_replay` (`1,200` rows, `215,317` sup. tok = `13.93%`) mixes all four Stage-1 sources without per-subsource counts recorded in the manifest.

---

### A. Cosmopedia (`HuggingFaceTB/cosmopedia`)
- **Actual usage:** Stage-1 `train` split (`openstax` excl. `young_children`: `10,000` kept, `khanacademy`: `12,000` kept, `auto_math_text`: `8,000` kept; accessed `2026-12-06T12:17:10Z`). Portion also appears in `Exp-1b` `stem_replay`.
- **Official source & authors:** `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia`; Loubna Ben Allal, Anton Lozhkov, Guilherme Penedo, Thomas Wolf, and Leandro von Werra (Feb 2024).
- **License:** **`Apache-2.0`** (explicit on HF card).
- **Attribution requirements:** Standard Apache-2.0 notice, license link, and dataset credit. Note synthetic origin (`Mixtral-8x7B-Instruct-v0.1`, also `Apache-2.0`).
- **Model-weight redistribution:** No share-alike/copyleft obligations under `Apache-2.0`.
- **Third-party copyright concerns:** Low-to-moderate nuance: prompts referenced public/scraped educational outlines (OpenStax, Khan Academy, AutoMathText snippets) fed into `Mixtral-8x7B-Instruct-v0.1`. Hugging Face packages the generated synthetic text under `Apache-2.0`. No evidence of verbatim third-party textbook redistribution in Gen-0 manifests, though seed-source provenance is documented honestly.
- **Missing historical revision SHA:** `"revision": null` — unverifiable retroactively.
- **Status:** **`PARTIALLY VERIFIED`** *(license & authors `VERIFIED`; historical SHA `UNVERIFIED`).*

### B. FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)
- **Actual usage:** Stage-1 `sample-10BT`, `train` split, filtered strictly to `score >= 3.5` (`25,000` kept; accessed `2026-12-06T12:17:10Z`). Portion also appears in `Exp-1b` `stem_replay`.
- **Official source & authors:** `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (`doi:10.57967/hf/2497`, `arXiv:2406.17557`); Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, and Thomas Wolf (2024), Hugging Face.
- **License:** **`ODC-By-1.0`** + **Common Crawl Terms of Use**.
- **Attribution requirements:** `ODC-By-1.0` Section 4.3 notice referencing database name, license link, and Common Crawl ToU.
- **Model-weight redistribution & third-party copyright:** Analyzed in detail in Section 5 below.
- **Missing historical revision SHA:** `"revision": null` — unverifiable retroactively.
- **Status:** **`REQUIRES LEGAL REVIEW`** *(dataset license `VERIFIED`; underlying third-party webpage copyright & CC ToU Sec 9 indemnity unresolved; historical SHA `UNVERIFIED`).*

### C. SmolTalk (`HuggingFaceTB/smoltalk` — `smol-magpie-ultra`)
- **Actual usage:** `Exp-1b` SFT `smol-magpie-ultra` config only (**not** the mixed `all` config), `train` split (`3,762` kept pre-split; `3,566` train rows / `49.65%` supervised train tokens; `196` val rows / `60.86%` supervised val tokens; accessed `2026-12-13T09:56:42Z`). Curation dropped `code_block`, `meta_refusal`, `trailing_followup`, `data_analysis`, low-quality rows, duplicates (`2,359`), and decontaminated hits (`4` smoltalk rows).
- **Official source & authors:** `https://huggingface.co/datasets/HuggingFaceTB/smoltalk` (`arXiv:2502.02737`); Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Andrés Marafioti, Hynek Kydlíček, Agustín Piqueres Lajarín, Vaibhav Srivastav, Joshua Lochner, Caleb Fahlgren, Xuan-Son Nguyen, Clémentine Fourrier, Ben Burtenshaw, Hugo Larcher, Haojun Zhao, Cyril Zakka, Mathieu Morlon, Colin Raffel, Leandro von Werra, and Thomas Wolf (2025).
- **License (dataset card verbatim):** *"All the new datasets (Smol-Magpie-Ultra, Smol-contraints, Smol-rewrite, Smol-summarize) are licensed under Apache 2.0."*
- **Generator origin (card verbatim):** *"400K samples generated using the Magpie pipeline with /Llama-3.1-405B-Instruct."*
- **Attribution & model-weight redistribution:** Analyzed in detail in Section 4 below.
- **Missing historical revision SHA:** `"revision": null` — unverifiable retroactively.
- **Status:** **`REQUIRES LEGAL REVIEW`** *(dataset license `VERIFIED`; Llama 3.1 Sec `1.b.i` transitive naming & notice applicability unresolved; historical SHA `UNVERIFIED`).*

### D. GSM8K (`openai/gsm8k` — `main`)
- **Actual usage:** `Exp-1b` SFT `main` config, `train` split (`6,882` kept pre-split; `6,563` train rows / `36.41%` sup. tokens; `319` val rows / `39.14%` sup. tokens; accessed `2026-12-13T09:56:42Z`), plus `test` split for question-only decontamination (`1` hit dropped) and `gsm8k_test[:100]` evaluation.
- **Official source & copyright:** `https://huggingface.co/datasets/openai/gsm8k` (upstream `https://github.com/openai/grade-school-math`); **`Copyright (c) 2021 OpenAI`**; paper Cobbe et al. (2021).
- **License:** **`MIT License`**.
- **Attribution requirements:** Retain MIT copyright and permission notice (`Copyright (c) 2021 OpenAI`).
- **Model-weight redistribution:** Permitted without restriction beyond retaining the MIT notice.
- **Third-party copyright concerns:** None identified; OpenAI originally authored/curated the dataset under MIT.
- **Missing historical revision SHA:** `"revision": null` — unverifiable retroactively.
- **Status:** **`PARTIALLY VERIFIED`** *(license & copyright `VERIFIED`; historical SHA `UNVERIFIED`).*

---

## 4. Meta Llama 3.1 Community License — Section `1.b.i` Analysis

**Authoritative source fetched verbatim (2026-12-24):** `https://www.llama.com/llama3_1/license/` (**Llama 3.1 Version Release Date: July 23, 2024**).

> **Correction to earlier summaries:** Some secondary web summaries and earlier search snippets conflated **Llama 3** (`"Llama 3"`) with **Llama 3.1** (`"Llama"`) or misnumbered this clause as `1.b.ii` or `2.b.i`. The **actual verbatim Llama 3.1 Community License** places both the `"Built with Llama"` clause and the `"Llama"` model-naming clause in **Section `1.b.i`**, and uses **`"Llama"`** (not `"Llama 3"`).

### 4.1 Explicit Verbatim License Wording

- **Acceptance preamble:**
  > *"By clicking “I Accept” below or by using or distributing any portion or element of the Llama Materials, you agree to be bound by this Agreement."*
- **Definitions:**
  - `“Llama 3.1”` means Meta's foundational large language models, model code, trained weights, inference/training/fine-tuning code, etc. distributed at `https://llama.com/llama-downloads`.
  - `“Llama Materials”` means Meta's proprietary `Llama 3.1` and `Documentation` (and any portion thereof) made available under the Agreement. *(Notice: `"outputs or results"` is **not** inside the definition of `"Llama Materials"` — it is named separately in Sec `1.b.i` sentence 2, Sec `3`, and Sec `5.c`.)*
- **Section `1.b.i` (verbatim):**
  > *"If you distribute or make available the Llama Materials (or any derivative works thereof), or a product or service (including another AI model) that contains any of them, you shall (A) provide a copy of this Agreement with any such Llama Materials; and (B) prominently display “Built with Llama” on a related website, user interface, blogpost, about page, or product documentation. **If you use the Llama Materials or any outputs or results of the Llama Materials to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available, you shall also include “Llama” at the beginning of any such AI model name.**"*
- **Section `1.b.iii` (verbatim):**
  > *"You must retain in all copies of the Llama Materials that you distribute the following attribution notice within a “Notice” text file distributed as a part of such copies: “Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.”"*
- **Section `1.b.iv`:** Compliance with applicable laws and the Acceptable Use Policy (`https://llama.com/llama3_1/use-policy`).
- **Section `2` (700M MAU):** Commercial license required only above `700 million` monthly active users as of release date *(clearly inapplicable to a college showcase)*.
- **Section `5.a` (Trademark license):**
  > *"Meta hereby grants you a license to use “Llama” (the “Mark”) solely as required to comply with the last sentence of Section 1.b.i. You will comply with Meta’s brand guidelines... All goodwill arising out of your use of the Mark will inure to the benefit of Meta."*
- **Section `5.c`:** Termination upon IP litigation against Meta alleging Llama Materials or Llama 3.1 outputs infringe; third-party indemnification for Licensee's use/distribution of Llama Materials.

### 4.2 Obligations vs Interpretation vs Unresolved Legal Questions

| Issue | Explicit Text Says | NEXUS Gen-0 Facts | Assessment |
| --- | --- | --- | :---: |
| **Synthetic data / distillation permitted?** | Yes — Llama 3.1 contains **no** ban like Llama 2 Sec `1.b.v` on training other AI models using outputs. | `Exp-1b` trained on `smol-magpie-ultra` (`49.65%` SFT sup. tokens; `0%` of Stage-1). | **`VERIFIED`** *(permitted subject to conditions below)* |
| **`"Built with Llama"` attribution** | Applies when distributing Llama Materials, derivatives, or products/services containing them (`1.b.i` sentence 1). | NEXUS contains **zero** Llama weights/code, only outputs via third-party `Apache-2.0` dataset. Still, displaying `"Built with Llama"` is low-cost and transparent. | **`REQUIRES LEGAL REVIEW`** *(recommended defensively in docs/UI/model card)* |
| **Model name starting with `"Llama"`** | Sentence 2 says *"any outputs or results of the Llama Materials"* used to train/improve a distributed AI model trigger putting **`"Llama"`** at the beginning of the model name. | **Does this bind NEXUS transitively?** NEXUS never clicked "I Accept", never accessed `Llama Materials`, and obtained `smol-magpie-ultra` under `Apache-2.0` from Hugging Face. *Industry observation (NOT legal advice):* Hugging Face's own `SmolLM2-*` models trained on `smoltalk` do **not** start with `"Llama"`. | **`REQUIRES LEGAL REVIEW`** *(do NOT assume exemption without advisor/legal sign-off)* |
| **Copy of Agreement / Notice file (`1.b.i(A)`, `1.b.iii`)** | Literally triggered by distributing `"Llama Materials"` (not outputs alone). | Providing a link/copy reference to the Llama 3.1 Community License inside `THIRD_PARTY_NOTICES.md` and model card is safe and transparent. | **`PARTIALLY VERIFIED`** *(strictly inapplicable unless outputs deemed "Llama Materials", included defensively)* |
| **700M MAU commercial threshold (Sec `2`)** | Applies if >700M MAU. | Non-commercial college showcase. | **`VERIFIED`** *(not triggered)* |
| **Acceptable Use Policy (Sec `1.b.iv`)** | Incorporated by reference for Licensees. | NEXUS is an educational Q&A showcase with no harmful purpose; avoid prohibited uses regardless. | **`VERIFIED`** *(aligned; no conflict found)* |

**Practical takeaway:** Adding `"Built with Llama"` disclosure + license link is easy and safe. **Renaming the distributed model (e.g., `Llama-NEXUS-Gen0`) vs keeping `NEXUS Gen-0` with upstream disclosure** is strictly a **legal/institutional decision (`REQUIRES LEGAL REVIEW`)**.

---

## 5. FineWeb-Edu & Common Crawl Analysis

### 5.1 Separating Dataset-Level License from Third-Party Source Content

There are **three distinct legal layers** in `HuggingFaceFW/fineweb-edu`:

| Layer | Owner / Publisher | Governing Terms | Key Implication |
| --- | --- | --- | --- |
| **1. Dataset curation, metadata & edu-score annotations** | HuggingFaceFW (Lozhkov et al.) | **`ODC-By-1.0`** (`https://opendatacommons.org/licenses/by/1.0/`) | **Attribution-only** (not share-alike). Exact Sec 4.3 notice pattern: *"Contains information from DATABASE NAME which is made available under the ODC Attribution License."* |
| **2. Crawled web archive access** | Common Crawl Foundation | **Common Crawl Terms of Use** (`https://commoncrawl.org/terms-of-use`) | Limited license to access/use Service; **Sec 2(d)** prohibits violating third-party IP; **Sec 3** disclaims lawfulness/accuracy & urges legal counsel; **Sec 6** `"AS IS"` + California Civil Code § 1542 release; **Sec 9** requires **indemnifying Common Crawl** against third-party claims specifically including **`(ii)` AI Systems / LLMs, `(iii)` Generated Content, `(iv)` IP infringement, `(vi)` copyrights (books, lyrics, creative content), and `(vii)` end-user actions**. |
| **3. Individual scraped webpages** | Millions of individual website authors/publishers | **Individual copyright / site ToS** (not cleared by HF or CC) | **Neither** `ODC-By-1.0` nor Common Crawl ToU grants permission to ignore underlying copyrights in individual webpages. |

### 5.2 Implications for Redistributing Trained Model Weights
- **Not share-alike:** `ODC-By-1.0` does **not** force NEXUS weights to be released under ODC-By or open-sourced.
- **Third-party copyright & jurisdiction:** Whether training a `17.46M`-parameter research model on Common Crawl-derived educational text (`25k` filtered docs in Stage-1, `score >= 3.5`) and redistributing the weights is protected by fair use, TDM exceptions, or similar doctrines depends on **applicable national copyright law** (e.g., US, EU, India) and **college/institutional policy**. Because **NEXUS Gen-0** is small (`17.46M` params) and filtered to educational content, practical memorization risk is lower than frontier LLMs, **but that is a technical observation, not legal clearance**.
- **Indemnification exposure (Common Crawl Sec 9):** Applies to Common Crawl's terms when using Crawled Content to train/deploy AI systems. Public distribution/end-user exposure should be reviewed by faculty/institution.
- **Status:** **`REQUIRES LEGAL REVIEW`**.

---

## 6. Draft Attribution Notices *(DRAFT ONLY — Not Yet Applied)*

> **Change control:** Per Phase 3.3.4 rules, **`docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `README.md`, and website files were NOT modified.** Apply these drafts only after explicit user approval.

### 6.1 Draft for `docs/DATA_CARD.md` *(Gen-0 `Exp-1b` Section — Separate from Legacy 5M `main_v2`)*

```markdown
## NEXUS Gen-0 v0.1 (`Exp-1b`) Corpus & Provenance

> **Important:** The Gen-0 v0.1 (`Exp-1b`) model does **NOT** use the legacy
> 5M `main_v2` mix and contains **zero** `wikimedia/wikipedia` (`CC-BY-SA-3.0 /
> GFDL`) data. Legacy `main_v2` details are preserved separately below solely
> for historical 5M experiment records.

### Provenance Summary
- **Stage-1 Pretraining (`nexus-20m-stem-main`):**
  - Manifest archive: `experiments/manifests/stem_v3_main_manifest.metadata.json`
  - Pipeline `corpus_manifest_hash`: `35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a`
  - Source manifest file SHA-256: `2daeed7250ac3c2a6e8bfa88d0d4b556ff62847982e8a7c35fc602e8b14507d2`
  - Dataset build UTC: `2026-12-06T12:17:10.696517+00:00`
  - Training run UTC: `2026-12-06T12:17:15Z` to `2026-12-06T14:18:28Z`
  - Totals: `52,012` train docs (`54,104,334` tokens, `28` shards); `2,743` val docs (`2,750,819` tokens, `2` shards); `0` exact overlap.
- **Stage-2 SFT (`Exp-1b`, `exp1b_curated_sft_run`):**
  - Manifest archive: `experiments/manifests/exp1b_curated_sft_manifest.metadata.json`
  - Pipeline `corpus_manifest_hash`: `abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3`
  - Source manifest file SHA-256: `0ba1b9ba264264c55d4bb8af0d0e6ea3ad13a609c992adf1bf9180b0753a318c`
  - Dataset build UTC: `2026-12-13T09:56:42.688652+00:00` (training run date: `2026-12-13`)
  - Totals: `11,329` train rows (`1,545,540` supervised tokens); `515` val rows (`68,566` supervised tokens); `0` canonical overlap.
- **Shared Tokenizer SHA-256:** `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`

### Datasets Used
1. **Cosmopedia** (`HuggingFaceTB/cosmopedia` — `openstax` excl. `young_children` [10,000 kept], `khanacademy` [12,000 kept], `auto_math_text` [8,000 kept]; `train` split).
   - License: `Apache-2.0` (`https://www.apache.org/licenses/LICENSE-2.0`).
   - Source: `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia`
   - Origin note: Synthetic textbooks/lessons generated by `Mixtral-8x7B-Instruct-v0.1` from educational seed outlines (OpenStax, Khan Academy, AutoMathText).
   - Citation: Ben Allal, L., Lozhkov, A., Penedo, G., Wolf, T., & von Werra, L. (2024). *Cosmopedia*.
   - Access date: `2026-12-06` (`revision: null` — HF commit SHA not pinned).

2. **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu` — `sample-10BT`, `train` split, filtered to `score >= 3.5` [25,000 kept]).
   - License: `ODC-By-1.0` (`https://opendatacommons.org/licenses/by/1.0/`) + Common Crawl Terms of Use (`https://commoncrawl.org/terms-of-use`).
   - Source: `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (`doi:10.57967/hf/2497`).
   - Third-party caveat: Derived from Common Crawl web archives. Individual underlying webpages remain subject to third-party copyrights; neither ODC-By-1.0 nor Common Crawl clears rights in source webpages.
   - Citation: Lozhkov, A., Ben Allal, L., von Werra, L., & Wolf, T. (2024). *FineWeb-Edu: the Finest Collection of Educational Content*.
   - Access date: `2026-12-06` (`revision: null` — HF commit SHA not pinned).

3. **SmolTalk — `smol-magpie-ultra` subset** (`HuggingFaceTB/smoltalk`, `train` split; curated to `information-seeking`, `reasoning`, `math`; `3,566` train rows / `49.65%` supervised train tokens; `196` val rows / `60.86%` supervised val tokens).
   - License (dataset): `Apache-2.0` (`https://www.apache.org/licenses/LICENSE-2.0`).
   - Source: `https://huggingface.co/datasets/HuggingFaceTB/smoltalk` (`arXiv:2502.02737`).
   - Synthetic-origin disclosure: Generated using the Magpie pipeline with Meta `Llama-3.1-405B-Instruct`. Built with Llama (upstream model terms: `https://www.llama.com/llama3_1/license/`).
   - Citation: Ben Allal, L., et al. (2025). *SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model*.
   - Access date: `2026-12-13` (`revision: null` — HF commit SHA not pinned).

4. **GSM8K** (`openai/gsm8k` — `main` config; `train` split [`6,563` train rows / `36.41%` sup. tokens; `319` val rows]; `test` split for decontamination & eval).
   - License: `MIT License` (`Copyright (c) 2021 OpenAI`, `https://opensource.org/license/mit`).
   - Source: `https://huggingface.co/datasets/openai/gsm8k` (upstream `https://github.com/openai/grade-school-math`).
   - Citation: Cobbe, K., et al. (2021). *Training Verifiers to Solve Math Word Problems*.
   - Access date: `2026-12-13` (`revision: null` — HF commit SHA not pinned).

### Unpinned Revision Disclosure
All four Hugging Face dataset streams were loaded with `revision=None` during Gen-0 data preparation (`2026-12-06` and `2026-12-13`). Historical 40-character Hugging Face commit SHAs were not captured at download time and **cannot be retroactively verified**. Exact metadata manifests and SHA-256 hashes recorded at build time are archived in `experiments/manifests/`. Future Gen-1 runs will pin immutable 40-character HF commit SHAs.
```

### 6.2 Draft for `docs/THIRD_PARTY_NOTICES.md` *(Replace Section 3 Only After Approval)*

```markdown
## 3. Training & Evaluation Dataset Notices (Gen-0 v0.1 / `Exp-1b`)

> **Notice status:** Prepared under Phase 3.3.4. Upstream licensing review for
> model-weight redistribution (Meta Llama 3.1 Sec `1.b.i` transitive naming &
> Common Crawl third-party webpage copyright) remains pending institutional /
> legal sign-off. All dataset revisions were unpinned (`revision: null`) at
> Gen-0 training time and cannot be retroactively verified.

- **Cosmopedia** (`HuggingFaceTB/cosmopedia`: `openstax` [excl. `young_children`], `khanacademy`, `auto_math_text`)
  - Source: https://huggingface.co/datasets/HuggingFaceTB/cosmopedia
  - License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
  - Synthetic educational data generated using `Mixtral-8x7B-Instruct-v0.1` from educational seed outlines. Authors: Loubna Ben Allal, Anton Lozhkov, Guilherme Penedo, Thomas Wolf, Leandro von Werra (2024). Accessed: `2026-12-06` (HF commit SHA unpinned).

- **FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`: `sample-10BT`, `score >= 3.5`)
  - Contains information from FineWeb-Edu (`doi:10.57967/hf/2497`), which is made available under the Open Data Commons Attribution License (ODC-By) v1.0 (https://opendatacommons.org/licenses/by/1.0/).
  - Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
  - Authors: Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, Thomas Wolf (2024).
  - Subject to Common Crawl Terms of Use (https://commoncrawl.org/terms-of-use). Underlying third-party webpages remain subject to their respective copyright owners' rights and terms. Accessed: `2026-12-06` (HF commit SHA unpinned).

- **SmolTalk — `smol-magpie-ultra`** (`HuggingFaceTB/smoltalk`)
  - Source: https://huggingface.co/datasets/HuggingFaceTB/smoltalk
  - Dataset License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
  - Authors: Loubna Ben Allal et al., *SmolLM2* (`arXiv:2502.02737`, 2025).
  - Origin Disclosure: Synthetically generated via Magpie using Meta `Llama-3.1-405B-Instruct`. Built with Llama. Upstream model license reference: Meta Llama 3.1 Community License Agreement (July 23, 2024), https://www.llama.com/llama3_1/license/. Accessed: `2026-12-13` (HF commit SHA unpinned).

- **GSM8K** (`openai/gsm8k`: `main`)
  - Source: https://huggingface.co/datasets/openai/gsm8k (upstream: https://github.com/openai/grade-school-math)
  - License: MIT License — Copyright (c) 2021 OpenAI (https://opensource.org/license/mit).
  - Accessed: `2026-12-13` (HF commit SHA unpinned).
```

### 6.3 Draft for Website Documentation (`/docs/` and `/about/` Footer Note)

```markdown
### Data Provenance & Attribution
NEXUS Gen-0 v0.1 (`Exp-1b`, `17,465,088` params) was trained from scratch using:
- **Cosmopedia** (`openstax`, `khanacademy`, `auto_math_text`) — Apache-2.0, Hugging Face (`Mixtral-8x7B-Instruct-v0.1` synthetic outputs).
- **FineWeb-Edu** (`sample-10BT`, `score >= 3.5`) — ODC-By-1.0, HuggingFaceFW; contains information from FineWeb-Edu derived from Common Crawl archives (subject to Common Crawl Terms of Use and underlying third-party webpage rights).
- **SmolTalk** (`smol-magpie-ultra` subset) — Apache-2.0, Hugging Face; synthetically generated with Meta `Llama-3.1-405B-Instruct`. **Built with Llama** (see [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)).
- **GSM8K** (`main`) — MIT License, Copyright (c) 2021 OpenAI.

*Disclosure:* Historical Hugging Face commit SHAs were not pinned during Gen-0 data streaming (`2026-12-06` and `2026-12-13`) and cannot be retroactively verified. Build-time metadata manifests and SHA-256 hashes are published in `experiments/manifests/`. See `/docs/` and `THIRD_PARTY_NOTICES.md` for full notices and caveats. This model contains no `Simple English Wikipedia` (`CC-BY-SA-3.0 / GFDL`) data.
```

### 6.4 Draft for Future Hugging Face Model Card (`README.md`)

*(Do NOT upload until Gate 3 approval and legal/institutional sign-off on model naming + weight redistribution.)*

```markdown
---
tags:
- educational
- small-language-model
- from-scratch
- onnx
- experimental
# NOTE: Set final `license:` tag (e.g., `mit` or `other` with license_name) ONLY after
# institutional/legal review of Llama 3.1 Sec 1.b.i & Common Crawl caveats.
datasets:
- HuggingFaceTB/cosmopedia
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/smoltalk
- openai/gsm8k
---

# [FINAL APPROVED MODEL NAME] — NEXUS Gen-0 v0.1 (`Exp-1b`)

Experimental `17,465,088`-parameter decoder-only Transformer trained from scratch in PyTorch for an educational college showcase. **Not** a general-purpose assistant; multi-step arithmetic accuracy on `gsm8k_test[:100]` is **0/100** genuine solutions (`2/100` accidental echo/guess hits).

## Training Data & Attribution
- **Stage-1 (`2026-12-06`, manifest hash `35c29a21…`):** `HuggingFaceTB/cosmopedia` (`openstax` excl. `young_children`, `khanacademy`, `auto_math_text`; `Apache-2.0`, synthetic via `Mixtral-8x7B-Instruct-v0.1`) and `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.5`; `ODC-By-1.0`, `doi:10.57967/hf/2497`, subject to Common Crawl Terms of Use and third-party webpage rights). Contains information from FineWeb-Edu, made available under ODC-By v1.0.
- **Stage-2 SFT (`2026-12-13`, manifest hash `abec0b28…`):** `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`, `Apache-2.0`, synthetically generated via Meta `Llama-3.1-405B-Instruct`; **Built with Llama** — see https://www.llama.com/llama3_1/license/), `openai/gsm8k` (`main`, `MIT License`, Copyright (c) 2021 OpenAI), and Stage-1 `stem_replay` (`1,200` train-only rows).
- **No Wikipedia:** Gen-0 `Exp-1b` contains zero `wikimedia/wikipedia` (`CC-BY-SA-3.0 / GFDL`) data.
- **Unpinned Revisions:** Upstream HF dataset commit SHAs were `null` at build time and cannot be retroactively verified. Build-time metadata manifests are archived in the project repository.

## Legal & Safety Caveats
- Third-party webpage rights in Common Crawl-derived FineWeb-Edu are not independently cleared by ODC-By-1.0 or Common Crawl Terms of Use.
- `Llama 3.1` Section `1.b.i` attribution/naming obligations for third-party synthetic datasets should be reviewed alongside institutional policy before commercial or downstream reuse.
- Tokenizer (`ae748482…`), FP32 KV ONNX (`fe74d3ca…`), and stateless ONNX (`248ec106…`) digests are published in the repository release manifest.
```

---

## 7. Public Showcase Release Assessment — Track A vs Track B

### 7.1 Crucial Legal & Technical Reality Check
1. **ONNX conversion does NOT remove licensing obligations:** Converting PyTorch weights (`.pt`) to `model_kv_fp32_exp.onnx` or `model_fp32.onnx` creates a format-converted copy of the **exact same trained weights**. Every dataset/license obligation applies identically to `.pt` and `.onnx`.
2. **Public browser inference IS weight distribution:** For client-side WebAssembly inference, every visitor's browser **downloads the full `78.40 MiB` `model_kv_fp32_exp.onnx` file**. Serving it on a public URL — even without a "Download" button — constitutes **distributing / making available** the trained model weights.
3. **Cloudflare Pages hard file-size limit:** Single static assets on Cloudflare Pages cannot exceed **`25 MiB`** (all plans). `model_kv_fp32_exp.onnx` (`78.40 MiB`) and `model_fp32.onnx` (`78.69 MiB`) **must** be hosted outside Pages static assets (e.g., pinned Hugging Face Hub repo or Cloudflare R2) — never inside `web/out/`.
4. **Never substitute:** Per project integrity rules, never replace NEXUS Gen-0 with an external LLM API, mock responder, or different pretrained model.

### 7.2 Track A — Public Website & Live Demo

| Component | Contains Trained Weights? | Hosting Limit Check | Status | Notes |
| --- | :---: | :---: | :---: | --- |
| **Public GitHub repo** (code, `web/`, tests, docs, metadata manifests) | **No** *(weights/datasets gitignored)* | OK | **`READY`** *(after notices + pre-commit audit)* | Code is `MIT License`. Verify zero `.pt`/`.onnx`/`.jsonl`/secrets staged. |
| **Cloudflare Pages website** (`/`, `/playground/`, `/research/`, `/benchmarks/`, `/architecture/`, `/docs/`, `/about/`) | **No** *(unpinned `web/out/` has zero ONNX files)* | OK (`< 25 MiB`/file) | **`READY`** *(after clean rebuild without `NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE`)* | Current local `web/out/` built WITH `/artifacts` for demo server `task-2687` — **do NOT deploy that build**. |
| **Live browser inference** (public URL serving `model_kv_fp32_exp.onnx` + `tokenizer.json`) | **YES** (`78.40 MiB` downloaded to every visitor) | Needs external host (`HF Hub` or `R2`) + verified CORS/CSP | **`UNVERIFIED`** (`REQUIRES LEGAL REVIEW`) | Cannot bypass weight-redistribution review simply by calling it a "demo." |
| **Controlled college showcase alternative (in-person / campus-restricted demo)** | Runs real local `Exp-1b` (`http://127.0.0.1:3000` or advisor-approved private/gated URL) | Already working locally via `task-2687` | **`READY`** *(for in-person/local evaluation)* | Fastest legitimate way to demonstrate **real** NEXUS Gen-0 live while formal sign-off for public hosting is completed. |

### 7.3 Track B — Public Model Downloads

| Artifact | Size | SHA-256 | Contains Learned Weights? | Redistribution Status | Rationale |
| --- | ---: | --- | :---: | :---: | --- |
| **PyTorch checkpoint** (`exp1b_curated_sft_run/checkpoints/best_val.pt`) | `211,819,211` B | `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872` | **YES** | **`UNVERIFIED`** (`REQUIRES LEGAL REVIEW`) | Full `Exp-1b` weights; requires Llama 3.1 Sec `1.b.i` naming decision + CC/FineWeb-Edu institutional sign-off + attribution card. |
| **FP32 KV ONNX** (`model_kv_fp32_exp.onnx`) | `82,209,937` B (`78.40 MiB`) | `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90` | **YES** | **`UNVERIFIED`** (`REQUIRES LEGAL REVIEW`) | Format conversion of identical `Exp-1b` weights; identical obligations. |
| **Stateless FP32 ONNX** (`model_fp32.onnx`) | `82,515,843` B (`78.69 MiB`) | `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6` | **YES** | **`UNVERIFIED`** (`REQUIRES LEGAL REVIEW`) | Same weights, stateless graph; identical obligations. |
| **Tokenizer** (`tokenizer.json`) | `539,594` B | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | No neural weights *(BPE vocab learned from Stage-1 corpus: Cosmopedia + FineWeb-Edu)* | **`PARTIALLY VERIFIED`** | Lower risk than neural weights (8k merge table/tokens), but derived from Stage-1 corpus; ship alongside Stage-1 `ODC-By-1.0` / `Apache-2.0` notices (no Llama 3.1 involvement). |
| **Model config** (`configs/model_nexus_20m.yaml` / JSON config) | Tiny | — | **No** (architecture hyperparameters only) | **`READY`** | Covered by repo `MIT License`. |

---

## 8. Remaining Blockers, Required Approvals & Exact Next Actions

### Licensing / Governance Blockers
1. **`REQUIRES LEGAL REVIEW` — Meta Llama 3.1 Sec `1.b.i` naming decision:** Faculty advisor / institutional legal reviewer decides whether to keep name `NEXUS Gen-0` with `"Built with Llama"` + license disclosure (citing non-privity / `Apache-2.0` third-party dataset), OR defensively prefix distributed model name with `"Llama"` (e.g., `Llama-NEXUS-Gen0`).
2. **`REQUIRES LEGAL REVIEW` — FineWeb-Edu / Common Crawl policy sign-off:** Confirm institutional/advisor acceptance of Common Crawl ToU Sec 9 indemnity & third-party web-copyright risk for a non-commercial `17.46M` educational showcase.
3. **`UNVERIFIED` — Unpinned historical HF SHAs:** Permanently unrecoverable for Gen-0; must be disclosed plainly (already drafted above).
4. **Notices not yet applied:** Draft notices in Section 6 are pending user approval before editing `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `README.md`, and `/docs/` UI copy.

### Technical Release Blockers (Separate from Licensing)
1. **Clean unpinned `web/out/` rebuild** (stop `task-2687` before any Cloudflare deploy; rebuild without `NEXT_PUBLIC_NEXUS_LOCAL_ARTIFACT_BASE=/artifacts`).
2. **Gate 3 HF Hub upload + 40-char immutable commit SHA pinning** in `web/src/config/releaseArtifacts.ts`.
3. **Live-origin CSP / CORS / redirect verification** (`web/public/_headers` currently has draft commented CSP with `<VERIFIED_HF_ORIGINS_AND_CDN_REDIRECTS>`).
4. **Unverified environments:** Physical iOS Safari / Android Chrome, Firefox / Safari desktop, Worker WASM peak RSS.
5. **Decoding default decision:** Keep `rep=1.12` (current baseline) or approve switching Chat default to `rep=1.30` (Phase 3.4.1 finding).

### Required Approvals Before Moving Forward
- **Faculty / institutional advisor sign-off:**
  1. Model naming under Meta Llama 3.1 Sec `1.b.i` (`NEXUS Gen-0` + `"Built with Llama"` vs `"Llama-..."` prefix).
  2. Common Crawl / FineWeb-Edu educational-showcase hosting acceptance.
  3. Permission to host `model_kv_fp32_exp.onnx` publicly (e.g., HF Hub) OR restrict showcase to gated/campus/local demo.
- **Explicit user approvals (project gates):**
  - Apply draft notices to repo docs (keeping Phase 3.2 UI unchanged unless `/docs/` text approved).
  - Gate 3: HF upload & SHA pinning.
  - Gate 4: Cloudflare Pages deployment.
  - Gate 5: Public release announcement.
  - Git commit & push (still uncommitted locally on `38bbc9e`).

---

## 9. Explicit Answers to the 7 Final Questions

1. **Which licensing issues are resolved?**
   - **No Wikipedia / `CC-BY-SA-3.0 / GFDL` contamination** in Gen-0 `Exp-1b` (`VERIFIED` from both recovered manifests).
   - **Complete Stage-1 & Exp-1b manifest provenance archival** with verified internal hashes (`35c29a21…`, `abec0b28…`) and raw file SHA-256s (`2daeed72…`, `0ba1b9ba…`) (`VERIFIED`).
   - **Published dataset-level licenses and citations verified** from primary sources (`Apache-2.0`, `ODC-By-1.0` + Common Crawl ToU, `Apache-2.0` + Llama 3.1 origin, `MIT`).
   - **Verbatim Meta Llama 3.1 Community License (July 23, 2024) text verified** (`Section 1.b.i`, correcting prior `"Llama 3"` / misnumbered-section summaries).
   - **Repo code & frontend npm dependencies audited** (`MIT` repo; `0` prod vulns; `0` GPL/AGPL/SSPL/UNKNOWN packages).

2. **Which issues remain unresolved?**
   - Historical 40-char HF dataset commit SHAs (`revision: null` on all 4 sources — permanently `UNVERIFIED`, disclose honestly).
   - Meta Llama 3.1 Sec `1.b.i` transitive naming-clause applicability via `Apache-2.0` `smol-magpie-ultra` (`REQUIRES LEGAL REVIEW`).
   - FineWeb-Edu / Common Crawl third-party webpage copyright & Sec 9 AI/ML indemnification (`REQUIRES LEGAL REVIEW`).
   - Draft notices not yet applied to `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `/docs/`, or HF model card.
   - Public hosting gate (`Gate 3`/`Gate 4`), live CSP verification, and unpinned clean `web/out/` rebuild.

3. **Can we publish the website?**
   - **YES** for the **code/documentation website itself** (GitHub repo + Cloudflare Pages static site **without** model weights or local `/artifacts` build), **once** draft attribution notices are applied and unpinned `web/out/` is rebuilt. Until weights are cleared and hosted, the chat button must honestly display the artifact-availability notice.

4. **Can we demonstrate the actual NEXUS model publicly?**
   - **Not on an unrestricted public URL yet (`UNVERIFIED` / `REQUIRES LEGAL REVIEW`)**, because client-side browser inference requires publicly serving the `78.40 MiB` ONNX weights to every visitor's browser — which legally is distribution/making available.
   - **YES right now** in a **controlled / local / in-person college showcase** (using the real `Exp-1b` browser demo already running on `http://127.0.0.1:3000` or an advisor-approved gated campus host) while waiting for public-host sign-off.

5. **Can we distribute ONNX and PyTorch weights?**
   - **Not yet (`UNVERIFIED` / `REQUIRES LEGAL REVIEW`).** ONNX conversion does not change licensing obligations. Both `.pt` and `.onnx` files require advisor/legal sign-off on the Llama 3.1 Sec `1.b.i` naming decision and Common Crawl / FineWeb-Edu showcase policy, plus complete notices in the HF model card.

6. **What is the fastest legitimate route to a real college showcase?**
   - **2-step path (zero shortcuts, zero mock models):**
     1. **Immediate (today):** Get a short written sign-off from your **faculty advisor / college department** covering the two open questions in a 1-page note: *(a)* `NEXUS Gen-0` + prominent `"Built with Llama"` / license disclosure vs `"Llama-NEXUS-Gen0"` naming, and *(b)* non-commercial educational hosting of `FineWeb-Edu` / Common Crawl-derived `17.46M` weights with attribution. In parallel, run the real local demo (`http://127.0.0.1:3000`) for live in-person previewing.
     2. **Immediately after sign-off:** Apply the draft notices in Section 6 → pin & upload `model_kv_fp32_exp.onnx` + `tokenizer.json` + card to HF (Gate 3, 40-char SHA) → rebuild clean `web/out/` → deploy to Cloudflare Pages + verify live CSP/CORS (Gate 4) → announce (Gate 5).

7. **What exact task should we perform next?**
   - **Wait for explicit user approval**, then execute **Phase 3.3.5 — Notice Application & Advisor Sign-Off Package**: apply Section 6 draft notices to `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `README.md`, and `/docs/` copy *(keeping Phase 3.2 UI layout untouched)*, and prepare a 1-page plain-English sign-off memo for your faculty advisor covering Llama 3.1 Sec `1.b.i` naming and Common Crawl educational showcase approval.

---

**Strict Change Control Verified:** Zero modifications made to model weights, checkpoints, ONNX, tokenizer, training code, datasets, Phase 3.2 UI, `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `README.md`, manifests, or existing user edits. Zero HF uploads, Cloudflare deployments, or Git commits/pushes/tags performed.

**Status:** STOP GATE active. Awaiting explicit user approval.

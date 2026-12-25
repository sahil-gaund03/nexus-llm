# NEXUS Gen-0 v0.1 — Dataset License & Redistribution Audit

**Date:** 2026-12-24  
**Scope:** Public redistribution of trained `Exp-1b` (`nexus-20m`, `17,465,088` params) model weights (and ONNX exports) for an experimental college showcase release.  
**Audit Type:** Technical provenance & license documentation review *(not formal legal advice)*.  
**Final Classification:** **`UNVERIFIED`** *(No confirmed license prohibition / `BLOCKED` restriction found, but missing revision pinning, uncommitted Drive manifests, and unfinalized downstream notices prevent issuing `CLEAR`.)*

---

## A. Executive Summary

- **No confirmed copyleft or non-commercial blocker exists in Gen-0 `Exp-1b`:** Unlike the legacy `NEXUS-5M main_v2` run, `Exp-1b` and its `Stage-1` ancestor (`stem-v3-main`) do **not** include `wikimedia/wikipedia` (`CC-BY-SA-3.0 / GFDL`). All four datasets actually used in `Exp-1b` carry permissive published licenses (`Apache-2.0`, `ODC-By-1.0` + Common Crawl Terms of Use, `Apache-2.0` [synthesized via `Llama-3.1-405B-Instruct`], and `MIT`).
- **Why the status is `UNVERIFIED` rather than `CLEAR`:**
  1. **Unpinned HF revisions:** Both `nexus/data/source.py` (`revision: str | None = None`) and `nexus/data/sft.py` stream from the mutable Hugging Face `main` branch. The exact 40-character HF commit SHAs served during training (`2026-12-06` Stage-1, `2026-12-13` Exp-1b) were not recorded in repository manifests.
  2. **Uncommitted manifests:** Exact build manifests (`stem_v3_main_manifest.json`, `exp1b_curated_sft_manifest.json`) reside on Google Drive rather than inside Git; only manifest hashes (`35c29a21…` Stage-1, `abec0b28…` Exp-1b) appear in repo logs.
  3. **Third-party / upstream origin obligations:**
     - `smoltalk:smol-magpie-ultra` was synthetically generated using **Meta `Llama-3.1-405B-Instruct`** (Meta Llama 3.1 Community License considerations, e.g., `"Built with Llama"` attribution review).
     - `fineweb-edu:sample-10BT` is derived from **Common Crawl** web text (underlying web pages remain subject to third-party copyrights and Common Crawl Terms of Use).
     - `cosmopedia` prompts used scraped outlines from OpenStax, Khan Academy, and AutoMathText (generated synthetically by `Mixtral-8x7B-Instruct-v0.1`, `Apache-2.0`).
  4. **Missing model-card notices:** Required attributions and license texts have not yet been published inside the target Hugging Face model card before upload.

### Permissions Matrix Distinction

| Dataset | Download & Use | Train Model | Public Weight Redistribution | Key Nuance |
| --- | :---: | :---: | :---: | --- |
| `HuggingFaceTB/cosmopedia` | Yes (`Apache-2.0`) | Yes (`Apache-2.0`) | Yes, with attribution/notice | Exact training commit SHA unpinned; synthetic outputs seeded by educational outlines. |
| `HuggingFaceFW/fineweb-edu` | Yes (`ODC-By-1.0` + CC ToU) | Yes (`ODC-By-1.0` + CC ToU) | Generally treated as permissible with ODC-By attribution; third-party copyright caveat | Not share-alike; exact training commit SHA unpinned; underlying scraped web pages are not cleared individually. |
| `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`) | Yes (`Apache-2.0`) | Yes (`Apache-2.0`) | Yes, subject to Llama 3.1 synthetic-origin attribution review | Generated via `Llama-3.1-405B-Instruct`; include Meta Llama 3.1 / `"Built with Llama"` disclosure review. |
| `openai/gsm8k` (`main`) | Yes (`MIT`) | Yes (`MIT`) | Yes, with MIT copyright/notice | Exact training commit SHA unpinned. |

---

## B. Dataset-by-Dataset Audit

### 1. Cosmopedia (`HuggingFaceTB/cosmopedia`)
- **Subsets actually used (`nexus/data/source.py:210-250`, Stage-1 `stem-v3-main`):**
  - `openstax` (`train`, `10,000` kept, excluding `audience="young_children"`, `shuffle_buffer_size=200`)
  - `khanacademy` (`train`, `12,000` kept, `shuffle_buffer_size=200`)
  - `auto_math_text` (`train`, `8,000` kept, `shuffle_buffer_size=200`)
  - *(Also feeds `1,200` Stage-1 train-only `stem_replay` snippets in `Exp-1b`.)*
- **Exact version / revision:** **UNPINNED (`revision=None`)** at training run `nexus-20m-stem-main` (`2026-12-06T12:17Z`, manifest hash `35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a`).
- **Source URL:** `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia`
- **Publisher / generator:** Hugging Face Smol Models Research (`Mixtral-8x7B-Instruct-v0.1`, synthetic corpus).
- **Published license:** **`Apache-2.0`**
- **License evidence:** Dataset card on Hugging Face (`HuggingFaceTB/cosmopedia`) lists `apache-2.0` for the synthetic dataset; mirrored in `nexus/data/source.py:224,236,247` and `docs/DATA_CARD.md`.
- **Commercial / non-commercial:** Both permitted under `Apache-2.0`.
- **Attribution requirements:** Retain copyright notice, license reference (`Apache-2.0`), and credit Ben Allal et al., *Cosmopedia* (2024).
- **Third-party / seed-source restrictions:** Seeded from OpenStax unit outlines, Khan Academy outlines, and AutoMathText prompts; Hugging Face packages the Mixtral-generated synthetic outputs under `Apache-2.0`.
- **Model-weight redistribution implication:** `Apache-2.0` imposes no copyleft / share-alike restriction on trained weights.
- **Verification confidence:** High for current dataset card license; **Low** for exact historical training revision.
- **Status:** **`UNVERIFIED`** *(license permissive; exact commit SHA at `2026-12-06` unpinned).*

### 2. FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)
- **Subset actually used (`nexus/data/source.py:251-262`, Stage-1 `stem-v3-main`):**
  - `sample-10BT` (`train`, `25,000` kept, filtered strictly to `score >= 3.5`)
- **Exact version / revision:** **UNPINNED (`revision=None`)** at training run `nexus-20m-stem-main` (`2026-12-06T12:17Z`).
- **Source URL:** `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu`
- **Publisher:** HuggingFaceFW (derived from Common Crawl web archives).
- **Published license:** **`ODC-By-1.0`** (Open Data Commons Attribution License v1.0) + **Common Crawl Terms of Use**.
- **License evidence:** Hugging Face dataset card (`HuggingFaceFW/fineweb-edu`) states `ODC-By-1.0` and Common Crawl Terms of Use; mirrored in `nexus/data/source.py:47-49,259-260` and `docs/DATA_CARD.md`.
- **Commercial / non-commercial:** Both permitted under `ODC-By-1.0` (with attribution) subject to Common Crawl Terms of Use.
- **Attribution requirements:** Credit Lozhkov et al. / HuggingFaceFW (*FineWeb-Edu*, 2024), link to `ODC-By-1.0`, and note Common Crawl origin/Terms of Use.
- **Share-alike / redistribution obligations:** `ODC-By-1.0` is attribution-only (not share-alike, unlike `ODC-DbCL`/`CC-BY-SA`). Underlying web pages carry individual third-party copyrights; Common Crawl does not grant separate copyrights in source web pages.
- **Model-weight redistribution implication:** Generally considered permissible for non-commercial college research showcases with attribution, though exact copyright treatment of web-trained model weights depends on jurisdiction and institutional policy.
- **Verification confidence:** High for current dataset card license; **Medium** regarding jurisdictional treatment of underlying web text; **Low** for exact historical training revision.
- **Status:** **`UNVERIFIED`** *(license permissive non-share-alike; exact commit SHA unpinned + third-party Common Crawl web text caveat).*

### 3. SmolTalk (`HuggingFaceTB/smoltalk`)
- **Subset actually used (`nexus/data/sft.py:939-947`, `Exp-1b`):**
  - Config: **`smol-magpie-ultra`** (`split="train"`, curated to `information-seeking`, `reasoning`, `math`; code blocks/meta refusals/trailing follow-ups filtered; deduplicated & decontaminated; capped at `≤50%` supervised train tokens).
  - *Crucial distinction:* `sft.py` does **not** stream the mixed `all` configuration containing arbitrary third-party datasets.
- **Exact version / revision:** **UNPINNED (`revision=None`)** at `Exp-1b` build (`2026-12-13`, manifest hash `abec0b28f63a069a934097076146448409bfe8093ea21ca51c52ee492b4823b3`).
- **Source URL:** `https://huggingface.co/datasets/HuggingFaceTB/smoltalk`
- **Publisher:** Hugging Face Smol Models Research (`smol-magpie-ultra` generated via Magpie using **`Llama-3.1-405B-Instruct`**).
- **Published license:** **`Apache-2.0`** (for Hugging Face's synthetic subsets including `smol-magpie-ultra`).
- **License evidence:** Hugging Face dataset card (`HuggingFaceTB/smoltalk`) documents `Apache-2.0` for newly created synthetic subsets (`smol-magpie-ultra`, `smol-constraints`, `smol-rewrite`, `smol-summarize`) and notes upstream licenses apply to pre-existing third-party subsets.
- **Commercial / non-commercial:** Permitted under `Apache-2.0` for the dataset. Under Meta Llama 3.1 Community License considerations, college showcase / small-scale redistribution is far below the 700M MAU commercial threshold, **however** reviewing Meta's acceptable-use & attribution language (`"Built with Llama"` / acknowledging `Llama-3.1-405B-Instruct` as synthetic data generator) is recommended.
- **Attribution requirements:** Credit HuggingFaceTB (*SmolTalk* / `smol-magpie-ultra`, `Apache-2.0`) and disclose synthetic generation origin (`Llama-3.1-405B-Instruct`).
- **Model-weight redistribution implication:** No share-alike obligation from `Apache-2.0`; verify Meta Llama 3.1 Community License naming/attribution compatibility before publishing weights.
- **Verification confidence:** High that `sft.py` uses `smol-magpie-ultra` (`Apache-2.0`); **Medium** on exact downstream applicability of Meta Llama 3.1 Community License clauses to third-party distilled datasets; **Low** for exact training commit SHA.
- **Status:** **`UNVERIFIED`** *(exact commit SHA unpinned + synthetic-origin Llama 3.1 attribution review pending).*

### 4. GSM8K (`openai/gsm8k`)
- **Subset actually used (`nexus/data/sft.py:404-410,951-956`):**
  - Config: **`main`**, `split="train"` (SFT math examples), `split="test"` (decontamination & `gsm8k_test[:100]` evaluation).
- **Exact version / revision:** **UNPINNED (`revision=None`)** at `Exp-1b` build (`2026-12-13`, manifest hash `abec0b28…`).
- **Source URL:** `https://huggingface.co/datasets/openai/gsm8k` (upstream: `https://github.com/openai/grade-school-math`)
- **Publisher:** OpenAI (Cobbe et al., 2021).
- **Published license:** **`MIT License`**
- **License evidence:** Hugging Face dataset card (`openai/gsm8k`) and GitHub repository (`openai/grade-school-math`) specify `MIT License`; mirrored in `nexus/data/sft.py:1230`.
- **Commercial / non-commercial:** Both permitted under `MIT`.
- **Attribution requirements:** Include MIT copyright/permission notice referencing OpenAI / `openai/grade-school-math`.
- **Share-alike / redistribution obligations:** None.
- **Model-weight redistribution implication:** Fully permitted under `MIT` with notice.
- **Verification confidence:** High for license; **Low** for exact historical training revision.
- **Status:** **`UNVERIFIED`** *(license fully permissive `MIT`; exact commit SHA unpinned).*

---

## C. Final Release Assessment

**Classification: `UNVERIFIED`** *(not `BLOCKED`, not yet `CLEAR`).*

**Rationale:**
1. **Why NOT `BLOCKED`:** No confirmed restrictive license (`NC`, `ND`, `CC-BY-SA`, `GPL`, or proprietary prohibition) was found in any dataset actually used to train `Exp-1b`. The `CC-BY-SA-3.0 / GFDL` Simple English Wikipedia source exists only in legacy `default_edu_mix_specs` (`main_v2` 5M), **not** in `stem-v3-main` or `Exp-1b`.
2. **Why NOT `CLEAR`:**
   - Exact Hugging Face commit SHAs (`revision=None`) were not pinned during data streaming, so we cannot cryptographically prove the exact upstream revision downloaded matches the current dataset card license text.
   - Full source manifests (`stem_v3_main_manifest.json`, `exp1b_curated_sft_manifest.json`) are stored on Google Drive rather than committed in Git.
   - Required attribution notices (`Apache-2.0`, `ODC-By-1.0` + Common Crawl ToU, `MIT`, and `Llama-3.1-405B-Instruct` synthetic-origin disclosure for `smol-magpie-ultra`) are not yet drafted into the Hugging Face release model card or website `/docs/`.

---

## D. Required Remediation Before Public Release

1. **Archive training provenance manifests:** Copy metadata-only summaries (no raw corpus rows) from Drive's `stem_v3_main_manifest.json` and `exp1b_curated_sft_manifest.json` (timestamps, counts, hashes, accessed UTC) into `experiments/manifests/` so provenance is auditable from Git.
2. **Note unpinned training revisions honestly:** Record the training access timestamps (`2026-12-06` Stage-1, `2026-12-13` Exp-1b) and explicitly document that upstream HF SHAs were unpinned at Gen-0 training time; pin exact 40-char HF commit SHAs for all future Gen-1 data builds.
3. **Add complete attribution notices before Gate 3 HF upload:** Include in the Hugging Face model card and `docs/THIRD_PARTY_NOTICES.md` / `/docs/`:
   - `HuggingFaceTB/cosmopedia` (`Apache-2.0`, Ben Allal et al., 2024; synthetic Mixtral-8x7B-Instruct-v0.1).
   - `HuggingFaceFW/fineweb-edu` (`ODC-By-1.0`, Lozhkov et al., 2024; subject to Common Crawl Terms of Use).
   - `HuggingFaceTB/smoltalk` config `smol-magpie-ultra` (`Apache-2.0`; disclose synthetic generation via Meta `Llama-3.1-405B-Instruct` and include `"Built with Llama"` note after verifying latest Meta Llama 3.1 Community License terms).
   - `openai/gsm8k` (`MIT`, Cobbe et al., 2021).
4. **Update `docs/DATA_CARD.md` and `/research` / `/docs` copy** *(only after approval)* to replace the generic `pending verification` text with these verified per-dataset licenses, caveats, and unpinned-revision disclosure.
5. **Confirm institutional/showcase approval:** Because this is a non-commercial educational college showcase, confirm with your faculty advisor or institution that `ODC-By-1.0` (Common Crawl web text) and `Llama-3.1-405B-Instruct` synthetic-distillation provenance satisfy showcase policy.

**Status:** STOP GATE active. Zero model, ONNX, worker, UI, dataset, commit, push, upload, or deployment changes made.

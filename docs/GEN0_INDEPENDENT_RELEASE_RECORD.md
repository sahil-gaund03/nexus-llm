# NEXUS Gen-0 v0.1 — Independent Release Record

**Date:** 2026-12-25
**Project Type:** Personal, independent open-source educational LLM project
**Active Approval Authority:** Project owner (no faculty advisor, institutional sponsor, or college approval applies)
**Historical Superseded Document:** [GEN0_FACULTY_ADVISOR_SIGNOFF.md](archive/GEN0_FACULTY_ADVISOR_SIGNOFF.md) (archived, not a release dependency)
**Overall Model-Weight Legal Clearance Status:** **`UNVERIFIED`** *(this record documents owner choices and open legal nuances; it is NOT formal legal advice or legal clearance).*

---

## 1. Release Identity & Artifacts

- **Approved working model name:** **`NEXUS Gen-0 v0.1`** (`nexus-20m`, run `exp1b_curated_sft_run`)
- **Parameters:** `17,465,088` (trained from scratch in PyTorch; no pretrained base weights)
- **PyTorch checkpoint (`best_val.pt`):** `211,819,211` B · SHA-256 `a6eb2e76b6ad4ed33f377221cbfe41f6ff9cce418fe5cb4f0d7d7290d0e53872`
- **Browser KV ONNX (`model_kv_fp32_exp.onnx`):** `82,209,937` B (`78.40 MiB`) · SHA-256 `fe74d3ca44a96e5a0e73339732282d09113169a42025ad0a2e144a4db980df90`
- **Stateless fallback ONNX (`model_fp32.onnx`):** `82,515,843` B (`78.69 MiB`) · SHA-256 `248ec1060cfd360a48e834ebfc70df251440d08cc2b1757f084b9376b66338d6`
- **Tokenizer (`tokenizer.json`):** `539,594` B · SHA-256 `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189`
- **Honest capability disclosure:** `0/100` genuine multi-step arithmetic solutions on `gsm8k_test[:100]` (`2/100` accidental echo/guess hits). Client-side WASM inference only; no external LLM API or mock model.

## 2. Dataset Provenance Summary (Verified Manifests)

- **Stage-1 (`nexus-20m-stem-main`, `2026-12-06`):** `experiments/manifests/stem_v3_main_manifest.metadata.json` (`corpus_manifest_hash = 35c29a21…`, file SHA-256 `2daeed72…`)
- **Stage-2 SFT (`Exp-1b`, `2026-12-13`):** `experiments/manifests/exp1b_curated_sft_manifest.metadata.json` (`corpus_manifest_hash = abec0b28…`, file SHA-256 `0ba1b9ba…`)
- **Zero `wikimedia/wikipedia` (`CC-BY-SA-3.0 / GFDL`)** rows exist in Gen-0 `Exp-1b`.
- **Full notices:** [DATA_CARD.md](DATA_CARD.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 3. Genuine Unresolved Licensing & Provenance Nuances (Preserved)

Removing fictional institutional gates does **not** clear upstream licensing questions. These remain explicitly disclosed and **`UNVERIFIED` / `REQUIRES LEGAL REVIEW`**:

1. **Meta Llama 3.1 Community License — Section `1.b.i` (`REQUIRES LEGAL REVIEW`):**
   - `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`, `49.65%` of `Exp-1b` SFT supervised train tokens; `0%` of Stage-1) is published under `Apache-2.0` by Hugging Face and synthetically generated via Meta `Llama-3.1-405B-Instruct`.
   - Verbatim Section `1.b.i` (July 23, 2024 release) mentions `"Built with Llama"` and prefixing models trained on `"any outputs or results"` with `"Llama"`. Whether this binds transitively when using a third-party `Apache-2.0` dataset without accepting Meta's clickwrap is legally unresolved.
   - **Owner decision recorded (2026-12-25):** Retain **`NEXUS Gen-0 v0.1`** naming with prominent **`"Built with Llama"`** attribution, synthetic-origin disclosure, and a link to https://www.llama.com/llama3_1/license/.
2. **FineWeb-Edu / Common Crawl (`REQUIRES LEGAL REVIEW`):**
   - `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.5`) is licensed under `ODC-By-1.0` (attribution-only, not share-alike), derived from Common Crawl web archives.
   - Neither `ODC-By-1.0` nor Common Crawl Terms of Use clears copyright in underlying third-party webpages.
   - Common Crawl Terms of Use **Section 9** indemnification (covering AI/ML systems, generated content, IP/copyrights, and end-user actions) applies to the project operator personally — not waived by being independent or non-commercial.
3. **Unpinned historical Hugging Face dataset commit SHAs (`UNVERIFIED`):**
   - All four streams ran with `revision: null` on `2026-12-06` and `2026-12-13`. Exact 40-char HF commit SHAs cannot be retroactively proven and are disclosed plainly.

## 4. Technical Release Checklist Before Live Public Weights

- [x] Frontend deployed cleanly to Cloudflare Workers Static Assets (`https://nexus-llm.sahilgaund42.workers.dev/`), zero broken `"Load NEXUS"` button when unpinned.
- [ ] Separate explicit owner go-ahead for public Hugging Face upload (acknowledging Section 3 items remain open legal nuances).
- [ ] Upload `model_kv_fp32_exp.onnx`, `tokenizer.json`, `config.json`, `artifacts_manifest.json`, and finalized `README.md` model card to public Hugging Face repo.
- [ ] Pin immutable 40-char HF commit SHA in Cloudflare env vars (`NEXT_PUBLIC_NEXUS_HF_REPO`, `NEXT_PUBLIC_NEXUS_HF_REVISION`) and redeploy.
- [ ] Verify live browser `Load NEXUS` download, SHA-256 verification, CORS/redirect origins, and enable verified CSP in `web/public/_headers`.
- [ ] Test desktop Firefox/Safari and physical mobile devices (or document Chrome desktop as verified target).

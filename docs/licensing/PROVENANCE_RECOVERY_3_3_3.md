# NEXUS Gen-0 — Phase 3.3.3: Stage-1 Provenance Recovery Report

**Date:** 2026-12-24  
**Status:** **RECOVERED & INTERNAL MANIFEST HASH MATCHED** (overall Gen-0 redistribution license status remains **`UNVERIFIED`** due to unpinned upstream HF revision SHAs and pending Llama 3.1 / notice sign-off).

---

## 1. Original File Availability & Source Path

- **Google Drive accessible:** **Yes** — via connected `gdrive` plugin (`readonly` subcommands only; original file untouched).
- **Exact Drive path:** `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_manifest.json`
- **Drive folder ID (`nexus-llm-runs`):** `1TFHlKxNWJOY_xj1ArGmJ8i7MQWBxfsMW`
- **Drive file ID:** `1rAqJSzYwfenOdUSywIfSGzrAAKPtiLhS`
- **Drive `modifiedTime`:** `2026-12-06T12:17:10.699Z`
- **File size:** `7,375` bytes

## 2. Hash Verification

| Hash Field | Expected Value | Observed Value | Result |
| --- | --- | --- | :---: |
| **`tokenizer.corpus_manifest_hash`** *(pipeline manifest hash recorded in `nexus_20m_stem_main_report.json`)* | `35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a` | `35c29a21c2dabc4c880e33df3bdfc117dcc3307f802f3ac7c6e89b81f972c78a` | **EXACT MATCH** |
| **`tokenizer.tokenizer_sha256`** | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | `ae74848274aeb3d09d3a19136c0874eb0380a2f8256e96bb405c0f5735ce0189` | **EXACT MATCH** |
| **Raw JSON file SHA-256** *(distinct from internal `corpus_manifest_hash`)* | *Not previously recorded* | `2daeed7250ac3c2a6e8bfa88d0d4b556ff62847982e8a7c35fc602e8b14507d2` | **RECORDED** |

*Important distinction:* The prompt listed `35c29a21…` as expected SHA-256. Inspection confirms `35c29a21…` is the exact **internal `tokenizer.corpus_manifest_hash`** (matching `Exp-1b`'s identical pattern where `abec0b28…` is `corpus_manifest_hash` and `0ba1b9ba…` is the raw file SHA-256). The raw JSON file SHA-256 (`2daeed72…`) is now newly recorded for byte-level archival integrity.

## 3. Metadata-Only Archival Copy

- **Archive path:** `experiments/manifests/stem_v3_main_manifest.metadata.json`
- **Preserved:** `created_utc`, `drive_file_id`, `drive_modified_time`, `source_manifest_bytes`, `source_manifest_file_sha256`, `seed`, `val_fraction`, `corpus_manifest_hash`, `tokenizer_sha256`, all 4 `sources` entries (dataset ID, subset, split, `revision: null`, counts, filters, license metadata, `accessed_utc`), `cleaning`, `split_summary`, `leakage_overlap_count` (`0`), `tokenizer` metadata (`tokenizers==0.22.2`), and shard totals (`train`: `52,012` docs / `54,104,334` tokens / `28` shards; `val`: `2,743` docs / `2,750,819` tokens / `2` shards).
- **Omitted:**
  - `split.train_path` and `split.val_path` (Drive-local absolute filesystem paths).
  - Top-level `source` key (redundant duplicate of `sources[0]`).
  - Per-shard filenames array inside `shards.train.shards` / `shards.val.shards` (summarized via `shard_count`).
  - Zero raw corpus rows, sample questions, credentials, or personal information existed in the original manifest.

## 4. Confirmed Sources & Missing / Unverifiable Fields

- **Confirmed exact Stage-1 sources (`0` Simple English Wikipedia):**
  1. `HuggingFaceTB/cosmopedia` (`openstax`, excl. `young_children`): `10,000` kept, `Apache-2.0`, **`revision: null`**
  2. `HuggingFaceTB/cosmopedia` (`khanacademy`): `12,000` kept, `Apache-2.0`, **`revision: null`**
  3. `HuggingFaceTB/cosmopedia` (`auto_math_text`): `8,000` kept, `Apache-2.0`, **`revision: null`**
  4. `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.5`): `25,000` kept, `ODC-By-1.0`, **`revision: null`**
- **Unverifiable fields:** Exact 40-character Hugging Face commit SHAs for all four streams at `2026-12-06T12:17:10Z` remain **`null` / unverifiable** retroactively.

## 5. Updated Provenance & Licensing Status

- **Stage-1 manifest provenance gap:** **RESOLVED** (both Stage-1 `stem_v3_main_manifest.metadata.json` and `Exp-1b` `exp1b_curated_sft_manifest.metadata.json` are now archived and hash-verified).
- **Overall Gen-0 weight redistribution status:** **`UNVERIFIED`** (remaining items: unpinned historical HF SHAs disclosed openly, institutional/legal sign-off on draft attributions & Llama 3.1 `1.b.i` naming-clause nuance for `smol-magpie-ultra`, and applying notices to `docs/DATA_CARD.md`, `docs/THIRD_PARTY_NOTICES.md`, `/docs/`, and HF model card prior to Gate 3 upload).

**Status:** STOP GATE active. Original Google Drive manifest untouched; zero model, ONNX, worker, UI, production-doc, commit, push, upload, or deployment changes made.

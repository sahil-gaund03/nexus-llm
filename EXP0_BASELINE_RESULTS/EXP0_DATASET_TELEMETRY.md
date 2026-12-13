# Exp-0: Stage-3 Dataset Telemetry (`EXP0_DATASET_TELEMETRY.md`)

**Status:** `PARTIAL / BLOCKED — Drive JSONL Files Unavailable Locally`  
**Scope:** Strictly separates **(A) Locally Verified Counts & Code-Derived Telemetry** (proven from `nexus_20m_stem_sft_v3_report.json`, `nexus_20m_stem_main_report.json`, `nexus/data/sft.py`, `nexus/retrieval.py`, and `scripts/prepare_sft.py`) from **(B) Drive-Gated Telemetry Unavailable Locally** (requiring read-only inspection of `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/sft_train.jsonl` and `sft_val.jsonl`).

---

## (A) Locally Verified Counts & Code-Derived Telemetry (`edu-sft-v3`)

### 1. Exact Example Counts & Validation Token Totals (Measured in Repo Logs)
From `experiments/logs/nexus_20m_stem_sft_v3_report.json`, `nexus_20m_stem_main_report.json`, and `nexus/data/sft.py`:

| Metric | Value (Verified) | Source / Derivation |
| :--- | :---: | :--- |
| **Total `sft_train.jsonl` examples** | **`19,122`** | `nexus_20m_stem_sft_v3_report.json:21` |
| **Total `sft_val.jsonl` examples** | **`961`** | `nexus_20m_stem_sft_v3_report.json:22, 42` |
| **Combined kept examples (`train + val`)** | **`20,083`** | `19,122 + 961` (`smoltalk=12,000` + `gsm8k=6,883` + `stem_replay=1,200`) |
| **`smoltalk` total kept / val / train** | **`12,000`** / **`616`** / **`11,384`** (`59.53%` of train) | `12,000 - 616 = 11,384` |
| **`gsm8k` total kept / val / train** | **`6,883`** / **`345`** / **`6,538`** (`34.19%` of train) | `6,883 - 345 = 6,538` (`590` of `7,473` raw dropped) |
| **`stem_replay` total kept / val / train** | **`1,200`** / **`0`** / **`1,200`** (`6.28%` of train) | Routed strictly to `sft_train.jsonl` (`sft.py:299-328`) from sequential `openstax` prefix of `stem_v3_main_data/splits/train.jsonl` |
| **Grounded `smoltalk` rows (`grounded`)** | **`1,997`** (`16.64%` of `12,000` `smoltalk`) | `nexus_20m_stem_sft_v3_report.json:20` (exact train vs val split Drive-gated) |
| **`overlong_skipped` (`> 513` tokens)** | **`38`** | `nexus_20m_stem_sft_v3_report.json:20` (`sft.py:268-270`) |
| **`decontaminated` (`_is_decontaminated`)** | **`0`** | `nexus_20m_stem_sft_v3_report.json:20` (checked only 16 `QUALITATIVE_PROMPTS`, omitting `gsm8k_test`, Stage-1 `val`, and paraphrases) |
| **Measured `sft_val` supervised tokens** | **`170,617`** (`177.54` tok/ex overall) | `nexus_20m_stem_sft_v3_report.json:40-42` (`31` batches, `batch_size=32`) |
| **Measured `sft_val` `smoltalk` tokens** | **`140,904`** (`82.58%` of val tokens; **`228.74`** tok/ex) | `nexus_20m_stem_sft_v3_report.json:53-59` (`140,904 / 170,617 = 82.585%`) |
| **Measured `sft_val` `gsm8k` tokens** | **`29,713`** (`17.42%` of val tokens; **`86.12`** tok/ex) | `nexus_20m_stem_sft_v3_report.json:46-52` (`29,713 / 170,617 = 17.415%`) |
| **Measured `sft_val` masked compute** | **`65.32%`** masked (`34.68%` active supervised) | `170,617 / (961 * 512) = 170,617 / 492,032 = 34.676%` active |
| **Train supervised token share (ESTIMATE)** | **`~76.4%–77.1%` `smoltalk`**, **`~16.5%–16.7%` `gsm8k`**, **`~6.2%–7.0%` `stem_replay`** | **VAL-EXTRAPOLATED ESTIMATE ONLY (NOT MEASURED):** Extrapolates `228.74` (`smoltalk` -> `~2,603,976` tok) and `86.12` (`gsm8k` -> `~563,053` tok) val tok/ex to train counts, assuming `stem_replay` (`1,200` rows, `<=900` chars) averages `~175–200` tok/ex (`210,000–240,000` tok). Exact `sft_train.jsonl` token totals are Drive-gated. |

### 2. Code-Derived Structural & Cleaning Telemetry (`nexus/data/sft.py` & `nexus/retrieval.py`)
- **Prompt & Seam Mechanics (`sft.py:32-37, 130, 448-454`):** `format_sft_prompt` (`"Question: {q}\nAnswer:"` or `"Context: {ctx}\nQuestion: {q}\nAnswer:"`) + `" {a}"` + `<|eos|>` is `ByteLevel`-seam-invariant, masks all prompt and padding positions to `-100` (`0.0` leakage), and preserves `<|eos|>` on `100%` of kept SFT rows (`drop_truncated=True`, `span=513`).
- **`smoltalk` Selection & Cleaning (`sft.py:23-29, 47-54, 92-115, 210-218`):**
  - Categories: `{"information-seeking", "reasoning", "math", "data-analysis"}`; quality: `{"good", "very_good"}`; `shuffle_buffer_size=500` permuting only the stream prefix before `kept >= 12,000` exits.
  - Multi-turn threads keep **turn 1 only** (`messages[:-1]` first `user -> assistant` pair), `_strip_code_fences` strips Markdown ` ```lang ` wrappers leaving raw code inline, and `_strip_filler_prefix` removes only single leading phrases (`sure|certainly|of course|great question|absolutely`), leaving multi-word preambles (`"I'd be happy to help!"`) and trailing follow-up questions intact.
- **`gsm8k` Cleaning (`sft.py:21-22, 40-44`):** `_CALC_TAG_RE.sub("", text)` deletes solitary `<<expr=val>>` steps (`Total is <<10+5=15>>15` -> `Total is 15`), and `_GSM8K_FINAL_RE` converts `#### ans` to `\n\nFinal Answer: ans`.
- **Grounded Attachment (`sft.py:191-193, 251-265`):** `BM25PassageRetriever.from_jsonl(replay_jsonl, max_docs=15_000)` indexes `[:2]` opening paragraphs from the first `15,000` lines of `train.jsonl` (`0% auto_math_text`, `0% fineweb-edu`), attaching hits with `min_matched_terms=3` and `score >= 8.0` to `smoltalk` prompts **without** modifying or verifying answer overlap in `response`.
- **`stem_replay` Construction (`sft.py:299-328`):** Reads the first `1,200` non-duplicate rows sequentially from `stem_v3_main_data/splits/train.jsonl` (`100% openstax`), snaps each to `<=900` chars (`snap_to_sentence_limit`), and writes `{"prompt": "", "response": snippet, "source": "stem_replay"}` exclusively to `sft_train.jsonl`.

---

## (B) Drive-Gated Telemetry Unavailable Locally

The following telemetry items required by Exp-0 **cannot** be computed locally because the Drive JSONL datasets and tokenizer do not exist on `C:\` or `D:\`:

- **Missing Drive Files:**
  - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/sft_train.jsonl`
  - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_data/sft_val.jsonl`
  - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_sft_v3_manifest.json`
  - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_tokenizer/tokenizer.json`
  - `/content/drive/MyDrive/nexus-llm-runs/stem_v3_main_data/splits/train.jsonl`

| Drive-Gated Telemetry Item | Current Status | Exact Read-Only Probe Definition (To Run Once Drive Is Mounted) |
| :--- | :--- | :--- |
| **1. Exact `sft_train.jsonl` supervised tokens per source** | `UNAVAILABLE (Drive JSONL missing)` | Tokenize every row in `sft_train.jsonl` with `stem_v3_main_tokenizer/tokenizer.json` via `SFTDataset` logic (`targets != -100`); report exact token count, mean/median tokens per example, share `%`, and active vs masked `%` for `smoltalk` (split into `grounded` vs `ungrounded`), `gsm8k`, and `stem_replay`. |
| **2. Exact `smoltalk` category distribution** | `UNAVAILABLE (Drive JSONL missing)` | Because `sft_train.jsonl` stores only `source="smoltalk"`, replay the deterministic `seed=42, shuffle_buffer_size=500` stream prefix of `HuggingFaceTB/smoltalk` (`smol-magpie-ultra`) or join by `q_key` to count exact kept share across `information-seeking`, `reasoning`, `math`, and `data-analysis`. |
| **3. Exact response-length distribution & percentiles** | `UNAVAILABLE (Drive JSONL missing)` | Compute character and BPE response token percentiles (`min`, `p10`, `p25`, `p50`, `p75`, `p90`, `p95`, `max`) per source across `sft_train.jsonl` and `sft_val.jsonl` (including `stem_replay` exact length distribution). |
| **4. Exact conversational filler, trailing-`?`, and raw-code rates** | `UNAVAILABLE (Drive JSONL missing)` | Scan `smoltalk` responses in `sft_train.jsonl` and `sft_val.jsonl` for residual conversational openers (`"I'd be happy"`, `"Here is"`, `"Let's"`), trailing follow-up questions (`endswith("?")` / `"Would you like"` / `"Let me know"`), and un-fenced multi-line code indicators (`def `, `import `, `SELECT `, `{ ... }`, indentation blocks). |
| **5. Exact solitary `<<calc>>` / `<<expr=val>>` deletion frequency** | `UNAVAILABLE (Drive JSONL missing)` | Scan `openai/gsm8k` `train` (`7,473` rows, filtered by `extract_qa_pair` to the `6,883` kept rows) counting rows where `<<expr=val>>` has no matching `expr` immediately preceding it before `_CALC_TAG_RE.sub` removes it. |
| **6. Exact grounded-context relevance & answer overlap (`1,997` rows)** | `UNAVAILABLE (Drive JSONL missing)` | Filter `sft_train.jsonl` and `sft_val.jsonl` for `prompt.startswith("Context:")` (`1,997` total rows); compute stopword-filtered content-term Jaccard/containment overlap between `Context:` and `response` (plus between `Context:` and `Question:`), and verify how many rows fall below `0.15` / `0.25` answer-to-context overlap. |
| **7. Grounded vs. ungrounded `sft_val` breakdown & `overlong_skipped` split** | `UNAVAILABLE (Drive JSONL missing)` | Split `sft_val.jsonl` `smoltalk` rows (`616`) by `prompt.startswith("Context:")` to measure grounded vs ungrounded validation token counts and NLL separately, and inspect `stem_v3_sft_v3_manifest.json` (`rejected`, `overlong_skipped=38`, `duplicates_dropped`). |

# Exp-0: Stage-3 Dataset Telemetry (`EXP0_DATASET_TELEMETRY.md`)

- **Status:** `COMPLETED — Live Drive JSONL Telemetry Verified on Google Colab`
- **Scope:** Combines **(A) Locally Verified Counts** (`nexus_20m_stem_sft_v3_report.json`) with **(B) Live Drive JSONL & Stream Telemetry** (`drive_dataset_telemetry.json`).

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

## (B) Live Drive-Measured Dataset Telemetry (`exp0_live_results/drive_dataset_telemetry.json`)

| Drive-Measured Telemetry Item | Measured Value (`sft_train` / `sft_val` / Stream) | Key Diagnostic Insight |
| :--- | :--- | :--- |
| **1. Exact `sft_train.jsonl` supervised tokens per source** | Total **`3,370,432`**: `smoltalk_ungrounded=2,182,374` (`64.75%`), `smoltalk_grounded=412,751` (`12.25%`) (**`smoltalk` combined `77.00%`**), `gsm8k=559,990` (`16.61%`), `stem_replay=215,317` (`6.39%`) | Confirms val extrapolation (`~77%`) almost to the decimal: `smoltalk` drives **`77.00%`** of all SFT gradient updates. |
| **2. Exact `smoltalk` category distribution (`12,000` kept)** | `math=4,529` (`37.74%`), `reasoning=3,828` (`31.90%`), `data-analysis=2,958` (`24.65%`), **`information-seeking=685` (`5.71%`)** | **Severe domain mismatch:** `94.29%` of `smoltalk` is college/synthetic math, reasoning, and data analysis; only **`685` (`3.4%` of total 20k corpus)** is `information-seeking`. |
| **3. Exact response BPE token percentiles** | Train `p10/p50/p90/p95/max`: `smoltalk` = `131 / 229 / 317 / 346 / 477`; `gsm8k` = `45 / 76 / 135 / 158 / 316`; `stem_replay` = `147 / 179 / 214 / 224 / 281` | `smoltalk` median (`229` tok) is **`3.0×`** `gsm8k` (`76` tok), amplifying verbosity bias. |
| **4. Conversational filler, trailing-`?`, and raw-code flags** | Train `smoltalk`: `filler=302`, `trailing_q=63`, `raw_code=3` (`368 / 11,384`); Val `smoltalk`: `filler=20`, `trailing_q=5`, `raw_code=0` | `filler=2.65%` is modest; raw un-fenced code (`3`) is rare. |
| **5. Solitary `<<calc>>` / `<<expr=val>>` deletion count** | **`4,759 / 6,883` (`69.14%`)** kept GSM8K rows have at least one solitary `<<expr=val>>` not echoed before `<<...>>` | Nearly **`70%`** of GSM8K solutions lose intermediate arithmetic equations when `_CALC_TAG_RE.sub` strips `<<...>>`. |
| **6. Grounded-context relevance & answer overlap (`1,997` rows)** | Train (`1,870`): `jaccard < 0.15` = **`1,634` (`87.38%`)**, `ans_cov < 0.25` = **`1,602` (`85.67%`)**, `mean_ctx_q_cov=0.4502`, `mean_ctx_a_cov=0.1510`. Val (`127`): `jaccard < 0.15` = `112` (`88.19%`), `ans_cov < 0.25` = `110` (`86.61%`), `mean_ctx_a_cov=0.1519`. | **Smoking gun for grounded poisoning:** **`~86%`** of grounded training pairs attach passages whose content shares `< 25%` overlap with the target answer, teaching the model to ignore `Context:`. |
| **7. `sft_val` grounded vs ungrounded token split** | `smoltalk_ungrounded=112,569` (`65.98%`), `smoltalk_grounded=28,335` (`16.61%`), `gsm8k=29,713` (`17.42%`) | Verified `1,870 + 127 = 1,997` grounded rows total across splits (`170,617` total val tokens). |

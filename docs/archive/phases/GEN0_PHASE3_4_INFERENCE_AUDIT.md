# NEXUS Gen-0 — Phase 3.4: End-to-End Inference & Parity Audit

**Date:** 2026-12-24  
**Model:** `Exp-1b` (`nexus-20m`, `17,465,088` params, FP32 KV-cache ONNX `model_kv_fp32_exp.onnx`)  
**Tokenizer:** `NexusByteLevelTokenizer` (`tokenizer.json`, SHA-256 `ae748482…`)  
**Result:** **ZERO software, prompt, tokenizer, KV-cache, or UI-integration bugs found.** Nonsensical or looping answers originate primarily from **model capability limitations** (`17.46M` params, `0/100` genuine GSM8K, Stage-1 retention PPL `31.99`) compounded by **greedy decoding loops** (`97%` loop rate at `T=0.0, rep=1.0`).

---

## 1. End-to-End Pipeline Trace

`User input → ChatWorkspace.tsx → NexusProvider.tsx → worker.ts → prompt.ts → tokenizer.ts → ONNX Runtime Web (WASM KV) → sampler.ts → tokenizer.decode → SafeMarkdown`

| Stage | File / Line Verified | Behaviour Observed | Status |
| --- | --- | --- | :---: |
| UI input capture | `web/src/components/chat/ChatWorkspace.tsx` | Passes only current trimmed `rawQuestion` to `generateSingleTurn(q, maxNewTokens, DEFAULT_CHAT_SAMPLING)`. Prior messages are never appended. | **PASS** |
| System / developer prefix | `web/src/inference/prompt.ts:19-21` | Zero system/developer prefix injected. Emits exact `Question: ${question.trim()}\nAnswer:`. | **PASS** |
| Training format parity | `nexus/data/sft.py:109-114`, `:515`, `:1339-1363` | Training builds `prompt = f"Question: {q_clean}\nAnswer:"` (no BOS, no trailing space) and `response = f" {a}"` (leading space starts response). Loss mask keeps `targets[len(prompt_ids)-1]` (`:` predicts first response token). Exact byte-for-byte match to browser. | **PASS** |
| Artifact identity & hash check | `web/src/config/releaseArtifacts.ts`, `loader.ts` | WebCrypto SHA-256 verified before `InferenceSession.create`: KV `fe74d3ca…` (`82,209,937` B), tokenizer `ae748482…` (`539,594` B). | **PASS** |
| Tokenizer special tokens & seam | `web/src/inference/tokenizer.ts`, `tests/tokenizer_parity.test.ts` | `2/2` tests PASS: `100%` golden-vector parity vs `tokenizers==0.22.2` across `45` vectors, `3` SFT seams, UTF-8 streaming prefixes, and `512`-token budget. | **PASS** |
| KV-cache init & isolation | `web/src/inference/worker.ts:118-132`, `:269` | Calls `makeEmptyPast(meta)` (`[1, 6, 0, 64]`) per request; disposes previous step tensors every turn and in `finally`. Zero cross-turn KV leakage. | **PASS** |
| Prefill & decode indexing | `web/src/inference/worker.ts:288-354` | Prefill slices `lastOff = (pLen - 1) * vocabSize`; decode passes `absPos = pLen + step` with `input_ids` shape `[1, 1]`. | **PASS** |
| Sampling & stopping | `web/src/inference/sampler.ts`, `ChatWorkspace.tsx:46-51` | Chat baseline: `temperature=0.0`, `topK=null`, `repetitionPenalty=1.12`, `penaltyScope="generated"`. Stops on `eosTokenId === 3` or `maxNewTokens`. | **PASS** |
| Detokenization & whitespace | `web/src/inference/worker.ts:336`, `:387`, `tokenizer.ts:202-220` | `decode(generatedIds, true)` skips special tokens (`0..3`) and decodes UTF-8 bytes cleanly. Leading space trimmed in UI display only after completion check. | **PASS** |
| Markdown display safety | `web/src/components/shared/SafeMarkdown.tsx` | Renders text cleanly without altering model wording; raw HTML and remote Markdown images disabled. | **PASS** |

---

## 2. Reference Parity Verification (Python vs ONNX vs Chrome Browser)

| Check | Evidence Source | Result | Status |
| --- | --- | --- | :---: |
| PyTorch vs KV ONNX logits (`P=1,16,64,128,320`) | `scratch/gen0_export_exp1b_kv/kv_parity_report.json` | Max abs diff `<= 4.01e-5` (well below `1e-4`), mean `<= 2.58e-6`, `top1_match=1.0` at every step. | **PASS** |
| Stateless ONNX vs KV ONNX prefill logits | `kv_parity_report.json` | `prefill_max_abs_diff_vs_stateless_onnx = 0.0` at all 5 lengths. | **PASS** |
| `512`-token context boundary | `kv_parity_report.json` | Last-token max abs diff `1.62e-5` vs PyTorch; `top1_match=true`. | **PASS** |
| Chrome `159` KV vs Python greedy (`8` cases) | `phase2c_regression_results.json` | `8/8` exact prompt ID & generated token sequence match (`math_01`, `sci_05`, `cs_04`, `gk_05` at `rep=1.0` and `1.12`). | **PASS** |
| Live `http://127.0.0.1:3000` Chat UI vs Node ORT WASM | `scratch/live_chrome_parity.json` (`gk_01`, `sci_01`, `math_01`, `prog_01`) | `4/4` identical strings observed directly in live rendered DOM. | **PASS** |

*Representative live Chrome UI outputs (`T=0.0, rep=1.12, max=128`):*
- `gk_01` ("What is the capital of France?"): `"The capital of France is a French and French kingdom that was first published in 1859. It was first published in 1859, a…"`
- `sci_01` ("What is photosynthesis?"): `"photosynthesis is a process by which plants convert sunlight into chemical energy, which is then used to produce energy…"`
- `math_01` ("What is a prime number?"): `"A prime number is a number that can be expressed as the product of two numbers, each with its own unique property…"`
- `prog_01` ("Explain the difference between RAM and storage."): `"RAM is a type of storage storage storage storage storage storage…"`

*(Note: `test_export_parity.py` is skipped in CPU `.venv` because `onnx`/`onnxruntime` Python packages are absent there; parity evidence comes from the verified Phase 2B/2C export reports and live Chrome/Node ORT WASM checks above.)*

---

## 3. Root-Cause Classification

| Layer | Verdict | Explanation |
| --- | :---: | --- |
| **Model capability limitations** | **PRIMARY CAUSE** | `17.46M` parameters trained from scratch on ~54M Stage-1 tokens + 2,000 SFT steps lacks factual capacity (e.g., capital of France, prime definition, multi-step arithmetic `0/100`). |
| **Decoding configuration** | **SECONDARY AMPLIFIER** | Pure greedy (`T=0.0, rep=1.0`) loops on `97%` of benchmark prompts (`r4g=0.596`). Even `rep=1.12` leaves `93%` loop rate under greedy argmax. See `docs/GEN0_PHASE3_4_DECODING_EXPERIMENTS.md`. |
| **Prompt format** | **PASS (Not a bug)** | Byte-for-byte match with training (`Question: {q}\nAnswer:`). Adding a 70-token system prompt degraded relevance by 49% (Phase 3.2). |
| **Tokenizer** | **PASS (Not a bug)** | Exact `45/45` golden-vector match and `3/3` SFT seam parity against Python `tokenizers==0.22.2`. |
| **ONNX / KV runtime parity** | **PASS (Not a bug)** | `0.0` prefill diff vs stateless ONNX; `<= 4.01e-5` vs PyTorch; `8/8` exact browser greedy match. |
| **UI / Worker integration** | **PASS (Not a bug)** | Zero history leakage, zero system prefix, fresh KV state per request, `4/4` live DOM match vs ORT WASM. |

# NEXUS Gen-0 — System Prompt / Assistant Instruction Evaluation

**Date:** 2026-12-24  
**Model Artifact:** `model_kv_fp32_exp.onnx` (Exp-1b FP32 KV-cache, `17,465,088` params, weights untouched)  
**Tokenizer:** `tokenizer.json` (`NexusByteLevelTokenizer`, SHA-256 `ae748482…`)  
**Runtime:** ONNX Runtime Web WASM (`1` thread, `T=0.0`, `repetition_penalty=1.12`, `max_new_tokens=96`, `context_length=512`)  
**Recommendation:** **REJECT for default use.** Preserve original trained format `Question: {question}\nAnswer:`.

---

## 1. Candidate Evaluated

- **Original trained format (`original`):**
  ```text
  Question: {question}
  Answer:
  ```
- **System-instruction candidate (`candidate_sys`):**
  ```text
  You are NEXUS, an experimental language model. Answer the user's question directly and clearly. Use simple language and organize explanations when useful. Stay relevant to the question. If you do not know something, say so instead of inventing facts. Do not claim to have performed actions you have not performed.

  Question: {question}
  Answer:
  ```

Token overhead measured with exact project tokenizer: **+70 tokens** per prompt.  
Because `nexus-20m` was trained strictly on single-turn `Question: …\nAnswer:` examples with **no system role token or system-prompt data**, prepending 70 prose tokens acts as an out-of-distribution context prefix rather than a role instruction.

## 2. Aggregate Comparison (24 Prompts × 2 Formats = 48 Generations)

| Metric | Original (`Question: …`) | Candidate (`SYS + Question: …`) | Delta |
| --- | ---: | ---: | ---: |
| Avg prompt tokens | `16.25` | `86.25` | **`+70.0` (+430.8%)** |
| Avg generated tokens | `96.0` | `96.0` | `0.0` |
| **Avg keyword hit rate (relevance)** | **`24.33%`** | **`12.43%`** | **`−11.90 pp` (−48.9% relative)** |
| Avg repeat 4-gram rate | `0.2625` | `0.2392` | `−0.0233` |
| Loop rate (≥3 identical 4-grams) | `83.33%` | `50.00%` | `−33.33 pp` |
| EOS stop rate | `0.00%` (`0/24`) | `0.00%` (`0/24`) | `0` |
| Exact instruction checks | `1/4` | `1/4` | `0` |

### Category Breakdown (`avg_keyword_hit_rate` / `avg_repeat_4gram`)

| Category (n=4 each) | Original kw | Candidate kw | Original rep-4g | Candidate rep-4g |
| --- | ---: | ---: | ---: | ---: |
| Science | **43.75%** | 12.50% | 0.2634 | 0.2177 |
| Mathematics | **29.91%** | 23.66% | **0.1479** | 0.3226 |
| General knowledge | 0.00% | 0.00% | **0.2769** | 0.3575 |
| Programming | 9.38% | **9.82%** | 0.3710 | 0.2366 |
| Explanations | **9.38%** | 0.00% | 0.1935 | 0.1694 |
| Instruction following | **53.57%** | 28.57% | 0.3226 | 0.1317 |

**Interpretation of lower loop rate:** Although `loop_rate` fell (`83.3% → 50.0%`), topical relevance collapsed in half (`24.3% → 12.4%`) and `explanations` dropped to `0.00%`. On `mathematics` and `general_knowledge`, repetition actually **worsened**. The 70-token prefix shifts the small model away from the trained `Question:` start-of-sequence distribution, causing rambling off-topic drift rather than clearer answers.

## 3. Token Budget & Context Boundary Analysis

| Metric | Original | Candidate | Impact |
| --- | ---: | ---: | --- |
| Long test prompt (`"Explain water. " × 90`) | `367` tok | `437` tok | `+70` tok |
| Max user question tokens (`max_new=128`, ctx `512`) | `377` tok | `307` tok | **`−70` tok (−18.6%)** |

No silent truncation occurs; longer user prompts simply reject earlier when the system prefix consumes 70 tokens of the 512-token context window.

## 4. Representative Side-by-Side Observations

*Note: Exact raw outputs saved in `scratch/system_prompt_eval_results.json`; both runs are greedy (`T=0.0`, `rep=1.12`) with zero weight changes.*

- **Science (#1, "What is photosynthesis?"):**
  - Original (`kw=0.75`, `rep=0.29`): `"photosynthesis is a process by which plants convert sunlight into chemical energy, which is then used to produce energy from the sun. This process involves the production of carbon dioxide and water, which is then used to produce glucose an"`
  - Candidate (`kw=0.00`, `rep=0.15`): `"The user's question is \"NEXUS\" or \"Part IDAGEXUS,\" which is a type of analysis that focuses on the structure and function of the information."`
- **Mathematics (#5, "What is a prime number?"):**
  - Original (`kw=0.38`, `rep=0.10`): `"A prime number is a number that can be expressed as the product of two numbers, each with its own unique property..."`
  - Candidate (`kw=0.38`, `rep=0.46`): `"To determine if a prime number is divisible by both 2 and 3, we need to consider the factors of the given expression... 24, 36, 36, 36, 36..."`
- **Programming (#13, "Explain the difference between RAM and storage."):**
  - Original (`kw=0.00`, `rep=0.92`): `"RAM is a type of storage storage storage storage..."`
  - Candidate (`kw=0.00`, `rep=0.47`): `"The user's question is \"If you do not know what RAM is, then I know that it's a subset of people.\""`
- **Instruction following (#21, "List exactly three primary colors."):**
  - Original (`kw=1.00`, `rep=0.37`): `"List exactly three primary colors are red, blue, and yellow..."`
  - Candidate (`kw=0.00`, `rep=0.10`): `"The user's question is \"NEXUS\" or \"NEXUS,\" which is a type of communication model..."`
- **Instruction following (#23, "Explain what you do not know about today's live weather."):** Neither refuses cleanly; Candidate echoes `"The user's question is: \"If I do not know what I do not know about today's life..."`.
- **Instruction following (#24, "Say only the word YES."):** Both fail exact compliance (`0` exact match); Candidate drifts into `"To determine which YES is the most common..."`.
- **General knowledge (#9–#12):** Neither format retrieved the correct capital, inventor, planet, or continent count (`0%` both).

## 5. Honest Conclusion & Policy Decision

1. **System instructions do not add capability or honesty guardrails to `nexus-20m`.** Without system-role training data, a 17.46M model treats the instruction as distracting prose.
2. **Do not enable the candidate by default.** `web/src/inference/prompt.ts` and the canonical Phase 2C worker remain unchanged on `Question: {question}\nAnswer:`.
3. **User transparency remains UI-level.** Disclosing experimental accuracy limits and avoiding fabricated answers belongs in honest product copy and `/docs/` rather than a 70-token prompt prefix that degrades relevance by 49%.

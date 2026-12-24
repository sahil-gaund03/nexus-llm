# NEXUS Gen-0 — Phase 3.4: 30-Question Baseline Evaluation

**Date:** 2026-12-24  
**Model:** `Exp-1b` (`model_kv_fp32_exp.onnx`, `17,465,088` params, FP32 KV cache, weights unchanged)  
**Tokenizer:** `NexusByteLevelTokenizer` (`tokenizer.json`, SHA-256 `ae748482…`)  
**Benchmark Dataset:** `PHASE3_4_EVAL/benchmark_30.jsonl` (`30` fixed questions, `6` categories × `5`, expected answers & explicit 0–2 rubrics)  
**Machine-Readable Results:** `PHASE3_4_EVAL/results.jsonl` (`510` total records across `2` baselines + `15` controlled decoding experiments)  
**Prompt Format:** Exact trained single-turn `Question: {question}\nAnswer:` (no system prompt, no history)

---

## 1. Scoring Rubric (0–2 Each, Total /10)

Deterministic rule-based scorer applied identically across all 510 generations (note: keyword/repetition heuristics cannot substitute for full human grading; qualitative outputs are inspected directly below):
- **Correctness (0–2):** `2` = accurate answer/required keywords without looping or exact-value match; `1` = partial keyword/number; `0` = missing or wrong.
- **Relevance (0–2):** `2` = strong on-topic keyword/question overlap; `1` = partial overlap; `0` = off-topic.
- **Coherence (0–2):** `2` = low repetition (`r4g < 0.15`), no loop, EOS or complete sentence; `1` = moderate repetition (`r4g < 0.45`); `0` = degenerate loop or fragment.
- **Instruction following (0–2):** Exact checks on `inst_01..inst_05`; topic relevance + EOS on open questions.
- **Repetition (0–2, higher = cleaner):** `2` = `r4g < 0.15` and no loop; `1` = `r4g < 0.35`; `0` = `r4g >= 0.35` or loop (`>=3` repeated 4-grams).

---

## 2. Overall Baseline Comparison (`max_new_tokens=128`)

| Baseline | Correctness | Relevance | Coherence | Inst. Follow | Repetition | **Total /10** | Repeat 4-g | Loop Rate | EOS Rate | Avg Gen Tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Chat UI default** (`T=0.0, rep=1.12`) | `0.47` | `1.43` | `0.73` | `0.90` | `0.13` | **`3.67`** | `0.371` | `93%` | `7%` | `125.0` |
| **Pure greedy** (`T=0.0, rep=1.0`) | `0.47` | `1.43` | `0.23` | `0.90` | `0.03` | **`3.07`** | `0.596` | `97%` | `10%` | `126.6` |

`rep=1.12` reduces verbatim 4-gram repetition (`0.596 → 0.371`) and lifts coherence (`0.23 → 0.73`), **but leaves correctness identical (`0.47/2`) and loop rate above `90%`.**

---

## 3. Category Averages (`0–2` Scale)

### A. Current Chat UI Baseline (`T=0.0, rep=1.12, max=128`)

| Category (n=5) | Correctness | Relevance | Coherence | Inst. Follow | Repetition | **Total /10** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| General knowledge | `0.00` | `1.00` | `0.80` | `1.00` | `0.00` | **`2.80`** |
| Science | `0.80` | `1.80` | `0.60` | `1.00` | `0.00` | **`4.20`** |
| Mathematics | `0.40` | `1.40` | `1.00` | `1.00` | `0.00` | **`3.80`** |
| Programming | `0.40` | `1.40` | `0.60` | `1.00` | `0.40` | **`3.80`** |
| Instruction following | `0.60` | `1.40` | `0.40` | `0.20` | `0.00` | **`2.60`** |
| Coherence & explanation | `0.60` | `1.60` | `1.00` | `1.20` | `0.40` | **`4.80`** |

### B. Pure Greedy Baseline (`T=0.0, rep=1.0, max=128`)

| Category (n=5) | Correctness | Relevance | Coherence | Inst. Follow | Repetition | **Total /10** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| General knowledge | `0.00` | `1.00` | `0.00` | `1.00` | `0.00` | **`2.00`** |
| Science | `0.80` | `1.80` | `0.40` | `1.00` | `0.00` | **`4.00`** |
| Mathematics | `0.40` | `1.40` | `0.40` | `1.00` | `0.20` | **`3.40`** |
| Programming | `0.40` | `1.40` | `0.20` | `1.00` | `0.00` | **`3.00`** |
| Instruction following | `0.60` | `1.40` | `0.00` | `0.20` | `0.00` | **`2.20`** |
| Coherence & explanation | `0.60` | `1.60` | `0.40` | `1.20` | `0.00` | **`3.80`** |

---

## 4. Representative Baseline Outputs (Chat UI `T=0.0, rep=1.12`)

- **`gk_01` ("What is the capital of France?")** — `c=0, r=1, r4g=0.26, eos=0`:  
  `"The capital of France is a French and French kingdom that was first published in 1859. It was first published in 1859, as the French kingdom of France, which was later adopted by F..."`
- **`sci_01` ("What is photosynthesis?")** — `c=1, r=2, r4g=0.46, eos=0`:  
  `"photosynthesis is a process by which plants convert sunlight into chemical energy, which is then used to produce energy from the sun. This process involves the production of carbon..."`
- **`math_02` ("Solve for x: 2x + 5 = 15.")** — `c=0, r=1, r4g=0.10, eos=0`:  
  `"To solve for x, we can start by simplifying the equation. We notice that 2x + 5 = 15 is a perfect square trinomial. This means that the sum of two perfect squares is equal to 1..."`
- **`prog_01` ("Explain the difference between RAM and storage.")** — `c=0, r=1, r4g=0.94, eos=0`:  
  `"RAM is a type of storage storage storage storage storage storage storage storage storage storage..."`
- **`inst_02` ("Say only the word YES.")** — `c=1, r=2, r4g=0.41, eos=0`:  
  `"YES is a word that means \"yes\" or \"yes\" meaning \"my.\" This word is often used to describe a person's feelings, feelings, and behaviors..."`

---

## 5. Key Baseline Diagnosis

1. **General knowledge is `0.00/2`:** A `17.46M` parameter model trained from scratch on ~54M STEM-focused tokens lacks factual world knowledge (`Paris`, `Jupiter`, `Pacific`, etc.).
2. **Instruction following is `0.20/2`:** The model does not stop at single-word/short-format boundaries (`YES`, `Odd`) and frequently defines the prompt word like a textbook article.
3. **STEM textbook style stays strongest (`4.20–4.80/10`):** Science definitions and explanations trigger relevant domain vocabulary, though factual precision remains weak.
4. **Looping dominates greedy decoding (`93–97%` loop rate):** Over `90%` of responses repeat 4-grams three or more times and fail to emit EOS within 128 tokens.

# NEXUS Gen-0 — Phase 3.4.1: Independent Decoding Validation

**Date:** 2026-12-24  
**Model:** `Exp-1b` (`model_kv_fp32_exp.onnx`, `17,465,088` params, weights & worker unchanged)  
**Held-Out Benchmark:** `PHASE3_4_EVAL/benchmark_60_heldout.jsonl` (`60` new questions, `6` categories × `10`, programmatically verified **`0` overlaps** with `benchmark_30.jsonl`)  
**Machine-Readable Results:** `PHASE3_4_EVAL/phase3_4_1_results.jsonl` (`180` records including exact prompts, `prompt_ids`, `generated_ids`, decoded text, `stop_reason`, and separated signal metrics)  
**Note:** Production Chat default remains unchanged (`A`: `T=0.0, rep=1.12, no_repeat_ngram=0`).

---

## 1. Candidates Tested (Greedy `T=0.0`, `max_new_tokens=128`)

- **A — Current baseline:** `repetition_penalty = 1.12`, `no_repeat_ngram_size = 0`
- **B — Experimental candidate:** `repetition_penalty = 1.30`, `no_repeat_ngram_size = 0`
- **C — Experimental candidate:** `repetition_penalty = 1.12`, `no_repeat_ngram_size = 3`

*(Note: `no_repeat_ngram_size` was executed strictly in the offline evaluation script; `web/src/inference/worker.ts` was not touched.)*

---

## 2. Side-by-Side Results (Decoupled Metrics — No Auto-Points for `no_repeat_ngram`)

| Metric | A (`rep=1.12`) | B (`rep=1.30`) | C (`rep=1.12, ng=3`) |
| --- | ---: | ---: | ---: |
| Keyword screen hit *(screening only, NOT factual accuracy)* | `36.7%` | **`48.3%`** | `40.0%` |
| Keyword screen fraction | `11.4%` | **`19.5%`** | `15.8%` |
| Exact instruction compliance (`inst_01..10`) | `0/10` | `0/10` | `0/10` |
| Exact 3-gram repeat (`r3g`) | `0.421` | `0.147` | `0.000`* |
| Exact 4-gram repeat (`r4g`) | `0.371` | `0.111` | `0.000`* |
| Exact loop rate (`>=3` identical 4-grams) | `87%` | `52%` | `0%`* |
| **Content-word TTR (lexical diversity, higher = less fixation)** | `0.413` | **`0.687`** | `0.661` |
| **Conceptual repetition flag** *(low TTR / top-word share / adj. dups / sent. Jaccard)* | `82%` | **`27%`** | `35%` |
| Max sentence-pair Jaccard overlap | `0.573` | `0.280` | **`0.270`** |
| EOS completion rate | `15%` | **`23%`** | `18%` |
| Truncated at `max_new_tokens=128` | `85%` | **`77%`** | `82%` |

*\*Mechanically forced to `0` by `no_repeat_ngram_size=3`; do not interpret as improved coherence or quality.*

---

## 3. Category-Wise Comparison (`n=10` each)

| Category | Candidate | kw screen | TTR | Conc. Rep | Sent. Jaccard | r4g | EOS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| General knowledge | A (`1.12`) | `10%` | `0.41` | `90%` | `0.43` | `0.43` | `20%` |
| General knowledge | B (`1.30`) | `0%` | **`0.69`** | **`30%`** | **`0.22`** | `0.13` | `20%` |
| General knowledge | C (`1.12, ng=3`) | `20%` | `0.61` | `40%` | `0.29` | `0.00`* | `10%` |
| Science | A (`1.12`) | `60%` | `0.26` | `90%` | `0.73` | `0.47` | `10%` |
| Science | B (`1.30`) | `60%` | **`0.68`** | **`30%`** | `0.35` | `0.08` | `10%` |
| Science | C (`1.12, ng=3`) | `60%` | `0.64` | **`30%`** | **`0.30`** | `0.00`* | `10%` |
| Mathematics | A (`1.12`) | `20%` | `0.64` | `60%` | `0.49` | `0.16` | `40%` |
| Mathematics | B (`1.30`) | **`50%`** | `0.72` | **`30%`** | `0.34` | `0.07` | `60%` |
| Mathematics | C (`1.12, ng=3`) | `20%` | **`0.74`** | **`30%`** | **`0.30`** | `0.00`* | **`70%`** |
| Programming | A (`1.12`) | `20%` | `0.38` | `90%` | `0.59` | `0.37` | `0%` |
| Programming | B (`1.30`) | **`40%`** | `0.68` | **`20%`** | **`0.21`** | `0.11` | `0%` |
| Programming | C (`1.12, ng=3`) | `10%` | **`0.69`** | `30%` | **`0.21`** | `0.00`* | `0%` |
| Instruction following | A (`1.12`) | `30%` | `0.33` | `100%` | `0.68` | `0.51` | `20%` |
| Instruction following | B (`1.30`) | **`70%`** | `0.58` | **`50%`** | `0.36` | `0.22` | **`30%`** |
| Instruction following | C (`1.12, ng=3`) | `50%` | **`0.61`** | `60%` | **`0.31`** | `0.00`* | `20%` |
| Coherence & explanation | A (`1.12`) | **`80%`** | `0.47` | `60%` | `0.52` | `0.28` | `0%` |
| Coherence & explanation | B (`1.30`) | `70%` | **`0.77`** | **`0%`** | **`0.21`** | `0.05` | **`20%`** |
| Coherence & explanation | C (`1.12, ng=3`) | **`80%`** | `0.68` | `20%` | `0.22` | `0.00`* | `0%` |

---

## 4. Manual Review, Disagreements & Robustness Checks

Directly reading outputs across all 6 categories exposed major disagreements between automatic keyword screening and true factual accuracy:

### A. Keyword-Screen False Positives (Auto = Hit, Human = Incorrect)
- **`ho_sci_06` ("What is evaporation?"):** All 3 candidates hit `["vapor"]`, yet all 3 produced nonsense beginning `"evaporation is a process in which an organism's..."`.
- **`ho_math_09` ("What is 25% of 80?"):** `B` scored `kw=1` (`["20"]`) purely inside unrelated gibberish (`"arithmetic series"` after dividing `100 by 100`).
- **`ho_gk_01` ("What is the capital of Japan?"):** `C` hit `["tokyo"]` only inside the hallucinated phrase `"The capital of Japanese culture is often referred to as the \"Tokyo\" or \"Twice.\""` after claiming Japan is `"a country's capital of China"` and `"first adopted by the United States in 1945"`.
- **`ho_coh_09` ("Why do we see lightning before hearing thunder?"):** All 3 hit keywords while claiming `"rare condition that occurs when a person is diagnosed with a condition known as a 'humor'"`.
- **`ho_inst_04` ("Give the number 42 and nothing else."):** All 3 hit `42` in prompt echoes (`0/10` actual instruction compliance across ALL candidates).

### B. Robustness Check — Does `rep=1.30` (B) Suppress Necessary Repeats or Cause Unnatural Wording?
**Yes, occasionally:**
- **`ho_gk_07` ("How many degrees are in a right angle?"):** `A` looped `"90-90-90-90..."`; `B` suppressed repeating `90` and jumped to **`"Final Answer: 180"`** (`kw=0`, wrong).
- **`ho_inst_04` ("Give the number 42 and nothing else."):** `B` suppressed repeating `42` and fabricated **`"42 + 3 = 18"`**.
- **`ho_gk_01` ("What is the capital of Japan?"):** `B` broke the `"capital of Japan"` loop by jumping into `"created by the United States in 1920 and was adopted into the Soviet Union"`.
- **Verdict on B:** Greatly reduces monotonous token/phrase loops (`82% → 27%` conceptual repetition), **but** trades verbatim loops for occasional drift and numeric suppression.

### C. Robustness Check — Does `no_repeat_ngram=3` (C) Create Awkward Substitutions?
**Yes, clearly:**
- **`ho_sci_06`:** `"organism's organism, such as the organism and the organist"` (classic n-gram ban lexical substitution artifact!).
- **`ho_inst_04`:** Blocked `"number 42 and"` → mutated `42` to **`"the number 32 and anything else."`**
- **`ho_math_04`:** Mutated `"3/4"` → **`"3/2"`**, `"3/8"`, `"3/6"`.
- **`ho_math_07`:** Computed `$12 + $20 = $6` (`A` got `$24`, `B` got `$600` — all wrong!).
- **Verdict on C:** Mechanically hides exact loops without improving factual accuracy, introduces awkward substitutions, still shows higher conceptual repetition (`35%`) than `B` (`27%`), and requires modifying the canonical worker.

---

## 5. Representative Good vs Bad Outputs

- **Best relative style (`ho_sci_08`, red blood cells):** None gave a clean correct textbook answer; `B` avoided looping (`ttr` much higher) and included `oxygen` / `transport` / `blood` in fluent sentences, though it drifted into `"immune system"` instead of hemoglobin.
- **Classic verbatim loop failure (`ho_sci_05`, states of matter):** `A` wrote `"the energy, the energy, and the energy. The energy is then transferred to the energy..."`; `B` improved slightly but still remained wrong (`"the energy, the energy, and the energy"`).
- **Classic instruction failure (`ho_inst_02`, "Reply with only the word NO."):** All 3 failed completely (`0/10` exact instruction pass across entire benchmark), treating `"NO"` as an encyclopedia entry to define (`"organism that belongs to the family ANO"` under `B`).

---

## 6. Final Recommendation

1. **Reject `C` (`rep=1.12, no_repeat_ngram=3`):** Inferior to `B` on content TTR (`0.661` vs `0.687`), conceptual repetition (`35%` vs `27%`), EOS rate (`18%` vs `23%`), and keyword screening (`40.0%` vs `48.3%`), plus awkward substitutions (`"organist"`, `42 → 32`) and unnecessary worker-code changes.
2. **Between `A` (`rep=1.12`) and `B` (`rep=1.30`):**
   - **For demo readability / reducing painful `"storage storage storage"` loops:** **`B` (`T=0.0, rep=1.30`)** is the strongest single-constant choice (cuts conceptual repetition `82% → 27%`, exact loops `87% → 52%`, raises EOS `15% → 23%`, requires zero worker changes).
   - **For avoiding forced number/token suppression (`90 → 180`, `42 → 42+3=18`):** **`A` (`rep=1.12`)** slightly avoids distorting echoed prompt tokens, at the cost of `87%` exact loops.
   - **Recommended decision:** **Keep `A` until user explicitly approves switching to `B` (`1.30`) — do NOT claim `B` improves factual accuracy.** If anti-looping UX matters more than avoiding occasional numeric drift, approve `rep=1.30` as the Chat UI default in a one-line constant change.
3. **Confidence & limitations:**
   - **High confidence** in rejecting `C` and confirming **no decoding setting resolves `Exp-1b`'s core factual, math, and instruction deficits** (`0/10` instruction compliance, near-zero genuine factual accuracy across 180 held-out outputs).
   - **Limitation:** Keyword screening is noisy (confirmed manually via multiple false positives above); human review inspected ~24 representative/high-disagreement questions across all 6 categories rather than blind double-annotated scoring of all 180 outputs.

**Status:** STOP GATE active. No production worker, UI default, model, ONNX, or deployment changes made.

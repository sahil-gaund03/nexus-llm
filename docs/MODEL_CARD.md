# NEXUS-5M Model Card

## Model Overview
- **Name:** `NEXUS-5M` (latest & best checkpoint: `nexus-5m-main-v2`)
- **Architecture:** Decoder-only causal Transformer (4 layers, 4 heads, `d_model=256`, `d_ff=1024`, `context_length=256`, `vocab_size=8000`, learned positional embeddings, LayerNorm, GELU, tied token/LM-head embeddings)
- **Measured Unique Parameters:** **5,273,088** (`2,113,536` embeddings + `3,159,040` Transformer blocks + `512` final LayerNorm)
- **Initialization:** Random initialization from scratch (`init_std=0.02`); zero pretrained weights or external LLM APIs used.
- **Tokenizer (`v2`):** Custom ByteLevel BPE (`vocab_size=8000`, SHA-256 `99cd5bee271336ccf9bc58719eb42b63c96f43298dba190b7bfbdf24a439d0d5`) trained solely on the `nexus-5m-main-v2` training split.

## Training Runs Summary

| Run | Corpus | Steps | Tokens Seen | Best Val Loss | Perplexity | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `nexus-5m-pilot` | `FineWeb-Edu` (`5k` raw) | `500` | `4.10M` | `5.9986` | `402.86` | Gate 3 passed |
| `nexus-5m-main` | `FineWeb-Edu` (`40k` raw) | `5,000` | `81.92M` | `4.3015` | `73.81` | Baseline |
| **`nexus-5m-main-v2`** | **`edu-mix` (`47,029` train docs)** | **`10,000`** | **`163.84M`** | **`3.5279`** | **`34.05`** | **Current Best `5M`** |

## Training Details (`nexus-5m-main-v2`, Git commit `05427bd`)
- **Corpus (`edu-mix`):** Curated mix of `HuggingFaceTB/cosmopedia` (`openstax` + `khanacademy`, `Apache-2.0`), `wikimedia/wikipedia` (`20231101.simple`, `CC-BY-SA-3.0 / GFDL`), and `HuggingFaceFW/fineweb-edu` (`sample-10BT` filtered to `score >= 3.5`, `ODC-By v1.0`).
  - Train split: `47,029` documents, `45,960,141` `uint16` tokens
  - Validation split: `2,441` documents, `2,357,645` `uint16` tokens (`0` exact-overlap leakage)
- **Hardware & Precision:** Google Colab `Tesla T4`, `torch.bfloat16`, peak CUDA memory `1,422.11 MiB`
- **Schedule:** AdamW (`lr=5e-4`, cosine decay to `3e-5`, `warmup_steps=300`, `weight_decay=0.1`, `grad_clip=1.0`), `batch_size=32`, `gradient_accumulation_steps=2` (`16,384` tokens/step), resumed mid-run cleanly from `latest.pt`.

## Evaluation (`main_v2_run/checkpoints/best_val.pt` at Step 10,000)
- **Held-out Validation Cross-Entropy (natural log):** `3.5279`
- **Validation Perplexity (`exp(val_loss)` on `v2` 8k BPE):** `34.05` (over `2,357,504` validation tokens)
- *(Perplexity is specific to each run's 8,000-token BPE vocabulary and validation split; it is not directly comparable across different tokenizers or corpora.)*

### Qualitative Prompt Samples (Transparent Record — `temp=0.6, top_k=25, rep_penalty=1.15, seed=42`)
1. `"Photosynthesis is"` → *"the most popular metal band of the world to be a concert-published metal band..."* *(off-topic Wikipedia-lead template hallucination)*
2. `"A computer network is"` → *"the most popular. The main character has a computer network, which means the first computer to create a computer network..."* *(on-topic terms, mixed narrative framing)*
3. `"The water cycle"` → *"is a process where it is stored in the air. There are three different types of water..."* *(on-topic prose)*
4. `"In mathematics, a prime number"` → *"is a mathematical tool that contains integers. This allows us to find the common factor... Let's start with an example: Example 1..."* *(coherent textbook lesson structure)*
5. `"A simple explanation of gravity:"` → *"A tape (the gravitational force) has a constant acceleration, which is the acceleration..."* *(physics terms present, formula hallucinated)*
6. `"An algorithm is"` → *"the most popular application of this algorithm to provide a more accurate representation of the algorithms..."* *(on-topic prose, hyphenated loop at end)*

## Intended Use & Known Limitations
- **Intended Use:** Educational and ML systems engineering showcase demonstrating a complete from-scratch LLM lifecycle.
- **Known Limitations:** With `5.27M` total parameters (`3.16M` non-embedding weights), `NEXUS-5M` cannot reliably recall encyclopedic facts or follow instructions. It frequently substitutes high-frequency corpus templates (e.g., Simple Wikipedia `"is the most popular..."`) on rare terms and must never be used as a factual authority.

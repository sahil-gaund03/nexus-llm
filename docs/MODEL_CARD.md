# NEXUS-5M Model Card

## Model Overview
- **Name:** `NEXUS-5M` (`nexus-5m-main`)
- **Architecture:** Decoder-only causal Transformer (4 layers, 4 heads, `d_model=256`, `d_ff=1024`, `context_length=256`, `vocab_size=8000`, learned positional embeddings, LayerNorm, GELU, tied token/LM-head embeddings)
- **Measured Unique Parameters:** **5,273,088**
- **Initialization:** Random initialization from scratch (`init_std=0.02`); zero pretrained weights or external LLM APIs used.
- **Tokenizer:** Custom ByteLevel BPE (`vocab_size=8000`, SHA-256 `d282dfc96e71165a6fa05a4023a84ce96fac8e522ca7ed1232830e91cc9776f2`) trained solely on the `nexus-5m-main` training split.

## Training Details (`nexus-5m-main`, Git commit `6a464fe`)
- **Corpus:** Bounded 40,000-record subset of `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By v1.0 + Common Crawl Terms of Use)
  - Train split: `37,874` documents, `42,871,000` `uint16` tokens
  - Validation split: `1,902` documents, `2,074,876` `uint16` tokens (`0` exact-overlap leakage)
- **Hardware & Precision:** Google Colab `Tesla T4`, `torch.bfloat16`, peak CUDA memory `1401.62 MiB`
- **Schedule:** AdamW (`lr=5e-4`, cosine decay to `5e-5`, `warmup_steps=200`, `weight_decay=0.1`, `grad_clip=1.0`), `batch_size=32`, `gradient_accumulation_steps=2` (`16,384` tokens/step)
- **Steps & Compute:** `5,000` steps (`81,920,000` tokens seen) in `1857.24s` (~31 min)

## Evaluation (`best_val.pt` at Step 5,000)
- **Held-out Validation Cross-Entropy (natural log):** `4.3015`
- **Validation Perplexity (`exp(val_loss)` on custom 8k BPE):** `73.81` (over `2,074,624` validation tokens)
- *(Perplexity is specific to this 8,000-token BPE vocabulary and validation distribution; it is not directly comparable across different tokenizers or corpora.)*

## Intended Use & Known Limitations
- **Intended Use:** Educational and systems engineering demonstration of training a small Transformer from scratch.
- **Limitations & Failure Modes (Observed):**
  - At 5.27M parameters and ~82M training tokens, outputs frequently exhibit **factual hallucination** (e.g., completing `"Photosynthesis is"` with medical/virus prose) and **phrase repetition** (`"server server"`, `"gravity of gravity"`).
  - Not suitable as a factual tutor, study guide, or instruction-following assistant.
  - Web-sourced training text may reflect biases or inaccuracies present in Common Crawl.

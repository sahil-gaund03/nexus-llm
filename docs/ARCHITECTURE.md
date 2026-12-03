# NEXUS-LLM Model Architecture

NEXUS-LLM uses a **decoder-only causal Transformer** (`NexusTransformer`, implemented in `nexus/model/`) trained strictly from **random initialization** on next-token prediction.

## 1. Tensor Flow & Shapes

For batch size `B`, sequence length `T <= context_length`, hidden width `D = d_model`, heads `H = n_heads` (`head_dim = D // H`), FFN width `F = d_ff`, and vocabulary size `V = vocab_size`:

1. **Input Token IDs:** `input_ids` of shape `(B, T)`, dtype `int64`.
2. **Token + Learned Positional Embeddings (`nexus/model/embeddings.py`):**
   - `token_embedding(input_ids)` -> `(B, T, D)`
   - `position_embedding(0..T-1)` -> `(T, D)` broadcast-added -> `(B, T, D)` + dropout.
3. **Pre-Norm Decoder Stack (`N = n_layers` blocks in `nexus/model/transformer.py`):**
   Each `TransformerBlock` applies:
   - `x = x + CausalSelfAttention(LayerNorm(x))`
   - `x = x + FeedForward(LayerNorm(x))`
4. **Explicit Multi-Head Causal Self-Attention (`nexus/model/attention.py`):**
   - `qkv_proj(x)` -> `(B, T, 3 * D)`, split into `Q, K, V` of shape `(B, T, D)`.
   - Reshape/transpose into heads -> `(B, H, T, head_dim)`.
   - Attention logits `(Q @ K^T) / sqrt(head_dim)` -> `(B, H, T, T)`.
   - Lower-triangular `causal_mask` sets future positions (`j > i`) to `-inf` before softmax so position `i` never reads future tokens `j > i`.
   - Weighted values `(attn @ V)` -> `(B, H, T, head_dim)` -> transposed/merged back to `(B, T, D)` -> `out_proj` + dropout.
   - *Design Note:* We use explicit tensor ops instead of fused `scaled_dot_product_attention` so every shape is transparent and ONNX export (Milestone 6) lowers to standard MatMul/Softmax ops.
5. **Feed-Forward MLP (`FeedForward`):**
   - `Linear(D -> F)` -> `GELU` -> `Linear(F -> D)` -> dropout.
6. **Final LayerNorm & Tied LM Head:**
   - `ln_final(x)` -> `(B, T, D)` -> `lm_head` -> `logits` of shape `(B, T, V)`.
   - When `weight_tying=True`, `lm_head.weight` shares storage with `embeddings.token_embedding.weight`.
   - Training loss: token-level natural-log cross-entropy over shifted targets `targets` `(B, T)`.

## 2. Weight Initialization

- `Linear` and `Embedding` weights: Normal `(mean=0.0, std=0.02)`.
- Biases: `0.0`; `LayerNorm` weights: `1.0`.
- Residual output projections (`out_proj.weight`, `fc_out.weight`): scaled by `init_std / sqrt(2 * n_layers)` to keep residual stream variance stable across depth.

## 3. Measured Parameter Counts (`scripts/count_parameters.py`)

Measured directly from instantiated PyTorch modules (`weight_tying=True`, `bias=True`):

| Model | Layers | Heads | `d_model` | `d_ff` | Context | Vocab | Embeddings | Blocks | `ln_final` | Total Unique Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nexus-5m`** (Primary) | 4 | 4 | 256 | 1,024 | 256 | 8,000 | 2,113,536 | 3,159,040 | 512 | **5,273,088** |
| **`nexus-20m`** (Optional/Deferred) | 8 | 6 | 384 | 1,536 | 512 | 8,000 | 3,268,608 | 14,195,712 | 768 | **17,465,088** |

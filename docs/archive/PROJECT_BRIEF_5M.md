# NEXUS-LLM Project Brief (Summary)

Refer to the root specification pack ([01_PROJECT_BRIEF.txt](spec_v0/01_PROJECT_BRIEF.txt) through [12_REFERENCES_AND_ASSUMPTIONS.txt](spec_v0/12_REFERENCES_AND_ASSUMPTIONS.txt)) for full requirements.

- **Model:** `NEXUS-5M` (decoder-only causal Transformer, random initialization, no pretrained weights).
- **Tokenizer:** Custom BPE tokenizer trained solely on the approved training split.
- **Training:** PyTorch on Google Colab GPU (when available), with Google Drive checkpointing.
- **Demo:** Custom React + TypeScript + Vite + Tailwind website with ONNX Runtime Web prototype.

# NEXUS-LLM Experiment Log

Only verified runs with actual logs/checkpoints are recorded here.

| Run ID | Date (UTC) | Git Commit | Model Config | Dataset Manifest | Hardware | Steps | Val Loss / PPL | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `nexus-5m-pilot` | 2026-12-03 | `8933583` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 5,000 raw (`4,706` train docs / `5,323,998` tok; `261` val docs / `291,824` tok; `0` leakage; tok `d1914319`) | Colab `Tesla T4` (`14.56 GiB`), `torch 2.14.1+cu130` | `500` (resumed at `200`) | `5.9986` / `402.86` | `54,284.5 tok/s`, `776.77 MiB` peak VRAM; monotonic val drop (`6.7061 -> 5.9986`) |
| `nexus-5m-main` | 2026-12-03 | `6a464fe` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 40,000 raw (`37,874` train docs / `42,871,000` tok; `1,902` val docs / `2,074,876` tok; `0` leakage; tok `d282dfc9`) | Colab `Tesla T4`, `torch.bfloat16` | `5,000` (`81.92M` tok seen) | `4.3015` / `73.81` | `1857.2s` (~31 min), `1401.62 MiB` peak VRAM; monotonic val drop (`6.1196 -> 4.3015`) |
| `nexus-5m-main-v2` | 2026-12-06 | `05427bd` | `nexus-5m` (`5,273,088` params) | `edu-mix` (`47,029` train docs / `45,960,141` tok; `2,441` val docs / `2,357,645` tok; `0` leakage; tok `99cd5bee`) | Colab `Tesla T4`, `torch.bfloat16` | `10,000` (resumed; `163.84M` tok seen) | `3.5279` / `34.05` | `1422.11 MiB` peak VRAM; resumed segment `849.96s`; val drop (`5.3563 -> 3.5279`) |
| `nexus-20m-stem-pilot` | 2026-12-06 | `b3b8f92` | `nexus-20m` (`17,465,088` params) | `stem-v3` (`per_source=5000`; `18,919` train docs / `18,192,741` tok; `1,006` val docs / `922,099` tok; `0` leakage; tok `83ea02f6`) | Colab `Tesla T4`, `torch.float16` | `1,000` (`16.384M` tok seen) | `4.6559` / `105.21` | `416.11s`, `48,470.8 tok/s`, `3360.64 MiB` peak VRAM; val drop (`5.5939 -> 4.6559`); zero Wikipedia band noise |

## Progression Summary (`NEXUS-5M` → `NEXUS-20M`)
- **Pilot → Main v1:** `val_loss` improved `5.9986 → 4.3015` (perplexity `402.86 → 73.81`).
- **Main v1 → Main v2 (`edu-mix` + 10k steps):** `val_loss` improved `4.3015 → 3.5279` (perplexity `73.81 → 34.05`, a **>2.1× perplexity reduction** over v1).
- **`NEXUS-20M` Controlled Pilot (`stem-v3`, step 1,000):** `val_loss=4.6559` / `ppl=105.21` vs `nexus-5m-main-v2` at step 1,000 (`val_loss=4.7031` / `ppl=110.28`), with Wikipedia noise removed and `48,470.8 tok/s` at `3360.64 MiB` VRAM (`~2.01 hr` projected for `350M` tokens). Pilot completions highlighted two next improvements before Stage-1 full training: (1) expand and rebalance `stem-v3-main` (~`55k` docs, higher `FineWeb-Edu` share) so `auto_math_text` does not skew non-math prompts, and (2) use `batch_size=32, grad_accum=1` and plan Stage-2 Q&A fine-tuning after Stage-1 pretraining.

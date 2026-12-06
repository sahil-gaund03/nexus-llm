# NEXUS-LLM Experiment Log

Only verified runs with actual logs/checkpoints are recorded here.

| Run ID | Date (UTC) | Git Commit | Model Config | Dataset Manifest | Hardware | Steps | Val Loss / PPL | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `nexus-5m-pilot` | 2026-12-03 | `8933583` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 5,000 raw (`4,706` train docs / `5,323,998` tok; `261` val docs / `291,824` tok; `0` leakage; tok `d1914319`) | Colab `Tesla T4` (`14.56 GiB`), `torch 2.14.1+cu130` | `500` (resumed at `200`) | `5.9986` / `402.86` | `54,284.5 tok/s`, `776.77 MiB` peak VRAM; monotonic val drop (`6.7061 -> 5.9986`) |
| `nexus-5m-main` | 2026-12-03 | `6a464fe` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 40,000 raw (`37,874` train docs / `42,871,000` tok; `1,902` val docs / `2,074,876` tok; `0` leakage; tok `d282dfc9`) | Colab `Tesla T4`, `torch.bfloat16` | `5,000` (`81.92M` tok seen) | `4.3015` / `73.81` | `1857.2s` (~31 min), `1401.62 MiB` peak VRAM; monotonic val drop (`6.1196 -> 4.3015`) |
| `nexus-5m-main-v2` | 2026-12-06 | `05427bd` | `nexus-5m` (`5,273,088` params) | `edu-mix` (`47,029` train docs / `45,960,141` tok; `2,441` val docs / `2,357,645` tok; `0` leakage; tok `99cd5bee`) | Colab `Tesla T4`, `torch.bfloat16` | `10,000` (resumed; `163.84M` tok seen) | `3.5279` / `34.05` | `1422.11 MiB` peak VRAM; resumed segment `849.96s`; val drop (`5.3563 -> 3.5279`) |
| `nexus-20m-stem-pilot` | 2026-12-06 | `b3b8f92` | `nexus-20m` (`17,465,088` params) | `stem-v3` (`per_source=5000`; `18,919` train docs / `18,192,741` tok; `1,006` val docs / `922,099` tok; `0` leakage; tok `83ea02f6`) | Colab `Tesla T4`, `torch.float16` | `1,000` (`16.384M` tok seen) | `4.6559` / `105.21` | `416.11s`, `48,470.8 tok/s`, `3360.64 MiB` peak VRAM; val drop (`5.5939 -> 4.6559`); zero Wikipedia band noise |
| `nexus-20m-stem-main` | 2026-12-06 | `6fa8a1f` | `nexus-20m` (`17,465,088` params) | `stem-v3-main` (`52,012` train docs / `54,104,334` tok; `2,743` val docs / `2,750,819` tok; `0` leakage; tok `ae748482`) | Colab `Tesla T4`, `torch.float16` | `18,000` (`294.91M` tok seen) | `2.9604` / `19.30` | `7273.26s` (~`2.02 hr`), `46,977.0 tok/s`, `6315.6 MiB` peak VRAM; monotonic drop (`4.60 -> 2.9604`) |

## Progression Summary (`NEXUS-5M` → `NEXUS-20M`)
- **Pilot → Main v1:** `val_loss` improved `5.9986 → 4.3015` (perplexity `402.86 → 73.81`).
- **Main v1 → Main v2 (`edu-mix` + 10k steps):** `val_loss` improved `4.3015 → 3.5279` (perplexity `73.81 → 34.05`, a **>2.1× perplexity reduction** over v1).
- **`NEXUS-20M` Controlled Pilot (`stem-v3`, step 1,000):** `val_loss=4.6559` / `ppl=105.21` vs `nexus-5m-main-v2` at step 1,000 (`val_loss=4.7031` / `ppl=110.28`), with Wikipedia noise removed and `48,470.8 tok/s` at `3360.64 MiB` VRAM (`~2.01 hr` projected for `350M` tokens).
- **`NEXUS-20M` Stage-1 Main (`stem-v3-main`, 18,000 steps / `294.9M` tokens):** `val_loss` dropped monotonically `4.6000 → 2.9604` (`ppl=19.30`, **3.8× better perplexity than 5M-v1 and 1.76× better than 5M-v2**), with `last_train_loss=3.1896 > best_val_loss=2.9604` (zero overfitting) and coherent topic-aligned completions (e.g., accurate statement of the Pythagorean theorem `a² + b² = c²`). Ready for Stage-2 Q&A SFT to transition from essay-style continuation to direct question answering.

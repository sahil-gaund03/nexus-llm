# NEXUS-LLM Experiment Log

Only verified runs with actual logs/checkpoints are recorded here.

| Run ID | Date (UTC) | Git Commit | Model Config | Dataset Manifest | Hardware | Steps | Val Loss / PPL | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `nexus-5m-pilot` | 2026-12-03 | `8933583` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 5,000 raw (`4,706` train docs / `5,323,998` tok; `261` val docs / `291,824` tok; `0` leakage; tok `d1914319`) | Colab `Tesla T4` (`14.56 GiB`), `torch 2.14.1+cu130` | `500` (resumed at `200`) | `5.9986` / `402.86` | `54,284.5 tok/s`, `776.77 MiB` peak VRAM; monotonic val drop (`6.7061 -> 5.9986`) |
| `nexus-5m-main` | 2026-12-03 | `6a464fe` | `nexus-5m` (`5,273,088` params) | `sample-10BT` 40,000 raw (`37,874` train docs / `42,871,000` tok; `1,902` val docs / `2,074,876` tok; `0` leakage; tok `d282dfc9`) | Colab `Tesla T4`, `torch.bfloat16` | `5,000` (`81.92M` tok seen) | `4.3015` / `73.81` | `1857.2s` (~31 min), `1401.62 MiB` peak VRAM; monotonic val drop (`6.1196 -> 4.3015`) |

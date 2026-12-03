# NEXUS-LLM Data Card

*Status: Source verified in Milestone 2; pilot corpus download and sharding pending user sign-off.*

## 1. Verified Source Candidate
- **Dataset:** `HuggingFaceFW/fineweb-edu` (version `v1.4.0`, Hub SHA `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, last modified `2025-07-11 20:16:53+00:00`)
- **URL:** https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- **Candidate Configuration / Split:** `sample-10BT` / `train` (streamed bounded subset only)
- **License:** Open Data Commons Attribution License (`ODC-By v1.0`)
- **Terms of Use:** Subject to ODC-By v1.0 attribution requirements and [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **Verified Schema (`sample-10BT`):** `text` (string), `id` (string), `dump` (string), `url` (string), `file_path` (string), `language` (string), `language_score` (float64), `token_count` (int64), `score` (float64), `int_score` (int64).

## 2. Known Limitations & Biases (From Dataset Card)
- Sourced from Common Crawl and filtered with a synthetic classifier (`int_score >= 3`); individual pages may still contain factual inaccuracies, outdated statements, or toxic/unwanted web content.
- Code and specialized formatted sources (e.g., LaTeX/math) are underrepresented relative to general educational prose.
- Raw documents will not be committed to Git or redistributed without license review.

## 3. Pilot Corpus Statistics (Pending Approval & Run)
*Will be overwritten automatically from actual manifest outputs by `scripts/validate_dataset.py` once the bounded pilot subset is approved and processed.*

## 4. Attribution
> Lozhkov, Anton, Loubna Ben Allal, Leandro von Werra, and Thomas Wolf. *FineWeb-Edu: the Finest Collection of Educational Content*. 2024. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu (ODC-By v1.0; subject to Common Crawl Terms of Use).

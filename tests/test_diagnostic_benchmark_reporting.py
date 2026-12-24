"""Regression tests for schema-safe diagnostic benchmark report extraction."""

import json
from pathlib import Path

from STAGE6A_ACCURACY_AUDIT.benchmark.run_diagnostic_benchmark import (
    extract_item_completion_text,
    summarize_benchmark_report,
)


def test_benchmark_report_extraction_handles_completion_preview_and_missing_fields(
    tmp_path: Path,
) -> None:
    # Real `evaluate-checkpoint` schema uses `completion_preview` (not `completion`).
    payload = {
        "checkpoint": "best_val.pt",
        "results": {
            "mode_a": {
                "summary": {"count": 2},
                "items": [
                    {
                        "id": "math_01",
                        "domain": "math",
                        "correctness": 0.25,
                        "relevance": 1.0,
                        "stopped_on_eos": True,
                        "repeat_4gram": 0.0,
                        "completion_preview": "Subtract 5 from both sides: 2x = 10.",
                    },
                    {
                        # Legacy/transcript item missing both completion and completion_preview.
                        "id": "sci_01",
                        "domain": "science",
                        "correctness": 0.5,
                    },
                ],
            },
            "continuation": {
                "summary": {"count": 1},
                "items": [
                    {
                        "id": "cont_01",
                        "correctness": 0.0,
                        "stopped_on_eos": True,
                        "repeat_4gram": 0.018,
                        "completion": "a" * 300,
                    }
                ],
            },
        },
    }
    report_path = tmp_path / "stage6a_v2_rep1_12.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = json.loads(report_path.read_text(encoding="utf-8"))

    assert extract_item_completion_text(loaded["results"]["mode_a"]["items"][0]) == (
        "Subtract 5 from both sides: 2x = 10."
    )
    assert extract_item_completion_text(loaded["results"]["mode_a"]["items"][1]) is None

    summary = summarize_benchmark_report(loaded, max_chars=40)
    assert summary["mode_a"][0]["id"] == "math_01"
    assert summary["mode_a"][0]["comp"] == "Subtract 5 from both sides: 2x = 10."
    assert summary["mode_a"][0]["missing_completion"] is False
    assert summary["mode_a"][1]["id"] == "sci_01"
    assert summary["mode_a"][1]["comp"] == ""
    assert summary["mode_a"][1]["missing_completion"] is True
    assert summary["mode_a"][1]["rel"] is None
    assert summary["mode_b"] == []
    assert len(summary["continuation"][0]["comp"]) == 40
    assert summary["continuation"][0]["missing_completion"] is False

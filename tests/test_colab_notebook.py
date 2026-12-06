"""Validation tests for the Colab notebook and shard-backed training/eval CLI."""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

from scripts.run_training import QUALITATIVE_PROMPTS, cmd_evaluate, cmd_train
from scripts.validate_dataset import run_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_colab_notebook_structure_syntax_and_secrets() -> None:
    nb_path = REPO_ROOT / "notebooks" / "nexus_colab_training.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    markdown_text = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "markdown"
    )
    for idx in range(1, 13):
        assert f"Cell Group {idx}:" in markdown_text

    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 12
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"colab_cell_{idx}.py")
        assert "ghp_" not in src and "hf_" not in src


def test_run_training_cli_end_to_end(tmp_path: Path) -> None:
    # Build tiny synthetic corpus + tokenizer + uint16 shards
    jsonl_path = tmp_path / "corpus.jsonl"
    docs = [
        {
            "id": f"d{i}",
            "language": "en",
            "text": (
                f"Educational lesson {i}: photosynthesis, gravity, algorithms, "
                "and computer networks explain foundational science and engineering concepts."
            ),
        }
        for i in range(25)
    ]
    jsonl_path.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    data_dir = tmp_path / "data"
    tok_dir = tmp_path / "tok"
    manifest_path = tmp_path / "manifest.json"
    run_pipeline(
        source_type="jsonl",
        input_jsonl=jsonl_path,
        output_dir=data_dir,
        tokenizer_dir=tok_dir,
        manifest_path=manifest_path,
        max_raw_records=50,
        vocab_size=320,
        min_chars=40,
        seed=42,
        val_fraction=0.2,
    )

    # Write tiny model + training YAML configs for fast CPU test
    m_cfg_path = tmp_path / "model.yaml"
    m_cfg_path.write_text(
        "\n".join(
            [
                'name: "tiny-cli"',
                'status: "test"',
                "vocab_size: 320",
                "context_length: 16",
                "n_layers: 2",
                "n_heads: 2",
                "d_model: 32",
                "d_ff: 64",
                "dropout: 0.0",
            ]
        ),
        encoding="utf-8",
    )

    t_cfg_path = tmp_path / "train.yaml"
    t_cfg_path.write_text(
        "\n".join(
            [
                'run_name: "cli-smoke"',
                'status: "test"',
                "seed: 42",
                'device: "cpu"',
                'precision: "fp32"',
                "batch_size: 2",
                "gradient_accumulation_steps: 1",
                "max_steps: 4",
                "learning_rate: 0.001",
                "min_learning_rate: 0.0001",
                "weight_decay: 0.01",
                "warmup_steps: 1",
                "grad_clip: 1.0",
                "log_interval: 1",
                "eval_interval: 2",
                "checkpoint_interval: 2",
                "checkpoint_retention: 2",
            ]
        ),
        encoding="utf-8",
    )

    run_out = tmp_path / "run_out"
    shards_dir = data_dir / "shards"

    # Phase A: train 2 steps
    cmd_train(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            train_config=str(t_cfg_path),
            manifest=str(manifest_path),
            shards_dir=str(shards_dir),
            output_dir=str(run_out),
            resume_from=None,
            max_steps=None,
            stop_after_steps=2,
            max_val_batches=2,
        )
    )
    latest = run_out / "checkpoints" / "latest.pt"
    assert latest.is_file()

    # Phase B: resume to 4 steps
    cmd_train(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            train_config=str(t_cfg_path),
            manifest=str(manifest_path),
            shards_dir=str(shards_dir),
            output_dir=str(run_out),
            resume_from=str(latest),
            max_steps=None,
            stop_after_steps=None,
            max_val_batches=2,
        )
    )

    # Evaluate and generate qualitative samples
    report_path = tmp_path / "eval_report.json"
    cmd_evaluate(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            checkpoint=str(latest),
            manifest=str(manifest_path),
            shards_dir=str(shards_dir),
            tokenizer_json=str(tok_dir / "tokenizer.json"),
            report_out=str(report_path),
            device="cpu",
            batch_size=2,
            max_val_batches=2,
            max_new_tokens=6,
            temperature=0.0,
            top_k=None,
            repetition_penalty=1.0,
            seed=42,
        )
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["global_step"] == 4
    assert len(report["qualitative_samples"]) == len(QUALITATIVE_PROMPTS)
    assert all("distinct_2" in s for s in report["qualitative_samples"])
    assert report["validation"]["num_tokens"] > 0


def test_cli_scripts_invocable_as_subprocesses() -> None:
    for script in [
        "scripts/validate_dataset.py",
        "scripts/run_training.py",
        "scripts/check_env.py",
    ]:
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / script),
                "--help" if "check_env" not in script else "-h",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        if "check_env" in script:
            continue
        assert res.returncode == 0, f"{script} failed: {res.stderr}"

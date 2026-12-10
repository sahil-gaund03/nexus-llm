"""Unit and CLI integration tests for Stage-3 Educational Q&A SFT."""

import argparse
import json
from pathlib import Path

import pytest

from nexus.data.deduplicate import find_leakage
from nexus.data.sft import (
    SFTDataset,
    build_sft_corpus,
    clean_gsm8k_answer,
    extract_qa_pair,
    format_sft_prompt,
)
from nexus.evaluation.evaluate import repeat_ngram_rate
from scripts.run_training import QUALITATIVE_PROMPTS, cmd_evaluate, cmd_train
from tokenizer.train_tokenizer import load_tokenizer, train_bpe_tokenizer


def test_clean_gsm8k_and_extract_qa_pair() -> None:
    ans = clean_gsm8k_answer("She travels 60 * 2.5 = <<60*2.5=150>>150 km in total.\n#### 150")
    assert "<<" not in ans and ">>" not in ans
    assert "Final Answer: 150" in ans

    good = {
        "quality": "good",
        "category": "information-seeking",
        "messages": [
            {"role": "user", "content": "What is the Pythagorean theorem?"},
            {
                "role": "assistant",
                "content": "Sure! ```text\nIn a right triangle, a squared plus b squared equals c squared.\n```",
            },
        ],
    }
    pair = extract_qa_pair(good, "smoltalk")
    assert pair == (
        "What is the Pythagorean theorem?",
        format_sft_prompt("What is the Pythagorean theorem?"),
        " In a right triangle, a squared plus b squared equals c squared.",
    )

    # Strict None metadata rejection and non-educational category rejection.
    assert extract_qa_pair({**good, "quality": None}, "smoltalk") is None
    assert extract_qa_pair({**good, "category": None}, "smoltalk") is None
    assert extract_qa_pair({**good, "category": "creative-writing"}, "smoltalk") is None


def test_sft_dataset_loss_masking_eos_guarantee_and_replay(tmp_path: Path) -> None:
    vocab = {"<|pad|>": 0, "<|eos|>": 1, "Q:": 2, "What": 3, "A": 4, "B": 5, "C": 6}

    def _enc(text: str) -> list[int]:
        return [vocab[tok] for tok in text.split() if tok in vocab]

    jsonl = tmp_path / "sft.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "Q: What", "response": "A B C", "source": "smoltalk"}),
                json.dumps({"prompt": "", "response": "A B C", "source": "stem_replay"}),
                json.dumps(
                    {"prompt": "Q: What What", "response": "A B C A B C A B", "source": "smoltalk"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ds = SFTDataset(jsonl, encode_fn=_enc, context_length=8, eos_token_id=1, pad_token_id=0)
    assert len(ds) == 2
    assert ds.dropped_overlong == 1
    assert ds.sources == ["smoltalk", "stem_replay"]

    # Q&A sample: prompt=[2, 3], resp=[4, 5, 6, 1] -> EOS guaranteed in targets.
    in_qa, tgt_qa = ds[0]
    assert in_qa.tolist() == [2, 3, 4, 5, 6, 1, 0, 0]
    assert tgt_qa.tolist() == [-100, 4, 5, 6, 1, -100, -100, -100]
    assert int((tgt_qa == 1).sum().item()) == 1

    # Replay sample: prompt=[], resp=[4, 5, 6, 1]
    in_rep, tgt_rep = ds[1]
    assert in_rep.tolist() == [4, 5, 6, 1, 0, 0, 0, 0]
    assert tgt_rep.tolist() == [5, 6, 1, -100, -100, -100, -100, -100]


def test_sft_prompt_seam_and_zero_leakage(tmp_path: Path) -> None:
    corpus = [
        "Question: What is photosynthesis?\nAnswer: Plants convert light energy into glucose.",
        "Context: Green plants absorb light.\nQuestion: Explain how.\nAnswer: Via chlorophyll.",
    ]
    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(texts=corpus, output_dir=tok_dir, vocab_size=320, min_frequency=1)
    tok = load_tokenizer(tok_dir / "tokenizer.json")
    tok_meta = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    p = format_sft_prompt("What is photosynthesis?")
    r = " Plants convert light energy into glucose."
    assert tok.encode(p).ids + tok.encode(r).ids == tok.encode(p + r).ids

    replay = tmp_path / "replay.jsonl"
    replay_docs = [
        f"Stem replay sentence {i}. Photosynthesis occurs in plant chloroplasts cleanly."
        for i in range(6)
    ]
    replay.write_text(
        "\n".join(json.dumps({"text": txt}) for txt in replay_docs) + "\n",
        encoding="utf-8",
    )

    # Identical question with two distinct responses must map to the same split; eval prompt dropped.
    smol_rows = [
        {
            "quality": "good",
            "category": "information-seeking",
            "messages": [
                {"role": "user", "content": "What is the Pythagorean theorem?"},
                {"role": "assistant", "content": "Should be decontaminated immediately from data."},
            ],
        },
        *[
            {
                "quality": "good",
                "category": "math",
                "messages": [
                    {"role": "user", "content": f"Compute kinetic energy cleanly for mass {i}."},
                    {
                        "role": "assistant",
                        "content": f"Kinetic energy equals one half mass {i} times squared speed.",
                    },
                ],
            }
            for i in range(15)
        ],
    ]
    manifest = build_sft_corpus(
        output_dir=tmp_path / "sft",
        manifest_path=tmp_path / "sft_manifest.json",
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        replay_jsonl=replay,
        replay_target=6,
        seed=42,
        val_fraction=0.25,
        context_length=64,
        encode_fn=lambda s: tok.encode(s).ids,
        decontaminate_prompts=QUALITATIVE_PROMPTS,
        grounded_fraction=0.0,
        custom_streams=[("smoltalk", smol_rows, 20)],
    )
    assert manifest["decontaminated_dropped"] == 1

    val_rows = [
        json.loads(line)
        for line in Path(manifest["sft_files"]["val_jsonl"]).open("r", encoding="utf-8")
        if line.strip()
    ]
    assert all(r["source"] != "stem_replay" for r in val_rows)
    assert (
        find_leakage(
            replay_docs,
            [r["response"] for r in val_rows],
        )
        == 0
    )


def test_sft_build_train_init_from_guard_and_eval_cli(tmp_path: Path) -> None:
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        "\n".join(
            json.dumps(
                {
                    "text": (
                        f"Photosynthesis doc {i}. Plants use sunlight, water, and carbon dioxide "
                        "inside chloroplasts to produce glucose and oxygen gas."
                    )
                }
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )

    smoltalk_rows = [
        {
            "quality": "good",
            "category": "information-seeking",
            "messages": [
                {"role": "user", "content": f"Explain scientific concept {i} cleanly."},
                {
                    "role": "assistant",
                    "content": (
                        f"Concept {i} describes how energy and matter interact cleanly in science."
                    ),
                },
            ],
        }
        for i in range(25)
    ]
    gsm_rows = [
        {
            "question": f"If a car travels {60 + i} km/h for 2 hours, how far does it go?",
            "answer": f"Distance is (60+{i}) * 2 = <<(60+{i})*2={120 + 2 * i}>>{120 + 2 * i} km.\n#### {120 + 2 * i}",
        }
        for i in range(15)
    ]

    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(
        texts=[r["messages"][1]["content"] for r in smoltalk_rows]
        + [r["answer"] for r in gsm_rows],
        output_dir=tok_dir,
        vocab_size=320,
        min_frequency=1,
        corpus_manifest_hash="test_tok",
    )
    tok_meta = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok = load_tokenizer(tok_dir / "tokenizer.json")

    sft_dir = tmp_path / "sft_data"
    manifest_path = tmp_path / "sft_manifest.json"
    manifest = build_sft_corpus(
        output_dir=sft_dir,
        manifest_path=manifest_path,
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        replay_jsonl=replay,
        replay_target=8,
        seed=42,
        val_fraction=0.2,
        context_length=192,
        encode_fn=lambda s: tok.encode(s).ids,
        custom_streams=[("smoltalk", smoltalk_rows, 25), ("gsm8k", gsm_rows, 15)],
    )
    assert manifest["counts"]["smoltalk"] == 25
    assert manifest["counts"]["gsm8k"] == 15
    assert manifest["sft_files"]["val_examples"] > 0

    m_cfg_path = tmp_path / "model.yaml"
    m_cfg_path.write_text(
        "\n".join(
            [
                'name: "tiny-sft"',
                'status: "test"',
                "vocab_size: 320",
                "context_length: 192",
                "n_layers: 2",
                "n_heads: 2",
                "d_model: 32",
                "d_ff: 64",
                "dropout: 0.0",
            ]
        ),
        encoding="utf-8",
    )
    t_cfg_path = tmp_path / "train_sft.yaml"
    t_cfg_path.write_text(
        "\n".join(
            [
                'run_name: "tiny-sft"',
                'status: "test"',
                "seed: 42",
                'device: "cpu"',
                'precision: "fp32"',
                "batch_size: 4",
                "gradient_accumulation_steps: 1",
                "max_steps: 2",
                "learning_rate: 0.0005",
                "min_learning_rate: 0.0001",
                "weight_decay: 0.0",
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

    out_dir = tmp_path / "sft_run"
    cmd_train(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            train_config=str(t_cfg_path),
            manifest=str(manifest_path),
            shards_dir=None,
            tokenizer_json=str(tok_dir / "tokenizer.json"),
            output_dir=str(out_dir),
            resume_from=None,
            init_from=None,
            max_steps=None,
            stop_after_steps=None,
            max_val_batches=2,
        )
    )
    assert (out_dir / "checkpoints" / "latest.pt").is_file()

    # Mismatched tokenizer hash on --init-from must fail loudly.
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["tokenizer"]["tokenizer_sha256"] = "deadbeef"
    bad_mpath = tmp_path / "bad_manifest.json"
    bad_mpath.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        cmd_train(
            argparse.Namespace(
                model_config=str(m_cfg_path),
                train_config=str(t_cfg_path),
                manifest=str(bad_mpath),
                shards_dir=None,
                tokenizer_json=str(tok_dir / "tokenizer.json"),
                output_dir=str(tmp_path / "bad_run"),
                resume_from=None,
                init_from=str(out_dir / "checkpoints" / "latest.pt"),
                max_steps=2,
                stop_after_steps=None,
                max_val_batches=2,
            )
        )

    # Verify --init-from loads weights into a fresh step-0 SFT run.
    sft2_dir = tmp_path / "sft_run2"
    cmd_train(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            train_config=str(t_cfg_path),
            manifest=str(manifest_path),
            shards_dir=None,
            tokenizer_json=str(tok_dir / "tokenizer.json"),
            output_dir=str(sft2_dir),
            resume_from=None,
            init_from=str(out_dir / "checkpoints" / "latest.pt"),
            max_steps=2,
            stop_after_steps=None,
            max_val_batches=2,
        )
    )
    meta2 = json.loads((sft2_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta2["global_step"] == 2
    assert meta2["last_train_loss_ema50"] is not None

    report_out = tmp_path / "sft_eval.json"
    cmd_evaluate(
        argparse.Namespace(
            model_config=str(m_cfg_path),
            checkpoint=str(sft2_dir / "checkpoints" / "latest.pt"),
            manifest=str(manifest_path),
            shards_dir=None,
            tokenizer_json=str(tok_dir / "tokenizer.json"),
            retrieval_jsonl=str(replay),
            report_out=str(report_out),
            device="cpu",
            batch_size=4,
            max_val_batches=2,
            max_new_tokens=8,
            temperature=0.0,
            top_k=5,
            repetition_penalty=1.1,
            penalty_scope="generated",
            seed=42,
        )
    )
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["validation"]["num_tokens"] > 0
    assert len(report["qualitative_samples"]) == 16
    assert "per_source_validation" in report
    assert (
        "qa_only" in report["per_source_validation"]
        or "smoltalk" in report["per_source_validation"]
    )
    assert len(report["grounded_qa_samples"]) == 10
    assert repeat_ngram_rate([1, 2, 3, 4, 1, 2, 3, 4], n=4) > 0.0

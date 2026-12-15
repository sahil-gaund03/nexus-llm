"""Unit and CLI integration tests for Stage-3 Educational Q&A SFT."""

import argparse
import json
from pathlib import Path

import pytest

from nexus.data.deduplicate import find_leakage
from nexus.data.sft import (
    SFTDataset,
    _is_decontaminated,
    build_sft_corpus,
    canonicalize_question_key,
    clean_gsm8k_answer,
    extract_qa_pair,
    format_sft_prompt,
    generate_math_drills,
    is_contaminated_question,
    load_benchmark_qa_questions,
    parse_smoltalk_category_targets,
)
from nexus.evaluation.evaluate import SFT_QA_PROMPTS, repeat_ngram_rate
from scripts.prepare_sft import build_parser, main as prepare_sft_main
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


def _smol_rec(
    question: str,
    answer: str,
    category: str = "information-seeking",
    quality: str = "good",
) -> dict:
    return {
        "quality": quality,
        "category": category,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def test_exp1b_smoltalk_curation_rules_and_legacy_compat(tmp_path: Path) -> None:
    # Legacy mode (curate_smoltalk=False) preserves data-analysis and fence stripping.
    da_rec = _smol_rec(
        "Summarize these monthly sales figures cleanly.",
        "Here is a summary of monthly sales figures across regions and quarters.",
        category="data-analysis",
    )
    assert extract_qa_pair(da_rec, "smoltalk") is not None
    assert extract_qa_pair(da_rec, "smoltalk", curate_smoltalk=True) is None

    # Clean ```text fence allowed under curate_smoltalk=True; programming code fences/syntax rejected.
    plain_fence = _smol_rec(
        "What is the Pythagorean theorem?",
        "Sure! I'd be happy to help! ```text\nIn a right triangle, a squared plus b squared equals c squared.\n```",
    )
    pair = extract_qa_pair(plain_fence, "smoltalk", curate_smoltalk=True)
    assert pair is not None
    assert pair[2] == " In a right triangle, a squared plus b squared equals c squared."

    for bad_answer in [
        "```python\ndef add(a, b):\n    return a + b\n```",
        "```sql\nSELECT name FROM users;\n```",
        "```\nline one of code\nline two of code\n```",
        "Use this helper:\ndef compute_sum(x, y):\n    return x + y",
        "First import numpy as np and run the array calculation.",
        "SELECT name, age FROM students WHERE age > 10;",
        "As an AI language model, I cannot access real-time information.",
        "Photosynthesis converts sunlight into chemical energy. What else can I explain?",
        "Photosynthesis converts sunlight into chemical energy. Would you like me to give examples.",
        "Photosynthesis converts sunlight into chemical energy. Let me know if you need more help.",
    ]:
        assert (
            extract_qa_pair(
                _smol_rec("Explain how this works in science.", bad_answer),
                "smoltalk",
                curate_smoltalk=True,
            )
            is None
        )

    # Preamble stripping removes multi-word polite intro clauses cleanly.
    preamble_rec = _smol_rec(
        "Explain cellular respiration.",
        "Thank you for asking! Here is a clear explanation: Cells break down glucose to produce ATP energy.",
    )
    cleaned = extract_qa_pair(preamble_rec, "smoltalk", curate_smoltalk=True)
    assert cleaned is not None
    assert cleaned[2] == " Cells break down glucose to produce ATP energy."

    # Build with curate_smoltalk=True & category targets and verify rejection telemetry + JSONL category.
    smol_rows = [
        da_rec,
        _smol_rec("Bad quality row?", "Valid long enough answer for testing quality.", quality="average"),
        _smol_rec("Bad cat row?", "Valid long enough answer for testing category.", category="creative-writing"),
        _smol_rec("Write Python code?", "```python\ndef f(x):\n    return x * 2\n```"),
        _smol_rec("Can you browse web?", "As an AI language model, I cannot browse the live web right now."),
        _smol_rec("What is gravity?", "Gravity pulls masses together toward each other. Want another example?"),
        _smol_rec("What is osmosis?", "Osmosis moves water molecules across a semipermeable membrane toward solute."),
        _smol_rec("What is mitosis?", "Mitosis divides a eukaryotic cell nucleus into two identical daughter nuclei."),
        _smol_rec("Extra info question?", "This third information seeking row should hit the category cap cleanly."),
        _smol_rec("Deduce parity rule?", "Adding two odd integers always yields an even integer by factoring two.", category="reasoning"),
        _smol_rec("Extra reasoning row?", "This second reasoning row should hit the reasoning category cap cleanly.", category="reasoning"),
        _smol_rec("Compute 15 squared?", "Fifteen squared equals fifteen times fifteen which gives two hundred twenty five.", category="math"),
    ]
    targets = parse_smoltalk_category_targets("information-seeking=2,reasoning=1,math=1")
    manifest = build_sft_corpus(
        output_dir=tmp_path / "curated",
        manifest_path=tmp_path / "manifest.json",
        tokenizer_sha256="tok_sha",
        seed=42,
        val_fraction=0.01,
        grounded_fraction=0.0,
        curate_smoltalk=True,
        smoltalk_category_targets=targets,
        custom_streams=[("smoltalk", smol_rows, 10)],
    )
    assert manifest["counts"]["smoltalk"] == 4
    rej = manifest["rejected"]
    assert rej["smoltalk_excluded_data_analysis"] == 1
    assert rej["smoltalk_low_or_missing_quality"] == 1
    assert rej["smoltalk_other_category"] == 1
    assert rej["smoltalk_contains_code_block"] == 1
    assert rej["smoltalk_meta_refusal"] == 1
    assert rej["smoltalk_trailing_followup"] == 1
    assert rej["smoltalk_category_cap_reached"] == 2

    written_rows = [
        json.loads(line)
        for p in (manifest["sft_files"]["train_jsonl"], manifest["sft_files"]["val_jsonl"])
        for line in Path(p).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sorted(r["category"] for r in written_rows) == sorted(
        ["information-seeking", "information-seeking", "reasoning", "math"]
    )


def test_exp1b_canonical_dedup_and_question_only_decontam(tmp_path: Path) -> None:
    # Decimals and arithmetic operators remain distinct under canonicalize_question_key.
    assert canonicalize_question_key("Solve for x: 2x + 5 = 15.") == "solve for x 2x + 5 = 15"
    assert canonicalize_question_key("solve for x 2x+5=15?") == "solve for x 2x + 5 = 15"
    assert canonicalize_question_key("Solve 2x - 5 = 15") != canonicalize_question_key(
        "Solve 2x + 5 = 15"
    )
    assert canonicalize_question_key("What is 2.5 * 4?") != canonicalize_question_key(
        "What is 25 * 4?"
    )
    assert canonicalize_question_key("Check a < b vs a > b") != canonicalize_question_key(
        "Check a > b vs a > b"
    )
    assert canonicalize_question_key("What is 50% of 20?") != canonicalize_question_key(
        "What is 50 of 20?"
    )
    assert canonicalize_question_key("Compute x^2 / y") != canonicalize_question_key("Compute x * 2 / y")

    # Helper correctness & legacy alias.
    assert is_contaminated_question(
        "Could you explain how to find the greatest common divisor of 12 and 18 step by step?",
        SFT_QA_PROMPTS,
    )
    assert _is_decontaminated("What is the Pythagorean theorem?", [("what is the pythagorean theorem", {"what", "is", "the", "pythagorean", "theorem"})])
    # Response-only STEM words must not trigger decontamination.
    assert not is_contaminated_question("Define cellular energy conversion.", SFT_QA_PROMPTS)

    bench_path = Path("STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json")
    bench_qs = load_benchmark_qa_questions(bench_path)
    assert len(bench_qs) >= 20
    assert "Photosynthesis is" not in bench_qs

    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        json.dumps(
            {
                "text": (
                    "Photosynthesis is the biological process where plants convert sunlight "
                    "and carbon dioxide into glucose inside chloroplasts."
                )
            }
        )
        + "\n",
        encoding="utf-8",
    )

    smol_rows = [
        # Variant pair: must deduplicate before split and hash canonical key identically.
        _smol_rec(
            "What is Newton's second law?",
            "Newton's second law states that net force equals mass multiplied by acceleration.",
            category="information-seeking",
        ),
        _smol_rec(
            "  what is newtons second law! ",
            "Force equals mass times acceleration in classical Newtonian mechanics.",
            category="information-seeking",
        ),
        # Contaminated against SFT_QA_PROMPTS (subset overlap) & diagnostic_benchmark.
        _smol_rec(
            "In detail, explain how to find the greatest common divisor of 12 and 18.",
            "List factors of twelve and eighteen and choose the largest common factor six.",
            category="math",
        ),
        # Contaminated against custom gsm8k_test source.
        _smol_rec(
            "Janet's ducks lay 16 eggs per day. How much does she make every day at the farmers' market?",
            "Compute remaining eggs after eating and baking then multiply by two dollars.",
            category="math",
        ),
        # Clean question whose RESPONSE mentions photosynthesis (must NOT be dropped!).
        _smol_rec(
            "How do green leaves synthesize sugars from light?",
            "Through photosynthesis in chloroplasts, green leaves convert light energy into glucose.",
            category="information-seeking",
        ),
    ]

    manifest = build_sft_corpus(
        output_dir=tmp_path / "decontam",
        manifest_path=tmp_path / "manifest.json",
        tokenizer_sha256="tok_sha",
        replay_jsonl=replay,
        replay_target=1,
        seed=42,
        val_fraction=0.30,
        grounded_fraction=0.0,
        curate_smoltalk=True,
        canonical_dedup=True,
        question_only_decontam=True,
        decontaminate_prompts=SFT_QA_PROMPTS,
        decontaminate_benchmark_json=bench_path,
        decontaminate_sources=[
            (
                "gsm8k_test",
                [
                    "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with four. How much does she make every day at the farmers' market?"
                ],
            )
        ],
        custom_streams=[("smoltalk", smol_rows, 20)],
    )
    curation = manifest["curation"]
    assert manifest["counts"]["smoltalk"] == 2
    assert manifest["counts"]["stem_replay"] == 1
    assert manifest["decontaminated_dropped"] == 2
    assert curation["decontaminated_by_train_source"] == {"smoltalk": 2}
    assert sum(curation["decontaminated_by_eval_source"].values()) == 2
    assert len(curation["decontamination_samples"]) == 2
    assert curation["duplicates_dropped_by_source"] == {"smoltalk": 1}
    assert len(curation["duplicate_samples"]) == 1
    assert curation["duplicate_samples"][0]["canonical_key"] == "what is newtons second law"
    assert curation["train_val_canonical_overlap"] == 0


def test_exp1b_token_rebalance_exact_math_and_determinism(tmp_path: Path) -> None:
    def _enc(text: str) -> list[int]:
        return [i + 1 for i, _ in enumerate(text.split())]

    # Fail loudly when max_smoltalk_train_token_share is set without encode_fn or non-smoltalk=0.
    with pytest.raises(ValueError, match="encode_fn"):
        build_sft_corpus(
            output_dir=tmp_path / "bad1",
            manifest_path=tmp_path / "bad1.json",
            tokenizer_sha256="sha",
            encode_fn=None,
            max_smoltalk_train_token_share=0.5,
            custom_streams=[],
        )
    with pytest.raises(ValueError, match="non-zero"):
        build_sft_corpus(
            output_dir=tmp_path / "bad2",
            manifest_path=tmp_path / "bad2.json",
            tokenizer_sha256="sha",
            encode_fn=_enc,
            max_smoltalk_train_token_share=0.5,
            val_fraction=0.01,
            grounded_fraction=0.0,
            custom_streams=[
                (
                    "smoltalk",
                    [_smol_rec("What is density?", "Density equals mass divided by volume in physics.")],
                    5,
                )
            ],
        )

    smol_rows = [
        _smol_rec(
            f"Explain STEM concept {i} cleanly.",
            " ".join(f"word{j}" for j in range(18)),
            category=["information-seeking", "reasoning", "math"][i % 3],
        )
        for i in range(24)
    ]
    gsm_rows = [
        {
            "question": f"If a train moves {50 + i} km/h for 2 hours, how far?",
            "answer": f"Distance is 2 * {50 + i} = {100 + 2 * i}.\n#### {100 + 2 * i}",
        }
        for i in range(10)
    ]
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        "\n".join(
            json.dumps(
                {
                    "text": (
                        f"Science replay document {i}. Energy conservation holds strictly in isolated physical systems "
                        "across mechanics, thermodynamics, and electromagnetism."
                    )
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )

    unrebalanced = build_sft_corpus(
        output_dir=tmp_path / "unreb",
        manifest_path=tmp_path / "unreb.json",
        tokenizer_sha256="sha",
        replay_jsonl=replay,
        replay_target=4,
        seed=42,
        val_fraction=0.20,
        context_length=128,
        encode_fn=_enc,
        grounded_fraction=0.0,
        curate_smoltalk=True,
        canonical_dedup=True,
        custom_streams=[("smoltalk", smol_rows, 24), ("gsm8k", gsm_rows, 10)],
    )
    reb1 = build_sft_corpus(
        output_dir=tmp_path / "reb1",
        manifest_path=tmp_path / "reb1.json",
        tokenizer_sha256="sha",
        replay_jsonl=replay,
        replay_target=4,
        seed=42,
        val_fraction=0.20,
        context_length=128,
        encode_fn=_enc,
        grounded_fraction=0.0,
        curate_smoltalk=True,
        canonical_dedup=True,
        max_smoltalk_train_token_share=0.50,
        custom_streams=[("smoltalk", smol_rows, 24), ("gsm8k", gsm_rows, 10)],
    )
    reb2 = build_sft_corpus(
        output_dir=tmp_path / "reb2",
        manifest_path=tmp_path / "reb2.json",
        tokenizer_sha256="sha",
        replay_jsonl=replay,
        replay_target=4,
        seed=42,
        val_fraction=0.20,
        context_length=128,
        encode_fn=_enc,
        grounded_fraction=0.0,
        curate_smoltalk=True,
        canonical_dedup=True,
        max_smoltalk_train_token_share=0.50,
        custom_streams=[("smoltalk", smol_rows, 24), ("gsm8k", gsm_rows, 10)],
    )

    # Determinism across runs.
    assert reb1["tokenizer"]["corpus_manifest_hash"] == reb2["tokenizer"]["corpus_manifest_hash"]

    # Val split is completely untouched by the train token cap.
    assert reb1["curation"]["val_stats"] == unrebalanced["curation"]["val_stats"]
    assert Path(reb1["sft_files"]["val_jsonl"]).read_text(encoding="utf-8") == Path(
        unrebalanced["sft_files"]["val_jsonl"]
    ).read_text(encoding="utf-8")

    # Train smoltalk token share <= 50% and gsm8k/stem_replay untouched.
    tr = reb1["curation"]["train_stats"]
    unreb_tr = unrebalanced["curation"]["train_stats"]
    assert tr["rows_by_source"]["gsm8k"] == unreb_tr["rows_by_source"]["gsm8k"]
    assert tr["rows_by_source"]["stem_replay"] == unreb_tr["rows_by_source"]["stem_replay"]
    assert tr["source_token_shares"]["smoltalk"] <= 0.50
    non_smol_tok = (
        tr["supervised_tokens_by_source"]["gsm8k"] + tr["supervised_tokens_by_source"]["stem_replay"]
    )
    assert tr["supervised_tokens_by_source"]["smoltalk"] <= non_smol_tok
    assert sum(reb1["curation"]["rebalance_cap_dropped"].values()) > 0
    assert reb1["curation"]["train_val_canonical_overlap"] == 0

    # Exact supervised token count matches SFTDataset target tokens.
    ds_train = SFTDataset(
        reb1["sft_files"]["train_jsonl"],
        encode_fn=_enc,
        context_length=128,
        eos_token_id=999,
        pad_token_id=0,
    )
    actual_sup_tokens = sum(int((tgt != -100).sum().item()) for _, tgt in ds_train)
    assert actual_sup_tokens == tr["supervised_tokens"]


def test_prepare_sft_cli_exp1b_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(
        texts=["Question: What is mass?\nAnswer: Mass measures matter."],
        output_dir=tok_dir,
        vocab_size=320,
        min_frequency=1,
        corpus_manifest_hash="cli_test",
    )
    parsed = build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path / "out"),
            "--manifest-path",
            str(tmp_path / "m.json"),
            "--tokenizer-config",
            str(tok_dir / "tokenizer_config.json"),
            "--grounded-fraction",
            "0.0",
            "--smoltalk-curate",
            "--smoltalk-shuffle-buffer",
            "10000",
            "--smoltalk-category-targets",
            "information-seeking=2000,reasoning=1200,math=1000",
            "--max-smoltalk-train-token-share",
            "0.50",
            "--canonical-dedup",
            "--decontaminate-benchmark-json",
            "--decontaminate-gsm8k-test",
        ]
    )
    assert parsed.smoltalk_curate is True
    assert parsed.smoltalk_shuffle_buffer == 10000
    assert parsed.smoltalk_category_targets == "information-seeking=2000,reasoning=1200,math=1000"
    assert parsed.max_smoltalk_train_token_share == 0.50
    assert parsed.canonical_dedup is True
    assert (
        parsed.decontaminate_benchmark_json
        == "STAGE6A_ACCURACY_AUDIT/benchmark/diagnostic_benchmark.json"
    )
    assert parsed.decontaminate_gsm8k_test is True

    captured: dict = {}

    def _fake_build_sft_corpus(**kwargs):
        captured.update(kwargs)
        return {"sft_files": {"train_examples": 0, "val_examples": 0}}

    monkeypatch.setattr("scripts.prepare_sft.build_sft_corpus", _fake_build_sft_corpus)
    prepare_sft_main(
        [
            "--output-dir",
            str(tmp_path / "out"),
            "--manifest-path",
            str(tmp_path / "m.json"),
            "--tokenizer-config",
            str(tok_dir / "tokenizer_config.json"),
            "--grounded-fraction",
            "0.0",
            "--smoltalk-curate",
            "--smoltalk-shuffle-buffer",
            "10000",
            "--smoltalk-category-targets",
            "information-seeking=2000,reasoning=1200,math=1000",
            "--max-smoltalk-train-token-share",
            "0.50",
            "--canonical-dedup",
            "--decontaminate-benchmark-json",
            "--decontaminate-gsm8k-test",
        ]
    )
    assert captured["curate_smoltalk"] is True
    assert captured["smoltalk_shuffle_buffer"] == 10000
    assert captured["question_only_decontam"] is True
    assert list(captured["decontaminate_prompts"]) == list(SFT_QA_PROMPTS)
    assert captured["decontaminate_gsm8k_test"] is True


def test_exp1b_decontam_content_subset_no_false_positive_regression() -> None:
    long_gsm8k_test = (
        "Natalia sold clips to 48 of her friends in April, bought 2 notebooks, "
        "packed 3 pencils, and mailed 5 letters before calculating the combined total "
        "items across every single box she prepared this week."
    )
    eval_prompts = list(SFT_QA_PROMPTS) + [long_gsm8k_test]

    # Short training question sharing 2, 3, 5 with a 25+ word gsm8k_test item must NOT trigger.
    assert not is_contaminated_question("Calculate 2 + 3 + 5.", eval_prompts)
    assert not is_contaminated_question("Find 2 + 3 + 5", eval_prompts)

    # Known paraphrases & core eval questions MUST still be caught cleanly.
    assert is_contaminated_question(
        "Can you explain the Pythagorean theorem and give an example?", eval_prompts
    )
    assert is_contaminated_question("Explain why ice floats on water.", eval_prompts)
    assert is_contaminated_question(
        "Can you explain why ice floats on liquid water cleanly?", eval_prompts
    )
    assert is_contaminated_question(long_gsm8k_test, eval_prompts)
    assert is_contaminated_question(
        "Suppose Natalia sold clips to 48 of her friends in April, bought 2 notebooks, "
        "packed 3 pencils, and mailed 5 letters; what is the combined total?",
        eval_prompts,
    )


def test_exp1c_solitary_calc_preservation_and_legacy_compat() -> None:
    redundant = "She travels 60 * 2.5 = <<60*2.5=150>>150 km.\n#### 150"
    solitary = "Total is <<10+5=15>>15 apples.\n#### 15"
    currency = "He earns $<<12*8=96>>96 today.\n#### 96"
    trailing_dollar = "She saves <<20-5=15>>$15.\n#### 15"

    # Legacy default strips all <<...>> tags identically.
    assert clean_gsm8k_answer(redundant) == "She travels 60 * 2.5 = 150 km.\n\nFinal Answer: 150"
    assert clean_gsm8k_answer(solitary) == "Total is 15 apples.\n\nFinal Answer: 15"

    # Exp-1c mode strips redundant `= <<...>>` while expanding solitary equations cleanly.
    assert (
        clean_gsm8k_answer(redundant, preserve_solitary_calc=True)
        == "She travels 60 * 2.5 = 150 km.\n\nFinal Answer: 150"
    )
    assert (
        clean_gsm8k_answer(solitary, preserve_solitary_calc=True)
        == "Total is 10 + 5 = 15 apples.\n\nFinal Answer: 15"
    )
    assert (
        clean_gsm8k_answer(currency, preserve_solitary_calc=True)
        == "He earns 12 * 8 = $96 today.\n\nFinal Answer: 96"
    )
    assert (
        clean_gsm8k_answer(trailing_dollar, preserve_solitary_calc=True)
        == "She saves (20 - 5 = 15) $15.\n\nFinal Answer: 15"
    )


def test_exp1c_v2_preceding_eq_currency_and_calc_edge_cases() -> None:
    # Exact live defects reported on Weng and Betty samples plus currency/whitespace/sign variations.
    assert (
        clean_gsm8k_answer("12/60 = $<<12/60=0.2>>0.2\n#### 0.2", preserve_solitary_calc=True)
        == "12/60 = $0.2\n\nFinal Answer: 0.2"
    )
    assert (
        clean_gsm8k_answer(
            "100 - 50 - 30 - 15 = $<<100-50-30-15=5>>5\n#### 5",
            preserve_solitary_calc=True,
        )
        == "100 - 50 - 30 - 15 = $5\n\nFinal Answer: 5"
    )
    assert (
        clean_gsm8k_answer("Total =€<<10+5=15>>15\n#### 15", preserve_solitary_calc=True)
        == "Total =€15\n\nFinal Answer: 15"
    )
    assert (
        clean_gsm8k_answer("Price = £<<20-4.5=15.5>>15.5\n#### 15.5", preserve_solitary_calc=True)
        == "Price = £15.5\n\nFinal Answer: 15.5"
    )
    assert (
        clean_gsm8k_answer("Sum = <<3+4=7>>7 and =<<8-2=6>>6\n#### 6", preserve_solitary_calc=True)
        == "Sum = 7 and =6\n\nFinal Answer: 6"
    )
    assert (
        clean_gsm8k_answer("Fee =$<<2*3=6>>6 or =  $ <<4*5=20>>20\n#### 20", preserve_solitary_calc=True)
        == "Fee =$6 or =  $ 20\n\nFinal Answer: 20"
    )

    multi_resp = (
        "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\n"
        "Working 50 minutes, she earned 0.2 * 50 = $<<0.2*50=10>>10.\n"
        "If she works 10 extra minutes she gets <<10*0.2=2>>2 more, delta = <<10-12.5=-2.5>>-2.5.\n"
        "Cost is $<<10-12.5=-2.5>>-2.5 net.\n"
        "#### 9.5"
    )
    assert clean_gsm8k_answer(multi_resp, preserve_solitary_calc=True) == (
        "Weng earns 12/60 = $0.2 per minute.\n"
        "Working 50 minutes, she earned 0.2 * 50 = $10.\n"
        "If she works 10 extra minutes she gets 10 * 0.2 = 2 more, delta = -2.5.\n"
        "Cost is 10 - 12.5 = $-2.5 net.\n\n"
        "Final Answer: 9.5"
    )
    # Non-currency legacy behavior remains unchanged when preserve_solitary_calc=False.
    assert clean_gsm8k_answer(multi_resp, preserve_solitary_calc=False) == (
        "Weng earns 12/60 = $0.2 per minute.\n"
        "Working 50 minutes, she earned 0.2 * 50 = $10.\n"
        "If she works 10 extra minutes she gets 2 more, delta = -2.5.\n"
        "Cost is $-2.5 net.\n\n"
        "Final Answer: 9.5"
    )


def test_exp1c_math_drills_disjoint_and_corpus_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drills_a = list(generate_math_drills(target=36, seed=42))
    drills_b = list(generate_math_drills(target=36, seed=42))
    assert drills_a == drills_b
    assert len(drills_a) >= 36

    bench_qs = load_benchmark_qa_questions(
        Path(__file__).resolve().parent.parent
        / "STAGE6A_ACCURACY_AUDIT"
        / "benchmark"
        / "diagnostic_benchmark.json"
    )
    eval_prompts = list(SFT_QA_PROMPTS) + bench_qs
    for d in drills_a:
        assert "#### " in d["answer"]
        assert "2x + 5 = 15" not in d["question"]
        assert "12 and 18" not in d["question"]
        assert not is_contaminated_question(d["question"], eval_prompts)

    smol_rows = [
        {
            "quality": "good",
            "category": "information-seeking",
            "messages": [
                {"role": "user", "content": f"Describe physical chemistry concept {i} cleanly."},
                {
                    "role": "assistant",
                    "content": f"Physical chemistry concept {i} explains reaction energetics, states of matter, and molecular bonding.",
                },
            ],
        }
        for i in range(12)
    ]
    gsm_rows = [
        {
            "question": f"Lia packs {i + 3} trays with 4 muffins each. How many muffins total?",
            "answer": f"She has <<{i + 3}*4={(i + 3) * 4}>>{(i + 3) * 4} muffins.\n#### {(i + 3) * 4}",
        }
        for i in range(10)
    ]

    corpus = (
        [r["messages"][0]["content"] + " " + r["messages"][1]["content"] for r in smol_rows]
        + [r["question"] + " " + clean_gsm8k_answer(r["answer"], preserve_solitary_calc=True) for r in gsm_rows]
        + [d["question"] + " " + clean_gsm8k_answer(d["answer"], preserve_solitary_calc=True) for d in drills_a]
    )
    tok_dir = tmp_path / "tok"
    train_bpe_tokenizer(texts=corpus, output_dir=tok_dir, vocab_size=360, min_frequency=1)
    tok = load_tokenizer(tok_dir / "tokenizer.json")
    tok_meta = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    manifest = build_sft_corpus(
        output_dir=tmp_path / "exp1c_sft",
        manifest_path=tmp_path / "exp1c_manifest.json",
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        smoltalk_target=12,
        gsm8k_target=10,
        replay_target=0,
        seed=42,
        val_fraction=0.2,
        context_length=256,
        encode_fn=lambda s: tok.encode(s).ids,
        decontaminate_prompts=SFT_QA_PROMPTS,
        grounded_fraction=0.0,
        custom_streams=[("smoltalk", smol_rows, 12), ("gsm8k", gsm_rows, 10)],
        curate_smoltalk=True,
        max_smoltalk_train_token_share=0.50,
        canonical_dedup=True,
        question_only_decontam=True,
        decontaminate_benchmark_json=Path(__file__).resolve().parent.parent
        / "STAGE6A_ACCURACY_AUDIT"
        / "benchmark"
        / "diagnostic_benchmark.json",
        preserve_solitary_calc=True,
        math_drills_target=24,
    )
    assert manifest["counts"]["math_drills"] == 24
    assert manifest["grounded_examples"] == 0
    assert manifest["curation"]["preserve_solitary_calc"] is True
    assert manifest["curation"]["math_drills_target"] == 24
    assert manifest["curation"]["train_val_canonical_overlap"] == 0
    assert manifest["curation"]["train_stats"]["source_token_shares"]["smoltalk"] <= 0.50

    train_rows = [
        json.loads(line)
        for line in Path(manifest["sft_files"]["train_jsonl"]).open("r", encoding="utf-8")
        if line.strip()
    ]
    gsm_train = [r for r in train_rows if r["source"] == "gsm8k"]
    assert gsm_train and any("* 4 = " in r["response"] for r in gsm_train)
    assert any(r["source"] == "math_drills" and "Final Answer: " in r["response"] for r in train_rows)

    captured: dict = {}
    monkeypatch.setattr("scripts.prepare_sft.build_sft_corpus", lambda **kw: captured.update(kw) or {"sft_files": {}})
    prepare_sft_main(
        [
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--manifest-path",
            str(tmp_path / "cli.json"),
            "--tokenizer-config",
            str(tok_dir / "tokenizer_config.json"),
            "--preserve-solitary-calc",
            "--math-drills-target",
            "3000",
        ]
    )
    assert captured["preserve_solitary_calc"] is True
    assert captured["math_drills_target"] == 3000

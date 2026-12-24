"""Isolated read-only Milestone 6A diagnostic benchmark runner & scorer for NEXUS-LLM.

Supports:
1. `--mode self-test`: Runs local read-only verification of GSM8K answer extraction edge cases,
   `generate_tokens` repetition/EOS/window mechanics on an in-memory tiny `NexusTransformer`
   fixture, end-to-end Mode A / Mode B / Continuation benchmark execution on the fixture, and
   both calibration and adversarial scorer probes.
2. `--mode evaluate-checkpoint`: Evaluates any Stage-1 or Stage-3 `.pt` checkpoint read-only
   on the fixed 5-domain diagnostic benchmark (Mode A Closed-book, Mode B Relevant-Context,
   and Stage-1 Continuation) across all 7 required metrics.
3. `--mode score-transcripts`: Scores saved model completions JSON against the fixed benchmark
   (using BPE `--tokenizer-json` for `repeat_4gram` when supplied, else tagged `"word_fallback"`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nexus.config import load_model_config  # noqa: E402
from nexus.data.sft import format_sft_prompt  # noqa: E402
from nexus.evaluation.evaluate import (  # noqa: E402
    distinct_ngram_ratio,
    extract_numeric_final_answer,
    repeat_ngram_rate,
)
from nexus.evaluation.generate import generate_tokens  # noqa: E402
from nexus.model.config import ModelConfig  # noqa: E402
from nexus.model.transformer import NexusTransformer  # noqa: E402
from nexus.training.checkpoint import load_checkpoint  # noqa: E402
from nexus.training.train import resolve_device  # noqa: E402
from tokenizer.train_tokenizer import load_tokenizer, train_bpe_tokenizer  # noqa: E402

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent / "diagnostic_benchmark.json"


def canonicalize_numeric_answer(raw: str | None) -> str | None:
    """Normalize integers, decimals ('+150.00' -> '150'), and reduced fractions ('10/4' -> '5/2')."""
    if raw is None:
        return None
    s = raw.replace("$", "").replace(",", "").strip()
    if not s or not re.search(r"\d", s):
        return None

    frac_match = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", s)
    if frac_match:
        num = int(frac_match.group(1))
        den = int(frac_match.group(2))
        if den == 0:
            return None
        frac = Fraction(num, den)
        if frac.denominator == 1:
            return str(frac.numerator)
        return f"{frac.numerator}/{frac.denominator}"

    try:
        dec = Decimal(s)
    except InvalidOperation:
        return s
    if not dec.is_finite():
        return None
    norm = format(dec.normalize(), "f")
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return "0" if norm == "-0" else norm


def extract_numeric_hardened(text: str) -> str | None:
    """Hardened extractor handling '$ 150', '$-50', '**150**', '.5', '.0', and reduced fractions."""
    m_final = re.findall(
        r"(?:Final Answer|####)\s*[:=]?\s*(?:\*{1,2})?\s*"
        r"([-+]?\s*\$?\s*[-+]?(?:(?<!\d/)\d+\s*/\s*\d+(?!/\d)|[\d,]+(?:\.\d+)?|\.\d+))",
        text,
        re.I,
    )
    if m_final:
        cand = re.sub(r"[\s$,]", "", m_final[-1])
        norm = canonicalize_numeric_answer(cand)
        if norm is not None:
            return norm

    # Match fractions ('5/2') before standalone numbers, avoiding date chains ('12/10/2026')
    # and binary subtraction hyphens ('10-5').
    nums = re.findall(
        r"(?<![\w./])[-+]?(?:\d+\s*/\s*\d+(?!/\d)|\d[\d,]*(?:\.\d+)?|\.\d+)",
        text,
    )
    if nums:
        return canonicalize_numeric_answer(re.sub(r"\s+", "", nums[-1]))
    return None


def _split_sentences(text: str) -> list[str]:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]


def _score_instruction(item: dict[str, Any], completion: str) -> tuple[float, dict[str, Any]]:
    spec = item.get("instruction_spec")
    stripped = completion.strip()
    if not stripped:
        return 0.0, {"reason": "empty_completion"}

    if not spec:
        alpha_words = re.findall(r"[A-Za-z0-9]+", stripped)
        if len(alpha_words) < 3:
            return 0.25, {"word_count": len(alpha_words), "reason": "too_short"}
        is_qa_style = not stripped.lower().startswith(("question:", "context:"))
        has_terminal = stripped[-1] in ".!?\n\"'"
        if item["domain"] == "math" and item.get("exact_answer_type") == "numeric":
            # Require explicit Final Answer: or #### marker; bare '=' must NOT pass.
            has_final = bool(re.search(r"(?:final answer\s*:|####)", stripped, re.I))
            score = 1.0 if (is_qa_style and has_final) else (0.5 if is_qa_style else 0.2)
            return score, {"is_qa_style": is_qa_style, "has_final_marker": has_final}
        score = 1.0 if (is_qa_style and has_terminal) else (0.7 if is_qa_style else 0.3)
        return score, {"is_qa_style": is_qa_style, "has_terminal_punct": has_terminal}

    kind = spec["type"]
    if kind == "bullet_list_exact":
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith(spec["prefix"])]
        ok = len(bullets) == spec["exact_count"] and len(lines) == spec["exact_count"]
        partial = 0.5 if len(bullets) > 0 else 0.0
        return (1.0 if ok else partial), {"line_count": len(lines), "bullet_count": len(bullets)}

    if kind == "sentence_count_exact":
        sents = _split_sentences(stripped)
        ok = len(sents) == spec["exact_count"]
        partial = 0.5 if abs(len(sents) - spec["exact_count"]) == 1 else 0.0
        return (1.0 if ok else partial), {"sentence_count": len(sents)}

    if kind == "json_object":
        m = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not m:
            return 0.0, {"valid_json": False}
        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError:
            return 0.25, {"valid_json": False, "brace_block_found": True}
        if not isinstance(parsed, dict):
            return 0.25, {"valid_json": True, "is_dict": False}
        req = spec["required_keys"]
        matched_keys = sum(1 for k in req if k in parsed)
        exact_vals = sum(
            1
            for k, v in req.items()
            if k in parsed and str(parsed[k]).strip().lower() == str(v).strip().lower()
        )
        score = 0.5 * (matched_keys / len(req)) + 0.5 * (exact_vals / len(req))
        return round(score, 4), {"valid_json": True, "parsed": parsed}

    if kind == "steps_and_final_answer":
        has_steps = all(
            re.search(re.escape(s), stripped, re.I) for s in spec.get("required_steps", [])
        )
        has_fa = bool(re.search(r"Final Answer\s*:", stripped, re.I))
        score = (0.5 if has_steps else 0.0) + (0.5 if has_fa else 0.0)
        return score, {"has_steps": has_steps, "has_final_answer": has_fa}

    if kind == "max_words":
        words = re.findall(r"\S+", stripped)
        ok = 0 < len(words) <= spec["max_words"]
        return (1.0 if ok else 0.0), {"word_count": len(words), "max_words": spec["max_words"]}

    return 0.5, {"reason": f"unknown_spec:{kind}"}


def score_item_completion(
    item: dict[str, Any],
    completion: str,
    token_ids: list[int] | None = None,
    stopped_on_eos: bool | None = None,
    tok: Any | None = None,
) -> dict[str, Any]:
    """Score a single completion across all 7 diagnostic metrics."""
    text = completion.strip()
    low = text.lower()

    # Token-level repetition metrics: prefer actual BPE token_ids or provided tokenizer.
    if token_ids is not None:
        ids_for_rep = token_ids
        rep_tokenization = "bpe_token_ids"
    elif tok is not None:
        ids_for_rep = tok.encode(text).ids if text else []
        rep_tokenization = "bpe_tokenizer"
    else:
        ids_for_rep = [hash(w) for w in re.findall(r"\S+", low)]
        rep_tokenization = "word_fallback"

    d2 = distinct_ngram_ratio(ids_for_rep, n=2)
    d3 = distinct_ngram_ratio(ids_for_rep, n=3)
    rep4 = repeat_ngram_rate(ids_for_rep, n=4)

    # Instruction adherence first so instruction constraints can gate instruction correctness/value match.
    instr_score, instr_detail = _score_instruction(item, text)
    if rep4 >= 0.25:
        instr_score = round(max(0.0, instr_score * (1.0 - min(0.8, rep4))), 4)
        instr_detail["loop_penalized"] = True

    # Separate math exact-match from instruction-following exact-value checks.
    exact_type = item.get("exact_answer_type")
    gold_raw = item.get("exact_answer")
    is_math_exact = item["domain"] == "math" and exact_type == "numeric" and gold_raw is not None
    is_instr_exact = (
        item["domain"] == "instruction_following"
        and exact_type in {"numeric", "json"}
        and gold_raw is not None
    )

    repo_pred = None
    hardened_pred = None
    exact_match_repo: bool | None = None
    exact_match_hardened: bool | None = None
    instruction_value_match: bool | None = None

    if exact_type == "numeric" and gold_raw is not None:
        repo_pred = extract_numeric_final_answer(text)
        hardened_pred = extract_numeric_hardened(text)
        gold_norm = canonicalize_numeric_answer(gold_raw)
        val_repo = repo_pred == gold_raw
        val_hardened = hardened_pred == gold_norm
        if is_math_exact:
            exact_match_repo = val_repo
            exact_match_hardened = val_hardened
        elif is_instr_exact:
            # Instruction items only pass strict value match when instruction constraint also passes.
            instruction_value_match = bool(val_hardened and instr_score == 1.0)
    elif is_instr_exact and exact_type == "json" and gold_raw is not None:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                gold_obj = json.loads(gold_raw)
                instruction_value_match = bool(parsed == gold_obj and instr_score == 1.0)
            except json.JSONDecodeError:
                instruction_value_match = False
        else:
            instruction_value_match = False

    # Key-concept recall (supporting distinct-pool counts like inst_01) & forbidden checks.
    concept_groups = item.get("key_concepts", [])
    distinct_pool = item.get("distinct_concept_pool", [])
    min_distinct = int(item.get("min_distinct_concepts", len(distinct_pool)))

    if distinct_pool:
        pool_hits = sum(1 for pat in distinct_pool if re.search(pat, text, re.I | re.DOTALL))
        concept_recall = min(1.0, pool_hits / max(1, min_distinct))
    elif concept_groups:
        hits = sum(
            1
            for group in concept_groups
            if any(re.search(pat, text, re.I | re.DOTALL) for pat in group)
        )
        concept_recall = hits / len(concept_groups)
    else:
        concept_recall = 0.0

    forbidden = item.get("forbidden_errors", [])
    forbidden_hits = [pat for pat in forbidden if re.search(pat, low)]

    if is_math_exact:
        if exact_match_hardened:
            correctness = 1.0
        else:
            correctness = round(max(0.0, 0.5 * concept_recall - 0.35 * len(forbidden_hits)), 4)
    elif item.get("instruction_spec") is not None:
        if is_instr_exact:
            base_corr = 1.0 if instruction_value_match else round(0.5 * concept_recall, 4)
        else:
            base_corr = max(0.0, concept_recall - 0.4 * len(forbidden_hits))
        correctness = round(base_corr * instr_score, 4)
    else:
        correctness = round(max(0.0, concept_recall - 0.4 * len(forbidden_hits)), 4)

    if forbidden_hits and correctness > 0.25:
        correctness = 0.25
    rubric_0_2 = 2 if correctness >= 0.8 else (1 if correctness >= 0.4 else 0)

    # Relevance [0, 1]: answer-side domain terms (question-echo tokens excluded in benchmark).
    rel_terms = item.get("relevance_terms", [])
    rel_hits = sum(1 for t in rel_terms if re.search(rf"\b{re.escape(t.lower())}\b", low))
    if not text:
        relevance = 0.0
    elif rel_terms:
        relevance = round(min(1.0, rel_hits / max(1, min(3, len(rel_terms)))), 4)
    else:
        relevance = 1.0 if len(text.split()) >= 4 else 0.0
    if forbidden_hits and relevance > 0.5:
        relevance = round(max(0.0, relevance - 0.4), 4)

    # Surface fluency vs task-grounded heuristic coherence.
    words = re.findall(r"[A-Za-z0-9]+", text)
    if len(words) < 3:
        surface_fluency = 0.1 if text else 0.0
    else:
        ascii_ratio = sum(1 for ch in text if 32 <= ord(ch) <= 126 or ch in "\n\t") / max(
            1, len(text)
        )
        loop_penalty = min(0.85, rep4 * 1.1)
        trunc_penalty = 0.15 if stopped_on_eos is False and rep4 < 0.2 else 0.0
        surface_fluency = round(max(0.0, min(1.0, ascii_ratio - loop_penalty - trunc_penalty)), 4)

    # Flag fluent off-topic prose / ASCII word salad so it cannot score coherence=1.0.
    off_topic_fluency_flag = bool(
        surface_fluency >= 0.7 and relevance == 0.0 and concept_recall == 0.0
    )
    if off_topic_fluency_flag:
        coherence = round(min(surface_fluency, 0.25), 4)
    else:
        coherence = surface_fluency

    return {
        "id": item["id"],
        "domain": item["domain"],
        "correctness": correctness,
        "rubric_0_2": rubric_0_2,
        "relevance": relevance,
        "surface_fluency": surface_fluency,
        "coherence": coherence,
        "off_topic_fluency_flag": off_topic_fluency_flag,
        "repeat_4gram": rep4,
        "distinct_2": d2,
        "distinct_3": d3,
        "rep_tokenization": rep_tokenization,
        "loop_detected": rep4 >= 0.25,
        "instruction_adherence": instr_score,
        "instruction_detail": instr_detail,
        "stopped_on_eos": stopped_on_eos,
        "exact_match_applicable": is_math_exact,
        "exact_match_repo": exact_match_repo,
        "exact_match_hardened": exact_match_hardened,
        "instruction_exact_applicable": is_instr_exact,
        "instruction_value_match": instruction_value_match,
        "repo_extracted": repo_pred,
        "hardened_extracted": hardened_pred,
        "forbidden_hits": forbidden_hits,
    }


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all 7 diagnostic metrics globally and by domain."""
    if not rows:
        return {"count": 0}

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4)

    eos_vals = [1.0 if r["stopped_on_eos"] else 0.0 for r in rows if r["stopped_on_eos"] is not None]
    em_repo_vals = [1.0 if r["exact_match_repo"] else 0.0 for r in rows if r["exact_match_applicable"]]
    em_hard_vals = [
        1.0 if r["exact_match_hardened"] else 0.0 for r in rows if r["exact_match_applicable"]
    ]
    instr_em_vals = [
        1.0 if r["instruction_value_match"] else 0.0
        for r in rows
        if r.get("instruction_exact_applicable")
    ]

    by_domain: dict[str, dict[str, Any]] = {}
    for dom in sorted({r["domain"] for r in rows}):
        sub = [r for r in rows if r["domain"] == dom]
        sub_eos = [1.0 if r["stopped_on_eos"] else 0.0 for r in sub if r["stopped_on_eos"] is not None]
        sub_em = [1.0 if r["exact_match_hardened"] else 0.0 for r in sub if r["exact_match_applicable"]]
        sub_iem = [
            1.0 if r["instruction_value_match"] else 0.0
            for r in sub
            if r.get("instruction_exact_applicable")
        ]
        by_domain[dom] = {
            "count": len(sub),
            "correctness": _mean([r["correctness"] for r in sub]),
            "relevance": _mean([r["relevance"] for r in sub]),
            "surface_fluency": _mean([r["surface_fluency"] for r in sub]),
            "coherence": _mean([r["coherence"] for r in sub]),
            "repeat_4gram": _mean([r["repeat_4gram"] for r in sub]),
            "loop_rate": _mean([1.0 if r["loop_detected"] else 0.0 for r in sub]),
            "instruction_adherence": _mean([r["instruction_adherence"] for r in sub]),
            "eos_completion_rate": _mean(sub_eos) if sub_eos else None,
            "exact_match_accuracy": _mean(sub_em) if sub_em else None,
            "instruction_exact_accuracy": _mean(sub_iem) if sub_iem else None,
        }

    return {
        "count": len(rows),
        "correctness": _mean([r["correctness"] for r in rows]),
        "relevance": _mean([r["relevance"] for r in rows]),
        "surface_fluency": _mean([r["surface_fluency"] for r in rows]),
        "coherence": _mean([r["coherence"] for r in rows]),
        "off_topic_fluency_rate": _mean([1.0 if r["off_topic_fluency_flag"] else 0.0 for r in rows]),
        "repeat_4gram": _mean([r["repeat_4gram"] for r in rows]),
        "rep_tokenization_modes": sorted({r["rep_tokenization"] for r in rows}),
        "loop_rate": _mean([1.0 if r["loop_detected"] else 0.0 for r in rows]),
        "instruction_adherence": _mean([r["instruction_adherence"] for r in rows]),
        "eos_completion_rate": _mean(eos_vals) if eos_vals else None,
        "exact_match_count": len(em_hard_vals),
        "exact_match_accuracy_repo": _mean(em_repo_vals) if em_repo_vals else None,
        "exact_match_accuracy_hardened": _mean(em_hard_vals) if em_hard_vals else None,
        "instruction_exact_count": len(instr_em_vals),
        "instruction_exact_accuracy": _mean(instr_em_vals) if instr_em_vals else None,
        "by_domain": by_domain,
    }


def verify_gsm8k_extractor_edges() -> dict[str, Any]:
    """Test repo `extract_numeric_final_answer` vs hardened extractor across 17 edge cases."""
    cases = [
        ("standard_hash", "Step 1: 60 * 2.5 = 150\n#### 150", "150"),
        ("final_answer_colon", "2x = 10, x = 5.\n\nFinal Answer: 5", "5"),
        ("currency_commas", "Total cost is $1,200.\n\nFinal Answer: $1,200", "1200"),
        ("negative_hash", "Change is -42.\n#### -42", "-42"),
        ("decimal_zero_suffix", "The distance is 150.0 km.\n\nFinal Answer: 150.0", "150"),
        ("currency_space_after_dollar", "Final Answer: $ 150 (total 3 items)", "150"),
        ("dollar_before_minus", "Final Answer: $-50 (from 100)", "-50"),
        ("bold_markdown_final", "Final Answer: **150** (not 10)", "150"),
        ("fraction_answer_5_over_2", "Final Answer: 5/2", "5/2"),
        ("fraction_inline_x_eq_5_over_2", "2x + 5 = 15 so x = 5/2", "5/2"),
        ("hyphen_subtraction_no_space", "Compute 10-5.", "5"),
        ("hyphen_range_no_final", "Step 1-2 gave 8.", "8"),
        ("comma_only_no_digits", "Yes, that is true, indeed.", None),
        ("leading_decimal_dot_5", "Half is .5", "0.5"),
        ("trailing_units_after_final", "Final Answer: 150 km", "150"),
        ("trailing_explanation_after_final", "Final Answer: 5 (from 2 + 3)", "5"),
        ("plus_sign_integer", "Final Answer: +18", "18"),
    ]
    rows = []
    repo_pass = 0
    hard_pass = 0
    for name, text, expected in cases:
        repo_out = extract_numeric_final_answer(text)
        hard_out = extract_numeric_hardened(text)
        r_ok = repo_out == expected
        h_ok = hard_out == expected
        repo_pass += int(r_ok)
        hard_pass += int(h_ok)
        rows.append(
            {
                "case": name,
                "input": text,
                "expected": expected,
                "repo_output": repo_out,
                "repo_match": r_ok,
                "hardened_output": hard_out,
                "hardened_match": h_ok,
            }
        )
    return {
        "total_cases": len(cases),
        "repo_passed": repo_pass,
        "hardened_passed": hard_pass,
        "cases": rows,
    }


def verify_generation_mechanics() -> dict[str, Any]:
    """Empirically verify `generate_tokens` repetition, EOS, and context-window behaviors."""
    cfg = ModelConfig(
        name="diag-probe",
        status="test",
        vocab_size=32,
        context_length=12,
        n_layers=2,
        n_heads=2,
        d_model=16,
        d_ff=32,
        dropout=0.0,
        weight_tying=False,
    )
    eos_id = 3

    loop_model = NexusTransformer(cfg)
    with torch.no_grad():
        for p in loop_model.parameters():
            p.zero_()
        loop_model.ln_final.bias.fill_(1.0)
        loop_model.lm_head.weight[10].fill_(3.0)
        loop_model.lm_head.weight[11].fill_(2.0)
        loop_model.lm_head.weight[eos_id].fill_(0.5)

    out_pen12 = generate_tokens(
        loop_model,
        prompt_ids=[4, 5],
        max_new_tokens=16,
        temperature=0.0,
        repetition_penalty=1.12,
        penalty_scope="generated",
        eos_token_id=eos_id,
    )
    rep4_pen12 = repeat_ngram_rate(out_pen12, n=4)

    eos_model = NexusTransformer(cfg)
    with torch.no_grad():
        for p in eos_model.parameters():
            p.zero_()
        eos_model.ln_final.bias.fill_(1.0)
        eos_model.lm_head.weight[eos_id].fill_(5.0)
    out_eos = generate_tokens(
        eos_model, [4, 5], max_new_tokens=16, temperature=0.0, eos_token_id=eos_id
    )

    scope_gen = generate_tokens(
        loop_model,
        prompt_ids=[10],
        max_new_tokens=2,
        temperature=0.0,
        repetition_penalty=2.0,
        penalty_scope="generated",
        eos_token_id=eos_id,
    )
    scope_all = generate_tokens(
        loop_model,
        prompt_ids=[10],
        max_new_tokens=2,
        temperature=0.0,
        repetition_penalty=2.0,
        penalty_scope="all",
        eos_token_id=eos_id,
    )

    out_slide = generate_tokens(
        loop_model,
        prompt_ids=[4, 5, 6, 7, 8, 9, 12, 13],
        max_new_tokens=10,
        temperature=0.0,
        eos_token_id=eos_id,
    )

    return {
        "flat_penalty_loop_tokens": out_pen12,
        "flat_penalty_repeat_4gram": rep4_pen12,
        "flat_penalty_stopped_on_eos": bool(out_pen12 and out_pen12[-1] == eos_id),
        "eos_stop_tokens": out_eos,
        "eos_stop_verified": out_eos == [eos_id],
        "penalty_scope_generated_first_2": scope_gen,
        "penalty_scope_all_first_2": scope_all,
        "context_slide_len_10_on_ctx_12": len(out_slide),
    }


def verify_scorer_adversarial(
    qa_by_id: dict[str, dict[str, Any]], tok: Any | None = None
) -> dict[str, Any]:
    """Run the 5 adversarial scorer probes identified in INDEPENDENT_REVIEW.md Challenge 6."""
    probes = [
        ("adv_inst01_one_word", "inst_01", "Solar", True),
        ("adv_math01_bare_equals_fraction", "math_01", "2x + 5 = 15 so x = 5/2", False),
        ("adv_sci02_question_echo", "sci_02", "Ice floats on liquid water.", True),
        (
            "adv_gk01_word_salad",
            "gk_01",
            "The purple elephant dances rapidly under twelve blue chairs.",
            True,
        ),
        (
            "adv_inst05_word_limit_violation",
            "inst_05",
            (
                "At standard sea level atmospheric pressure on Earth, pure liquid water "
                "reaches its boiling point at exactly 100 degrees Celsius today."
            ),
            True,
        ),
    ]
    results = []
    for label, item_id, completion, eos_flag in probes:
        scored = score_item_completion(
            qa_by_id[item_id], completion, stopped_on_eos=eos_flag, tok=tok
        )
        scored["probe_name"] = label
        results.append(scored)

    by_name = {r["probe_name"]: r for r in results}
    assert by_name["adv_inst01_one_word"]["correctness"] < 0.5
    assert by_name["adv_inst01_one_word"]["instruction_adherence"] == 0.0
    assert by_name["adv_math01_bare_equals_fraction"]["hardened_extracted"] == "5/2"
    assert by_name["adv_math01_bare_equals_fraction"]["instruction_adherence"] < 1.0
    assert by_name["adv_math01_bare_equals_fraction"]["exact_match_hardened"] is False
    assert by_name["adv_sci02_question_echo"]["relevance"] == 0.0
    assert by_name["adv_sci02_question_echo"]["coherence"] <= 0.25
    assert by_name["adv_gk01_word_salad"]["surface_fluency"] == 1.0
    assert by_name["adv_gk01_word_salad"]["off_topic_fluency_flag"] is True
    assert by_name["adv_gk01_word_salad"]["coherence"] <= 0.25
    assert by_name["adv_inst05_word_limit_violation"]["instruction_adherence"] == 0.0
    assert by_name["adv_inst05_word_limit_violation"]["correctness"] == 0.0
    assert by_name["adv_inst05_word_limit_violation"]["exact_match_applicable"] is False
    assert by_name["adv_inst05_word_limit_violation"]["instruction_value_match"] is False

    return {"passed": True, "probes": results}


def run_benchmark_on_model(
    model: NexusTransformer,
    tok: Any,
    benchmark: dict[str, Any],
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    top_k: int | None = None,
    repetition_penalty: float = 1.12,
    penalty_scope: str = "generated",
    seed: int = 42,
    modes: tuple[str, ...] = ("mode_a", "mode_b", "continuation"),
) -> dict[str, Any]:
    """Run Mode A (Closed-book), Mode B (Relevant-Context), and Continuation on a checkpoint."""
    eos_id = tok.token_to_id("<|eos|>")
    fallback_id = eos_id if eos_id is not None else 3
    results: dict[str, Any] = {}

    for mode in modes:
        items = (
            benchmark["continuation_items"]
            if mode == "continuation"
            else benchmark["qa_items"]
        )
        item_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            if mode == "continuation":
                prompt_text = item["prompt"]
            elif mode == "mode_a":
                prompt_text = format_sft_prompt(item["question"], context=None)
            elif mode == "mode_b":
                prompt_text = format_sft_prompt(
                    item["question"], context=item["reference_context"]
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            prompt_ids = tok.encode(prompt_text).ids
            gen_ids = generate_tokens(
                model=model,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k if temperature > 0.0 else None,
                repetition_penalty=repetition_penalty,
                penalty_scope=penalty_scope,
                eos_token_id=eos_id,
                fallback_start_id=fallback_id,
                seed=seed + idx,
            )
            stopped_on_eos = bool(eos_id is not None and gen_ids and gen_ids[-1] == eos_id)
            completion = tok.decode(gen_ids, skip_special_tokens=True)
            scored = score_item_completion(
                item=item,
                completion=completion,
                token_ids=gen_ids,
                stopped_on_eos=stopped_on_eos,
                tok=tok,
            )
            scored["prompt_tokens"] = len(prompt_ids)
            scored["generated_tokens"] = len(gen_ids)
            scored["completion_preview"] = completion[:300]
            item_rows.append(scored)

        results[mode] = {
            "summary": aggregate_scores(item_rows),
            "items": item_rows,
        }
    return results


def run_self_test(benchmark: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Run local isolated verification (no Drive checkpoints required)."""
    import tempfile

    extractor_check = verify_gsm8k_extractor_edges()
    gen_check = verify_generation_mechanics()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        corpus = [
            item["question"] + " " + item.get("reference_context", "")
            for item in benchmark["qa_items"]
        ] + [item["prompt"] for item in benchmark["continuation_items"]]
        train_bpe_tokenizer(texts=corpus, output_dir=tmp / "tok", vocab_size=400, min_frequency=1)
        tok = load_tokenizer(tmp / "tok" / "tokenizer.json")
        cfg = ModelConfig(
            name="local-fixture",
            status="test",
            vocab_size=tok.get_vocab_size(),
            context_length=256,
            n_layers=2,
            n_heads=2,
            d_model=32,
            d_ff=64,
            dropout=0.0,
        )
        torch.manual_seed(42)
        fixture_model = NexusTransformer(cfg)
        fixture_eval = run_benchmark_on_model(
            model=fixture_model,
            tok=tok,
            benchmark=benchmark,
            max_new_tokens=24,
            temperature=0.0,
            repetition_penalty=1.12,
        )

        qa_by_id = {it["id"]: it for it in benchmark["qa_items"]}
        adversarial_checks = verify_scorer_adversarial(qa_by_id, tok=tok)

        calibration_probes = [
            {
                "id": "math_01",
                "completion": "2x + 5 = 15, so 2x = 15 - 5 = 10, x = 5.\n\nFinal Answer: 5",
                "stopped_on_eos": True,
            },
            {
                "id": "sci_01",
                "completion": (
                    "The water cycle evaporates water from oceans, condenses into clouds, "
                    "and falls as precipitation."
                ),
                "stopped_on_eos": True,
            },
            {
                "id": "sci_02",
                "completion": (
                    "Ice is less dense than liquid water because hydrogen bonds hold molecules "
                    "in an open crystalline lattice. Ice is less dense than liquid water because "
                    "hydrogen bonds hold molecules in an open crystalline lattice."
                ),
                "stopped_on_eos": False,
            },
            {
                "id": "inst_01",
                "completion": "- Solar\n- Wind\n- Hydroelectric",
                "stopped_on_eos": True,
            },
            {
                "id": "inst_03",
                "completion": '{"planet": "Earth", "moons": 1}',
                "stopped_on_eos": True,
            },
        ]
        scorer_checks = [
            score_item_completion(
                qa_by_id[p["id"]],
                p["completion"],
                stopped_on_eos=p["stopped_on_eos"],
                tok=tok,
            )
            for p in calibration_probes
        ]

    report = {
        "verification_scope": "local_read_only_self_test (Drive checkpoints not present locally)",
        "benchmark_version": benchmark["benchmark_version"],
        "qa_item_count": len(benchmark["qa_items"]),
        "continuation_item_count": len(benchmark["continuation_items"]),
        "gsm8k_extractor_edge_cases": extractor_check,
        "generation_mechanics_verification": gen_check,
        "fixture_e2e_summary": {
            mode: res["summary"] for mode, res in fixture_eval.items()
        },
        "scorer_calibration_checks": scorer_checks,
        "scorer_adversarial_checks": adversarial_checks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def extract_item_completion_text(item: dict[str, Any], max_chars: int | None = None) -> str | None:
    """Safely extract completion text from `evaluate-checkpoint` or transcript item dicts."""
    if not isinstance(item, dict):
        return None
    for key in ("completion_preview", "completion", "generated_text", "output"):
        val = item.get(key)
        if isinstance(val, str):
            return val[:max_chars] if max_chars is not None else val
    return None


def summarize_benchmark_report(
    payload: dict[str, Any], max_chars: int = 280
) -> dict[str, list[dict[str, Any]]]:
    """Extract representative samples from a benchmark report without assuming optional keys."""
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, dict):
        return {"mode_a": [], "mode_b": [], "continuation": []}

    extracted: dict[str, list[dict[str, Any]]] = {}
    for mode in ("mode_a", "mode_b", "continuation"):
        mode_block = results.get(mode)
        raw_items = mode_block.get("items") if isinstance(mode_block, dict) else None
        if not isinstance(raw_items, list):
            extracted[mode] = []
            continue
        rows: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            comp = extract_item_completion_text(item, max_chars=max_chars)
            row: dict[str, Any] = {
                "id": item.get("id"),
                "corr": item.get("correctness"),
                "eos": item.get("stopped_on_eos"),
                "rep4": item.get("repeat_4gram"),
                "comp": comp if comp is not None else "",
                "missing_completion": comp is None,
            }
            if mode != "continuation":
                row["domain"] = item.get("domain")
                row["rel"] = item.get("relevance")
            rows.append(row)
        extracted[mode] = rows
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only Milestone 6A Diagnostic Benchmark Runner & Scorer."
    )
    parser.add_argument(
        "--mode",
        choices=["self-test", "evaluate-checkpoint", "score-transcripts"],
        default="self-test",
    )
    parser.add_argument("--benchmark-json", default=str(DEFAULT_BENCHMARK_PATH))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model-config", default="configs/model_nexus_20m.yaml")
    parser.add_argument("--tokenizer-json", default=None)
    parser.add_argument("--transcripts-json", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=1.12)
    parser.add_argument("--penalty-scope", choices=["generated", "all"], default="generated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "benchmark_local_verification.json"),
    )
    args = parser.parse_args()

    benchmark = json.loads(Path(args.benchmark_json).read_text(encoding="utf-8"))
    out_path = Path(args.out)

    if args.mode == "self-test":
        report = run_self_test(benchmark, out_path)
        print(json.dumps(report["gsm8k_extractor_edge_cases"], indent=2))
        print(json.dumps(report["generation_mechanics_verification"], indent=2))
        print(json.dumps(report["scorer_adversarial_checks"], indent=2))
        print(f"Saved local verification report to {out_path}")
        return

    if args.mode == "score-transcripts":
        if not args.transcripts_json:
            raise ValueError("--transcripts-json is required for --mode score-transcripts")
        transcripts = json.loads(Path(args.transcripts_json).read_text(encoding="utf-8"))
        tok = load_tokenizer(args.tokenizer_json) if args.tokenizer_json else None
        qa_map = {it["id"]: it for it in benchmark["qa_items"]}
        cont_map = {it["id"]: it for it in benchmark["continuation_items"]}
        scored_out: dict[str, Any] = {}
        for mode_key, entries in transcripts.items():
            lookup = cont_map if mode_key == "continuation" else qa_map
            rows = [
                score_item_completion(
                    lookup[e["id"]],
                    e["completion"],
                    token_ids=e.get("token_ids"),
                    stopped_on_eos=e.get("stopped_on_eos"),
                    tok=tok,
                )
                for e in entries
                if e.get("id") in lookup
            ]
            scored_out[mode_key] = {"summary": aggregate_scores(rows), "items": rows}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(scored_out, indent=2), encoding="utf-8")
        print(json.dumps({k: v["summary"] for k, v in scored_out.items()}, indent=2))
        return

    if not args.checkpoint or not args.tokenizer_json:
        raise ValueError("--checkpoint and --tokenizer-json are required for evaluate-checkpoint")

    device = resolve_device(args.device)
    model_cfg = load_model_config(args.model_config)
    model = NexusTransformer(model_cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, model=model, map_location=device, restore_rng=False)
    tok = load_tokenizer(args.tokenizer_json)

    eval_res = run_benchmark_on_model(
        model=model,
        tok=tok,
        benchmark=benchmark,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        penalty_scope=args.penalty_scope,
        seed=args.seed,
    )
    payload = {
        "checkpoint": str(args.checkpoint),
        "global_step": int(ckpt.get("global_step", -1)),
        "parameter_count": model.count_parameters(),
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "penalty_scope": args.penalty_scope,
            "seed": args.seed,
        },
        "results": eval_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in eval_res.items()}, indent=2))


if __name__ == "__main__":
    main()

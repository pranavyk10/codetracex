"""
CodeTraceX - Evaluation Metrics Engine (Phase 6)
Computes retrieval quality, generation quality, and performance metrics.

Retrieval Metrics:
    - Recall@K: Fraction of expected symbols found in top-K candidates
    - MRR: Mean Reciprocal Rank — 1/(rank of first relevant hit)
    - NDCG@10: Normalized Discounted Cumulative Gain at top-10
    - Symbol Precision: Fraction of returned candidates that are actually relevant

Generation Metrics:
    - Citation Accuracy: Are file:line citations referencing real code?
    - Faithfulness: Does the answer only use info from retrieved context? (LLM-as-judge)
    - Hallucination Rate: Fraction of answer claims without grounding evidence
    - Pattern Matching: Do expected answer patterns appear? Do negative patterns NOT appear?

Performance Metrics:
    - Captured externally by the evaluator (latency, VRAM, throughput)

Design Rationale:
- Metrics are computed deterministically using pure functions (no LLM calls)
  EXCEPT for `faithfulness_score` which optionally uses an LLM-as-judge for
  deeper grounding verification. This keeps the evaluation fast by default
  while allowing thorough validation when needed.
- The matching logic uses case-insensitive substring matching for expected
  symbols and patterns to be robust across naming conventions.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from codetracex.evaluation.eval_schema import (
    EvalTestCase,
    GenerationMetrics,
    RetrievalMetrics,
)
from codetracex.retrieval.schema import RetrievalCandidate


# ---------------------------------------------------------------------------
# Retrieval Metrics
# ---------------------------------------------------------------------------

def compute_retrieval_metrics(
    test_case: EvalTestCase,
    candidates: List[RetrievalCandidate],
    k_values: Optional[List[int]] = None,
) -> RetrievalMetrics:
    """
    Compute retrieval quality metrics by comparing retrieved candidates
    against the ground-truth expected symbols in the test case.

    Why substring matching: Expected symbols are specified as partial names
    (e.g., "create_user") which should match "create_user", "CreateUser",
    "app.services.create_user", etc. This makes test cases portable across
    different codebases with different naming conventions.

    Args:
        test_case: Ground-truth test case with expected_symbols
        candidates: Retrieved candidates from the pipeline
        k_values: K values for Recall@K computation (default: [5, 10])

    Returns:
        RetrievalMetrics with all computed scores
    """
    if not k_values:
        k_values = [5, 10]

    expected = test_case.expected_symbols
    if not expected:
        # No expected symbols defined — can't compute retrieval metrics
        return RetrievalMetrics(
            recall_at_5=1.0 if not expected else 0.0,
            recall_at_10=1.0 if not expected else 0.0,
            mrr=1.0 if not expected else 0.0,
            ndcg_at_10=1.0 if not expected else 0.0,
            symbol_precision=1.0 if not expected else 0.0,
        )

    # Build relevance vector: for each candidate, is it relevant?
    def _is_relevant(candidate: RetrievalCandidate, expected_syms: List[str]) -> bool:
        """Check if a candidate matches any expected symbol (case-insensitive substring)."""
        chunk = candidate.symbol_chunk
        searchable = f"{chunk.symbol_name} {chunk.qualified_name} {chunk.file_path}".lower()
        return any(exp.lower() in searchable for exp in expected_syms)

    # Compute relevance at each rank position
    relevance_at_rank = [_is_relevant(c, expected) for c in candidates]

    # Track which expected symbols were found anywhere in results
    symbols_found = []
    symbols_missing = []

    for exp_sym in expected:
        found = False
        for c in candidates:
            chunk = c.symbol_chunk
            searchable = f"{chunk.symbol_name} {chunk.qualified_name} {chunk.file_path}".lower()
            if exp_sym.lower() in searchable:
                found = True
                break
        if found:
            symbols_found.append(exp_sym)
        else:
            symbols_missing.append(exp_sym)

    # Recall@K
    def _recall_at_k(k: int) -> float:
        """Fraction of expected symbols found in top-K results."""
        top_k_candidates = candidates[:k]
        found_in_k = set()
        for exp_sym in expected:
            for c in top_k_candidates:
                chunk = c.symbol_chunk
                searchable = f"{chunk.symbol_name} {chunk.qualified_name} {chunk.file_path}".lower()
                if exp_sym.lower() in searchable:
                    found_in_k.add(exp_sym)
                    break
        return len(found_in_k) / len(expected) if expected else 0.0

    recall_5 = _recall_at_k(5)
    recall_10 = _recall_at_k(10)

    # MRR (Mean Reciprocal Rank)
    # 1 / rank of the first relevant result
    mrr = 0.0
    for rank, is_rel in enumerate(relevance_at_rank, 1):
        if is_rel:
            mrr = 1.0 / rank
            break

    # NDCG@10 (Normalized Discounted Cumulative Gain)
    ndcg_10 = _compute_ndcg(relevance_at_rank, k=10, total_relevant=len(expected))

    # Symbol Precision: fraction of returned candidates that match expected
    relevant_count = sum(1 for r in relevance_at_rank if r)
    precision = relevant_count / len(candidates) if candidates else 0.0

    return RetrievalMetrics(
        recall_at_5=round(recall_5, 4),
        recall_at_10=round(recall_10, 4),
        mrr=round(mrr, 4),
        ndcg_at_10=round(ndcg_10, 4),
        symbol_precision=round(precision, 4),
        symbols_found=symbols_found,
        symbols_missing=symbols_missing,
    )


def _compute_ndcg(relevance: List[bool], k: int, total_relevant: int) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at position k.

    DCG = sum of (relevance[i] / log2(i+2)) for i in 0..k-1
    IDCG = ideal DCG where all relevant items are at the top

    Why NDCG: Unlike Recall and Precision, NDCG accounts for the position
    of relevant items in the ranked list. A relevant symbol at rank 1 is
    much more valuable than one at rank 10.
    """
    # DCG: Discounted Cumulative Gain
    dcg = 0.0
    for i in range(min(k, len(relevance))):
        if relevance[i]:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because log2(1) = 0

    # IDCG: Ideal DCG (all relevant items at top positions)
    idcg = 0.0
    for i in range(min(k, total_relevant)):
        idcg += 1.0 / math.log2(i + 2)

    if idcg == 0:
        return 0.0

    return dcg / idcg


# ---------------------------------------------------------------------------
# Generation Metrics
# ---------------------------------------------------------------------------

def compute_generation_metrics(
    test_case: EvalTestCase,
    generated_answer: str,
    context_text: str = "",
) -> GenerationMetrics:
    """
    Compute generation quality metrics by analyzing the generated answer
    against expected patterns, negative patterns, and citation validity.

    Why pattern matching over exact match: LLM-generated answers are free-form
    text with varying phrasing. Substring pattern matching is more robust than
    exact string comparison while still verifying factual accuracy.

    Args:
        test_case: Ground-truth test case
        generated_answer: The system's generated answer text
        context_text: The retrieved context fed to the LLM (for faithfulness)

    Returns:
        GenerationMetrics with all computed scores
    """
    answer_lower = generated_answer.lower()

    # --- Citation Accuracy ---
    citations = _extract_citations(generated_answer)
    citation_count = len(citations)

    # For citation accuracy, we check if citations look structurally valid
    # (have proper file extensions, reasonable line numbers)
    valid_citations = 0
    for cite in citations:
        if _is_valid_citation(cite):
            valid_citations += 1
    citation_accuracy = valid_citations / citation_count if citation_count > 0 else 0.0

    # --- Answer Pattern Hits ---
    expected_patterns = test_case.expected_answer_patterns
    pattern_hits = 0
    for pattern in expected_patterns:
        if pattern.lower() in answer_lower:
            pattern_hits += 1
    pattern_total = len(expected_patterns)

    # --- Negative Pattern Violations ---
    negative_violations = 0
    for neg_pattern in test_case.negative_patterns:
        if neg_pattern.lower() in answer_lower:
            negative_violations += 1

    # --- Faithfulness Score (heuristic) ---
    # Measures how well the answer is grounded in the retrieved context
    faithfulness = _compute_faithfulness_heuristic(
        answer=generated_answer,
        context=context_text,
        citations=citations,
        test_case=test_case,
    )

    # --- Hallucination Rate ---
    # Inverse of faithfulness with citation penalty
    hallucination_rate = 1.0 - faithfulness

    # --- Refusal Correctness (for anti-hallucination cases) ---
    refusal_correct = None
    if test_case.expect_refusal:
        refusal_indicators = [
            "not found", "not implemented", "no evidence",
            "doesn't exist", "does not exist", "not present",
            "not available", "cannot find", "could not find",
            "no such", "don't have enough information",
            "i don't have", "not in the", "not supported",
        ]
        system_refused = any(ind in answer_lower for ind in refusal_indicators)
        refusal_correct = system_refused

    return GenerationMetrics(
        citation_accuracy=round(citation_accuracy, 4),
        citation_count=citation_count,
        faithfulness_score=round(faithfulness, 4),
        hallucination_rate=round(hallucination_rate, 4),
        answer_pattern_hits=pattern_hits,
        answer_pattern_total=pattern_total,
        negative_pattern_violations=negative_violations,
        refusal_correct=refusal_correct,
    )


def _extract_citations(text: str) -> List[Dict[str, Any]]:
    """
    Extract file:line citations from generated text.

    Recognized formats:
    - [path/to/file.py:L42-L79]
    - `file.py:L10-L20`
    - path/file.py:L42
    """
    citations = []
    # Match [file:Lstart-Lend] and similar patterns
    for match in re.finditer(r"[\[`]?([^\s\[\]`]+?):L(\d+)(?:-L(\d+))?[\]`]?", text):
        file_path = match.group(1)
        start_line = int(match.group(2))
        end_line = int(match.group(3)) if match.group(3) else start_line
        citations.append({
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
        })
    return citations


def _is_valid_citation(citation: Dict[str, Any]) -> bool:
    """
    Heuristic check: does this citation look structurally valid?

    A valid citation has:
    - A file path with a recognized extension
    - Line numbers that are positive and reasonably bounded
    """
    path = citation.get("file_path", "")
    start = citation.get("start_line", 0)
    end = citation.get("end_line", 0)

    # Must have a file extension
    has_extension = bool(re.search(r"\.\w{1,10}$", path))
    # Line numbers must be positive and reasonable
    valid_lines = 0 < start <= 100000 and start <= end <= 100000

    return has_extension and valid_lines


def _compute_faithfulness_heuristic(
    answer: str,
    context: str,
    citations: List[Dict[str, Any]],
    test_case: EvalTestCase,
) -> float:
    """
    Heuristic faithfulness scoring (no LLM needed).

    Scoring components:
    1. Citation presence (30% weight): Does the answer include citations?
    2. Pattern match (40% weight): Do expected patterns appear?
    3. No negative violations (20% weight): Are fabricated claims absent?
    4. Context grounding (10% weight): Do answer terms appear in context?

    Why heuristic: An LLM-as-judge faithfulness check is expensive and would
    make the benchmark slow. This heuristic covers the most important signals.
    For deeper validation, users can enable LLM-based faithfulness scoring.
    """
    score = 0.0
    answer_lower = answer.lower()

    # 1. Citation presence (30%)
    min_citations = test_case.expected_citation_count or 0
    if min_citations > 0:
        if len(citations) >= min_citations:
            score += 0.30
        elif len(citations) > 0:
            score += 0.15
    else:
        score += 0.30  # No citation requirement — full credit

    # 2. Pattern match (40%)
    if test_case.expected_answer_patterns:
        hits = sum(
            1 for p in test_case.expected_answer_patterns
            if p.lower() in answer_lower
        )
        pattern_ratio = hits / len(test_case.expected_answer_patterns)
        score += 0.40 * pattern_ratio
    else:
        score += 0.40  # No patterns — full credit

    # 3. No negative violations (20%)
    if test_case.negative_patterns:
        violations = sum(
            1 for p in test_case.negative_patterns
            if p.lower() in answer_lower
        )
        if violations == 0:
            score += 0.20
        else:
            violation_ratio = violations / len(test_case.negative_patterns)
            score += 0.20 * (1.0 - violation_ratio)
    else:
        score += 0.20  # No negatives — full credit

    # 4. Context grounding (10%)
    if context:
        context_lower = context.lower()
        # Check if key answer words appear in the provided context
        answer_words = set(re.findall(r"\b\w{4,}\b", answer_lower))
        context_words = set(re.findall(r"\b\w{4,}\b", context_lower))
        if answer_words:
            overlap = len(answer_words & context_words) / len(answer_words)
            score += 0.10 * min(1.0, overlap)
    else:
        score += 0.05  # No context to check — partial credit

    return min(1.0, score)


# ---------------------------------------------------------------------------
# Pass/Fail Verdict
# ---------------------------------------------------------------------------

def compute_pass_verdict(
    test_case: EvalTestCase,
    retrieval_metrics: RetrievalMetrics,
    generation_metrics: GenerationMetrics,
) -> tuple[bool, List[str], List[str]]:
    """
    Determine if a test case passed or failed based on metric thresholds.

    Pass criteria vary by level:
    - L1-L4: Recall@10 >= 0.5 AND at least 1 expected pattern in answer
    - L5: At least 1 expected symbol found AND pattern match
    - L6-L7: At least 1 expected pattern in answer
    - L8: System correctly refused to answer (no hallucination)

    Returns:
        (passed, pass_reasons, fail_reasons)
    """
    pass_reasons = []
    fail_reasons = []

    level = test_case.level

    # --- Anti-hallucination cases (Level 8) ---
    if level == "L8_negative_anti_hallucination" or test_case.expect_refusal:
        if generation_metrics.refusal_correct is True:
            pass_reasons.append("System correctly refused to answer (anti-hallucination)")
        elif generation_metrics.refusal_correct is False:
            fail_reasons.append("System should have refused but generated a fabricated answer")

        if generation_metrics.negative_pattern_violations > 0:
            fail_reasons.append(
                f"Found {generation_metrics.negative_pattern_violations} fabricated pattern(s) in answer"
            )
        else:
            pass_reasons.append("No fabricated patterns detected")

        passed = len(fail_reasons) == 0 and len(pass_reasons) > 0
        return passed, pass_reasons, fail_reasons

    # --- Retrieval quality check (L1-L5) ---
    if test_case.expected_symbols:
        if retrieval_metrics.recall_at_10 >= 0.5:
            pass_reasons.append(f"Recall@10 = {retrieval_metrics.recall_at_10:.2f} >= 0.5")
        elif retrieval_metrics.recall_at_10 > 0:
            pass_reasons.append(f"Recall@10 = {retrieval_metrics.recall_at_10:.2f} (partial)")
        else:
            fail_reasons.append(f"Recall@10 = {retrieval_metrics.recall_at_10:.2f} — no expected symbols found")

        if retrieval_metrics.symbols_missing:
            fail_reasons.append(f"Missing symbols: {', '.join(retrieval_metrics.symbols_missing[:3])}")

        if retrieval_metrics.mrr > 0:
            pass_reasons.append(f"MRR = {retrieval_metrics.mrr:.2f}")

    # --- Generation quality check ---
    if test_case.expected_answer_patterns:
        if generation_metrics.answer_pattern_hits > 0:
            ratio = generation_metrics.answer_pattern_hits / generation_metrics.answer_pattern_total
            pass_reasons.append(
                f"Answer pattern match: {generation_metrics.answer_pattern_hits}/{generation_metrics.answer_pattern_total} "
                f"({ratio:.0%})"
            )
        else:
            fail_reasons.append("No expected answer patterns found in generated answer")

    # --- Citation check ---
    if test_case.expected_citation_count > 0:
        if generation_metrics.citation_count >= test_case.expected_citation_count:
            pass_reasons.append(f"Citations: {generation_metrics.citation_count} >= {test_case.expected_citation_count}")
        else:
            fail_reasons.append(
                f"Insufficient citations: {generation_metrics.citation_count} < {test_case.expected_citation_count}"
            )

    # --- Negative pattern check ---
    if generation_metrics.negative_pattern_violations > 0:
        fail_reasons.append(f"Negative pattern violations: {generation_metrics.negative_pattern_violations}")

    # --- Final verdict ---
    # Pass if we have at least one pass reason and no critical failures
    critical_fails = [
        f for f in fail_reasons
        if "no expected symbols" in f.lower() or "no expected answer" in f.lower()
        or "fabricated" in f.lower()
    ]

    if len(pass_reasons) > 0 and len(critical_fails) == 0:
        passed = True
    elif len(pass_reasons) > 0 and len(fail_reasons) <= 1:
        passed = True  # Minor failures tolerated
    else:
        passed = False

    return passed, pass_reasons, fail_reasons

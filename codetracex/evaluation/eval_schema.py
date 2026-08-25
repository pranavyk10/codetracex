"""
CodeTraceX - Evaluation Suite Schemas (Phase 6)
Data models for the 8-level benchmark evaluation framework.

Defines:
- EvalComplexityLevel: The 8 evaluation difficulty tiers from the implementation plan.
- EvalTestCase: A single ground-truth test case with expected symbols, files, and answer patterns.
- RetrievalMetrics: Recall@K, MRR, NDCG@10, Symbol Precision per test case.
- GenerationMetrics: Citation Accuracy, Faithfulness, Hallucination Rate per test case.
- PerformanceMetrics: Latency, VRAM footprint, throughput per test case.
- EvalCaseResult: Combined evaluation outcome for a single test case.
- LevelScorecard: Aggregated metrics for one complexity level.
- EvalSuiteReport: Full benchmark report across all 8 levels.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Complexity Levels (8-Level Taxonomy from the Implementation Plan)
# ---------------------------------------------------------------------------

class EvalComplexityLevel(str, Enum):
    """
    8-level evaluation difficulty taxonomy.

    Each level targets a fundamentally different retrieval and reasoning capability.
    Level 1 is the simplest (exact symbol lookup), Level 8 is the hardest
    (anti-hallucination — the system must refuse to fabricate non-existent features).
    """
    LEVEL_1_DIRECT_SYMBOL = "L1_direct_symbol_retrieval"
    LEVEL_2_SEMANTIC = "L2_semantic_question"
    LEVEL_3_MULTI_HOP = "L3_multi_hop_flow"
    LEVEL_4_STRUCTURAL = "L4_structural_dependency"
    LEVEL_5_CROSS_FILE = "L5_cross_file_orm"
    LEVEL_6_REASONING = "L6_codebase_reasoning"
    LEVEL_7_MODIFICATION = "L7_modification_planning"
    LEVEL_8_ANTI_HALLUCINATION = "L8_negative_anti_hallucination"


# ---------------------------------------------------------------------------
# Ground-Truth Test Case
# ---------------------------------------------------------------------------

class EvalTestCase(BaseModel):
    """
    A single ground-truth benchmark test case.

    Each test case specifies:
    - The query to evaluate
    - The complexity level it belongs to
    - Expected symbols and files that MUST appear in retrieval results
    - Expected answer patterns that MUST appear in the generated answer
    - Negative patterns that MUST NOT appear (for anti-hallucination testing)
    """
    model_config = ConfigDict(extra="ignore")

    case_id: str = Field(description="Unique test case identifier, e.g. 'L1_001'")
    level: EvalComplexityLevel = Field(description="Complexity level this case belongs to")
    query: str = Field(description="The natural language or code query to evaluate")
    description: str = Field(default="", description="Human-readable description of what this case tests")

    # Retrieval ground-truth
    expected_symbols: List[str] = Field(
        default_factory=list,
        description="Symbol names that MUST appear in top-K retrieval results"
    )
    expected_files: List[str] = Field(
        default_factory=list,
        description="File paths (partial match) that MUST appear in retrieval results"
    )
    expected_symbol_types: List[str] = Field(
        default_factory=list,
        description="Expected symbol types (function, class, etc.) in results"
    )

    # Generation ground-truth
    expected_answer_patterns: List[str] = Field(
        default_factory=list,
        description="Substrings or patterns that MUST appear in the generated answer"
    )
    negative_patterns: List[str] = Field(
        default_factory=list,
        description="Substrings that MUST NOT appear in the answer (anti-hallucination)"
    )
    expected_citation_count: int = Field(
        default=0,
        description="Minimum number of file:line citations expected in the answer"
    )

    # Expected reasoning mode
    expected_mode: Optional[str] = Field(
        default=None,
        description="Expected reasoning mode: grounded_qa, investigation, impact_analysis, temporal_git"
    )

    # Anti-hallucination flag (for Level 8)
    expect_refusal: bool = Field(
        default=False,
        description="If True, the system should refuse to answer / state feature doesn't exist"
    )

    # Tags for filtering
    tags: List[str] = Field(
        default_factory=list,
        description="Tags for filtering test cases: 'python', 'fastapi', 'orm', etc."
    )


# ---------------------------------------------------------------------------
# Metric Models
# ---------------------------------------------------------------------------

class RetrievalMetrics(BaseModel):
    """
    Retrieval quality metrics for a single test case.

    Recall@K: Fraction of expected symbols found in top-K results.
    MRR: Mean Reciprocal Rank — 1/rank of the first relevant result.
    NDCG@10: Normalized Discounted Cumulative Gain at top 10.
    Symbol Precision: Fraction of returned symbols that are actually relevant.
    """
    model_config = ConfigDict(extra="ignore")

    recall_at_5: float = Field(default=0.0, description="Recall@5: fraction of expected items in top 5")
    recall_at_10: float = Field(default=0.0, description="Recall@10: fraction of expected items in top 10")
    mrr: float = Field(default=0.0, description="Mean Reciprocal Rank of first relevant result")
    ndcg_at_10: float = Field(default=0.0, description="Normalized Discounted Cumulative Gain @10")
    symbol_precision: float = Field(default=0.0, description="Precision: fraction of returned symbols that are relevant")
    symbols_found: List[str] = Field(default_factory=list, description="Which expected symbols were found")
    symbols_missing: List[str] = Field(default_factory=list, description="Which expected symbols were NOT found")


class GenerationMetrics(BaseModel):
    """
    Generation quality metrics for a single test case.

    Citation Accuracy: Fraction of citations referencing real files/lines.
    Faithfulness: Whether the answer only uses information from retrieved context.
    Hallucination Rate: Fraction of claims with no supporting evidence.
    """
    model_config = ConfigDict(extra="ignore")

    citation_accuracy: float = Field(default=0.0, description="Fraction of citations referencing valid file:line locations")
    citation_count: int = Field(default=0, description="Total number of citations in the answer")
    faithfulness_score: float = Field(default=0.0, description="Faithfulness: 0.0 (hallucinated) to 1.0 (fully grounded)")
    hallucination_rate: float = Field(default=0.0, description="Fraction of claims without supporting evidence")
    answer_pattern_hits: int = Field(default=0, description="Number of expected answer patterns found")
    answer_pattern_total: int = Field(default=0, description="Total expected answer patterns")
    negative_pattern_violations: int = Field(default=0, description="Number of negative patterns found (should be 0)")
    refusal_correct: Optional[bool] = Field(default=None, description="For anti-hallucination: did system correctly refuse?")


class PerformanceMetrics(BaseModel):
    """
    Performance metrics for a single test case execution.
    """
    model_config = ConfigDict(extra="ignore")

    end_to_end_latency_seconds: float = Field(default=0.0, description="Total wall-clock time")
    retrieval_latency_seconds: float = Field(default=0.0, description="Time spent in retrieval pipeline")
    generation_latency_seconds: float = Field(default=0.0, description="Time spent in LLM generation")
    vram_peak_mb: float = Field(default=0.0, description="Peak VRAM usage during execution")
    tokens_generated: int = Field(default=0, description="Approximate output token count")


# ---------------------------------------------------------------------------
# Per-Case Result
# ---------------------------------------------------------------------------

class EvalCaseResult(BaseModel):
    """
    Complete evaluation result for a single test case.
    Combines retrieval, generation, and performance metrics with pass/fail verdict.
    """
    model_config = ConfigDict(extra="ignore")

    case_id: str = Field(description="Test case ID")
    level: EvalComplexityLevel = Field(description="Complexity level")
    query: str = Field(description="The evaluated query")
    passed: bool = Field(default=False, description="Overall pass/fail verdict")
    pass_reasons: List[str] = Field(default_factory=list, description="Why it passed")
    fail_reasons: List[str] = Field(default_factory=list, description="Why it failed")
    generated_answer: str = Field(default="", description="The system's generated answer")
    retrieval_metrics: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation_metrics: GenerationMetrics = Field(default_factory=GenerationMetrics)
    performance_metrics: PerformanceMetrics = Field(default_factory=PerformanceMetrics)
    error: Optional[str] = Field(default=None, description="Error message if execution failed")


# ---------------------------------------------------------------------------
# Level-Aggregated Scorecard
# ---------------------------------------------------------------------------

class LevelScorecard(BaseModel):
    """
    Aggregated metrics for all test cases at one complexity level.
    Provides mean, min, max across all cases in that level.
    """
    model_config = ConfigDict(extra="ignore")

    level: EvalComplexityLevel = Field(description="Complexity level")
    level_label: str = Field(default="", description="Human-readable level name")
    total_cases: int = Field(default=0, description="Number of test cases in this level")
    passed_cases: int = Field(default=0, description="Number of passing test cases")
    pass_rate: float = Field(default=0.0, description="Fraction of passing cases (0.0 - 1.0)")

    # Aggregated retrieval metrics (means across all cases)
    avg_recall_at_5: float = Field(default=0.0)
    avg_recall_at_10: float = Field(default=0.0)
    avg_mrr: float = Field(default=0.0)
    avg_ndcg_at_10: float = Field(default=0.0)
    avg_symbol_precision: float = Field(default=0.0)

    # Aggregated generation metrics
    avg_citation_accuracy: float = Field(default=0.0)
    avg_faithfulness: float = Field(default=0.0)
    avg_hallucination_rate: float = Field(default=0.0)

    # Aggregated performance metrics
    avg_latency_seconds: float = Field(default=0.0)
    p95_latency_seconds: float = Field(default=0.0)


# ---------------------------------------------------------------------------
# Full Suite Report
# ---------------------------------------------------------------------------

class EvalSuiteReport(BaseModel):
    """
    Complete evaluation suite report across all 8 complexity levels.
    This is the top-level output of the benchmark runner.
    """
    model_config = ConfigDict(extra="ignore")

    timestamp: float = Field(default_factory=time.time, description="Report generation timestamp")
    repo_id: Optional[str] = Field(default=None, description="Repository evaluated against")
    model_used: str = Field(default="", description="LLM model used for generation")
    total_cases: int = Field(default=0, description="Total test cases executed")
    total_passed: int = Field(default=0, description="Total passing cases")
    overall_pass_rate: float = Field(default=0.0, description="Overall pass rate (0.0 - 1.0)")

    # Per-level breakdown
    level_scorecards: List[LevelScorecard] = Field(
        default_factory=list,
        description="Scorecard for each of the 8 complexity levels"
    )

    # Global aggregate metrics
    global_avg_recall_at_5: float = Field(default=0.0)
    global_avg_recall_at_10: float = Field(default=0.0)
    global_avg_mrr: float = Field(default=0.0)
    global_avg_ndcg_at_10: float = Field(default=0.0)
    global_avg_citation_accuracy: float = Field(default=0.0)
    global_avg_faithfulness: float = Field(default=0.0)
    global_avg_hallucination_rate: float = Field(default=0.0)
    global_avg_latency_seconds: float = Field(default=0.0)

    # Individual case results (for drill-down)
    case_results: List[EvalCaseResult] = Field(
        default_factory=list,
        description="Detailed results for each test case"
    )

    total_duration_seconds: float = Field(default=0.0, description="Total benchmark execution time")

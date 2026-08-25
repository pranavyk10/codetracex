"""
CodeTraceX - Evaluation and Benchmarking Package (Phase 6)

Provides:
- Hardware/model performance benchmarks (Phase 1): LLM throughput, embedding latency, VRAM usage
- RAG evaluation suite (Phase 6): 304 ground-truth test cases across 8 complexity levels
  with automated Recall@K, MRR, NDCG, Citation Accuracy, Faithfulness, and Hallucination metrics
"""

# Phase 1 — Hardware & Model Performance Benchmarks
from codetracex.evaluation.benchmark_runner import (
    ModelBenchmarkResult,
    EmbeddingBenchmarkResult,
    BenchmarkReport,
    run_llm_benchmark,
    run_embedding_benchmark,
    print_benchmark_report,
)

# Phase 6 — Evaluation Schemas
from codetracex.evaluation.eval_schema import (
    EvalComplexityLevel,
    EvalTestCase,
    RetrievalMetrics,
    GenerationMetrics,
    PerformanceMetrics,
    EvalCaseResult,
    LevelScorecard,
    EvalSuiteReport,
)

# Phase 6 — Ground-Truth Test Cases
from codetracex.evaluation.test_cases import (
    get_all_test_cases,
    get_test_cases_by_level,
    get_test_cases_by_tag,
    get_test_case_by_id,
)

# Phase 6 — Metrics Engine
from codetracex.evaluation.metrics import (
    compute_retrieval_metrics,
    compute_generation_metrics,
    compute_pass_verdict,
)

# Phase 6 — RAG Evaluator
from codetracex.evaluation.rag_evaluator import (
    RAGEvaluator,
    print_eval_report,
)

__all__ = [
    # Phase 1
    "ModelBenchmarkResult",
    "EmbeddingBenchmarkResult",
    "BenchmarkReport",
    "run_llm_benchmark",
    "run_embedding_benchmark",
    "print_benchmark_report",
    # Phase 6 — Schemas
    "EvalComplexityLevel",
    "EvalTestCase",
    "RetrievalMetrics",
    "GenerationMetrics",
    "PerformanceMetrics",
    "EvalCaseResult",
    "LevelScorecard",
    "EvalSuiteReport",
    # Phase 6 — Test Cases
    "get_all_test_cases",
    "get_test_cases_by_level",
    "get_test_cases_by_tag",
    "get_test_case_by_id",
    # Phase 6 — Metrics
    "compute_retrieval_metrics",
    "compute_generation_metrics",
    "compute_pass_verdict",
    # Phase 6 — Evaluator
    "RAGEvaluator",
    "print_eval_report",
]

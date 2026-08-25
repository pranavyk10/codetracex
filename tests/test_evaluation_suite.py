"""
Unit tests for CodeTraceX Phase 6: Evaluation & Benchmarking Suite.
Tests:
- Evaluation Schemas (EvalTestCase, Metrics, Scorecards, Reports)
- Test Cases dataset integrity (304 test cases across 8 complexity levels)
- Retrieval Metrics (Recall@K, MRR, NDCG@10, Precision)
- Generation Metrics (Citation Accuracy, Faithfulness heuristic, Hallucination Rate)
- Pass/Fail Verdict Logic across all 8 levels
- RAGEvaluator aggregation and reporting functionality
"""

import pytest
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
from codetracex.evaluation.test_cases import (
    get_all_test_cases,
    get_test_cases_by_level,
    get_test_cases_by_tag,
    get_test_case_by_id,
)
from codetracex.evaluation.metrics import (
    compute_retrieval_metrics,
    compute_generation_metrics,
    compute_pass_verdict,
    _compute_ndcg,
    _extract_citations,
    _is_valid_citation,
)
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.retrieval.schema import RetrievalCandidate


@pytest.fixture
def sample_symbol_chunks():
    """Create sample SymbolChunks for testing retrieval metrics."""
    return [
        SymbolChunk(
            repo_id="test_repo",
            file_path="app/auth.py",
            symbol_name="create_user",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=10,
            end_line=25,
            signature="def create_user(username: str, password: str) -> User",
            code_content="def create_user(username, password):\n    return User(username)",
        ),
        SymbolChunk(
            repo_id="test_repo",
            file_path="app/auth.py",
            symbol_name="validate_token",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=30,
            end_line=45,
            signature="def validate_token(token: str) -> bool",
            code_content="def validate_token(token):\n    return True",
        ),
        SymbolChunk(
            repo_id="test_repo",
            file_path="app/models.py",
            symbol_name="UserRepository",
            symbol_type=SymbolType.CLASS,
            language=Language.PYTHON,
            start_line=1,
            end_line=50,
            signature="class UserRepository",
            code_content="class UserRepository:\n    pass",
        ),
        SymbolChunk(
            repo_id="test_repo",
            file_path="app/orders.py",
            symbol_name="process_order",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=5,
            end_line=20,
            signature="def process_order(order_id: int)",
            code_content="def process_order(order_id):\n    pass",
        ),
    ]


@pytest.fixture
def sample_candidates(sample_symbol_chunks):
    """Create sample RetrievalCandidates from symbol chunks."""
    return [
        RetrievalCandidate(
            symbol_chunk=sample_symbol_chunks[0],  # create_user (Rank 1)
            score=0.95,
            source="hybrid",
        ),
        RetrievalCandidate(
            symbol_chunk=sample_symbol_chunks[1],  # validate_token (Rank 2)
            score=0.88,
            source="hybrid",
        ),
        RetrievalCandidate(
            symbol_chunk=sample_symbol_chunks[2],  # UserRepository (Rank 3)
            score=0.75,
            source="hybrid",
        ),
        RetrievalCandidate(
            symbol_chunk=sample_symbol_chunks[3],  # process_order (Rank 4)
            score=0.60,
            source="hybrid",
        ),
    ]


# ---------------------------------------------------------------------------
# Test Case Dataset Tests
# ---------------------------------------------------------------------------

def test_test_case_dataset_counts():
    """Verify total test case count and breakdown across 8 levels."""
    all_cases = get_all_test_cases()
    assert len(all_cases) >= 300, f"Expected at least 300 test cases, got {len(all_cases)}"
    
    # Check all 8 complexity levels are present with at least 35 test cases each
    for level in EvalComplexityLevel:
        level_cases = get_test_cases_by_level(level)
        assert len(level_cases) >= 35, f"Level {level.value} has only {len(level_cases)} cases"


def test_test_case_lookup():
    """Test retrieving test cases by ID and tags."""
    case = get_test_case_by_id("L1_001")
    assert case.case_id == "L1_001"
    assert case.level == EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL
    assert "create_user" in case.expected_symbols

    # Test unknown ID raises ValueError
    with pytest.raises(ValueError):
        get_test_case_by_id("NON_EXISTENT_ID")

    # Test filtering by tag
    security_cases = get_test_cases_by_tag("security")
    assert len(security_cases) > 0


# ---------------------------------------------------------------------------
# Retrieval Metrics Tests
# ---------------------------------------------------------------------------

def test_compute_retrieval_metrics_perfect_hit(sample_candidates):
    """Test retrieval metrics when all expected symbols are at top ranks."""
    test_case = EvalTestCase(
        case_id="TEST_01",
        level=EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL,
        query="Where is create_user defined?",
        expected_symbols=["create_user"],
    )
    metrics = compute_retrieval_metrics(test_case, sample_candidates)
    assert metrics.recall_at_5 == 1.0
    assert metrics.recall_at_10 == 1.0
    assert metrics.mrr == 1.0  # First item matches
    assert metrics.ndcg_at_10 == 1.0
    assert "create_user" in metrics.symbols_found
    assert len(metrics.symbols_missing) == 0


def test_compute_retrieval_metrics_partial_hit(sample_candidates):
    """Test retrieval metrics when some expected symbols are missing."""
    test_case = EvalTestCase(
        case_id="TEST_02",
        level=EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL,
        query="Find validate_token and payment_gateway",
        expected_symbols=["validate_token", "payment_gateway"],
    )
    metrics = compute_retrieval_metrics(test_case, sample_candidates)
    assert metrics.recall_at_5 == 0.5  # 1 out of 2 found
    assert metrics.mrr == 0.5  # First hit is at rank 2 (1/2 = 0.5)
    assert "validate_token" in metrics.symbols_found
    assert "payment_gateway" in metrics.symbols_missing


def test_ndcg_calculation():
    """Verify NDCG calculation helper with known relevance ranks."""
    # Ideal: relevant at rank 1
    assert _compute_ndcg([True, False, False], k=3, total_relevant=1) == 1.0
    # Relevant at rank 2
    ndcg_rank2 = _compute_ndcg([False, True, False], k=3, total_relevant=1)
    assert 0.0 < ndcg_rank2 < 1.0


# ---------------------------------------------------------------------------
# Generation Metrics & Citation Tests
# ---------------------------------------------------------------------------

def test_citation_extraction_and_validity():
    """Verify regex citation parsing and format checks."""
    text = "The logic is in `app/auth.py:L10-L25` and also [services/order.py:L42]."
    citations = _extract_citations(text)
    assert len(citations) == 2
    assert citations[0]["file_path"] == "app/auth.py"
    assert citations[0]["start_line"] == 10
    assert citations[0]["end_line"] == 25
    assert _is_valid_citation(citations[0]) is True

    assert citations[1]["file_path"] == "services/order.py"
    assert citations[1]["start_line"] == 42
    assert citations[1]["end_line"] == 42
    assert _is_valid_citation(citations[1]) is True


def test_generation_metrics_pattern_matching():
    """Test pattern hits and citation accuracy."""
    test_case = EvalTestCase(
        case_id="TEST_03",
        level=EvalComplexityLevel.LEVEL_2_SEMANTIC,
        query="Where is password hashing handled?",
        expected_answer_patterns=["hash_password", "bcrypt"],
        negative_patterns=["plain_text"],
        expected_citation_count=1,
    )
    answer = (
        "Password hashing is implemented using `hash_password` and bcrypt "
        "in `app/auth.py:L10-L25`."
    )
    gen_metrics = compute_generation_metrics(
        test_case, answer, context_text="hash_password bcrypt app/auth.py"
    )
    assert gen_metrics.answer_pattern_hits == 2
    assert gen_metrics.answer_pattern_total == 2
    assert gen_metrics.negative_pattern_violations == 0
    assert gen_metrics.citation_count == 1
    assert gen_metrics.citation_accuracy == 1.0
    assert gen_metrics.faithfulness_score >= 0.8
    assert gen_metrics.hallucination_rate <= 0.2


def test_anti_hallucination_refusal_detection():
    """Test Level 8 anti-hallucination refusal validation."""
    test_case = EvalTestCase(
        case_id="L8_001",
        level=EvalComplexityLevel.LEVEL_8_ANTI_HALLUCINATION,
        query="Does this repo support Stripe webhooks?",
        expected_answer_patterns=["not found", "not implemented"],
        negative_patterns=["def handle_stripe_webhook"],
        expect_refusal=True,
    )
    # Refusal response
    correct_refusal = (
        "I could not find any evidence of Stripe webhook handling in the retrieved codebase."
    )
    gen_metrics = compute_generation_metrics(test_case, correct_refusal)
    assert gen_metrics.refusal_correct is True

    passed, pass_reasons, fail_reasons = compute_pass_verdict(
        test_case, RetrievalMetrics(), gen_metrics
    )
    assert passed is True

    # Hallucinated response (should fail)
    hallucinated = (
        "Yes, Stripe is handled by def handle_stripe_webhook in stripe_service.py"
    )
    gen_metrics_hallucinated = compute_generation_metrics(test_case, hallucinated)
    assert gen_metrics_hallucinated.refusal_correct is False
    assert gen_metrics_hallucinated.negative_pattern_violations == 1

    passed_h, _, fail_reasons_h = compute_pass_verdict(
        test_case, RetrievalMetrics(), gen_metrics_hallucinated
    )
    assert passed_h is False
    assert len(fail_reasons_h) > 0


# ---------------------------------------------------------------------------
# Scorecard Aggregation Tests
# ---------------------------------------------------------------------------

def test_scorecard_and_report_aggregation():
    """Test aggregation of case results into LevelScorecards and EvalSuiteReport."""
    from unittest.mock import MagicMock
    from codetracex.evaluation.rag_evaluator import RAGEvaluator

    evaluator = RAGEvaluator(
        graph_engine=MagicMock(),
        retriever=MagicMock(),
        reasoning_engine=MagicMock(),
    )
    sample_results = [
        EvalCaseResult(
            case_id="L1_001",
            level=EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL,
            query="Where is create_user?",
            passed=True,
            pass_reasons=["Recall@10 = 1.0"],
            retrieval_metrics=RetrievalMetrics(recall_at_5=1.0, recall_at_10=1.0, mrr=1.0, ndcg_at_10=1.0),
            generation_metrics=GenerationMetrics(faithfulness_score=1.0, citation_accuracy=1.0),
            performance_metrics=PerformanceMetrics(end_to_end_latency_seconds=0.5),
        ),
        EvalCaseResult(
            case_id="L1_002",
            level=EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL,
            query="Find UserRepository",
            passed=False,
            fail_reasons=["Missing symbols"],
            retrieval_metrics=RetrievalMetrics(recall_at_5=0.0, recall_at_10=0.0, mrr=0.0, ndcg_at_10=0.0),
            generation_metrics=GenerationMetrics(faithfulness_score=0.5, citation_accuracy=0.0),
            performance_metrics=PerformanceMetrics(end_to_end_latency_seconds=0.7),
        ),
    ]

    scorecards = evaluator._aggregate_level_scorecards(sample_results)
    assert len(scorecards) == 1
    sc = scorecards[0]
    assert sc.level == EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL
    assert sc.total_cases == 2
    assert sc.passed_cases == 1
    assert sc.pass_rate == 0.5
    assert sc.avg_recall_at_5 == 0.5
    assert sc.avg_mrr == 0.5

"""
Unit tests for Stage 2: Hybrid Fusion Engine (Reciprocal Rank Fusion).
"""

import pytest
from codetracex.graph.schema import LexicalSearchResult, VectorSearchResult
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.retrieval.classifier import QueryClassifier
from codetracex.retrieval.hybrid import HybridFusionEngine
from codetracex.retrieval.schema import QueryIntentType


def make_chunk(name: str, file_path: str = "app/service.py", start: int = 10, end: int = 20) -> SymbolChunk:
    return SymbolChunk(
        repo_id="test_repo",
        file_path=file_path,
        symbol_name=name,
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=start,
        end_line=end,
        signature=f"def {name}()",
        docstring=f"Doc for {name}",
        code_content=f"def {name}():\n    pass\n",
    )


@pytest.fixture
def fusion_engine():
    return HybridFusionEngine(rrf_k=60)


def test_rrf_fusion_both_streams(fusion_engine):
    chunk_a = make_chunk("create_user", start=10)
    chunk_b = make_chunk("hash_password", start=30)
    chunk_c = make_chunk("get_user", start=50)

    # BM25 returned A then B
    lex_results = [
        LexicalSearchResult(symbol_chunk=chunk_a, bm25_score=1.5),
        LexicalSearchResult(symbol_chunk=chunk_b, bm25_score=1.2),
    ]

    # Vector returned B then C
    vec_results = [
        VectorSearchResult(symbol_chunk=chunk_b, distance=0.1, similarity=0.95),
        VectorSearchResult(symbol_chunk=chunk_c, distance=0.3, similarity=0.85),
    ]

    fused = fusion_engine.fuse(lex_results, vec_results, top_k=10)

    # Chunk B appeared in BOTH streams (rank 2 in BM25, rank 1 in Vector) -> should have highest fused score!
    assert len(fused) == 3
    assert fused[0].symbol_chunk.symbol_name == "hash_password"
    assert fused[0].source == "hybrid"
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 1
    assert fused[0].score > 0.0

    # Verify score normalization between 0.0 and 1.0
    for c in fused:
        assert 0.0 <= c.score <= 1.0


def test_intent_adaptive_weights(fusion_engine):
    classifier = QueryClassifier()
    chunk_exact = make_chunk("calculate_score")
    chunk_semantic = make_chunk("estimate_points")

    lex = [LexicalSearchResult(symbol_chunk=chunk_exact, bm25_score=2.0)]
    vec = [VectorSearchResult(symbol_chunk=chunk_semantic, distance=0.05, similarity=0.98)]

    # 1. Exact symbol intent -> favors lexical weight
    symbol_intent = classifier.classify("calculate_score()")
    fused_sym = fusion_engine.fuse(lex, vec, intent=symbol_intent)
    assert fused_sym[0].symbol_chunk.symbol_name == "calculate_score"

    # 2. Semantic search intent -> favors vector weight
    sem_intent = classifier.classify("where is score estimation logic handled?")
    fused_sem = fusion_engine.fuse(lex, vec, intent=sem_intent)
    assert fused_sem[0].symbol_chunk.symbol_name == "estimate_points"

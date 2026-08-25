"""
Unit tests for Stage 4: Cross-Encoder Reranker.
"""

import pytest
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.retrieval.reranker import CrossEncoderReranker
from codetracex.retrieval.schema import RetrievalCandidate


def make_candidate(name: str, sig: str = "", doc: str = "", code: str = "", score: float = 0.5) -> RetrievalCandidate:
    chunk = SymbolChunk(
        repo_id="test_repo",
        file_path="app/auth.py",
        symbol_name=name,
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=10,
        end_line=25,
        signature=sig or f"def {name}()",
        docstring=doc or f"Docstring for {name}",
        code_content=code or f"def {name}():\n    return True\n",
    )
    return RetrievalCandidate(symbol_chunk=chunk, score=score, source="hybrid")


def test_heuristic_reranker():
    reranker = CrossEncoderReranker(use_deep_model=False)

    cand1 = make_candidate(
        name="verify_jwt_token",
        sig="def verify_jwt_token(token: str) -> dict",
        doc="Verifies JWT signature and returns payload claims.",
        code="def verify_jwt_token(token):\n    jwt.decode(token)\n",
        score=0.4,
    )
    cand2 = make_candidate(
        name="format_date",
        sig="def format_date(d: datetime) -> str",
        doc="Formats datetime into ISO string.",
        code="def format_date(d):\n    return d.isoformat()\n",
        score=0.6,
    )

    query = "where is JWT token verification handled?"
    reranked = reranker.rerank(query, [cand2, cand1], top_k=2)

    # cand1 has exact keyword matches for JWT, token, verification -> should jump to rank 1
    assert len(reranked) == 2
    assert reranked[0].symbol_chunk.symbol_name == "verify_jwt_token"
    assert reranked[0].score > reranked[1].score
    assert reranked[0].rerank_score is not None

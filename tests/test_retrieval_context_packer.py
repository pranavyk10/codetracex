"""
Unit tests for Stage 5: Context Packer & Citation Generator.
"""

import pytest
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.retrieval.context_packer import ContextPacker
from codetracex.retrieval.schema import RetrievalCandidate


def make_candidate(name: str, start: int = 42, end: int = 46, score: float = 0.95) -> RetrievalCandidate:
    code = (
        "async def create_user(db, payload):\n"
        "    hashed = hash_password(payload.password)\n"
        "    user = User(email=payload.email, pw=hashed)\n"
        "    db.add(user)\n"
        "    return user"
    )
    chunk = SymbolChunk(
        repo_id="my_repo",
        file_path="app/services/user_service.py",
        symbol_name=name,
        symbol_type=SymbolType.ASYNC_FUNCTION,
        language=Language.PYTHON,
        start_line=start,
        end_line=end,
        signature="async def create_user(db: AsyncSession, payload: UserCreate) -> User",
        docstring="Creates a new user and hashes password.",
        code_content=code,
    )
    return RetrievalCandidate(
        symbol_chunk=chunk,
        score=score,
        source="hybrid",
        relationship_path="callee of auth_controller",
    )


def test_context_packer_formatting_and_citations():
    packer = ContextPacker(max_tokens=4096)
    cand = make_candidate("create_user")

    packed = packer.pack([cand])

    # Check formatted context
    assert "app/services/user_service.py:L42-L46" in packed.formatted_context
    assert "[async_function: create_user]" in packed.formatted_context
    assert "42 | async def create_user(db, payload):" in packed.formatted_context
    assert "43 |     hashed = hash_password(payload.password)" in packed.formatted_context
    assert "Graph Connection: callee of auth_controller" in packed.formatted_context

    # Check Citations
    assert len(packed.citations) == 1
    citation = packed.citations[0]
    assert citation.file_path == "app/services/user_service.py"
    assert citation.start_line == 42
    assert citation.end_line == 46
    assert citation.symbol_name == "create_user"
    assert citation.relevance_score == 0.95

    assert packed.total_lines == 5
    assert packed.estimated_tokens > 0
    assert not packed.truncated


def test_context_packer_budget_truncation():
    # Set a tiny token limit (e.g. 50 tokens)
    packer = ContextPacker(max_tokens=50)
    cands = [
        make_candidate("func1", start=1, end=10),
        make_candidate("func2", start=20, end=30),
        make_candidate("func3", start=40, end=50),
    ]

    packed = packer.pack(cands)
    assert packed.truncated is True
    assert len(packed.candidates) < len(cands)

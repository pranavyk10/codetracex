"""
Unit tests for Stage 3: Graph Expansion Engine.
"""

from unittest.mock import MagicMock
import pytest

from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.retrieval.graph_expander import GraphExpander
from codetracex.retrieval.schema import RetrievalCandidate


def make_chunk(name: str, file_path: str = "app/service.py", start: int = 10, end: int = 20, calls=None) -> SymbolChunk:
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
        calls=calls or [],
    )


def test_graph_expander_with_mock_engine():
    mock_engine = MagicMock()

    seed_chunk = make_chunk("checkout", calls=["validate_cart", "charge_card"])
    callee1_chunk = make_chunk("validate_cart", start=30, end=40)
    callee2_chunk = make_chunk("charge_card", start=50, end=60)
    caller_chunk = make_chunk("api_handle_checkout", start=1, end=9)

    seed_candidate = RetrievalCandidate(
        symbol_chunk=seed_chunk,
        score=0.90,
        source="hybrid",
    )

    # Configure mock graph engine responses
    mock_engine.get_symbol_neighbors.return_value = {
        "callees": [{"id": "test_repo:app/service.py:validate_cart:30", "name": "validate_cart"}],
        "callers": [{"id": "test_repo:app/service.py:api_handle_checkout:1", "name": "api_handle_checkout"}],
    }

    mock_engine.get_symbol_by_id.side_effect = lambda sid: {
        "test_repo:app/service.py:validate_cart:30": callee1_chunk,
        "test_repo:app/service.py:api_handle_checkout:1": caller_chunk,
    }.get(sid)

    expander = GraphExpander(graph_engine=mock_engine, max_hops=1, decay_factor=0.8)
    expanded = expander.expand(seed_candidates=[seed_candidate])

    # Should contain seed + 1 callee + 1 caller
    assert len(expanded) == 3
    names = [c.symbol_chunk.symbol_name for c in expanded]
    assert "checkout" in names
    assert "validate_cart" in names
    assert "api_handle_checkout" in names

    # Verify score decay
    callee_cand = next(c for c in expanded if c.symbol_chunk.symbol_name == "validate_cart")
    assert callee_cand.score == round(0.90 * 0.8, 4)
    assert callee_cand.source == "graph_expansion"
    assert callee_cand.expansion_depth == 1
    assert "callee of checkout" in callee_cand.relationship_path

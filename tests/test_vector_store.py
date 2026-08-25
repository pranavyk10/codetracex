"""
Tests for LanceDB Vector Store (Phase 3).
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from codetracex.graph.vector_store import LanceVectorStore
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.models.base import EmbeddingResponse


def test_vector_store_indexing_and_search():
    """Verify LanceDB embedding indexing and dense vector search."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_lance"

        # Mock EmbeddingClient to avoid requiring live Ollama or downloading models in quick test
        mock_embedding_client = MagicMock()
        # Return deterministic mock 4-dim vectors
        mock_embedding_client.embed_texts.side_effect = lambda texts, **kwargs: EmbeddingResponse(
            embeddings=[[0.1 * i, 0.2 * i, 0.3 * i, 0.4 * i] for i in range(1, len(texts) + 1)],
            model="mock-embed",
            provider="mock",
            dimension=4,
            latency_seconds=0.01,
            num_items=len(texts),
        )
        mock_embedding_client.embed_query.return_value = [0.1, 0.2, 0.3, 0.4]

        store = LanceVectorStore(db_path=db_path, embedding_client=mock_embedding_client)

        chunk1 = SymbolChunk(
            repo_id="test_repo",
            file_path="app/auth.py",
            symbol_name="authenticate_user",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=10,
            end_line=20,
            signature="def authenticate_user(token: str) -> bool",
            docstring="Validates JWT bearer token.",
            code_content="def authenticate_user(token: str):\n    return jwt.decode(token)",
        )

        chunk2 = SymbolChunk(
            repo_id="test_repo",
            file_path="app/db.py",
            symbol_name="connect_database",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=1,
            end_line=10,
            signature="def connect_database() -> Engine",
            docstring="Initializes PostgreSQL connection pool.",
            code_content="def connect_database():\n    return create_engine(DB_URL)",
        )

        indexed = store.index_symbols([chunk1, chunk2])
        assert indexed == 2
        assert store.count() == 2

        # Search
        hits = store.search("authenticate token", repo_id="test_repo", limit=5)
        assert len(hits) >= 1
        assert hits[0].symbol_chunk.symbol_name == "authenticate_user"
        assert 0.0 <= hits[0].similarity <= 1.0

        # Filtered search
        fn_hits = store.search("database pool", repo_id="test_repo", symbol_type="function")
        assert len(fn_hits) >= 1

        # Clear repo
        store.clear_repo("test_repo")
        assert store.count("test_repo") == 0

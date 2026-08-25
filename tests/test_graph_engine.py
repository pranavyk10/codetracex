"""
Tests for unified GraphEngine facade (Phase 3).
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from codetracex.config.settings import Settings
from codetracex.graph.bm25_store import BM25LexicalStore
from codetracex.graph.graph_engine import GraphEngine
from codetracex.graph.kuzu_graph import KuzuGraphStore
from codetracex.graph.vector_store import LanceVectorStore
from codetracex.ingestion.schema import (
    FileIngestResult,
    Language,
    RepositoryIngestResult,
    SymbolChunk,
    SymbolType,
)
from codetracex.models.base import EmbeddingResponse


def test_graph_engine_end_to_end():
    """Verify end-to-end repository indexing, multi-store queries, and stats reporting."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = Path(tmpdir)
        settings = Settings()
        settings.data_dir = base_dir

        bm25_db = base_dir / "bm25.db"
        lance_dir = base_dir / "lance"
        kuzu_dir = base_dir / "kuzu_db"

        lexical_store = BM25LexicalStore(db_path=bm25_db, settings=settings)

        mock_embedding = MagicMock()
        mock_embedding.embed_texts.side_effect = lambda texts, **kwargs: EmbeddingResponse(
            embeddings=[[0.05 * i, 0.1 * i, 0.15 * i, 0.2 * i] for i in range(1, len(texts) + 1)],
            model="mock-embed",
            provider="mock",
            dimension=4,
            latency_seconds=0.01,
            num_items=len(texts),
        )
        mock_embedding.embed_query.return_value = [0.05, 0.1, 0.15, 0.2]

        vector_store = LanceVectorStore(
            db_path=lance_dir, embedding_client=mock_embedding, settings=settings
        )
        graph_store = KuzuGraphStore(db_path=kuzu_dir, settings=settings)

        engine = GraphEngine(
            settings=settings,
            embedding_client=mock_embedding,
            lexical_store=lexical_store,
            vector_store=vector_store,
            graph_store=graph_store,
        )

        # Create mock repository ingest result
        chunk1 = SymbolChunk(
            repo_id="my_service",
            file_path="app/api.py",
            symbol_name="login_endpoint",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=10,
            end_line=22,
            signature="async def login_endpoint(creds: LoginRequest) -> Token",
            docstring="Authenticates user with username and password.",
            code_content="@router.post('/login')\nasync def login_endpoint(creds: LoginRequest):\n    return verify_credentials(creds.user, creds.pwd)",
            imports=["verify_credentials"],
            calls=["verify_credentials"],
            metadata={"decorators": ["@router.post('/login')"]},
        )

        chunk2 = SymbolChunk(
            repo_id="my_service",
            file_path="app/auth.py",
            symbol_name="verify_credentials",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=1,
            end_line=15,
            signature="def verify_credentials(user: str, pwd: str) -> bool",
            docstring="Validates password against user record in database.",
            code_content="def verify_credentials(user: str, pwd: str):\n    db.execute('SELECT FROM users WHERE name = :user')\n    return True",
            imports=["db"],
            calls=["db.execute"],
        )

        chunk3 = SymbolChunk(
            repo_id="my_service",
            file_path="db/schema.sql",
            symbol_name="users",
            symbol_type=SymbolType.SQL_TABLE,
            language=Language.SQL,
            start_line=1,
            end_line=5,
            code_content="CREATE TABLE users (id INT PRIMARY KEY, name TEXT);",
        )

        file1 = FileIngestResult(
            file_path="app/api.py",
            language=Language.PYTHON,
            symbols=[chunk1],
            total_lines=25,
            size_bytes=600,
        )
        file2 = FileIngestResult(
            file_path="app/auth.py",
            language=Language.PYTHON,
            symbols=[chunk2],
            total_lines=20,
            size_bytes=500,
        )
        file3 = FileIngestResult(
            file_path="db/schema.sql",
            language=Language.SQL,
            symbols=[chunk3],
            total_lines=10,
            size_bytes=200,
        )

        ingest_result = RepositoryIngestResult(
            repo_id="my_service",
            root_path=str(base_dir),
            total_files_scanned=3,
            total_files_parsed=3,
            total_symbols=3,
            files=[file1, file2, file3],
        )

        # Index repository
        summary = engine.index_repository(ingest_result, skip_embeddings=False)
        assert summary["symbols_indexed_bm25"] == 3
        assert summary["symbols_indexed_vector"] == 3
        assert summary["graph_nodes_inserted"] >= 3

        # 1. Lexical BM25 Search
        lex_results = engine.search_lexical("login_endpoint", repo_id="my_service")
        assert len(lex_results) >= 1
        assert lex_results[0].symbol_chunk.symbol_name == "login_endpoint"

        # 2. Vector Semantic Search
        vec_results = engine.search_vector("authenticate credentials", repo_id="my_service")
        assert len(vec_results) >= 1

        # 3. Route Mappings
        routes = engine.get_route_mappings(repo_id="my_service")
        assert len(routes) == 1
        assert routes[0].http_method == "POST"
        assert routes[0].route_path == "/login"
        assert routes[0].handler_name == "login_endpoint"

        # 4. Call Hierarchy
        tree = engine.trace_call_hierarchy("login_endpoint", repo_id="my_service", direction="downstream")
        assert tree is not None
        assert tree.symbol_name == "login_endpoint"
        assert len(tree.callees) == 1
        assert tree.callees[0].symbol_name == "verify_credentials"

        # 5. Repository Statistics
        stats = engine.get_repository_stats("my_service")
        assert stats["lexical_symbols_count"] == 3
        assert stats["vector_embeddings_count"] == 3
        assert stats["routes_count"] == 1
        assert stats["tables_count"] == 1
        assert stats["functions_count"] == 2

        # 6. Clear repository
        engine.clear_repository("my_service")
        cleared_stats = engine.get_repository_stats("my_service")
        assert cleared_stats["lexical_symbols_count"] == 0

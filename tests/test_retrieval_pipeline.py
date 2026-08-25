"""
Integration test for Hybrid Multi-Stage Retrieval Engine (Phase 4).
"""

from unittest.mock import MagicMock
import pytest

from codetracex.config.settings import Settings
from codetracex.graph.bm25_store import BM25LexicalStore
from codetracex.graph.graph_engine import GraphEngine
from codetracex.graph.kuzu_graph import KuzuGraphStore
from codetracex.graph.vector_store import LanceVectorStore
from codetracex.ingestion.schema import FileIngestResult, Language, RepositoryIngestResult, SymbolChunk, SymbolType
from codetracex.retrieval.retriever import HybridRetriever
from codetracex.retrieval.schema import QueryIntentType


@pytest.fixture
def mock_embedding_client():
    client = MagicMock()
    # Return 768-dim mock embeddings
    client.embed_texts.return_value = MagicMock(embeddings=[[0.01 * (i + 1)] * 768 for i in range(10)])
    client.embed_query.return_value = [0.05] * 768
    return client


@pytest.fixture
def populated_graph_engine(tmp_path, mock_embedding_client):
    settings = Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache")
    lex_store = BM25LexicalStore(db_path=tmp_path / "test_bm25.db", settings=settings)
    vec_store = LanceVectorStore(
        db_path=tmp_path / "lancedb",
        embedding_client=mock_embedding_client,
        settings=settings,
    )
    graph_store = KuzuGraphStore(db_path=tmp_path / "kuzu", settings=settings)

    engine = GraphEngine(
        settings=settings,
        embedding_client=mock_embedding_client,
        lexical_store=lex_store,
        vector_store=vec_store,
        graph_store=graph_store,
    )

    # Ingest a sample FastAPI backend structure
    symbols = [
        SymbolChunk(
            repo_id="fastapi_app",
            file_path="app/auth.py",
            symbol_name="hash_password",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=10,
            end_line=18,
            signature="def hash_password(password: str) -> str",
            docstring="Hashes raw password using bcrypt with salt rounds.",
            code_content="def hash_password(password: str) -> str:\n    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()",
            imports=["bcrypt"],
            calls=[],
        ),
        SymbolChunk(
            repo_id="fastapi_app",
            file_path="app/services/user_service.py",
            symbol_name="create_user",
            symbol_type=SymbolType.ASYNC_FUNCTION,
            language=Language.PYTHON,
            start_line=25,
            end_line=45,
            signature="async def create_user(db: AsyncSession, payload: UserCreate) -> User",
            docstring="Creates a new user record and hashes their password.",
            code_content="async def create_user(db: AsyncSession, payload: UserCreate) -> User:\n    hashed = hash_password(payload.password)\n    user = User(email=payload.email, pw=hashed)\n    db.add(user)\n    return user",
            imports=["hash_password", "User"],
            calls=["hash_password"],
        ),
        SymbolChunk(
            repo_id="fastapi_app",
            file_path="app/routers/user_router.py",
            symbol_name="register_user",
            symbol_type=SymbolType.API_ENDPOINT,
            language=Language.PYTHON,
            start_line=50,
            end_line=65,
            signature="@router.post('/api/v1/users') async def register_user(payload: UserCreate)",
            docstring="API endpoint to register new user.",
            code_content="@router.post('/api/v1/users')\nasync def register_user(payload: UserCreate):\n    return await create_user(db, payload)",
            imports=["create_user"],
            calls=["create_user"],
            metadata={"http_method": "POST", "route_path": "/api/v1/users"},
        ),
    ]

    file1 = FileIngestResult(file_path="app/auth.py", language=Language.PYTHON, symbols=[symbols[0]], total_lines=20)
    file2 = FileIngestResult(file_path="app/services/user_service.py", language=Language.PYTHON, symbols=[symbols[1]], total_lines=50)
    file3 = FileIngestResult(file_path="app/routers/user_router.py", language=Language.PYTHON, symbols=[symbols[2]], total_lines=70)

    ingest_res = RepositoryIngestResult(
        repo_id="fastapi_app",
        root_path=str(tmp_path),
        total_files_scanned=3,
        total_files_parsed=3,
        total_symbols=3,
        files=[file1, file2, file3],
    )

    engine.index_repository(ingest_res, skip_embeddings=False)
    return engine


def test_e2e_symbol_lookup(populated_graph_engine):
    retriever = HybridRetriever(graph_engine=populated_graph_engine)

    result = retriever.retrieve(query="hash_password()", repo_id="fastapi_app", top_k=3)

    assert result.intent.intent_type == QueryIntentType.SYMBOL_LOOKUP
    assert len(result.candidates) >= 1
    assert result.candidates[0].symbol_chunk.symbol_name == "hash_password"
    assert "app/auth.py:L10-L18" in result.packed_context.formatted_context
    assert len(result.packed_context.citations) >= 1
    assert result.total_latency_seconds > 0.0


def test_e2e_semantic_search_with_graph_expansion(populated_graph_engine):
    retriever = HybridRetriever(graph_engine=populated_graph_engine)

    result = retriever.retrieve(
        query="where is password hashing and user registration handled?",
        repo_id="fastapi_app",
        top_k=5,
        enable_graph_expansion=True,
    )

    assert result.intent.intent_type == QueryIntentType.SEMANTIC_SEARCH
    candidate_names = [c.symbol_chunk.symbol_name for c in result.candidates]
    assert "hash_password" in candidate_names or "create_user" in candidate_names
    assert len(result.packed_context.citations) >= 1
    assert result.packed_context.total_lines > 0


def test_e2e_flow_trace(populated_graph_engine):
    retriever = HybridRetriever(graph_engine=populated_graph_engine)

    result = retriever.retrieve(query="trace POST /api/v1/users", repo_id="fastapi_app", top_k=5)

    assert result.intent.intent_type == QueryIntentType.FLOW_TRACE
    assert len(result.candidates) >= 1

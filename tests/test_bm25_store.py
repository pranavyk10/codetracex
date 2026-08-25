"""
Tests for SQLite FTS5 BM25 Lexical Store and CodeTokenizer (Phase 3).
"""

import tempfile
from pathlib import Path
import pytest

from codetracex.graph.bm25_store import BM25LexicalStore, CodeTokenizer
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


def test_code_tokenizer_splitting():
    """Verify code identifier splitting into subwords and lowercase tokens."""
    tokens = CodeTokenizer.split_identifier("getUserById")
    assert "getuserbyid" in tokens
    assert "get" in tokens
    assert "user" in tokens
    assert "by" in tokens
    assert "id" in tokens

    snake_tokens = CodeTokenizer.split_identifier("create_user_table")
    assert "create" in snake_tokens
    assert "user" in snake_tokens
    assert "table" in snake_tokens

    path_tokens = CodeTokenizer.split_identifier("codetracex/core/hardware.py")
    assert "codetracex" in path_tokens
    assert "core" in path_tokens
    assert "hardware" in path_tokens
    assert "py" in path_tokens


def test_bm25_store_index_and_search():
    """Verify SQLite FTS5 BM25 store indexing and relevance ranking."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_bm25.db"
        store = BM25LexicalStore(db_path=db_path)

        chunk1 = SymbolChunk(
            repo_id="test_repo",
            file_path="app/services/user_service.py",
            symbol_name="create_user",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=10,
            end_line=25,
            signature="def create_user(payload: dict) -> dict",
            docstring="Creates a new user record in the database and hashes password.",
            code_content="def create_user(payload: dict):\n    hashed = hash_password(payload['pwd'])\n    return db.save(hashed)",
            imports=["hash_password", "db"],
            calls=["hash_password", "db.save"],
        )

        chunk2 = SymbolChunk(
            repo_id="test_repo",
            file_path="app/auth/security.py",
            symbol_name="hash_password",
            symbol_type=SymbolType.FUNCTION,
            language=Language.PYTHON,
            start_line=5,
            end_line=15,
            signature="def hash_password(password: str) -> str",
            docstring="Computes bcrypt hash of plaintext password.",
            code_content="def hash_password(password: str) -> str:\n    return bcrypt.hash(password)",
            imports=["bcrypt"],
            calls=["bcrypt.hash"],
        )

        indexed = store.index_symbols([chunk1, chunk2])
        assert indexed == 2
        assert store.count("test_repo") == 2

        # 1. Exact symbol search
        hits = store.search("create_user", repo_id="test_repo")
        assert len(hits) >= 1
        assert hits[0].symbol_chunk.symbol_name == "create_user"
        assert hits[0].bm25_score > 0.5

        # 2. Semantic keyword search in docstring
        doc_hits = store.search("bcrypt hash", repo_id="test_repo")
        assert len(doc_hits) >= 1
        assert doc_hits[0].symbol_chunk.symbol_name == "hash_password"

        # 3. Lookup by exact name
        by_name = store.get_by_symbol_name("hash_password", repo_id="test_repo")
        assert len(by_name) == 1
        assert by_name[0].file_path == "app/auth/security.py"

        # 4. Lookup by file
        file_syms = store.get_file_symbols("app/services/user_service.py", repo_id="test_repo")
        assert len(file_syms) == 1
        assert file_syms[0].symbol_name == "create_user"

        # 5. Clear repository
        store.clear_repo("test_repo")
        assert store.count("test_repo") == 0

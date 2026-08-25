"""
Tests for Static Call Graph & Route Resolver (Phase 3).
"""

from datetime import datetime
import pytest

from codetracex.graph.resolver import GraphResolver
from codetracex.graph.schema import GraphNodeType, GraphRelationType
from codetracex.ingestion.schema import (
    FileIngestResult,
    GitCommitInfo,
    Language,
    SymbolChunk,
    SymbolType,
)


def test_resolver_build_graph():
    """Verify static resolution of calls, routes, tables, tests, and commits."""
    resolver = GraphResolver(repo_id="test_repo")

    # Symbols:
    # 1. API Route Handler in routes.py
    chunk_route = SymbolChunk(
        repo_id="test_repo",
        file_path="app/routes.py",
        symbol_name="create_user_endpoint",
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=15,
        end_line=25,
        signature="async def create_user_endpoint(payload: UserCreate) -> UserResponse",
        docstring="Endpoint for user registration.",
        code_content="@router.post('/users')\nasync def create_user_endpoint(payload: UserCreate):\n    return await user_service.create_user(payload)",
        imports=["user_service"],
        calls=["user_service.create_user"],
        metadata={"decorators": ["@router.post('/users')"]},
    )

    # 2. Service Function in user_service.py
    chunk_service = SymbolChunk(
        repo_id="test_repo",
        file_path="app/services/user_service.py",
        symbol_name="create_user",
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=20,
        end_line=35,
        signature="async def create_user(payload: dict) -> dict",
        docstring="Creates user and hashes password.",
        code_content="async def create_user(payload: dict):\n    hashed = hash_password(payload['password'])\n    db.execute('INSERT INTO users VALUES (...)')\n    return {'status': 'ok'}",
        imports=["hash_password"],
        calls=["hash_password"],
    )

    # 3. Security Utility in security.py
    chunk_hash = SymbolChunk(
        repo_id="test_repo",
        file_path="app/core/security.py",
        symbol_name="hash_password",
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=5,
        end_line=12,
        signature="def hash_password(pwd: str) -> str",
        code_content="def hash_password(pwd: str):\n    return bcrypt.hash(pwd)",
        imports=["bcrypt"],
        calls=["bcrypt.hash"],
    )

    # 4. SQL Table in schema.sql
    chunk_table = SymbolChunk(
        repo_id="test_repo",
        file_path="db/schema.sql",
        symbol_name="users",
        symbol_type=SymbolType.SQL_TABLE,
        language=Language.SQL,
        start_line=1,
        end_line=10,
        code_content="CREATE TABLE users (id SERIAL PRIMARY KEY, username VARCHAR(50));",
        metadata={"schema": "public"},
    )

    # 5. Unit Test in test_users.py
    chunk_test = SymbolChunk(
        repo_id="test_repo",
        file_path="tests/test_users.py",
        symbol_name="test_create_user",
        symbol_type=SymbolType.FUNCTION,
        language=Language.PYTHON,
        start_line=10,
        end_line=20,
        code_content="def test_create_user():\n    res = create_user({'username': 'alice'})\n    assert res['status'] == 'ok'",
        imports=["create_user"],
        calls=["create_user"],
    )

    symbols = [chunk_route, chunk_service, chunk_hash, chunk_table, chunk_test]

    commits = [
        GitCommitInfo(
            commit_sha="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            short_sha="a1b2c3d",
            author_name="Alice Dev",
            author_email="alice@example.com",
            authored_datetime=datetime.now(),
            message="Add user registration endpoint",
            files_changed=["app/routes.py", "app/services/user_service.py"],
        )
    ]

    nodes, edges = resolver.build_graph(symbols=symbols, commits=commits)

    # Node validation
    node_types = {n.node_type for n in nodes}
    assert GraphNodeType.FILE in node_types
    assert GraphNodeType.FUNCTION in node_types
    assert GraphNodeType.API_ENDPOINT in node_types
    assert GraphNodeType.DATABASE_TABLE in node_types
    assert GraphNodeType.COMMIT in node_types

    # Find the APIEndpoint node
    endpoint_node = next(n for n in nodes if n.node_type == GraphNodeType.API_ENDPOINT)
    assert endpoint_node.properties["http_method"] == "POST"
    assert endpoint_node.properties["route_path"] == "/users"

    # Edge validation
    edge_rels = {e.relation_type for e in edges}
    assert GraphRelationType.EXPOSES_ROUTE in edge_rels
    assert GraphRelationType.CALLS in edge_rels
    assert GraphRelationType.MODIFIES_TABLE in edge_rels
    assert GraphRelationType.TESTED_BY in edge_rels
    assert GraphRelationType.COMMITTED_IN in edge_rels
    assert GraphRelationType.DEFINES in edge_rels

    # Check CALLS edge from route -> service and service -> hash
    calls_edges = [e for e in edges if e.relation_type == GraphRelationType.CALLS]
    assert len(calls_edges) >= 2

    # Check MODIFIES_TABLE edge to users table
    mod_edges = [e for e in edges if e.relation_type == GraphRelationType.MODIFIES_TABLE]
    assert len(mod_edges) == 1
    assert mod_edges[0].properties.get("operation") == "INSERT"

    # Check TESTED_BY edge linking create_user to test_create_user
    test_edges = [e for e in edges if e.relation_type == GraphRelationType.TESTED_BY]
    assert len(test_edges) == 1

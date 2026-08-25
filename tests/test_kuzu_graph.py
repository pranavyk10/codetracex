"""
Tests for KùzuDB Relational Knowledge Graph Engine (Phase 3).
"""

import tempfile
from pathlib import Path
import pytest

from codetracex.graph.kuzu_graph import KuzuGraphStore
from codetracex.graph.schema import (
    GraphEdge,
    GraphNode,
    GraphNodeType,
    GraphRelationType,
)


def test_kuzu_graph_store_crud_and_traversal():
    """Verify KùzuDB graph population, Cypher queries, and call hierarchy traversal."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_kuzu"
        store = KuzuGraphStore(db_path=db_path)

        # 1. Create Nodes
        file_node = GraphNode(
            id="repo:file:app.py",
            repo_id="test_repo",
            node_type=GraphNodeType.FILE,
            name="app.py",
            file_path="app.py",
            properties={"language": "python", "total_lines": 50, "size_bytes": 1200},
        )

        fn_route = GraphNode(
            id="repo:fn:app.py:handle_register:10",
            repo_id="test_repo",
            node_type=GraphNodeType.FUNCTION,
            name="handle_register",
            file_path="app.py",
            start_line=10,
            end_line=20,
            properties={"qualified_name": "handle_register", "signature": "def handle_register()", "is_async": True},
        )

        fn_service = GraphNode(
            id="repo:fn:services.py:create_user:1",
            repo_id="test_repo",
            node_type=GraphNodeType.FUNCTION,
            name="create_user",
            file_path="services.py",
            start_line=1,
            end_line=15,
            properties={"qualified_name": "create_user", "signature": "def create_user()", "is_async": False},
        )

        fn_hash = GraphNode(
            id="repo:fn:security.py:hash_password:1",
            repo_id="test_repo",
            node_type=GraphNodeType.FUNCTION,
            name="hash_password",
            file_path="security.py",
            start_line=1,
            end_line=8,
            properties={"qualified_name": "hash_password", "signature": "def hash_password()", "is_async": False},
        )

        ep_node = GraphNode(
            id="repo:ep:POST:/api/v1/register",
            repo_id="test_repo",
            node_type=GraphNodeType.API_ENDPOINT,
            name="POST /api/v1/register",
            file_path="app.py",
            start_line=9,
            properties={"http_method": "POST", "route_path": "/api/v1/register", "handler_name": "handle_register"},
        )

        tbl_node = GraphNode(
            id="repo:tbl:users",
            repo_id="test_repo",
            node_type=GraphNodeType.DATABASE_TABLE,
            name="users",
            file_path="schema.sql",
            start_line=1,
            properties={"table_name": "users", "schema_name": "public"},
        )

        nodes_inserted = store.populate_nodes([file_node, fn_route, fn_service, fn_hash, ep_node, tbl_node])
        assert nodes_inserted == 6

        # 2. Create Edges
        edges = [
            # Endpoint exposes handler
            GraphEdge(
                source_id="repo:ep:POST:/api/v1/register",
                target_id="repo:fn:app.py:handle_register:10",
                relation_type=GraphRelationType.EXPOSES_ROUTE,
            ),
            # Handler calls service
            GraphEdge(
                source_id="repo:fn:app.py:handle_register:10",
                target_id="repo:fn:services.py:create_user:1",
                relation_type=GraphRelationType.CALLS,
                properties={"call_site_line": 15},
            ),
            # Service calls hash_password
            GraphEdge(
                source_id="repo:fn:services.py:create_user:1",
                target_id="repo:fn:security.py:hash_password:1",
                relation_type=GraphRelationType.CALLS,
                properties={"call_site_line": 5},
            ),
            # Service modifies users table
            GraphEdge(
                source_id="repo:fn:services.py:create_user:1",
                target_id="repo:tbl:users",
                relation_type=GraphRelationType.MODIFIES_TABLE,
                properties={"operation": "INSERT"},
            ),
        ]
        edges_inserted = store.populate_edges(edges)
        assert edges_inserted == 4

        # 3. Call Hierarchy Traversal (Downstream from handle_register)
        hierarchy = store.get_call_hierarchy("handle_register", repo_id="test_repo", direction="downstream", max_depth=3)
        assert hierarchy is not None
        assert hierarchy.symbol_name == "handle_register"
        assert len(hierarchy.callees) == 1
        assert hierarchy.callees[0].symbol_name == "create_user"
        assert len(hierarchy.callees[0].callees) == 1
        assert hierarchy.callees[0].callees[0].symbol_name == "hash_password"

        # 4. Call Hierarchy Traversal (Upstream from hash_password)
        upstream = store.get_call_hierarchy("hash_password", repo_id="test_repo", direction="upstream", max_depth=3)
        assert upstream is not None
        assert len(upstream.callers) == 1
        assert upstream.callers[0].symbol_name == "create_user"

        # 5. Route Mappings Query
        routes = store.get_route_mappings(repo_id="test_repo")
        assert len(routes) == 1
        assert routes[0].http_method == "POST"
        assert routes[0].route_path == "/api/v1/register"
        assert "create_user" in routes[0].downstream_calls

        # 6. Table Modifiers Query
        impacts = store.get_table_modifiers(table_name="users", repo_id="test_repo")
        assert len(impacts) == 1
        assert impacts[0].table_name == "users"
        assert len(impacts[0].modifying_functions) == 1
        assert impacts[0].modifying_functions[0]["name"] == "create_user"

        # 7. Graph Statistics
        stats = store.get_graph_stats("test_repo")
        assert stats.total_nodes == 6
        assert stats.total_edges == 4
        assert stats.total_functions == 3
        assert stats.total_routes == 1
        assert stats.total_tables == 1

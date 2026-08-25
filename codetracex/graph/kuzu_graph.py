"""
CodeTraceX - KùzuDB Relational Knowledge Graph Engine
Embedded C++ Graph Database storing AST symbol hierarchies, call graphs, routes, and DB relationships.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import kuzu

from codetracex.config.settings import Settings, get_settings
from codetracex.core.exceptions import GraphError
from codetracex.core.logger import logger
from codetracex.graph.schema import (
    CallHierarchyItem,
    GraphEdge,
    GraphNode,
    GraphNodeType,
    GraphRelationType,
    GraphStats,
    RouteMapping,
    TableImpactResult,
)


class KuzuGraphStore:
    """
    Embedded Graph Database powered by KùzuDB with Cypher query interface.
    Manages structural code entities, call-chains, API routes, and schema modifications.
    """

    _shared_databases: Dict[str, kuzu.Database] = {}
    _db_lock: threading.Lock = threading.Lock()

    def __init__(self, db_path: Optional[Path | str] = None, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = self.settings.kuzu_dir / "codetracex_kuzu"

        # Kùzu creates its own database directory
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = None
        self._conn = None
        self._init_db()

    @property
    def conn(self) -> kuzu.Connection:
        """Get or initialize Kùzu connection."""
        if self._conn is None:
            db_key = str(self.db_path.resolve())
            with self._db_lock:
                if db_key not in self._shared_databases:
                    self._shared_databases[db_key] = kuzu.Database(db_key)
                self._db = self._shared_databases[db_key]
            self._conn = kuzu.Connection(self._db)
        return self._conn

    def _init_db(self) -> None:
        """Initialize all Node and Rel tables idempotently."""
        node_tables = [
            "CREATE NODE TABLE File(id STRING, repo_id STRING, file_path STRING, language STRING, total_lines INT64, size_bytes INT64, PRIMARY KEY(id));",
            "CREATE NODE TABLE Module(id STRING, repo_id STRING, name STRING, file_path STRING, PRIMARY KEY(id));",
            "CREATE NODE TABLE Class(id STRING, repo_id STRING, name STRING, qualified_name STRING, file_path STRING, start_line INT64, end_line INT64, docstring STRING, PRIMARY KEY(id));",
            "CREATE NODE TABLE Function(id STRING, repo_id STRING, name STRING, qualified_name STRING, file_path STRING, start_line INT64, end_line INT64, signature STRING, docstring STRING, is_async BOOLEAN, PRIMARY KEY(id));",
            "CREATE NODE TABLE APIEndpoint(id STRING, repo_id STRING, http_method STRING, route_path STRING, handler_name STRING, file_path STRING, start_line INT64, PRIMARY KEY(id));",
            "CREATE NODE TABLE DatabaseTable(id STRING, repo_id STRING, table_name STRING, schema_name STRING, file_path STRING, start_line INT64, PRIMARY KEY(id));",
            "CREATE NODE TABLE Commit(id STRING, repo_id STRING, commit_sha STRING, short_sha STRING, author_name STRING, author_email STRING, message STRING, authored_timestamp STRING, PRIMARY KEY(id));",
        ]

        rel_tables = [
            "CREATE REL TABLE DEFINES(FROM File TO Class, FROM File TO Function, FROM File TO Module, FROM File TO APIEndpoint, FROM File TO DatabaseTable, FROM Class TO Function);",
            "CREATE REL TABLE CALLS(FROM Function TO Function, call_site_line INT64);",
            "CREATE REL TABLE IMPORTS(FROM File TO Module, FROM File TO File, FROM File TO Class, FROM File TO Function);",
            "CREATE REL TABLE INHERITS(FROM Class TO Class);",
            "CREATE REL TABLE EXPOSES_ROUTE(FROM APIEndpoint TO Function);",
            "CREATE REL TABLE MODIFIES_TABLE(FROM Function TO DatabaseTable, operation STRING);",
            "CREATE REL TABLE TESTED_BY(FROM Function TO Function, FROM Class TO Function);",
            "CREATE REL TABLE COMMITTED_IN(FROM File TO Commit);",
        ]

        conn = self.conn
        for stmt in node_tables + rel_tables:
            try:
                conn.execute(stmt)
            except Exception as e:
                # Table already exists or initialized
                logger.debug(f"Kùzu schema statement notice: {e}")

    def execute_query(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[List[Any]]:
        """Execute arbitrary Cypher query and return rows as list of lists."""
        try:
            res = self.conn.execute(cypher)
            rows = []
            while res.has_next():
                rows.append(res.get_next())
            return rows
        except Exception as e:
            logger.error(f"Cypher query execution error: {e}\nQuery: {cypher}")
            raise GraphError(f"Cypher error: {e}") from e

    def _sanitize(self, val: Any) -> str:
        """Sanitize string values for Cypher literals."""
        if val is None:
            return ""
        s = str(val)
        return s.replace("\\", "\\\\").replace("'", "\\'").replace('"', '\\"').replace("\n", " ").replace("\r", "")

    def populate_nodes(self, nodes: List[GraphNode]) -> int:
        """Batch insert graph nodes."""
        if not nodes:
            return 0

        inserted = 0
        conn = self.conn
        for n in nodes:
            try:
                if n.node_type == GraphNodeType.FILE:
                    cypher = (
                        f"CREATE (:File {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"file_path: '{self._sanitize(n.file_path)}', language: '{self._sanitize(n.properties.get('language', 'unknown'))}', "
                        f"total_lines: {n.properties.get('total_lines', 0)}, size_bytes: {n.properties.get('size_bytes', 0)}}})"
                    )
                elif n.node_type == GraphNodeType.MODULE:
                    cypher = (
                        f"CREATE (:Module {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"name: '{self._sanitize(n.name)}', file_path: '{self._sanitize(n.file_path)}'}})"
                    )
                elif n.node_type == GraphNodeType.CLASS:
                    cypher = (
                        f"CREATE (:Class {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"name: '{self._sanitize(n.name)}', qualified_name: '{self._sanitize(n.properties.get('qualified_name', n.name))}', "
                        f"file_path: '{self._sanitize(n.file_path)}', start_line: {n.start_line or 0}, "
                        f"end_line: {n.end_line or 0}, docstring: '{self._sanitize(n.properties.get('docstring', ''))}'}})"
                    )
                elif n.node_type == GraphNodeType.FUNCTION:
                    is_async = "true" if n.properties.get("is_async", False) else "false"
                    cypher = (
                        f"CREATE (:Function {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"name: '{self._sanitize(n.name)}', qualified_name: '{self._sanitize(n.properties.get('qualified_name', n.name))}', "
                        f"file_path: '{self._sanitize(n.file_path)}', start_line: {n.start_line or 0}, "
                        f"end_line: {n.end_line or 0}, signature: '{self._sanitize(n.properties.get('signature', ''))}', "
        
                        f"docstring: '{self._sanitize(n.properties.get('docstring', ''))}', is_async: {is_async}}})"
                    )
                elif n.node_type == GraphNodeType.API_ENDPOINT:
                    cypher = (
                        f"CREATE (:APIEndpoint {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"http_method: '{self._sanitize(n.properties.get('http_method', 'GET'))}', "
                        f"route_path: '{self._sanitize(n.properties.get('route_path', '/'))}', "
                        f"handler_name: '{self._sanitize(n.properties.get('handler_name', n.name))}', "
                        f"file_path: '{self._sanitize(n.file_path)}', start_line: {n.start_line or 0}}})"
                    )
                elif n.node_type == GraphNodeType.DATABASE_TABLE:
                    cypher = (
                        f"CREATE (:DatabaseTable {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"table_name: '{self._sanitize(n.properties.get('table_name', n.name))}', "
                        f"schema_name: '{self._sanitize(n.properties.get('schema_name', 'public'))}', "
                        f"file_path: '{self._sanitize(n.file_path)}', start_line: {n.start_line or 0}}})"
                    )
                elif n.node_type == GraphNodeType.COMMIT:
                    cypher = (
                        f"CREATE (:Commit {{id: '{self._sanitize(n.id)}', repo_id: '{self._sanitize(n.repo_id)}', "
                        f"commit_sha: '{self._sanitize(n.properties.get('commit_sha', ''))}', "
                        f"short_sha: '{self._sanitize(n.properties.get('short_sha', ''))}', "
                        f"author_name: '{self._sanitize(n.properties.get('author_name', ''))}', "
                        f"author_email: '{self._sanitize(n.properties.get('author_email', ''))}', "
                        f"message: '{self._sanitize(n.properties.get('message', ''))}', "
                        f"authored_timestamp: '{self._sanitize(n.properties.get('authored_timestamp', ''))}'}})"
                    )
                else:
                    continue

                conn.execute(cypher)
                inserted += 1
            except Exception as e:
                logger.debug(f"Failed to insert node '{n.id}': {e}")

        return inserted

    def populate_edges(self, edges: List[GraphEdge]) -> int:
        """Batch insert graph relationships."""
        if not edges:
            return 0

        inserted = 0
        conn = self.conn

        for e in edges:
            src = self._sanitize(e.source_id)
            tgt = self._sanitize(e.target_id)
            rel = e.relation_type

            try:
                if rel == GraphRelationType.CALLS:
                    line = e.properties.get("call_site_line", 0)
                    cypher = (
                        f"MATCH (a:Function {{id: '{src}'}}), (b:Function {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:CALLS {{call_site_line: {line}}}]->(b)"
                    )
                elif rel == GraphRelationType.EXPOSES_ROUTE:
                    cypher = (
                        f"MATCH (a:APIEndpoint {{id: '{src}'}}), (b:Function {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:EXPOSES_ROUTE]->(b)"
                    )
                elif rel == GraphRelationType.MODIFIES_TABLE:
                    op = self._sanitize(e.properties.get("operation", "WRITE"))
                    cypher = (
                        f"MATCH (a:Function {{id: '{src}'}}), (b:DatabaseTable {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:MODIFIES_TABLE {{operation: '{op}'}}]->(b)"
                    )
                elif rel == GraphRelationType.INHERITS:
                    cypher = (
                        f"MATCH (a:Class {{id: '{src}'}}), (b:Class {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:INHERITS]->(b)"
                    )
                elif rel == GraphRelationType.TESTED_BY:
                    cypher = (
                        f"MATCH (a:Function {{id: '{src}'}}), (b:Function {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:TESTED_BY]->(b)"
                    )
                elif rel == GraphRelationType.COMMITTED_IN:
                    cypher = (
                        f"MATCH (a:File {{id: '{src}'}}), (b:Commit {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:COMMITTED_IN]->(b)"
                    )
                elif rel == GraphRelationType.DEFINES:
                    # Match source File/Class to target Class/Function/Endpoint/Table
                    src_type = e.properties.get("source_type", "File")
                    tgt_type = e.properties.get("target_type", "Function")
                    cypher = (
                        f"MATCH (a:{src_type} {{id: '{src}'}}), (b:{tgt_type} {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:DEFINES]->(b)"
                    )
                elif rel == GraphRelationType.IMPORTS:
                    src_type = e.properties.get("source_type", "File")
                    tgt_type = e.properties.get("target_type", "Module")
                    cypher = (
                        f"MATCH (a:{src_type} {{id: '{src}'}}), (b:{tgt_type} {{id: '{tgt}'}}) "
                        f"CREATE (a)-[:IMPORTS]->(b)"
                    )
                else:
                    continue

                conn.execute(cypher)
                inserted += 1
            except Exception as ex:
                logger.debug(f"Failed to create edge {src}-[:{rel}]->{tgt}: {ex}")

        return inserted

    def get_call_hierarchy(
        self,
        symbol_name: str,
        repo_id: Optional[str] = None,
        direction: str = "both",
        max_depth: int = 3,
    ) -> Optional[CallHierarchyItem]:
        """
        Build call hierarchy tree for a given function (callees downstream, callers upstream).
        """
        sanitized_name = self._sanitize(symbol_name)
        match_clause = f"(f:Function) WHERE (f.name = '{sanitized_name}' OR f.qualified_name = '{sanitized_name}')"
        if repo_id:
            match_clause += f" AND f.repo_id = '{self._sanitize(repo_id)}'"

        root_rows = self.execute_query(f"MATCH {match_clause} RETURN f.id, f.name, f.qualified_name, f.file_path, f.start_line, f.end_line LIMIT 1")
        if not root_rows:
            return None

        r = root_rows[0]
        root_item = CallHierarchyItem(
            symbol_id=r[0],
            symbol_name=r[1],
            qualified_name=r[2],
            file_path=r[3],
            start_line=r[4],
            end_line=r[5],
            depth=0,
        )

        visited: Set[str] = {root_item.symbol_id}

        # Downstream Callees
        if direction in ("downstream", "both"):
            self._expand_callees(root_item, visited, current_depth=1, max_depth=max_depth)

        # Upstream Callers
        if direction in ("upstream", "both"):
            visited_callers: Set[str] = {root_item.symbol_id}
            self._expand_callers(root_item, visited_callers, current_depth=1, max_depth=max_depth)

        return root_item

    def _expand_callees(self, parent: CallHierarchyItem, visited: Set[str], current_depth: int, max_depth: int):
        if current_depth > max_depth:
            return

        query = (
            f"MATCH (a:Function {{id: '{self._sanitize(parent.symbol_id)}'}})-[r:CALLS]->(b:Function) "
            f"RETURN b.id, b.name, b.qualified_name, b.file_path, b.start_line, b.end_line, r.call_site_line"
        )
        try:
            rows = self.execute_query(query)
            for row in rows:
                child_id = row[0]
                child_item = CallHierarchyItem(
                    symbol_id=child_id,
                    symbol_name=row[1],
                    qualified_name=row[2],
                    file_path=row[3],
                    start_line=row[4],
                    end_line=row[5],
                    depth=current_depth,
                    call_line=row[6],
                )
                parent.callees.append(child_item)
                if child_id not in visited:
                    visited.add(child_id)
                    self._expand_callees(child_item, visited, current_depth + 1, max_depth)
        except Exception as e:
            logger.debug(f"Error expanding callees for {parent.symbol_id}: {e}")

    def _expand_callers(self, parent: CallHierarchyItem, visited: Set[str], current_depth: int, max_depth: int):
        if current_depth > max_depth:
            return

        query = (
            f"MATCH (a:Function)-[r:CALLS]->(b:Function {{id: '{self._sanitize(parent.symbol_id)}'}}) "
            f"RETURN a.id, a.name, a.qualified_name, a.file_path, a.start_line, a.end_line, r.call_site_line"
        )
        try:
            rows = self.execute_query(query)
            for row in rows:
                caller_id = row[0]
                caller_item = CallHierarchyItem(
                    symbol_id=caller_id,
                    symbol_name=row[1],
                    qualified_name=row[2],
                    file_path=row[3],
                    start_line=row[4],
                    end_line=row[5],
                    depth=current_depth,
                    call_line=row[6],
                )
                parent.callers.append(caller_item)
                if caller_id not in visited:
                    visited.add(caller_id)
                    self._expand_callers(caller_item, visited, current_depth + 1, max_depth)
        except Exception as e:
            logger.debug(f"Error expanding callers for {parent.symbol_id}: {e}")

    def get_route_mappings(
        self, repo_id: Optional[str] = None, route_path: Optional[str] = None
    ) -> List[RouteMapping]:
        """Retrieve all resolved API route endpoints and their handler call chains."""
        match_clause = "MATCH (e:APIEndpoint)-[:EXPOSES_ROUTE]->(f:Function)"
        where_clauses = []
        if repo_id:
            where_clauses.append(f"e.repo_id = '{self._sanitize(repo_id)}'")
        if route_path:
            where_clauses.append(f"e.route_path = '{self._sanitize(route_path)}'")

        if where_clauses:
            match_clause += " WHERE " + " AND ".join(where_clauses)

        query = (
            f"{match_clause} "
            "OPTIONAL MATCH (f)-[:CALLS*1..2]->(d:Function) "
            "OPTIONAL MATCH (f)-[:MODIFIES_TABLE]->(t:DatabaseTable) "
            "RETURN e.id, e.repo_id, e.http_method, e.route_path, e.handler_name, "
            "f.qualified_name, f.file_path, f.start_line, d.name, t.table_name"
        )

        try:
            rows = self.execute_query(query)
            routes_dict: Dict[str, RouteMapping] = {}

            for row in rows:
                eid = row[0]
                if eid not in routes_dict:
                    routes_dict[eid] = RouteMapping(
                        endpoint_id=eid,
                        repo_id=row[1],
                        http_method=row[2],
                        route_path=row[3],
                        handler_name=row[4],
                        handler_qualified_name=row[5] or row[4],
                        file_path=row[6],
                        start_line=row[7],
                        downstream_calls=[],
                        tables_modified=[],
                    )
                mapping = routes_dict[eid]
                downstream_func = row[8]
                table_name = row[9]
                if downstream_func and downstream_func not in mapping.downstream_calls:
                    mapping.downstream_calls.append(downstream_func)
                if table_name and table_name not in mapping.tables_modified:
                    mapping.tables_modified.append(table_name)

            return list(routes_dict.values())
        except Exception as e:
            logger.error(f"Failed to query route mappings: {e}")
            return []

    def get_table_modifiers(
        self, table_name: Optional[str] = None, repo_id: Optional[str] = None
    ) -> List[TableImpactResult]:
        """Find functions and API routes that modify database tables."""
        match_clause = "MATCH (f:Function)-[r:MODIFIES_TABLE]->(t:DatabaseTable)"
        where_clauses = []
        if repo_id:
            where_clauses.append(f"t.repo_id = '{self._sanitize(repo_id)}'")
        if table_name:
            where_clauses.append(f"t.table_name = '{self._sanitize(table_name)}'")

        if where_clauses:
            match_clause += " WHERE " + " AND ".join(where_clauses)

        query = (
            f"{match_clause} "
            "OPTIONAL MATCH (e:APIEndpoint)-[:EXPOSES_ROUTE]->(f) "
            "RETURN t.table_name, t.repo_id, t.file_path, t.start_line, "
            "f.id, f.name, f.qualified_name, f.file_path, f.start_line, r.operation, "
            "e.id, e.http_method, e.route_path"
        )

        try:
            rows = self.execute_query(query)
            table_dict: Dict[str, TableImpactResult] = {}

            for row in rows:
                t_name = row[0]
                t_repo = row[1]
                key = f"{t_repo}:{t_name}"

                if key not in table_dict:
                    table_dict[key] = TableImpactResult(
                        table_name=t_name,
                        repo_id=t_repo,
                        schema_file=row[2],
                        schema_line=row[3],
                        modifying_functions=[],
                        exposing_routes=[],
                    )

                impact = table_dict[key]
                func_info = {
                    "id": row[4],
                    "name": row[5],
                    "qualified_name": row[6],
                    "file_path": row[7],
                    "start_line": row[8],
                    "operation": row[9] or "WRITE",
                }
                if func_info not in impact.modifying_functions:
                    impact.modifying_functions.append(func_info)

                endpoint_id = row[10]
                if endpoint_id:
                    route = RouteMapping(
                        endpoint_id=endpoint_id,
                        repo_id=t_repo,
                        http_method=row[11],
                        route_path=row[12],
                        handler_name=row[5],
                        handler_qualified_name=row[6],
                        file_path=row[7],
                        start_line=row[8],
                        tables_modified=[t_name],
                    )
                    if not any(r.endpoint_id == endpoint_id for r in impact.exposing_routes):
                        impact.exposing_routes.append(route)

            return list(table_dict.values())
        except Exception as e:
            logger.error(f"Failed to query table impact for '{table_name}': {e}")
            return []

    def get_symbol_neighbors(self, symbol_id: str, hops: int = 1) -> Dict[str, Any]:
        """Retrieve 1-hop or 2-hop graph neighbors for a given symbol node."""
        sanitized_id = self._sanitize(symbol_id)
        out_query = (
            f"MATCH (a:Function {{id: '{sanitized_id}'}})-[r:CALLS]->(b:Function) "
            f"RETURN 'callee' as dir, b.id, b.name, b.qualified_name, b.file_path, b.start_line, b.end_line"
        )
        in_query = (
            f"MATCH (a:Function)-[r:CALLS]->(b:Function {{id: '{sanitized_id}'}}) "
            f"RETURN 'caller' as dir, a.id, a.name, a.qualified_name, a.file_path, a.start_line, a.end_line"
        )
        route_query = (
            f"MATCH (e:APIEndpoint)-[:EXPOSES_ROUTE]->(f:Function {{id: '{sanitized_id}'}}) "
            f"RETURN e.id, e.http_method, e.route_path"
        )
        table_query = (
            f"MATCH (f:Function {{id: '{sanitized_id}'}})-[r:MODIFIES_TABLE]->(t:DatabaseTable) "
            f"RETURN t.id, t.table_name, r.operation"
        )

        neighbors: Dict[str, Any] = {
            "symbol_id": symbol_id,
            "callees": [],
            "callers": [],
            "routes": [],
            "tables": [],
        }

        try:
            for row in self.execute_query(out_query):
                neighbors["callees"].append({"id": row[1], "name": row[2], "qualified_name": row[3], "file_path": row[4], "start_line": row[5], "end_line": row[6]})
            for row in self.execute_query(in_query):
                neighbors["callers"].append({"id": row[1], "name": row[2], "qualified_name": row[3], "file_path": row[4], "start_line": row[5], "end_line": row[6]})
            for row in self.execute_query(route_query):
                neighbors["routes"].append({"id": row[0], "http_method": row[1], "route_path": row[2]})
            for row in self.execute_query(table_query):
                neighbors["tables"].append({"id": row[0], "table_name": row[1], "operation": row[2]})
        except Exception as e:
            logger.debug(f"Error fetching neighbors for {symbol_id}: {e}")

        return neighbors

    def get_graph_stats(self, repo_id: Optional[str] = None) -> GraphStats:
        """Compute aggregated node and edge counts in KùzuDB."""
        stats = GraphStats(repo_id=repo_id)

        node_types = [
            ("File", GraphNodeType.FILE),
            ("Module", GraphNodeType.MODULE),
            ("Class", GraphNodeType.CLASS),
            ("Function", GraphNodeType.FUNCTION),
            ("APIEndpoint", GraphNodeType.API_ENDPOINT),
            ("DatabaseTable", GraphNodeType.DATABASE_TABLE),
            ("Commit", GraphNodeType.COMMIT),
        ]

        for table_name, node_enum in node_types:
            q = f"MATCH (n:{table_name})"
            if repo_id:
                q += f" WHERE n.repo_id = '{self._sanitize(repo_id)}'"
            q += " RETURN count(n)"
            try:
                rows = self.execute_query(q)
                cnt = int(rows[0][0]) if rows else 0
                stats.nodes_by_type[node_enum.value] = cnt
                stats.total_nodes += cnt
                if node_enum == GraphNodeType.FILE:
                    stats.total_files = cnt
                elif node_enum == GraphNodeType.FUNCTION:
                    stats.total_functions = cnt
                elif node_enum == GraphNodeType.CLASS:
                    stats.total_classes = cnt
                elif node_enum == GraphNodeType.API_ENDPOINT:
                    stats.total_routes = cnt
                elif node_enum == GraphNodeType.DATABASE_TABLE:
                    stats.total_tables = cnt
                elif node_enum == GraphNodeType.COMMIT:
                    stats.total_commits = cnt
            except Exception:
                stats.nodes_by_type[node_enum.value] = 0

        rel_types = [
            ("CALLS", GraphRelationType.CALLS),
            ("DEFINES", GraphRelationType.DEFINES),
            ("IMPORTS", GraphRelationType.IMPORTS),
            ("INHERITS", GraphRelationType.INHERITS),
            ("EXPOSES_ROUTE", GraphRelationType.EXPOSES_ROUTE),
            ("MODIFIES_TABLE", GraphRelationType.MODIFIES_TABLE),
            ("TESTED_BY", GraphRelationType.TESTED_BY),
            ("COMMITTED_IN", GraphRelationType.COMMITTED_IN),
        ]

        for rel_name, rel_enum in rel_types:
            q = f"MATCH ()-[r:{rel_name}]->() RETURN count(r)"
            try:
                rows = self.execute_query(q)
                cnt = int(rows[0][0]) if rows else 0
                stats.edges_by_type[rel_enum.value] = cnt
                stats.total_edges += cnt
            except Exception:
                stats.edges_by_type[rel_enum.value] = 0

        return stats

    def clear_repo(self, repo_id: str) -> None:
        """Remove all nodes and relationships belonging to repo_id."""
        sanitized = self._sanitize(repo_id)
        node_tables = ["APIEndpoint", "DatabaseTable", "Function", "Class", "Module", "File", "Commit"]
        for table in node_tables:
            try:
                self.conn.execute(f"MATCH (n:{table} {{repo_id: '{sanitized}'}}) DETACH DELETE n")
            except Exception as e:
                logger.debug(f"Clear repo notice on table {table}: {e}")

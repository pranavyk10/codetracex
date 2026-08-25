"""
CodeTraceX - Call Graph & Route Resolver
Static resolution engine linking symbols, call chains, API endpoints, database tables, and tests.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from codetracex.core.logger import logger
from codetracex.graph.schema import (
    GraphEdge,
    GraphNode,
    GraphNodeType,
    GraphRelationType,
    RouteMapping,
)
from codetracex.ingestion.schema import (
    FileIngestResult,
    GitCommitInfo,
    Language,
    RepositoryIngestResult,
    SymbolChunk,
    SymbolType,
)


class GraphResolver:
    """
    Static Code Knowledge Graph Builder & Link Resolver.
    Transforms raw AST symbol chunks and Git history into fully connected nodes and edges.
    """

    def __init__(self, repo_id: str = "default_repo"):
        self.repo_id = repo_id

    def build_graph(
        self,
        symbols: List[SymbolChunk],
        files: Optional[List[FileIngestResult]] = None,
        commits: Optional[List[GitCommitInfo]] = None,
    ) -> Tuple[List[GraphNode], List[GraphEdge]]:
        """
        Build complete set of GraphNodes and GraphEdges from extracted symbols.
        """
        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []

        # Symbol lookup indexes
        # 1. file_path -> list of symbols
        file_to_symbols: Dict[str, List[SymbolChunk]] = {}
        # 2. qualified_name -> list of (node_id, chunk)
        qual_to_chunk: Dict[str, List[Tuple[str, SymbolChunk]]] = {}
        # 3. unqualified_name -> list of (node_id, chunk)
        name_to_chunk: Dict[str, List[Tuple[str, SymbolChunk]]] = {}
        # 4. table_name -> node_id
        table_nodes: Dict[str, str] = {}
        # 5. class_name -> node_id
        class_nodes: Dict[str, str] = {}
        # 6. file_path -> file_node_id
        file_node_ids: Dict[str, str] = {}

        # 1. Generate File Nodes
        if files:
            for f in files:
                f_id = f"{self.repo_id}:file:{f.file_path}"
                file_node_ids[f.file_path] = f_id
                nodes.append(
                    GraphNode(
                        id=f_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.FILE,
                        name=f.file_path.split("/")[-1],
                        file_path=f.file_path,
                        properties={
                            "language": f.language.value,
                            "total_lines": f.total_lines,
                            "size_bytes": f.size_bytes,
                        },
                    )
                )

        # 2. Generate Symbol Nodes (Class, Function, DatabaseTable, APIEndpoint)
        for chunk in symbols:
            fpath = chunk.file_path
            if fpath not in file_to_symbols:
                file_to_symbols[fpath] = []
            file_to_symbols[fpath].append(chunk)

            # Ensure file node exists if not created from files list
            if fpath not in file_node_ids:
                f_id = f"{self.repo_id}:file:{fpath}"
                file_node_ids[fpath] = f_id
                nodes.append(
                    GraphNode(
                        id=f_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.FILE,
                        name=fpath.split("/")[-1],
                        file_path=fpath,
                        properties={"language": chunk.language.value, "total_lines": 0, "size_bytes": 0},
                    )
                )

            # Process by Symbol Type
            if chunk.symbol_type in (SymbolType.CLASS, SymbolType.INTERFACE):
                c_id = f"{self.repo_id}:class:{chunk.file_path}:{chunk.qualified_name}"
                class_nodes[chunk.symbol_name] = c_id
                class_nodes[chunk.qualified_name] = c_id
                nodes.append(
                    GraphNode(
                        id=c_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.CLASS,
                        name=chunk.symbol_name,
                        file_path=chunk.file_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        properties={
                            "qualified_name": chunk.qualified_name,
                            "docstring": chunk.docstring or "",
                        },
                    )
                )
                # Edge: File -> DEFINES -> Class
                edges.append(
                    GraphEdge(
                        source_id=file_node_ids[chunk.file_path],
                        target_id=c_id,
                        relation_type=GraphRelationType.DEFINES,
                        properties={"source_type": "File", "target_type": "Class"},
                    )
                )
                self._index_lookup(qual_to_chunk, name_to_chunk, c_id, chunk)

            elif chunk.symbol_type in (
                SymbolType.FUNCTION,
                SymbolType.ASYNC_FUNCTION,
                SymbolType.METHOD,
                SymbolType.ASYNC_METHOD,
            ):
                is_async = chunk.symbol_type in (SymbolType.ASYNC_FUNCTION, SymbolType.ASYNC_METHOD)
                fn_id = f"{self.repo_id}:fn:{chunk.file_path}:{chunk.qualified_name}:{chunk.start_line}"
                nodes.append(
                    GraphNode(
                        id=fn_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.FUNCTION,
                        name=chunk.symbol_name,
                        file_path=chunk.file_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        properties={
                            "qualified_name": chunk.qualified_name,
                            "signature": chunk.signature or "",
                            "docstring": chunk.docstring or "",
                            "is_async": is_async,
                        },
                    )
                )

                # Edge: Class -> DEFINES -> Method OR File -> DEFINES -> Function
                if chunk.parent_class and chunk.parent_class in class_nodes:
                    edges.append(
                        GraphEdge(
                            source_id=class_nodes[chunk.parent_class],
                            target_id=fn_id,
                            relation_type=GraphRelationType.DEFINES,
                            properties={"source_type": "Class", "target_type": "Function"},
                        )
                    )
                else:
                    edges.append(
                        GraphEdge(
                            source_id=file_node_ids[chunk.file_path],
                            target_id=fn_id,
                            relation_type=GraphRelationType.DEFINES,
                            properties={"source_type": "File", "target_type": "Function"},
                        )
                    )

                self._index_lookup(qual_to_chunk, name_to_chunk, fn_id, chunk)

                # Check if this function exposes an API route
                route_info = self._extract_route_info(chunk)
                if route_info:
                    method, path = route_info
                    ep_id = f"{self.repo_id}:endpoint:{method}:{path}"
                    nodes.append(
                        GraphNode(
                            id=ep_id,
                            repo_id=self.repo_id,
                            node_type=GraphNodeType.API_ENDPOINT,
                            name=f"{method} {path}",
                            file_path=chunk.file_path,
                            start_line=chunk.start_line,
                            properties={
                                "http_method": method,
                                "route_path": path,
                                "handler_name": chunk.symbol_name,
                            },
                        )
                    )
                    # Edge: APIEndpoint -> EXPOSES_ROUTE -> Function
                    edges.append(
                        GraphEdge(
                            source_id=ep_id,
                            target_id=fn_id,
                            relation_type=GraphRelationType.EXPOSES_ROUTE,
                        )
                    )
                    # Edge: File -> DEFINES -> APIEndpoint
                    edges.append(
                        GraphEdge(
                            source_id=file_node_ids[chunk.file_path],
                            target_id=ep_id,
                            relation_type=GraphRelationType.DEFINES,
                            properties={"source_type": "File", "target_type": "APIEndpoint"},
                        )
                    )

            elif chunk.symbol_type in (SymbolType.SQL_TABLE, SymbolType.SQL_VIEW):
                t_id = f"{self.repo_id}:table:{chunk.symbol_name}"
                table_nodes[chunk.symbol_name.lower()] = t_id
                nodes.append(
                    GraphNode(
                        id=t_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.DATABASE_TABLE,
                        name=chunk.symbol_name,
                        file_path=chunk.file_path,
                        start_line=chunk.start_line,
                        properties={
                            "table_name": chunk.symbol_name,
                            "schema_name": chunk.metadata.get("schema", "public"),
                        },
                    )
                )
                # Edge: File -> DEFINES -> DatabaseTable
                edges.append(
                    GraphEdge(
                        source_id=file_node_ids[chunk.file_path],
                        target_id=t_id,
                        relation_type=GraphRelationType.DEFINES,
                        properties={"source_type": "File", "target_type": "DatabaseTable"},
                    )
                )

        # 3. Resolve Relationships

        # (a) Resolve Function Calls (CALLS)
        for chunk in symbols:
            if chunk.symbol_type not in (
                SymbolType.FUNCTION,
                SymbolType.ASYNC_FUNCTION,
                SymbolType.METHOD,
                SymbolType.ASYNC_METHOD,
            ):
                continue

            caller_id = f"{self.repo_id}:fn:{chunk.file_path}:{chunk.qualified_name}:{chunk.start_line}"

            for call_expr in chunk.calls:
                target_node_id = self._resolve_call_target(
                    call_expr=call_expr,
                    caller_chunk=chunk,
                    qual_to_chunk=qual_to_chunk,
                    name_to_chunk=name_to_chunk,
                )
                if target_node_id and target_node_id != caller_id:
                    edges.append(
                        GraphEdge(
                            source_id=caller_id,
                            target_id=target_node_id,
                            relation_type=GraphRelationType.CALLS,
                            properties={"call_site_line": chunk.start_line},
                        )
                    )

            # (b) Resolve Database Table Modifications (MODIFIES_TABLE)
            db_ops = self._detect_table_operations(chunk, table_nodes)
            for tbl_id, operation in db_ops:
                edges.append(
                    GraphEdge(
                        source_id=caller_id,
                        target_id=tbl_id,
                        relation_type=GraphRelationType.MODIFIES_TABLE,
                        properties={"operation": operation},
                    )
                )

            # (c) Resolve Test-to-Target mapping (TESTED_BY)
            if self._is_test_symbol(chunk):
                target_sym_id = self._resolve_test_target(chunk, name_to_chunk)
                if target_sym_id:
                    edges.append(
                        GraphEdge(
                            source_id=target_sym_id,
                            target_id=caller_id,
                            relation_type=GraphRelationType.TESTED_BY,
                        )
                    )

        # (d) Resolve Class Inheritance (INHERITS)
        for chunk in symbols:
            if chunk.symbol_type in (SymbolType.CLASS, SymbolType.INTERFACE):
                child_id = f"{self.repo_id}:class:{chunk.file_path}:{chunk.qualified_name}"
                bases = chunk.metadata.get("bases", [])
                for base_name in bases:
                    # Clean base name (e.g. models.Base or BaseUser)
                    simple_base = base_name.split(".")[-1]
                    if simple_base in class_nodes:
                        parent_id = class_nodes[simple_base]
                        if parent_id != child_id:
                            edges.append(
                                GraphEdge(
                                    source_id=child_id,
                                    target_id=parent_id,
                                    relation_type=GraphRelationType.INHERITS,
                                )
                            )

        # (e) Resolve Git Commits (COMMITTED_IN)
        if commits:
            for c in commits:
                c_id = f"{self.repo_id}:commit:{c.commit_sha}"
                nodes.append(
                    GraphNode(
                        id=c_id,
                        repo_id=self.repo_id,
                        node_type=GraphNodeType.COMMIT,
                        name=c.short_sha,
                        properties={
                            "commit_sha": c.commit_sha,
                            "short_sha": c.short_sha,
                            "author_name": c.author_name,
                            "author_email": c.author_email,
                            "message": c.message,
                            "authored_timestamp": c.authored_datetime.isoformat(),
                        },
                    )
                )
                for touched_file in c.files_changed:
                    if touched_file in file_node_ids:
                        edges.append(
                            GraphEdge(
                                source_id=file_node_ids[touched_file],
                                target_id=c_id,
                                relation_type=GraphRelationType.COMMITTED_IN,
                            )
                        )

        return nodes, edges

    def _index_lookup(
        self,
        qual_map: Dict[str, List[Tuple[str, SymbolChunk]]],
        name_map: Dict[str, List[Tuple[str, SymbolChunk]]],
        node_id: str,
        chunk: SymbolChunk,
    ):
        """Register node in lookup maps."""
        qual_key = chunk.qualified_name
        if qual_key not in qual_map:
            qual_map[qual_key] = []
        qual_map[qual_key].append((node_id, chunk))

        name_key = chunk.symbol_name
        if name_key not in name_map:
            name_map[name_key] = []
        name_map[name_key].append((node_id, chunk))

    def _resolve_call_target(
        self,
        call_expr: str,
        caller_chunk: SymbolChunk,
        qual_to_chunk: Dict[str, List[Tuple[str, SymbolChunk]]],
        name_to_chunk: Dict[str, List[Tuple[str, SymbolChunk]]],
    ) -> Optional[str]:
        """
        Statically resolve a function call expression to a target node ID.
        """
        clean_call = call_expr.strip()
        if not clean_call:
            return None

        # Clean method call syntax (e.g. self.save() or service.create_user)
        parts = clean_call.split(".")
        func_name = parts[-1]

        # 1. Check if it is a method on same parent class (e.g. self._helper)
        if caller_chunk.parent_class and len(parts) >= 2 and parts[0] in ("self", "cls", "this"):
            target_qual = f"{caller_chunk.parent_class}.{func_name}"
            if target_qual in qual_to_chunk:
                for nid, c in qual_to_chunk[target_qual]:
                    if c.file_path == caller_chunk.file_path:
                        return nid

        # 2. Check same-file match for unqualified function
        if func_name in name_to_chunk:
            for nid, c in name_to_chunk[func_name]:
                if c.file_path == caller_chunk.file_path:
                    return nid

        # 3. Check imports
        for imp in caller_chunk.imports:
            if imp.endswith(f".{func_name}") or imp == func_name:
                if func_name in name_to_chunk:
                    for nid, c in name_to_chunk[func_name]:
                        return nid

        # 4. Check qualified match (e.g. Class.method)
        if len(parts) >= 2:
            qual_try = f"{parts[-2]}.{parts[-1]}"
            if qual_try in qual_to_chunk:
                return qual_to_chunk[qual_try][0][0]

        # 5. Global unique symbol match
        if func_name in name_to_chunk and len(name_to_chunk[func_name]) == 1:
            return name_to_chunk[func_name][0][0]

        return None

    def _extract_route_info(self, chunk: SymbolChunk) -> Optional[Tuple[str, str]]:
        """
        Detect HTTP route decorator and extract (METHOD, PATH).
        Supports FastAPI, Flask, Starlette, Express.
        """
        decorators = chunk.metadata.get("decorators", [])
        code = chunk.code_content

        # 1. Check FastAPI / Flask decorators: @app.get("/path"), @router.post("/path")
        for dec in decorators:
            m = re.search(r"@(app|router|api_router|blueprint|bp)\.(get|post|put|delete|patch|options|head)\s*\(\s*['\"]([^'\"]+)['\"]", dec, re.IGNORECASE)
            if m:
                return m.group(2).upper(), m.group(3)

            # Flask route: @app.route("/path", methods=["POST"])
            m_flask = re.search(r"@\w+\.route\s*\(\s*['\"]([^'\"]+)['\"](?:.*methods\s*=\s*\[['\"]([A-Za-z]+)['\"]\])?", dec)
            if m_flask:
                path = m_flask.group(1)
                method = m_flask.group(2).upper() if m_flask.group(2) else "GET"
                return method, path

        # 2. Check Express route in code content (e.g. app.get('/users', ...))
        m_express = re.search(r"(?:app|router)\.(get|post|put|delete|patch)\s*\(\s*['\"]([^'\"]+)['\"]", code, re.IGNORECASE)
        if m_express:
            return m_express.group(1).upper(), m_express.group(2)

        return None

    def _detect_table_operations(
        self, chunk: SymbolChunk, table_nodes: Dict[str, str]
    ) -> List[Tuple[str, str]]:
        """
        Detect SQL or ORM operations modifying database tables inside function chunk.
        """
        results: List[Tuple[str, str]] = []
        code_lower = chunk.code_content.lower()

        for tbl_name, tbl_id in table_nodes.items():
            # Check SQL queries
            if f"insert into {tbl_name}" in code_lower:
                results.append((tbl_id, "INSERT"))
            elif f"update {tbl_name}" in code_lower:
                results.append((tbl_id, "UPDATE"))
            elif f"delete from {tbl_name}" in code_lower:
                results.append((tbl_id, "DELETE"))
            elif f"from {tbl_name}" in code_lower or f"join {tbl_name}" in code_lower:
                results.append((tbl_id, "SELECT"))

            # Check ORM models / patterns: e.g. UserModel.create, prisma.user.create
            clean_tbl = tbl_name.replace("_", "").lower()
            if f"{clean_tbl}.create" in code_lower or f"{clean_tbl}.save" in code_lower or f"{clean_tbl}.add" in code_lower:
                results.append((tbl_id, "WRITE"))

        return results

    def _is_test_symbol(self, chunk: SymbolChunk) -> bool:
        """Determine if symbol is a unit test."""
        if "test" in chunk.file_path.lower():
            return True
        if chunk.symbol_name.startswith("test_") or chunk.symbol_name.endswith("Test"):
            return True
        return False

    def _resolve_test_target(
        self, test_chunk: SymbolChunk, name_to_chunk: Dict[str, List[Tuple[str, SymbolChunk]]]
    ) -> Optional[str]:
        """Match test_foo to production function foo."""
        name = test_chunk.symbol_name
        target_candidate = None
        if name.startswith("test_"):
            target_candidate = name[5:]
        elif name.startswith("test"):
            target_candidate = name[4:].lower()

        if target_candidate and target_candidate in name_to_chunk:
            for nid, c in name_to_chunk[target_candidate]:
                if not self._is_test_symbol(c):
                    return nid

        return None

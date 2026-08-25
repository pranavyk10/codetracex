"""
CodeTraceX - Unified Code Knowledge Graph Engine
Orchestrates BM25 Lexical Search (SQLite FTS5), Dense Vectors (LanceDB), and Relational Graph (KùzuDB).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.graph.bm25_store import BM25LexicalStore
from codetracex.graph.kuzu_graph import KuzuGraphStore
from codetracex.graph.resolver import GraphResolver
from codetracex.graph.schema import (
    CallHierarchyItem,
    GraphStats,
    LexicalSearchResult,
    RouteMapping,
    TableImpactResult,
    VectorSearchResult,
)
from codetracex.graph.vector_store import LanceVectorStore
from codetracex.ingestion.schema import (
    GitCommitInfo,
    RepositoryIngestResult,
    SymbolChunk,
)
from codetracex.models.embedding_client import EmbeddingClient


class GraphEngine:
    """
    Unified Knowledge Graph Engine for CodeTraceX.
    Coordinates embedded lexical, vector, and relational graph storage systems.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        lexical_store: Optional[BM25LexicalStore] = None,
        vector_store: Optional[LanceVectorStore] = None,
        graph_store: Optional[KuzuGraphStore] = None,
    ):
        self.settings = settings or get_settings()
        self.embedding_client = embedding_client or EmbeddingClient(settings=self.settings)
        self.lexical_store = lexical_store or BM25LexicalStore(settings=self.settings)
        self.vector_store = vector_store or LanceVectorStore(
            settings=self.settings, embedding_client=self.embedding_client
        )
        self.graph_store = graph_store or KuzuGraphStore(settings=self.settings)

    def index_repository(
        self,
        ingest_result: RepositoryIngestResult,
        skip_embeddings: bool = False,
        clear_existing: bool = True,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Index an entire repository into BM25 Lexical, Dense Vector, and Kùzu Graph stores.
        """
        start_time = time.perf_counter()
        repo_id = ingest_result.repo_id

        # Collect all extracted symbols across all files
        all_symbols: List[SymbolChunk] = []
        for f in ingest_result.files:
            all_symbols.extend(f.symbols)

        total_symbols = len(all_symbols)
        logger.info(f"Indexing repository '{repo_id}' with {total_symbols} symbols into Knowledge Graph...")

        if clear_existing:
            self.clear_repository(repo_id)

        # 1. Index into BM25 Lexical Store (SQLite FTS5)
        if progress_callback:
            progress_callback("Indexing lexical BM25 store...", 0, 100)
        bm25_count = self.lexical_store.index_symbols(all_symbols, clear_existing_repo=clear_existing)

        # 2. Index into Dense Vector Store (LanceDB)
        vector_count = 0
        if not skip_embeddings:
            if progress_callback:
                progress_callback("Generating dense embeddings (LanceDB)...", 25, 100)

            def on_vec_progress(cur: int, tot: int, path: str):
                if progress_callback:
                    pct = 25 + int((cur / max(1, tot)) * 40)
                    progress_callback(f"Embedding: {path[:35]}", pct, 100)

            vector_count = self.vector_store.index_symbols(
                all_symbols,
                batch_size=32,
                clear_existing_repo=clear_existing,
                progress_callback=on_vec_progress,
            )

        # 3. Resolve Graph Nodes & Edges (KùzuDB)
        if progress_callback:
            progress_callback("Resolving Call Graph & API routes...", 65, 100)

        resolver = GraphResolver(repo_id=repo_id)
        nodes, edges = resolver.build_graph(
            symbols=all_symbols,
            files=ingest_result.files,
            commits=ingest_result.git_commits if ingest_result.git_available else None,
        )

        if progress_callback:
            progress_callback("Populating KùzuDB Graph nodes & relationships...", 80, 100)

        nodes_inserted = self.graph_store.populate_nodes(nodes)
        edges_inserted = self.graph_store.populate_edges(edges)

        if progress_callback:
            progress_callback("Finalizing Knowledge Graph...", 100, 100)

        elapsed = time.perf_counter() - start_time

        summary = {
            "repo_id": repo_id,
            "symbols_indexed_bm25": bm25_count,
            "symbols_indexed_vector": vector_count,
            "graph_nodes_inserted": nodes_inserted,
            "graph_edges_inserted": edges_inserted,
            "duration_seconds": round(elapsed, 2),
        }
        logger.info(f"Knowledge Graph indexing complete in {elapsed:.2f}s: {summary}")
        return summary

    def search_lexical(
        self,
        query: str,
        repo_id: Optional[str] = None,
        limit: int = 20,
        symbol_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[LexicalSearchResult]:
        """Execute BM25 keyword/symbol lookup."""
        return self.lexical_store.search(
            query=query,
            repo_id=repo_id,
            limit=limit,
            symbol_type=symbol_type,
            language=language,
        )

    def search_vector(
        self,
        query: str,
        repo_id: Optional[str] = None,
        limit: int = 20,
        symbol_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[VectorSearchResult]:
        """Execute dense semantic vector similarity search."""
        return self.vector_store.search(
            query=query,
            repo_id=repo_id,
            limit=limit,
            symbol_type=symbol_type,
            language=language,
        )

    def trace_call_hierarchy(
        self,
        symbol_name: str,
        repo_id: Optional[str] = None,
        direction: str = "both",
        max_depth: int = 3,
    ) -> Optional[CallHierarchyItem]:
        """Trace deterministic call hierarchy tree (upstream callers, downstream callees)."""
        return self.graph_store.get_call_hierarchy(
            symbol_name=symbol_name,
            repo_id=repo_id,
            direction=direction,
            max_depth=max_depth,
        )

    def get_route_mappings(
        self, repo_id: Optional[str] = None, route_path: Optional[str] = None
    ) -> List[RouteMapping]:
        """Get API endpoints mapped to controller functions and DB operations."""
        return self.graph_store.get_route_mappings(repo_id=repo_id, route_path=route_path)

    def get_table_impact(
        self, table_name: Optional[str] = None, repo_id: Optional[str] = None
    ) -> List[TableImpactResult]:
        """Get database table side effects and modifying functions."""
        return self.graph_store.get_table_modifiers(table_name=table_name, repo_id=repo_id)

    def get_symbol_neighbors(self, symbol_id: str, hops: int = 1) -> Dict[str, Any]:
        """Get 1-hop or 2-hop graph neighbors for a symbol."""
        return self.graph_store.get_symbol_neighbors(symbol_id=symbol_id, hops=hops)

    def get_symbol_by_id(self, symbol_id: str) -> Optional[SymbolChunk]:
        """Retrieve full SymbolChunk by unique symbol ID."""
        return self.lexical_store.get_by_id(symbol_id)

    def get_symbols_by_name(
        self, symbol_name: str, repo_id: Optional[str] = None, limit: int = 10
    ) -> List[SymbolChunk]:
        """Retrieve symbol chunks matching an exact symbol name or qualified name."""
        return self.lexical_store.get_by_symbol_name(symbol_name, repo_id=repo_id, limit=limit)

    def get_file_symbols(self, file_path: str, repo_id: Optional[str] = None) -> List[SymbolChunk]:
        """Retrieve all symbol chunks in a given file ordered by line number."""
        return self.lexical_store.get_file_symbols(file_path, repo_id=repo_id)

    def get_repository_stats(self, repo_id: Optional[str] = None) -> Dict[str, Any]:
        """Retrieve aggregated statistics across all 3 stores."""
        lexical_count = self.lexical_store.count(repo_id=repo_id)
        vector_count = self.vector_store.count(repo_id=repo_id)
        graph_stats = self.graph_store.get_graph_stats(repo_id=repo_id)

        return {
            "repo_id": repo_id or "all",
            "lexical_symbols_count": lexical_count,
            "vector_embeddings_count": vector_count,
            "graph_nodes_total": graph_stats.total_nodes,
            "graph_nodes_by_type": graph_stats.nodes_by_type,
            "graph_edges_total": graph_stats.total_edges,
            "graph_edges_by_type": graph_stats.edges_by_type,
            "files_count": graph_stats.total_files,
            "functions_count": graph_stats.total_functions,
            "classes_count": graph_stats.total_classes,
            "routes_count": graph_stats.total_routes,
            "tables_count": graph_stats.total_tables,
            "commits_count": graph_stats.total_commits,
        }

    def clear_repository(self, repo_id: str) -> None:
        """Purge repository data across all stores."""
        self.lexical_store.clear_repo(repo_id)
        self.vector_store.clear_repo(repo_id)
        self.graph_store.clear_repo(repo_id)

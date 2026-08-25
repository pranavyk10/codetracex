"""
CodeTraceX - Hybrid Multi-Stage Retrieval & Graph Expansion Engine (Phase 4)
Orchestrates Intent Classification, BM25 Lexical Search, LanceDB Vector Search,
Reciprocal Rank Fusion, KùzuDB Graph Expansion, Cross-Encoder Reranking, and Context Packing.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.graph.graph_engine import GraphEngine
from codetracex.graph.schema import LexicalSearchResult, VectorSearchResult
from codetracex.ingestion.schema import SymbolChunk
from codetracex.retrieval.classifier import QueryClassifier
from codetracex.retrieval.context_packer import ContextPacker
from codetracex.retrieval.graph_expander import GraphExpander
from codetracex.retrieval.hybrid import HybridFusionEngine
from codetracex.retrieval.reranker import CrossEncoderReranker
from codetracex.retrieval.schema import (
    PackedContext,
    QueryIntent,
    QueryIntentType,
    RetrievalCandidate,
    RetrievalResult,
)


class HybridRetriever:
    """
    Unified 5-Stage Codebase Retrieval Engine.
    Combines lexical precision, dense semantic awareness, and relational graph topology.
    """

    def __init__(
        self,
        graph_engine: Optional[GraphEngine] = None,
        settings: Optional[Settings] = None,
        classifier: Optional[QueryClassifier] = None,
        fusion_engine: Optional[HybridFusionEngine] = None,
        graph_expander: Optional[GraphExpander] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        context_packer: Optional[ContextPacker] = None,
    ):
        self.settings = settings or get_settings()
        self.graph_engine = graph_engine or GraphEngine(settings=self.settings)
        self.classifier = classifier or QueryClassifier()
        self.fusion_engine = fusion_engine or HybridFusionEngine(settings=self.settings)
        self.graph_expander = graph_expander or GraphExpander(
            graph_engine=self.graph_engine, settings=self.settings
        )
        self.reranker = reranker or CrossEncoderReranker(settings=self.settings)
        self.context_packer = context_packer or ContextPacker(settings=self.settings)

    def retrieve(
        self,
        query: str,
        repo_id: Optional[str] = None,
        top_k: Optional[int] = None,
        symbol_type: Optional[str] = None,
        language: Optional[str] = None,
        enable_graph_expansion: bool = True,
        enable_reranking: bool = True,
        max_context_tokens: Optional[int] = None,
    ) -> RetrievalResult:
        """
        Execute the full 5-stage retrieval pipeline.
        """
        start_total = time.perf_counter()
        latencies: Dict[str, float] = {}
        effective_top_k = top_k or self.settings.retrieval_top_k

        # ---------------------------------------------------------
        # Stage 1: Query & Intent Classification
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        intent = self.classifier.classify(query)
        latencies["stage1_classification"] = round(time.perf_counter() - t0, 4)
        logger.debug(f"Query classified as '{intent.intent_type.value}' (Confidence: {intent.confidence:.2f})")

        # ---------------------------------------------------------
        # Strategy-Specific Seed Retrieval
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        specialized_candidates: List[RetrievalCandidate] = []

        if intent.intent_type == QueryIntentType.SYMBOL_LOOKUP and intent.target_symbol:
            specialized_candidates.extend(
                self._retrieve_exact_symbols(intent.target_symbol, repo_id)
            )
        elif intent.intent_type == QueryIntentType.FLOW_TRACE:
            specialized_candidates.extend(
                self._retrieve_flow_trace_seeds(intent, repo_id)
            )
        elif intent.intent_type == QueryIntentType.TABLE_IMPACT and intent.target_table:
            specialized_candidates.extend(
                self._retrieve_table_impact_seeds(intent.target_table, repo_id)
            )
        elif intent.intent_type == QueryIntentType.TEMPORAL_GIT and intent.target_file:
            specialized_candidates.extend(
                self._retrieve_file_symbols(intent.target_file, repo_id)
            )

        # Standard Multi-Stream Search (BM25 + Dense Vectors)
        fetch_limit = max(effective_top_k * 2, 20)
        lexical_hits = self.graph_engine.search_lexical(
            query=query,
            repo_id=repo_id,
            limit=fetch_limit,
            symbol_type=symbol_type,
            language=language,
        )
        vector_hits = self.graph_engine.search_vector(
            query=query,
            repo_id=repo_id,
            limit=fetch_limit,
            symbol_type=symbol_type,
            language=language,
        )
        latencies["search_fetch"] = round(time.perf_counter() - t0, 4)

        # ---------------------------------------------------------
        # Stage 2: Hybrid Fusion (Reciprocal Rank Fusion)
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        fused_candidates = self.fusion_engine.fuse(
            lexical_results=lexical_hits,
            vector_results=vector_hits,
            intent=intent,
            top_k=fetch_limit,
        )

        # Merge specialized strategy candidates with fused candidates
        merged_candidates = self._merge_candidate_pools(specialized_candidates, fused_candidates)
        latencies["stage2_fusion"] = round(time.perf_counter() - t0, 4)

        # ---------------------------------------------------------
        # Stage 3: Graph Expansion (KùzuDB Neighbors)
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        graph_expanded_count = 0
        if enable_graph_expansion and merged_candidates:
            expanded_candidates = self.graph_expander.expand(
                seed_candidates=merged_candidates,
                max_seeds=min(5, len(merged_candidates)),
                max_neighbors_per_seed=3,
                max_total_expanded=8,
            )
            graph_expanded_count = len(expanded_candidates) - len(merged_candidates)
            candidate_pool = expanded_candidates
        else:
            candidate_pool = merged_candidates
        latencies["stage3_graph_expansion"] = round(time.perf_counter() - t0, 4)

        # ---------------------------------------------------------
        # Stage 4: Cross-Encoder Reranking
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        if enable_reranking and candidate_pool:
            reranked_candidates = self.reranker.rerank(
                query=query,
                candidates=candidate_pool,
                top_k=effective_top_k,
            )
        else:
            reranked_candidates = candidate_pool[:effective_top_k]
        latencies["stage4_reranking"] = round(time.perf_counter() - t0, 4)

        # ---------------------------------------------------------
        # Stage 5: Context Window Packing & Citations
        # ---------------------------------------------------------
        t0 = time.perf_counter()
        packed_context = self.context_packer.pack(
            candidates=reranked_candidates,
            max_tokens=max_context_tokens or self.settings.context_max_tokens,
        )
        latencies["stage5_packing"] = round(time.perf_counter() - t0, 4)

        total_elapsed = round(time.perf_counter() - start_total, 4)

        return RetrievalResult(
            query=query,
            repo_id=repo_id,
            intent=intent,
            packed_context=packed_context,
            candidates=reranked_candidates,
            graph_expansions_count=graph_expanded_count,
            stage_latencies=latencies,
            total_latency_seconds=total_elapsed,
        )

    def _retrieve_exact_symbols(self, symbol_name: str, repo_id: Optional[str]) -> List[RetrievalCandidate]:
        """Fetch exact symbol definitions by name."""
        matches = self.graph_engine.get_symbols_by_name(symbol_name, repo_id=repo_id, limit=5)
        candidates = []
        for rank, chunk in enumerate(matches, 1):
            candidates.append(
                RetrievalCandidate(
                    symbol_chunk=chunk,
                    score=0.98,
                    bm25_score=1.0,
                    bm25_rank=rank,
                    source="symbol_lookup",
                    expansion_depth=0,
                    relationship_path=f"exact symbol match: {chunk.qualified_name}",
                )
            )
        return candidates

    def _retrieve_flow_trace_seeds(self, intent: QueryIntent, repo_id: Optional[str]) -> List[RetrievalCandidate]:
        """Retrieve root handlers and call paths for route or trace flows."""
        candidates = []
        # Check API Route mapping
        if intent.target_route:
            routes = self.graph_engine.get_route_mappings(repo_id=repo_id, route_path=intent.target_route)
            for r in routes:
                # Find matching function symbol for route handler
                handler_matches = self.graph_engine.get_symbols_by_name(r.handler_name, repo_id=repo_id, limit=1)
                if handler_matches:
                    chunk = handler_matches[0]
                    candidates.append(
                        RetrievalCandidate(
                            symbol_chunk=chunk,
                            score=0.95,
                            source="route_handler",
                            expansion_depth=0,
                            relationship_path=f"route handler for {r.http_method} {r.route_path}",
                        )
                    )
                # Fetch downstream calls
                for down in r.downstream_calls[:3]:
                    down_matches = self.graph_engine.get_symbols_by_name(down, repo_id=repo_id, limit=1)
                    if down_matches:
                        candidates.append(
                            RetrievalCandidate(
                                symbol_chunk=down_matches[0],
                                score=0.88,
                                source="graph_expansion",
                                expansion_depth=1,
                                relationship_path=f"downstream call of {r.handler_name}",
                            )
                        )

        # Check Symbol Call Hierarchy
        if intent.target_symbol:
            hierarchy = self.graph_engine.trace_call_hierarchy(
                symbol_name=intent.target_symbol, repo_id=repo_id, max_depth=2
            )
            if hierarchy:
                root_chunk = self.graph_engine.get_symbol_by_id(hierarchy.symbol_id)
                if not root_chunk:
                    matches = self.graph_engine.get_symbols_by_name(hierarchy.symbol_name, repo_id=repo_id, limit=1)
                    root_chunk = matches[0] if matches else None

                if root_chunk:
                    candidates.append(
                        RetrievalCandidate(
                            symbol_chunk=root_chunk,
                            score=0.95,
                            source="call_hierarchy",
                            expansion_depth=0,
                            relationship_path=f"call tree root: {root_chunk.qualified_name}",
                        )
                    )

                for callee in hierarchy.callees[:3]:
                    c_chunk = self.graph_engine.get_symbol_by_id(callee.symbol_id)
                    if c_chunk:
                        candidates.append(
                            RetrievalCandidate(
                                symbol_chunk=c_chunk,
                                score=0.85,
                                source="graph_expansion",
                                expansion_depth=1,
                                relationship_path=f"callee: {callee.qualified_name}",
                            )
                        )

        return candidates

    def _retrieve_table_impact_seeds(self, table_name: str, repo_id: Optional[str]) -> List[RetrievalCandidate]:
        """Retrieve functions modifying database table."""
        impacts = self.graph_engine.get_table_impact(table_name=table_name, repo_id=repo_id)
        candidates = []
        for imp in impacts:
            for func_meta in imp.modifying_functions[:4]:
                func_id = func_meta.get("id")
                chunk = self.graph_engine.get_symbol_by_id(func_id) if func_id else None
                if not chunk and func_meta.get("name"):
                    matches = self.graph_engine.get_symbols_by_name(func_meta["name"], repo_id=repo_id, limit=1)
                    chunk = matches[0] if matches else None

                if chunk:
                    candidates.append(
                        RetrievalCandidate(
                            symbol_chunk=chunk,
                            score=0.92,
                            source="table_modifier",
                            expansion_depth=0,
                            relationship_path=f"modifies table '{imp.table_name}' ({func_meta.get('operation', 'WRITE')})",
                        )
                    )
        return candidates

    def _retrieve_file_symbols(self, file_path: str, repo_id: Optional[str]) -> List[RetrievalCandidate]:
        """Retrieve all symbols residing in target file."""
        file_chunks = self.graph_engine.get_file_symbols(file_path, repo_id=repo_id)
        candidates = []
        for rank, chunk in enumerate(file_chunks[:10], 1):
            candidates.append(
                RetrievalCandidate(
                    symbol_chunk=chunk,
                    score=0.90,
                    source="file_symbol",
                    expansion_depth=0,
                    relationship_path=f"file member: {chunk.file_path}",
                )
            )
        return candidates

    def _merge_candidate_pools(
        self,
        specialized: List[RetrievalCandidate],
        fused: List[RetrievalCandidate],
    ) -> List[RetrievalCandidate]:
        """Merge specialized strategy candidates with fused BM25/Vector candidates, preserving highest scores."""
        seen: Dict[str, RetrievalCandidate] = {}

        # Add specialized first with high priority
        for c in specialized:
            seen[c.symbol_id] = c

        # Add or update from fused stream
        for c in fused:
            if c.symbol_id not in seen:
                seen[c.symbol_id] = c
            else:
                # Retain whichever score is higher and enrich with fusion stats
                existing = seen[c.symbol_id]
                existing.bm25_score = c.bm25_score or existing.bm25_score
                existing.bm25_rank = c.bm25_rank or existing.bm25_rank
                existing.vector_score = c.vector_score or existing.vector_score
                existing.vector_rank = c.vector_rank or existing.vector_rank
                existing.rrf_score = c.rrf_score or existing.rrf_score
                existing.score = max(existing.score, c.score)

        merged = list(seen.values())
        merged.sort(key=lambda x: x.score, reverse=True)
        return merged

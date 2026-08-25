"""
CodeTraceX - Hybrid Fusion Engine (Stage 2)
Combines BM25 lexical rankings (SQLite FTS5) and dense vector similarities (LanceDB)
using Reciprocal Rank Fusion (RRF) with intent-adaptive weighting.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.graph.schema import LexicalSearchResult, VectorSearchResult
from codetracex.ingestion.schema import SymbolChunk
from codetracex.retrieval.schema import QueryIntent, QueryIntentType, RetrievalCandidate


class HybridFusionEngine:
    """
    Reciprocal Rank Fusion (RRF) and Score Normalization Engine.
    Fuses multiple heterogeneous retrieval streams (BM25 keyword search + LanceDB dense cosine similarity).
    """

    def __init__(self, rrf_k: int = 60, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.rrf_k = rrf_k or self.settings.rrf_k

    def fuse(
        self,
        lexical_results: List[LexicalSearchResult],
        vector_results: List[VectorSearchResult],
        intent: Optional[QueryIntent] = None,
        lexical_weight: Optional[float] = None,
        vector_weight: Optional[float] = None,
        top_k: int = 20,
    ) -> List[RetrievalCandidate]:
        """
        Merge and rank search results from BM25 and Dense Vector stores using weighted RRF.
        """
        # Determine intent-adaptive weights if not explicitly overridden
        w_lex, w_vec = self._determine_weights(intent, lexical_weight, vector_weight)

        # Map by unique symbol ID: id -> dict of candidate properties
        candidate_map: Dict[str, Dict] = {}

        # 1. Process BM25 Lexical Results
        for rank_0, lex_res in enumerate(lexical_results):
            chunk = lex_res.symbol_chunk
            sym_id = self._generate_symbol_id(chunk)
            rank = rank_0 + 1  # 1-based rank

            if sym_id not in candidate_map:
                candidate_map[sym_id] = {
                    "chunk": chunk,
                    "bm25_score": lex_res.bm25_score,
                    "bm25_rank": rank,
                    "vector_score": None,
                    "vector_rank": None,
                    "source": "bm25",
                }
            else:
                candidate_map[sym_id]["bm25_score"] = lex_res.bm25_score
                candidate_map[sym_id]["bm25_rank"] = rank
                candidate_map[sym_id]["source"] = "hybrid"

        # 2. Process Dense Vector Results
        for rank_0, vec_res in enumerate(vector_results):
            chunk = vec_res.symbol_chunk
            sym_id = self._generate_symbol_id(chunk)
            rank = rank_0 + 1  # 1-based rank

            if sym_id not in candidate_map:
                candidate_map[sym_id] = {
                    "chunk": chunk,
                    "bm25_score": None,
                    "bm25_rank": None,
                    "vector_score": vec_res.similarity,
                    "vector_rank": rank,
                    "source": "vector",
                }
            else:
                candidate_map[sym_id]["vector_score"] = vec_res.similarity
                candidate_map[sym_id]["vector_rank"] = rank
                candidate_map[sym_id]["source"] = "hybrid"

        if not candidate_map:
            return []

        # 3. Calculate RRF Scores
        # Formula: RRF(d) = (w_lex / (k + rank_lex)) + (w_vec / (k + rank_vec))
        scored_candidates: List[RetrievalCandidate] = []
        max_rrf = 0.0

        for sym_id, data in candidate_map.items():
            rrf_score = 0.0
            if data["bm25_rank"] is not None:
                rrf_score += w_lex * (1.0 / (self.rrf_k + data["bm25_rank"]))
            if data["vector_rank"] is not None:
                rrf_score += w_vec * (1.0 / (self.rrf_k + data["vector_rank"]))

            if rrf_score > max_rrf:
                max_rrf = rrf_score

            candidate = RetrievalCandidate(
                symbol_chunk=data["chunk"],
                score=rrf_score,  # Raw RRF for now
                bm25_score=data["bm25_score"],
                bm25_rank=data["bm25_rank"],
                vector_score=data["vector_score"],
                vector_rank=data["vector_rank"],
                rrf_score=round(rrf_score, 6),
                source=data["source"],
                expansion_depth=0,
                relationship_path=None,
            )
            scored_candidates.append(candidate)

        # 4. Normalize RRF scores to 0.0 - 1.0 interval
        if max_rrf > 0.0:
            for c in scored_candidates:
                # Scaled relative to theoretical maximum possible RRF score
                # Max theoretical: (w_lex / (k + 1)) + (w_vec / (k + 1)) = (w_lex + w_vec) / (k + 1)
                theoretical_max = (w_lex + w_vec) / (self.rrf_k + 1.0)
                norm_score = min(1.0, (c.rrf_score or 0.0) / theoretical_max)
                c.score = round(norm_score, 4)

        # 5. Sort by normalized score descending
        scored_candidates.sort(key=lambda x: x.score, reverse=True)
        return scored_candidates[:top_k]

    def _determine_weights(
        self,
        intent: Optional[QueryIntent],
        lexical_weight: Optional[float],
        vector_weight: Optional[float],
    ) -> Tuple[float, float]:
        """
        Dynamically adjust lexical vs vector weights according to query intent.
        """
        if lexical_weight is not None and vector_weight is not None:
            return lexical_weight, vector_weight

        if not intent:
            return 0.5, 0.5

        if intent.intent_type == QueryIntentType.SYMBOL_LOOKUP:
            # Lexical matching is supreme for exact symbol/class/method queries
            return 0.75, 0.25
        elif intent.intent_type == QueryIntentType.SEMANTIC_SEARCH:
            # Dense vectors excel at conceptual/paraphrased questions
            return 0.4, 0.6
        elif intent.intent_type in (QueryIntentType.FLOW_TRACE, QueryIntentType.TABLE_IMPACT):
            # Balanced for route & table identifiers
            return 0.6, 0.4
        else:
            return 0.5, 0.5

    def _generate_symbol_id(self, chunk: SymbolChunk) -> str:
        """Deterministic unique symbol chunk key."""
        return f"{chunk.repo_id}:{chunk.file_path}:{chunk.qualified_name}:{chunk.start_line}"

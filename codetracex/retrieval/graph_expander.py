"""
CodeTraceX - Graph Expansion Engine (Stage 3)
Expands top retrieved seed symbols along 1-hop and 2-hop graph topology neighbors
(CALLS, CALLED_BY, MODIFIES_TABLE, EXPOSES_ROUTE, DEFINES) using KùzuDB.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.graph.graph_engine import GraphEngine
from codetracex.ingestion.schema import SymbolChunk
from codetracex.retrieval.schema import RetrievalCandidate


class GraphExpander:
    """
    Structural AST & Call-Graph Expansion Engine.
    Navigates code dependencies in KùzuDB to pull in upstream callers, downstream callees,
    and schema dependencies for top-ranked seed symbols.
    """

    def __init__(
        self,
        graph_engine: GraphEngine,
        settings: Optional[Settings] = None,
        max_hops: int = 1,
        decay_factor: float = 0.75,
    ):
        self.graph_engine = graph_engine
        self.settings = settings or get_settings()
        self.max_hops = max_hops or self.settings.graph_expansion_hops
        self.decay_factor = decay_factor or self.settings.graph_expansion_decay

    def expand(
        self,
        seed_candidates: List[RetrievalCandidate],
        max_seeds: int = 5,
        max_neighbors_per_seed: int = 4,
        max_total_expanded: int = 10,
    ) -> List[RetrievalCandidate]:
        """
        Expand top seed candidates by querying KùzuDB graph topology for connected symbols.
        Returns combined list of original seeds + newly discovered neighbor candidates.
        """
        if not seed_candidates:
            return []

        # Track all known candidate keys to avoid duplicate chunks
        existing_keys: Set[str] = {c.symbol_id for c in seed_candidates}
        discovered_candidates: List[RetrievalCandidate] = []

        # Select top-N seeds to expand
        seeds_to_expand = seed_candidates[:max_seeds]

        for seed in seeds_to_expand:
            seed_chunk = seed.symbol_chunk
            seed_name = seed_chunk.qualified_name or seed_chunk.symbol_name
            seed_score = seed.score

            # Fetch 1-hop graph neighbors from KùzuDB
            try:
                # 1. Query call graph neighbors (callees and callers)
                neighbors = self.graph_engine.get_symbol_neighbors(symbol_id=seed.symbol_id, hops=1)
                
                # If no neighbors found by full symbol ID, try looking up by symbol name
                if not neighbors.get("callees") and not neighbors.get("callers"):
                    # Check if symbol has calls in its chunk metadata
                    for call_target in seed_chunk.calls[:max_neighbors_per_seed]:
                        matches = self.graph_engine.get_symbols_by_name(call_target, repo_id=seed_chunk.repo_id, limit=1)
                        if matches:
                            target_chunk = matches[0]
                            target_id = f"{target_chunk.repo_id}:{target_chunk.file_path}:{target_chunk.qualified_name}:{target_chunk.start_line}"
                            if target_id not in existing_keys:
                                existing_keys.add(target_id)
                                neighbor_score = round(seed_score * self.decay_factor, 4)
                                discovered_candidates.append(
                                    RetrievalCandidate(
                                        symbol_chunk=target_chunk,
                                        score=neighbor_score,
                                        source="graph_expansion",
                                        expansion_depth=1,
                                        relationship_path=f"callee: {target_chunk.symbol_name} (called by {seed_name})",
                                    )
                                )

                # Process Callees (Functions called by this seed)
                callees_added = 0
                for callee_info in neighbors.get("callees", []):
                    if callees_added >= max_neighbors_per_seed or len(discovered_candidates) >= max_total_expanded:
                        break
                    callee_id = callee_info.get("id")
                    if callee_id and callee_id not in existing_keys:
                        chunk = self.graph_engine.get_symbol_by_id(callee_id)
                        if not chunk and callee_info.get("name"):
                            matches = self.graph_engine.get_symbols_by_name(callee_info["name"], repo_id=seed_chunk.repo_id, limit=1)
                            if matches:
                                chunk = matches[0]

                        if chunk:
                            existing_keys.add(callee_id)
                            neighbor_score = round(seed_score * self.decay_factor, 4)
                            discovered_candidates.append(
                                RetrievalCandidate(
                                    symbol_chunk=chunk,
                                    score=neighbor_score,
                                    source="graph_expansion",
                                    expansion_depth=1,
                                    relationship_path=f"callee of {seed_name}",
                                )
                            )
                            callees_added += 1

                # Process Callers (Functions that invoke this seed)
                callers_added = 0
                for caller_info in neighbors.get("callers", []):
                    if callers_added >= max_neighbors_per_seed or len(discovered_candidates) >= max_total_expanded:
                        break
                    caller_id = caller_info.get("id")
                    if caller_id and caller_id not in existing_keys:
                        chunk = self.graph_engine.get_symbol_by_id(caller_id)
                        if not chunk and caller_info.get("name"):
                            matches = self.graph_engine.get_symbols_by_name(caller_info["name"], repo_id=seed_chunk.repo_id, limit=1)
                            if matches:
                                chunk = matches[0]

                        if chunk:
                            existing_keys.add(caller_id)
                            neighbor_score = round(seed_score * self.decay_factor, 4)
                            discovered_candidates.append(
                                RetrievalCandidate(
                                    symbol_chunk=chunk,
                                    score=neighbor_score,
                                    source="graph_expansion",
                                    expansion_depth=1,
                                    relationship_path=f"caller of {seed_name}",
                                )
                            )
                            callers_added += 1

            except Exception as e:
                logger.debug(f"Graph expansion error for seed '{seed_name}': {e}")

        # Combine seed candidates and discovered graph neighbors
        combined = list(seed_candidates) + discovered_candidates
        # Re-sort combined list by score descending
        combined.sort(key=lambda c: c.score, reverse=True)
        return combined

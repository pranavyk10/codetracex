"""
CodeTraceX - Retrieval Engine Schemas (Phase 4)
Data models for query classification, candidate ranking, graph expansion, citations, and packed context.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class QueryIntentType(str, Enum):
    """Classified intent of a developer codebase query."""
    SYMBOL_LOOKUP = "symbol_lookup"      # Direct symbol lookup: calculate_score(), UserAuth
    FLOW_TRACE = "flow_trace"            # Multi-hop call chain or API route trace: trace POST /users
    SEMANTIC_SEARCH = "semantic_search"  # Natural language / conceptual question: where is password hashing done?
    TEMPORAL_GIT = "temporal_git"        # Git history / blame / commit reason: why was Redis caching added?
    TABLE_IMPACT = "table_impact"        # Database schema & table side-effects: which routes modify orders?


class QueryIntent(BaseModel):
    """Parsed and classified intent details for an incoming query."""
    model_config = ConfigDict(extra="ignore")

    raw_query: str = Field(description="Original user query string")
    intent_type: QueryIntentType = Field(description="Primary classified query intent")
    target_symbol: Optional[str] = Field(default=None, description="Extracted symbol name if symbol or trace query")
    target_route: Optional[str] = Field(default=None, description="Extracted HTTP route path if route query")
    target_method: Optional[str] = Field(default=None, description="Extracted HTTP method (GET, POST, etc.)")
    target_table: Optional[str] = Field(default=None, description="Extracted database table name if schema query")
    target_file: Optional[str] = Field(default=None, description="Extracted file path if file-specific query")
    keywords: List[str] = Field(default_factory=list, description="Extracted search tokens and identifiers")
    confidence: float = Field(default=1.0, description="Confidence score of classification (0.0 - 1.0)")
    reasoning: Optional[str] = Field(default=None, description="Explanation for classification")


class RetrievalCandidate(BaseModel):
    """
    Unified candidate code symbol moving through the multi-stage retrieval pipeline.
    Tracks scores and provenance across BM25, Dense Vector, Graph Expansion, and Cross-Encoder Reranker.
    """
    model_config = ConfigDict(extra="ignore")

    symbol_chunk: SymbolChunk = Field(description="Underlying AST-extracted symbol chunk")
    score: float = Field(default=0.0, description="Composite normalized relevance score (0.0 - 1.0)")
    bm25_score: Optional[float] = Field(default=None, description="BM25 lexical relevance score")
    bm25_rank: Optional[int] = Field(default=None, description="Rank position in BM25 search (1-based)")
    vector_score: Optional[float] = Field(default=None, description="Dense vector cosine similarity score")
    vector_rank: Optional[int] = Field(default=None, description="Rank position in vector search (1-based)")
    rrf_score: Optional[float] = Field(default=None, description="Reciprocal Rank Fusion score")
    rerank_score: Optional[float] = Field(default=None, description="Cross-encoder reranker score")
    source: str = Field(default="hybrid", description="Retrieval source: bm25, vector, hybrid, graph_expansion, route_handler")
    expansion_depth: int = Field(default=0, description="Graph expansion hop distance (0 = seed match, 1 = 1-hop, 2 = 2-hop)")
    relationship_path: Optional[str] = Field(default=None, description="Graph relationship provenance (e.g. 'callee of create_user')")

    @property
    def symbol_id(self) -> str:
        """Deterministic chunk ID."""
        c = self.symbol_chunk
        return f"{c.repo_id}:{c.file_path}:{c.qualified_name}:{c.start_line}"

    @property
    def location_breadcrumb(self) -> str:
        return self.symbol_chunk.location_breadcrumb


class Citation(BaseModel):
    """Grounded code citation linking directly to exact file and line bounds."""
    model_config = ConfigDict(extra="ignore")

    file_path: str = Field(description="Relative file path in repository")
    start_line: int = Field(description="Starting line number (1-based)")
    end_line: int = Field(description="Ending line number (inclusive)")
    symbol_name: str = Field(description="Name of code symbol")
    symbol_type: str = Field(description="Type of symbol (function, class, etc.)")
    location_breadcrumb: str = Field(description="Formatted breadcrumb header")
    relevance_score: float = Field(default=0.0, description="Confidence score")


class PackedContext(BaseModel):
    """
    Formatted and bounded code context ready for direct injection into LLM prompts.
    Guarantees line-numbered boundaries, deduplication, and token budget adherence.
    """
    model_config = ConfigDict(extra="ignore")

    formatted_context: str = Field(description="Complete formatted context string with line numbers and headers")
    candidates: List[RetrievalCandidate] = Field(default_factory=list, description="Included candidate symbol chunks")
    citations: List[Citation] = Field(default_factory=list, description="Extracted citation references")
    total_lines: int = Field(default=0, description="Total number of code lines packed")
    estimated_tokens: int = Field(default=0, description="Estimated token count of formatted context")
    truncated: bool = Field(default=False, description="Whether context had to be truncated to fit token budget")


class RetrievalResult(BaseModel):
    """Complete outcome of the Hybrid Multi-Stage Retrieval Engine."""
    model_config = ConfigDict(extra="ignore")

    query: str = Field(description="Query string executed")
    repo_id: Optional[str] = Field(default=None, description="Repository identifier")
    intent: QueryIntent = Field(description="Classified query intent")
    packed_context: PackedContext = Field(description="Packed, bounded context for LLM reasoning")
    candidates: List[RetrievalCandidate] = Field(default_factory=list, description="Top ranked candidates")
    graph_expansions_count: int = Field(default=0, description="Number of candidates discovered via graph expansion")
    stage_latencies: Dict[str, float] = Field(default_factory=dict, description="Latency breakdown in seconds per stage")
    total_latency_seconds: float = Field(default=0.0, description="Total retrieval pipeline latency in seconds")

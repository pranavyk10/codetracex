"""
CodeTraceX - Retrieval Engine Package (Phase 4)
Exports hybrid retrieval, intent classification, Reciprocal Rank Fusion,
graph expansion, cross-encoder reranking, and context packing modules.
"""

from codetracex.retrieval.classifier import QueryClassifier
from codetracex.retrieval.context_packer import ContextPacker
from codetracex.retrieval.graph_expander import GraphExpander
from codetracex.retrieval.hybrid import HybridFusionEngine
from codetracex.retrieval.reranker import CrossEncoderReranker
from codetracex.retrieval.retriever import HybridRetriever
from codetracex.retrieval.schema import (
    Citation,
    PackedContext,
    QueryIntent,
    QueryIntentType,
    RetrievalCandidate,
    RetrievalResult,
)

__all__ = [
    "HybridRetriever",
    "QueryClassifier",
    "HybridFusionEngine",
    "GraphExpander",
    "CrossEncoderReranker",
    "ContextPacker",
    "QueryIntentType",
    "QueryIntent",
    "RetrievalCandidate",
    "Citation",
    "PackedContext",
    "RetrievalResult",
]

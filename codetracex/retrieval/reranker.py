"""
CodeTraceX - Cross-Encoder Reranker (Stage 4)
Applies a deep cross-encoder model (BAAI/bge-reranker-small) to joint (query, code) pairs
with an intelligent lightweight heuristic fallback for instant execution.
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple
from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.ingestion.schema import SymbolChunk
from codetracex.retrieval.schema import RetrievalCandidate


class CrossEncoderReranker:
    """
    Two-stage Cross-Encoder Reranker.
    Computes fine-grained query-document cross-attention scores across candidate symbols.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "auto",
        settings: Optional[Settings] = None,
        use_deep_model: bool = True,
    ):
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.reranker_model
        self.device = device if device != "auto" else self.settings.device
        self.use_deep_model = use_deep_model
        self._model = None
        self._model_load_attempted = False

    def _load_model(self):
        """Lazy load SentenceTransformer CrossEncoder."""
        if not self._model_load_attempted and self.use_deep_model:
            self._model_load_attempted = True
            try:
                from sentence_transformers import CrossEncoder
                import torch

                dev = self.device
                if dev == "auto":
                    dev = "cuda" if torch.cuda.is_available() else "cpu"

                logger.info(f"Loading Cross-Encoder reranker '{self.model_name}' on device '{dev}'...")
                self._model = CrossEncoder(self.model_name, device=dev, max_length=512)
                logger.info("Cross-Encoder reranker initialized successfully.")
            except Exception as e:
                logger.warning(f"Could not load deep CrossEncoder '{self.model_name}': {e}. Using heuristic scoring fallback.")
                self._model = None

    def rerank(
        self,
        query: str,
        candidates: List[RetrievalCandidate],
        top_k: Optional[int] = None,
        min_score: float = 0.05,
    ) -> List[RetrievalCandidate]:
        """
        Score and reorder candidate symbols based on relevance to query.
        """
        if not candidates:
            return []

        limit = top_k or self.settings.retrieval_top_k
        self._load_model()

        if self._model is not None:
            return self._rerank_with_model(query, candidates, limit, min_score)
        else:
            return self._rerank_with_heuristics(query, candidates, limit, min_score)

    def _prepare_candidate_text(self, candidate: RetrievalCandidate) -> str:
        """Format candidate symbol into rich document string for cross-encoder scoring."""
        chunk = candidate.symbol_chunk
        parts = [
            f"File: {chunk.file_path} (Lines {chunk.start_line}-{chunk.end_line})",
            f"{chunk.symbol_type.value}: {chunk.qualified_name}",
        ]
        if chunk.signature:
            parts.append(f"Signature: {chunk.signature}")
        if chunk.docstring:
            parts.append(f"Description: {chunk.docstring}")
        if candidate.relationship_path:
            parts.append(f"Connection: {candidate.relationship_path}")

        # Add code body snippet (up to 400 chars)
        code_snip = chunk.code_content.strip()
        if len(code_snip) > 400:
            code_snip = code_snip[:400] + "..."
        parts.append(f"Code:\n{code_snip}")

        return "\n".join(parts)

    def _rerank_with_model(
        self,
        query: str,
        candidates: List[RetrievalCandidate],
        top_k: int,
        min_score: float,
    ) -> List[RetrievalCandidate]:
        """Execute deep neural cross-encoder inference."""
        pairs = [[query, self._prepare_candidate_text(c)] for c in candidates]
        try:
            raw_scores = self._model.predict(pairs)
            
            # Normalize scores with sigmoid if logits, or min-max
            scored: List[Tuple[float, RetrievalCandidate]] = []
            for i, raw_s in enumerate(raw_scores):
                # Sigmoid transform: 1 / (1 + exp(-x))
                score_val = float(raw_s)
                sig_score = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, score_val))))
                c = candidates[i]
                c.rerank_score = round(sig_score, 4)
                # Combine reranker score (70%) with previous stage score (30%)
                c.score = round(0.7 * sig_score + 0.3 * c.score, 4)
                scored.append((c.score, c))

            scored.sort(key=lambda x: x[0], reverse=True)
            filtered = [c for s, c in scored if s >= min_score]
            return filtered[:top_k]
        except Exception as e:
            logger.error(f"Deep Cross-Encoder scoring failed: {e}. Falling back to heuristics.")
            return self._rerank_with_heuristics(query, candidates, top_k, min_score)

    def _rerank_with_heuristics(
        self,
        query: str,
        candidates: List[RetrievalCandidate],
        top_k: int,
        min_score: float,
    ) -> List[RetrievalCandidate]:
        """
        Lightweight, deterministic multi-signal heuristic reranker.
        Evaluates exact symbol matches, signature terms, docstring relevance, and file path proximity.
        """
        query_norm = query.strip().lower()
        tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9_]+\b", query) if len(t) > 1]

        scored: List[Tuple[float, RetrievalCandidate]] = []

        for c in candidates:
            chunk = c.symbol_chunk
            name_lower = chunk.symbol_name.lower()
            qname_lower = chunk.qualified_name.lower()
            doc_lower = (chunk.docstring or "").lower()
            sig_lower = (chunk.signature or "").lower()
            file_lower = chunk.file_path.lower()
            code_lower = chunk.code_content.lower()

            h_score = 0.0

            # 1. Exact / Substring Symbol Name Match (0.40 max)
            if query_norm == name_lower or query_norm == qname_lower:
                h_score += 0.40
            elif name_lower in query_norm or any(t == name_lower for t in tokens):
                h_score += 0.30
            elif any(t in name_lower for t in tokens):
                h_score += 0.18

            # 2. Signature Parameter & Return Match (0.25 max)
            if sig_lower:
                sig_matches = sum(1 for t in tokens if t in sig_lower)
                if tokens:
                    h_score += 0.25 * min(1.0, sig_matches / len(tokens))

            # 3. Docstring & Comment Semantic Match (0.20 max)
            if doc_lower:
                doc_matches = sum(1 for t in tokens if t in doc_lower)
                if tokens:
                    h_score += 0.20 * min(1.0, doc_matches / len(tokens))

            # 4. Code Body Density (0.15 max)
            code_matches = sum(1 for t in tokens if t in code_lower)
            if tokens:
                h_score += 0.15 * min(1.0, code_matches / (len(tokens) * 2))

            # 5. File Path Relevance Bonus (0.10 max)
            if any(t in file_lower for t in tokens):
                h_score += 0.10

            # 6. Graph Connection Bonus
            if c.source == "graph_expansion":
                h_score += 0.05

            # Blend with previous hybrid score
            combined_score = round(0.65 * min(1.0, h_score) + 0.35 * c.score, 4)
            c.rerank_score = round(min(1.0, h_score), 4)
            c.score = combined_score
            scored.append((combined_score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        filtered = [c for s, c in scored if s >= min_score]
        return filtered[:top_k]

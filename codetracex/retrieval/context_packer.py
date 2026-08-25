"""
CodeTraceX - Context Packer & Bounded Snippet Formatter (Stage 5)
Formats retrieved candidate code chunks into line-numbered, breadcrumb-tagged,
and token-budgeted prompt contexts with strict citation grounding.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
from codetracex.config.settings import Settings, get_settings
from codetracex.ingestion.schema import SymbolChunk
from codetracex.retrieval.schema import Citation, PackedContext, RetrievalCandidate


class ContextPacker:
    """
    Assembles, deduplicates, and formats retrieved code symbols into compact bounded context.
    Ensures strict line numbering and citation mappings for zero-hallucination downstream reasoning.
    """

    def __init__(self, max_tokens: Optional[int] = None, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.max_tokens = max_tokens or self.settings.context_max_tokens

    def pack(
        self,
        candidates: List[RetrievalCandidate],
        max_tokens: Optional[int] = None,
    ) -> PackedContext:
        """
        Pack top candidates into a formatted markdown context string respecting token limits.
        """
        budget = max_tokens or self.max_tokens
        # Character budget estimation: ~3.8 chars per token for code
        char_budget = budget * 4

        if not candidates:
            return PackedContext(
                formatted_context="[No relevant codebase symbols retrieved]",
                candidates=[],
                citations=[],
                total_lines=0,
                estimated_tokens=0,
                truncated=False,
            )

        included_candidates: List[RetrievalCandidate] = []
        citations: List[Citation] = []
        context_blocks: List[str] = []
        current_chars = 0
        total_lines = 0
        is_truncated = False

        for idx, candidate in enumerate(candidates, 1):
            block, lines_in_block, block_chars = self._format_candidate_block(idx, candidate)

            # Check token/character budget
            if current_chars + block_chars > char_budget and included_candidates:
                is_truncated = True
                break

            context_blocks.append(block)
            included_candidates.append(candidate)
            current_chars += block_chars
            total_lines += lines_in_block

            # Create grounded citation
            chunk = candidate.symbol_chunk
            citations.append(
                Citation(
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    symbol_name=chunk.qualified_name or chunk.symbol_name,
                    symbol_type=chunk.symbol_type.value,
                    location_breadcrumb=chunk.location_breadcrumb,
                    relevance_score=candidate.score,
                )
            )

        separator = "\n" + "=" * 80 + "\n"
        full_formatted = separator.join(context_blocks)
        estimated_tokens = max(1, len(full_formatted) // 4)

        return PackedContext(
            formatted_context=full_formatted,
            candidates=included_candidates,
            citations=citations,
            total_lines=total_lines,
            estimated_tokens=estimated_tokens,
            truncated=is_truncated,
        )

    def _format_candidate_block(
        self, index: int, candidate: RetrievalCandidate
    ) -> Tuple[str, int, int]:
        """
        Format a single SymbolChunk into a syntax-bounded, line-numbered block.
        """
        chunk = candidate.symbol_chunk
        lines = chunk.code_content.splitlines()
        line_count = len(lines)

        # Header metadata
        header_lines = [
            f"[CONTEXT {index}] {chunk.file_path}:L{chunk.start_line}-L{chunk.end_line} "
            f"[{chunk.symbol_type.value}: {chunk.qualified_name}] "
            f"(Score: {candidate.score:.2f} | Source: {candidate.source})"
        ]

        if candidate.relationship_path:
            header_lines.append(f"Graph Connection: {candidate.relationship_path}")

        if chunk.signature:
            header_lines.append(f"Signature: {chunk.signature}")

        if chunk.docstring:
            clean_doc = " ".join(chunk.docstring.split())
            if len(clean_doc) > 150:
                clean_doc = clean_doc[:150] + "..."
            header_lines.append(f"Docstring: {clean_doc}")

        # Code lines with 1-based start-line offset
        code_lines = []
        curr_line_num = chunk.start_line
        for line in lines:
            code_lines.append(f"{curr_line_num:4d} | {line}")
            curr_line_num += 1

        divider = "-" * 80
        block_text = "\n".join(header_lines) + "\n" + divider + "\n" + "\n".join(code_lines)
        return block_text, line_count, len(block_text)

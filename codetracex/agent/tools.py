"""
CodeTraceX - Agent Tool Registry (Phase 5)
Deterministic tool functions that the Investigation Agent can invoke during multi-step reasoning.
Each tool wraps existing Phase 3/4 infrastructure (GraphEngine, BM25, KùzuDB, Git) and returns
structured string results for the LLM to observe and reason over.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from codetracex.agent.schema import AgentTool, ToolCall, ToolParameter
from codetracex.core.logger import logger
from codetracex.graph.graph_engine import GraphEngine
from codetracex.ingestion.git_extractor import GitHistoryExtractor


class AgentToolRegistry:
    """
    Registry of deterministic tools available to the Investigation Agent.

    Each tool wraps an existing data retrieval method from GraphEngine or GitHistoryExtractor,
    formats the output as a human-readable string, and returns a ToolCall record with timing.

    Design rationale:
    - Tools are pure data fetchers with no LLM calls — they provide deterministic,
      verifiable evidence that the LLM reasons over.
    - String outputs are designed to be compact but information-dense so they fit
      within the agent's observation window without wasting context tokens.
    - Every tool returns structured breadcrumb-style citations so the LLM can
      reference exact file:line locations in its final answer.
    """

    def __init__(
        self,
        graph_engine: GraphEngine,
        repo_root: Optional[str] = None,
    ):
        self.graph_engine = graph_engine
        self.repo_root = repo_root
        self._git_extractor: Optional[GitHistoryExtractor] = None

        # Map of tool_name -> callable
        self._tools: Dict[str, Callable[..., str]] = {
            "search_symbols": self._tool_search_symbols,
            "find_references": self._tool_find_references,
            "read_file_lines": self._tool_read_file_lines,
            "get_call_chain": self._tool_get_call_chain,
            "get_git_blame": self._tool_get_git_blame,
        }

    @property
    def git_extractor(self) -> Optional[GitHistoryExtractor]:
        """Lazy-initialize Git extractor only when needed."""
        if self._git_extractor is None and self.repo_root:
            try:
                self._git_extractor = GitHistoryExtractor(self.repo_root)
            except Exception as e:
                logger.debug(f"Git extractor init failed: {e}")
        return self._git_extractor

    # -----------------------------------------------------------------
    # Tool Definitions (metadata for prompt injection)
    # -----------------------------------------------------------------

    def get_tool_definitions(self) -> List[AgentTool]:
        """Return the full set of tool definitions the agent can invoke."""
        return [
            AgentTool(
                name="search_symbols",
                description=(
                    "Search for code symbols (functions, classes, methods) by name or keyword. "
                    "Returns matching symbol definitions with file paths and line numbers."
                ),
                parameters=[
                    ToolParameter(name="name", param_type="string", description="Symbol name or keyword to search for"),
                ],
            ),
            AgentTool(
                name="find_references",
                description=(
                    "Find all callers and callees of a symbol using the knowledge graph. "
                    "Returns upstream callers, downstream callees, and graph relationships."
                ),
                parameters=[
                    ToolParameter(name="symbol", param_type="string", description="Symbol name to find references for"),
                ],
            ),
            AgentTool(
                name="read_file_lines",
                description=(
                    "Read exact source code lines from a file in the repository. "
                    "Returns line-numbered code content for the specified range."
                ),
                parameters=[
                    ToolParameter(name="path", param_type="string", description="Relative file path in the repository"),
                    ToolParameter(name="start", param_type="int", description="Start line number (1-based)"),
                    ToolParameter(name="end", param_type="int", description="End line number (1-based, inclusive)"),
                ],
            ),
            AgentTool(
                name="get_call_chain",
                description=(
                    "Trace the full call hierarchy tree from an entry symbol, showing both "
                    "upstream callers and downstream callees up to 3 levels deep."
                ),
                parameters=[
                    ToolParameter(name="entry_symbol", param_type="string", description="Root symbol to trace call chain from"),
                ],
            ),
            AgentTool(
                name="get_git_blame",
                description=(
                    "Get Git blame information for a specific file and line, showing who last "
                    "modified it, when, and the commit message."
                ),
                parameters=[
                    ToolParameter(name="path", param_type="string", description="Relative file path"),
                    ToolParameter(name="line", param_type="int", description="Line number to blame (1-based)"),
                ],
            ),
        ]

    def get_tool_signatures_text(self) -> str:
        """Format all tool signatures as a text block for prompt injection."""
        definitions = self.get_tool_definitions()
        lines = []
        for i, tool in enumerate(definitions, 1):
            lines.append(f"{i}. {tool.signature}")
            lines.append(f"   Description: {tool.description}")
            lines.append("")
        return "\n".join(lines)

    # -----------------------------------------------------------------
    # Tool Executor
    # -----------------------------------------------------------------

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> ToolCall:
        """
        Execute a named tool with the given arguments and return a ToolCall record.

        This is the single entry point the reasoning loop uses. It dispatches to
        the appropriate internal method, catches any errors, and always returns
        a structured ToolCall (never raises).
        """
        t0 = time.perf_counter()

        if tool_name not in self._tools:
            return ToolCall(
                tool_name=tool_name,
                arguments=arguments,
                error=f"Unknown tool '{tool_name}'. Available: {list(self._tools.keys())}",
                latency_seconds=round(time.perf_counter() - t0, 4),
            )

        try:
            result = self._tools[tool_name](**arguments)
            return ToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                latency_seconds=round(time.perf_counter() - t0, 4),
            )
        except Exception as e:
            logger.warning(f"Tool '{tool_name}' failed: {e}")
            return ToolCall(
                tool_name=tool_name,
                arguments=arguments,
                error=f"Tool execution error: {str(e)}",
                latency_seconds=round(time.perf_counter() - t0, 4),
            )

    # -----------------------------------------------------------------
    # Tool Implementations
    # -----------------------------------------------------------------

    def _tool_search_symbols(self, name: str) -> str:
        """
        Search for symbols by name across BM25 lexical index.

        Why BM25 first: Symbol names are exact identifiers — lexical matching
        is faster and more precise than semantic vector search for this use case.
        Falls back to fuzzy BM25 search if exact name lookup returns nothing.
        """
        # Try exact name match first (fastest path)
        exact_matches = self.graph_engine.get_symbols_by_name(name, limit=5)

        if exact_matches:
            lines = [f"Found {len(exact_matches)} exact symbol match(es) for '{name}':\n"]
            for i, chunk in enumerate(exact_matches, 1):
                lines.append(
                    f"  [{i}] {chunk.location_breadcrumb}\n"
                    f"      Signature: {chunk.signature or 'N/A'}\n"
                    f"      Docstring: {(chunk.docstring or 'N/A')[:100]}\n"
                    f"      Calls: {', '.join(chunk.calls[:5]) or 'none'}"
                )
            return "\n".join(lines)

        # Fall back to BM25 keyword search
        from codetracex.graph.schema import LexicalSearchResult
        lexical_hits = self.graph_engine.search_lexical(query=name, limit=8)

        if not lexical_hits:
            return f"No symbols found matching '{name}'."

        lines = [f"Found {len(lexical_hits)} BM25 search result(s) for '{name}':\n"]
        for i, hit in enumerate(lexical_hits, 1):
            c = hit.symbol_chunk
            lines.append(
                f"  [{i}] {c.location_breadcrumb} (BM25 score: {hit.bm25_score:.3f})\n"
                f"      Signature: {c.signature or 'N/A'}"
            )
        return "\n".join(lines)

    def _tool_find_references(self, symbol: str) -> str:
        """
        Find callers and callees of a symbol via the KùzuDB knowledge graph.

        Why graph traversal: This uses the deterministic call-graph edges stored
        in KùzuDB (Phase 3) rather than LLM inference. The graph was built from
        AST-extracted call sites, so the relationships are structurally verified.
        """
        # Get symbol's graph neighbors
        matches = self.graph_engine.get_symbols_by_name(symbol, limit=1)
        if not matches:
            return f"Symbol '{symbol}' not found in the knowledge graph."

        chunk = matches[0]
        symbol_id = f"{chunk.repo_id}:{chunk.file_path}:{chunk.qualified_name}"

        neighbors = self.graph_engine.get_symbol_neighbors(symbol_id, hops=1)

        lines = [
            f"References for '{chunk.qualified_name}' ({chunk.location_breadcrumb}):\n"
        ]

        # Format outgoing (callees)
        outgoing = neighbors.get("outgoing", [])
        if outgoing:
            lines.append(f"  CALLS ({len(outgoing)} callees):")
            for edge in outgoing[:8]:
                target = edge.get("target_name", edge.get("target_id", "?"))
                rel = edge.get("relation_type", "CALLS")
                lines.append(f"    → {target} [{rel}]")
        else:
            lines.append("  CALLS: none found")

        # Format incoming (callers)
        incoming = neighbors.get("incoming", [])
        if incoming:
            lines.append(f"\n  CALLED BY ({len(incoming)} callers):")
            for edge in incoming[:8]:
                source = edge.get("source_name", edge.get("source_id", "?"))
                rel = edge.get("relation_type", "CALLS")
                lines.append(f"    ← {source} [{rel}]")
        else:
            lines.append("\n  CALLED BY: none found")

        return "\n".join(lines)

    def _tool_read_file_lines(self, path: str, start: int, end: int) -> str:
        """
        Read exact source lines from a file in the repository.

        Why raw file reading: The agent sometimes needs to see code beyond what's
        stored in symbol chunks (e.g., imports at the top of a file, or code between
        two functions). This tool provides raw access with line numbers for citation.
        """
        start = int(start)
        end = int(end)

        # Clamp range to prevent excessive reads
        max_lines = 100
        if end - start + 1 > max_lines:
            end = start + max_lines - 1

        # Resolve file path
        resolved = None
        if self.repo_root:
            candidate = Path(self.repo_root) / path
            if candidate.exists():
                resolved = candidate

        if resolved is None:
            # Try as absolute path
            candidate = Path(path)
            if candidate.exists():
                resolved = candidate

        if resolved is None:
            return f"File not found: '{path}'"

        try:
            all_lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception as e:
            return f"Error reading file '{path}': {e}"

        total_lines = len(all_lines)
        # Clamp to file bounds
        start = max(1, min(start, total_lines))
        end = max(start, min(end, total_lines))

        numbered_lines = []
        for i in range(start - 1, end):
            numbered_lines.append(f"{i + 1:4d} | {all_lines[i]}")

        header = f"File: {path} (lines {start}-{end} of {total_lines})"
        return header + "\n" + "-" * 60 + "\n" + "\n".join(numbered_lines)

    def _tool_get_call_chain(self, entry_symbol: str) -> str:
        """
        Trace the full call hierarchy from an entry symbol.

        Why deterministic graph traversal: The call chain is resolved through
        KùzuDB Cypher queries over AST-extracted CALLS edges. No LLM inference
        is involved, so the chain is 100% structurally accurate.
        """
        hierarchy = self.graph_engine.trace_call_hierarchy(
            symbol_name=entry_symbol, direction="both", max_depth=3
        )

        if not hierarchy:
            return f"No call hierarchy found for '{entry_symbol}'."

        lines = [
            f"Call Hierarchy for '{hierarchy.qualified_name}'\n"
            f"  Location: {hierarchy.file_path}:L{hierarchy.start_line}-L{hierarchy.end_line}\n"
        ]

        # Render downstream callees as tree
        if hierarchy.callees:
            lines.append("  DOWNSTREAM CALLEES:")
            self._render_hierarchy_tree(hierarchy.callees, lines, indent=4, direction="→")

        # Render upstream callers as tree
        if hierarchy.callers:
            lines.append("\n  UPSTREAM CALLERS:")
            self._render_hierarchy_tree(hierarchy.callers, lines, indent=4, direction="←")

        if not hierarchy.callees and not hierarchy.callers:
            lines.append("  No callers or callees found in graph.")

        return "\n".join(lines)

    def _render_hierarchy_tree(
        self,
        items: List,
        output: List[str],
        indent: int = 4,
        direction: str = "→",
    ) -> None:
        """Recursively render call hierarchy items as indented tree."""
        prefix = " " * indent
        for item in items:
            output.append(
                f"{prefix}{direction} {item.qualified_name} "
                f"({item.file_path}:L{item.start_line}-L{item.end_line})"
            )
            # Recurse into children
            children = item.callees if direction == "→" else item.callers
            if children:
                self._render_hierarchy_tree(children, output, indent + 4, direction)

    def _tool_get_git_blame(self, path: str, line: int) -> str:
        """
        Get Git blame for a specific file and line number.

        Why line-level blame: For temporal reasoning (Mode 4), the agent needs to
        know who changed a specific line and why. This connects code to its
        version control history for root-cause analysis.
        """
        line = int(line)

        if not self.git_extractor:
            return "Git history not available (repository root not configured or not a Git repo)."

        blame = self.git_extractor.get_blame_for_line(path, line)
        if not blame:
            return f"No blame data found for {path}:L{line}."

        date_str = blame.authored_datetime.isoformat() if blame.authored_datetime else "unknown"

        return (
            f"Git Blame for {path}:L{line}\n"
            f"  Commit: {blame.commit_sha[:7]}\n"
            f"  Author: {blame.author_name} <{blame.author_email}>\n"
            f"  Date:   {date_str}\n"
            f"  Line:   {blame.line_content.strip()}"
        )

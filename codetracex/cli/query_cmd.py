"""
Grounded QA CLI command execution with citation formatting.
"""

from __future__ import annotations

import json
import sys
from typing import Optional

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger
from codetracex.cli.theme import render_code_snippet
from codetracex.cli.editor import open_in_editor


def run_query(
    query: str,
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    as_json: bool = False,
    auto_open_first: bool = False,
):
    """Execute Grounded QA with strict evidence citations."""
    settings = get_settings()
    engine = ReasoningEngine(settings=settings)

    if not as_json:
        console.print(f"[bold cyan]Asking Codebase:[/bold cyan] {query}\n")

    with console.status("[bold green]Synthesizing grounded answer...[/bold green]", spinner="dots"):
        result = engine.grounded_qa(
            query=query,
            repo_id=repo_id,
            model=model,
            max_context_tokens=max_tokens,
        )

    if as_json:
        out = {
            "query": result.query,
            "answer": result.answer,
            "confidence": result.confidence,
            "model_used": result.model_used,
            "latency_seconds": result.latency_seconds,
            "citations": [
                {
                    "file_path": c.file_path,
                    "symbol_name": c.symbol_name,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "relevance_score": c.relevance_score,
                }
                for c in result.citations
            ],
        }
        print(json.dumps(out, indent=2))
        return

    # Render Answer Panel
    answer_panel = Panel(
        result.answer,
        title=f"[bold green]Grounded Answer[/bold green] [dim](Confidence: {result.confidence:.0%})[/dim]",
        border_style="green",
        subtitle=f"[dim]Model: {result.model_used} | Latency: {result.latency_seconds:.2f}s[/dim]",
        subtitle_align="right",
    )
    console.print(answer_panel)

    # Render Citations Table
    if result.citations:
        table = Table(title="[Grounded Citations & Source Evidence]", header_style="bold cyan")
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("File & Line Range", style="bold white")
        table.add_column("Symbol", style="cyan")
        table.add_column("Relevance", justify="right", style="yellow")

        for idx, c in enumerate(result.citations, 1):
            line_str = f"{c.file_path}:{c.start_line}" if c.start_line == c.end_line else f"{c.file_path}:{c.start_line}-{c.end_line}"
            table.add_row(
                str(idx),
                line_str,
                c.symbol_name or "-",
                f"{c.relevance_score:.2f}" if c.relevance_score else "-",
            )
        console.print(table)

    # Render top code snippets if available in context
    if result.context_used and result.context_used.candidates:
        console.print("\n[bold cyan]Context Snippets Used:[/bold cyan]")
        for c in result.context_used.candidates[:3]:
            chunk = c.symbol_chunk
            console.print(
                render_code_snippet(
                    code=chunk.code_content,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    symbol_name=chunk.qualified_name,
                )
            )

    if auto_open_first and result.citations:
        first = result.citations[0]
        target = f"{first.file_path}:{first.start_line}"
        console.print(f"[dim]Opening primary citation: {target}[/dim]")
        open_in_editor(target)

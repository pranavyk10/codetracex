"""
CodeTraceX - Retrieval CLI Command
Interactive & Headless interface for running Hybrid Multi-Stage Retrieval & Graph Expansion.
"""

from __future__ import annotations

import json
from typing import Optional
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from codetracex.config.settings import get_settings
from codetracex.core.logger import console
from codetracex.retrieval.retriever import HybridRetriever


def run_retrieve(
    query: str,
    repo_id: Optional[str] = None,
    top_k: int = 5,
    enable_graph_expansion: bool = True,
    enable_reranking: bool = True,
    max_tokens: int = 4096,
    as_json: bool = False,
):
    """Execute hybrid retrieval and print rich terminal visualization."""
    settings = get_settings()
    retriever = HybridRetriever(settings=settings)

    with console.status("[bold cyan]Executing Hybrid Multi-Stage Retrieval Pipeline...[/bold cyan]"):
        result = retriever.retrieve(
            query=query,
            repo_id=repo_id,
            top_k=top_k,
            enable_graph_expansion=enable_graph_expansion,
            enable_reranking=enable_reranking,
            max_context_tokens=max_tokens,
        )

    if as_json:
        out = {
            "query": result.query,
            "repo_id": result.repo_id,
            "intent": result.intent.model_dump(),
            "total_latency_seconds": result.total_latency_seconds,
            "stage_latencies": result.stage_latencies,
            "graph_expansions_count": result.graph_expansions_count,
            "candidates": [
                {
                    "breadcrumb": c.location_breadcrumb,
                    "score": c.score,
                    "source": c.source,
                    "expansion_depth": c.expansion_depth,
                    "relationship_path": c.relationship_path,
                }
                for c in result.candidates
            ],
            "citations": [c.model_dump() for c in result.packed_context.citations],
            "formatted_context": result.packed_context.formatted_context,
        }
        console.print(json.dumps(out, indent=2))
        return

    # Render Intent Panel
    intent = result.intent
    intent_text = Text()
    intent_text.append("Intent: ", style="bold white")
    intent_text.append(f"{intent.intent_type.value.upper()}\n", style="bold green")
    intent_text.append(f"Confidence: ", style="bold white")
    intent_text.append(f"{intent.confidence * 100:.0f}%\n", style="bold cyan")
    if intent.target_symbol:
        intent_text.append(f"Target Symbol: ", style="bold white")
        intent_text.append(f"{intent.target_symbol}\n", style="yellow")
    if intent.target_route:
        intent_text.append(f"Target Route: ", style="bold white")
        intent_text.append(f"{intent.target_method or 'ANY'} {intent.target_route}\n", style="yellow")
    if intent.target_table:
        intent_text.append(f"Target Table: ", style="bold white")
        intent_text.append(f"{intent.target_table}\n", style="yellow")
    intent_text.append(f"Keywords: ", style="bold white")
    intent_text.append(f"{', '.join(intent.keywords)}\n", style="dim")
    intent_text.append(f"Reasoning: ", style="bold white")
    intent_text.append(f"{intent.reasoning or '-'}", style="italic dim")

    console.print(Panel(intent_text, title=f"[bold cyan]Query Classification: '{query}'[/bold cyan]", border_style="cyan"))

    # Render Candidate Table
    table = Table(title="[Retrieved Code Candidates & Topology Connections]", header_style="bold cyan")
    table.add_column("#", justify="center", style="bold cyan")
    table.add_column("Location Breadcrumb", style="bold white")
    table.add_column("Type", style="yellow")
    table.add_column("Score", justify="right", style="bold green")
    table.add_column("Source / Provenance", style="magenta")

    for idx, c in enumerate(result.candidates, 1):
        chunk = c.symbol_chunk
        prov = c.source
        if c.relationship_path:
            prov += f" ({c.relationship_path})"
        table.add_row(
            str(idx),
            chunk.location_breadcrumb,
            chunk.symbol_type.value,
            f"{c.score:.3f}",
            prov,
        )

    console.print(table)

    # Render Packed Code Snippets
    console.print("\n[bold green]Packed Bounded Context Window[/bold green] [dim](Line-Numbered for Strict Grounding):[/dim]")
    for idx, c in enumerate(result.candidates[:3], 1):
        chunk = c.symbol_chunk
        title = f"[CONTEXT {idx}] {chunk.file_path}:L{chunk.start_line}-L{chunk.end_line} [{chunk.symbol_type.value}: {chunk.qualified_name}]"
        lang_str = chunk.language.value if chunk.language else "python"
        syntax = Syntax(chunk.code_content, lang_str, line_numbers=True, start_line=chunk.start_line, theme="monokai")
        console.print(Panel(syntax, title=title, subtitle=f"Score: {c.score:.2f} | Source: {c.source}", border_style="green"))

    # Render Latency & Metrics Footer
    timing_str = " | ".join([f"{k}: {v*1000:.1f}ms" for k, v in result.stage_latencies.items()])
    metrics_text = Text()
    metrics_text.append(f"Total Latency: ", style="bold white")
    metrics_text.append(f"{result.total_latency_seconds * 1000:.1f} ms  ", style="bold green")
    metrics_text.append(f"Graph Expansions: ", style="bold white")
    metrics_text.append(f"{result.graph_expansions_count}  ", style="bold cyan")
    metrics_text.append(f"Packed Lines: ", style="bold white")
    metrics_text.append(f"{result.packed_context.total_lines} lines (~{result.packed_context.estimated_tokens} tokens)\n", style="bold yellow")
    metrics_text.append(f"Stages: {timing_str}", style="dim")

    console.print(Panel(metrics_text, title="Retrieval Performance & Context Budget", border_style="dim"))

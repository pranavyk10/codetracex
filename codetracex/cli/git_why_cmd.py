"""
Temporal Git History Reasoning CLI command execution.
"""

from __future__ import annotations

import json
from typing import Optional

from rich.panel import Panel
from rich.table import Table

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.cli.editor import parse_file_target
from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger


def run_git_why(
    target_or_query: str,
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
    as_json: bool = False,
):
    """Execute temporal Git reasoning to explain why code was written or modified."""
    settings = get_settings()
    engine = ReasoningEngine(settings=settings)

    # Check if target_or_query is a file[:line] pattern or a question
    target_file = None
    target_line = None
    query = target_or_query

    parsed_file, parsed_line = parse_file_target(target_or_query)
    # If the string looks like a file path (has extension or contains / or \)
    if "." in parsed_file or "/" in parsed_file or "\\" in parsed_file:
        target_file = parsed_file
        target_line = parsed_line
        query = f"Why was {target_file}" + (f" at line {target_line}" if target_line else "") + " written or modified this way?"

    if not as_json:
        console.print(f"[bold cyan]Temporal Git History Reasoning[/bold cyan]")
        if target_file:
            console.print(f"[bold white]Target File:[/bold white] {target_file}" + (f":{target_line}" if target_line else ""))
        console.print(f"[bold yellow]Reasoning Objective:[/bold yellow] {query}\n")

    with console.status("[bold green]Analyzing Git commits, diffs, and blame history...[/bold green]", spinner="dots"):
        result = engine.temporal_reasoning(
            query=query,
            target_file=target_file,
            target_line=target_line,
            repo_id=repo_id,
            model=model,
        )

    if as_json:
        out = {
            "query": result.query,
            "answer": result.answer,
            "latency_seconds": result.latency_seconds,
            "commits": [
                {
                    "sha": c.commit_sha,
                    "author": c.author,
                    "date": c.date,
                    "message": c.message,
                    "relevance": c.relevance,
                }
                for c in result.relevant_commits
            ],
            "blame_insights": result.blame_insights,
            "citations": [
                {
                    "file_path": c.file_path,
                    "symbol_name": c.symbol_name,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                }
                for c in result.citations
            ],
        }
        print(json.dumps(out, indent=2))
        return

    # Render Rationale Panel
    console.print(Panel(
        result.answer,
        title="[bold green]Historical Context & Architectural Rationale[/bold green]",
        border_style="green",
        subtitle=f"[dim]Latency: {result.latency_seconds:.2f}s[/dim]",
        subtitle_align="right",
    ))

    # Render Relevant Commits Table
    if result.relevant_commits:
        table = Table(title="[Relevant Historical Commits & Authors]", header_style="bold cyan")
        table.add_column("SHA", style="bold yellow", width=8)
        table.add_column("Author", style="cyan")
        table.add_column("Date", style="dim")
        table.add_column("Commit Message", style="white")

        for c in result.relevant_commits[:10]:
            table.add_row(c.commit_sha, c.author, c.date[:10] if len(c.date) >= 10 else c.date, c.message)
        console.print(table)

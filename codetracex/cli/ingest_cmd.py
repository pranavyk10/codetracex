"""
CodeTraceX - CLI Ingestion Command
Runs AST parsing and structural repository ingestion with Rich terminal visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from codetracex.core.logger import console
from codetracex.graph.graph_engine import GraphEngine
from codetracex.ingestion.pipeline import IngestionPipeline
from codetracex.ingestion.schema import RepositoryIngestResult


def run_ingest(
    path: str = ".",
    repo_id: Optional[str] = None,
    include_git: bool = True,
    max_commits: int = 50,
    build_graph: bool = True,
    skip_embeddings: bool = False,
    output_json: Optional[str] = None,
) -> Tuple[RepositoryIngestResult, Optional[dict]]:
    """
    Execute repository scanning, AST symbol extraction, and Knowledge Graph indexing.
    """
    target_path = Path(path).resolve()
    if not target_path.exists():
        console.print(f"[bold red]Error:[/bold red] Target path '{target_path}' does not exist.")
        raise FileNotFoundError(f"Path not found: {target_path}")

    actual_repo_id = repo_id or target_path.name
    console.print(
        Panel(
            f"[bold cyan]Scanning & Ingesting Repository:[/bold cyan] [green]{target_path}[/green]\n"
            f"[bold white]Repo ID:[/bold white] {actual_repo_id} | [bold white]Git Ingestion:[/bold white] {'Enabled' if include_git else 'Disabled'} | "
            f"[bold white]Knowledge Graph:[/bold white] {'Enabled (BM25 + KùzuDB' + ('' if skip_embeddings else ' + LanceDB') + ')' if build_graph else 'Disabled'}",
            title="[CodeTraceX] Structural Ingestion & Knowledge Graph Pipeline",
            border_style="cyan",
        )
    )

    pipeline = IngestionPipeline(root_path=target_path, repo_id=actual_repo_id)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Parsing AST symbols...", total=100)

        def on_progress(current: int, total: int, current_file: str):
            progress.update(
                task,
                total=total,
                completed=current,
                description=f"Parsing: [cyan]{current_file[:40]}[/cyan]",
            )

        result = pipeline.run(
            include_git=include_git,
            max_commits=max_commits,
            progress_callback=on_progress,
        )

    # Render Ingestion Summary Table
    summary_table = Table(title="[Repository Ingestion Summary]", header_style="bold cyan")
    summary_table.add_column("Metric", style="white")
    summary_table.add_column("Value", style="bold green")

    summary_table.add_row("Root Directory", str(result.root_path))
    summary_table.add_row("Repository ID", result.repo_id)
    summary_table.add_row("Files Scanned & Parsed", str(result.total_files_parsed))
    summary_table.add_row("Total Symbols Extracted", str(result.total_symbols))
    summary_table.add_row("Git History Ingested", f"{len(result.git_commits)} commits" if result.git_available else "Not a Git repo")
    summary_table.add_row("AST Pipeline Duration", f"{result.duration_seconds:.2f}s")
    console.print(summary_table)

    # 2. Knowledge Graph Indexing
    graph_summary = None
    if build_graph:
        console.print("\n[bold cyan]Building Code Knowledge Graph (BM25 + Vectors + KùzuDB)...[/bold cyan]")
        graph_engine = GraphEngine()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            g_task = progress.add_task("Indexing Knowledge Graph...", total=100)

            def on_graph_progress(desc: str, current: int, total: int):
                progress.update(g_task, total=total, completed=current, description=f"[cyan]{desc}[/cyan]")

            graph_summary = graph_engine.index_repository(
                ingest_result=result,
                skip_embeddings=skip_embeddings,
                progress_callback=on_graph_progress,
            )

        # Render Knowledge Graph Stats Table
        graph_table = Table(title="[Code Knowledge Graph Index Summary]", header_style="bold green")
        graph_table.add_column("Graph Store / Entity", style="cyan")
        graph_table.add_column("Indexed Count", justify="right", style="bold white")

        graph_table.add_row("SQLite FTS5 (BM25 Symbols)", str(graph_summary.get("symbols_indexed_bm25", 0)))
        graph_table.add_row("LanceDB (Vector Embeddings)", str(graph_summary.get("symbols_indexed_vector", 0)))
        graph_table.add_row("KùzuDB (Graph Nodes)", str(graph_summary.get("graph_nodes_inserted", 0)))
        graph_table.add_row("KùzuDB (Relationships/Edges)", str(graph_summary.get("graph_edges_inserted", 0)))
        graph_table.add_row("Total Graph Build Time", f"{graph_summary.get('duration_seconds', 0.0):.2f}s")
        console.print(graph_table)

    # Render Symbols by Type
    if result.symbols_by_type:
        type_table = Table(title="[Extracted Symbols by Type]", header_style="bold yellow")
        type_table.add_column("Symbol Type", style="yellow")
        type_table.add_column("Count", justify="right", style="bold white")

        for sym_type, count in sorted(result.symbols_by_type.items(), key=lambda x: x[1], reverse=True):
            type_table.add_row(sym_type.replace("_", " ").title(), str(count))
        console.print(type_table)

    # Optional JSON output
    if output_json:
        out_path = Path(output_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[bold green]Saved ingestion metadata to:[/bold green] {out_path}")

    return result, graph_summary


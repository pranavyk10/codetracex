"""Main CLI entrypoint for CodeTraceX."""

import sys
from typing import Optional, List
import typer
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codetracex import __version__
from codetracex.config.settings import get_settings
from codetracex.core.logger import console
from codetracex.models.base import ChatMessage
from codetracex.models.llm_client import LLMClient, OllamaProvider
from codetracex.cli.doctor import run_doctor
from codetracex.cli.benchmark_cmd import run_benchmark_suite
from codetracex.cli.ingest_cmd import run_ingest
from codetracex.cli.retrieve_cmd import run_retrieve
from codetracex.cli.query_cmd import run_query
from codetracex.cli.investigate_cmd import run_investigate
from codetracex.cli.impact_cmd import run_impact
from codetracex.cli.git_why_cmd import run_git_why
from codetracex.cli.eval_cmd import run_eval
from codetracex.cli.editor import open_in_editor, set_preferred_editor, detect_installed_editors, get_preferred_editor
from codetracex.cli.theme import get_active_theme, set_active_theme, AVAILABLE_THEMES
from codetracex.cli.repl import run_repl

app = typer.Typer(
    name="codetracex",
    help="CodeTraceX: Production Codebase Intelligence & Software Engineering Graph-RAG Platform",
    add_completion=False,
    invoke_without_command=True,
)


def print_banner():
    """Print clean ASCII / Rich Banner."""
    banner_text = Text()
    banner_text.append("[CodeTraceX] ", style="bold cyan")
    banner_text.append(f"v{__version__} ", style="bold white")
    banner_text.append("-- Codebase Intelligence & Graph RAG Engine\n", style="dim")
    banner_text.append("Engineered for 100% Local GPU Inference (RTX 3050 4GB / 16GB RAM)", style="italic green")
    console.print(Panel(banner_text, border_style="cyan"))


@app.callback()
def main_callback(
    ctx: typer.Context,
    version_flag: bool = typer.Option(False, "--version", "-v", help="Display version and exit"),
):
    """Entrypoint callback. If no subcommand provided, launch interactive REPL."""
    if version_flag:
        console.print(f"[bold cyan]CodeTraceX[/bold cyan] version [green]{__version__}[/green]")
        raise typer.Exit()

    if ctx.invoked_subcommand is None:
        # Default behavior: start interactive REPL
        run_repl()


@app.command()
def repl(
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
):
    """Launch interactive terminal REPL shell with slash commands and auto-completion."""
    run_repl(repo_id=repo_id, model=model)


@app.command()
def query(
    query_str: str = typer.Argument(..., help="Question or query to ask the codebase"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Max context tokens"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON for CI/CD"),
    open_first: bool = typer.Option(False, "--open", "-o", help="Open primary citation in code editor"),
):
    """Ask questions with 100% grounded citations and line-range code snippets."""
    if not as_json:
        print_banner()
    run_query(
        query=query_str,
        repo_id=repo_id,
        model=model,
        max_tokens=max_tokens,
        as_json=as_json,
        auto_open_first=open_first,
    )


@app.command(name="ask")
def ask(
    query_str: str = typer.Argument(..., help="Question or query to ask the codebase"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON for CI/CD"),
):
    """Alias for 'query' command."""
    if not as_json:
        print_banner()
    run_query(query=query_str, repo_id=repo_id, model=model, as_json=as_json)


@app.command()
def investigate(
    query_str: str = typer.Argument(..., help="Investigation objective or hypothesis"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    max_steps: int = typer.Option(8, "--max-steps", "-s", help="Max ReAct investigation steps"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON for CI/CD"),
):
    """Run Autonomous Investigation Agent (ReAct) with live step tracing and tool calls."""
    if not as_json:
        print_banner()
    run_investigate(
        query=query_str,
        repo_id=repo_id,
        model=model,
        max_steps=max_steps,
        as_json=as_json,
    )


@app.command()
def impact(
    symbol: str = typer.Argument(..., help="Target function, class, or symbol name to analyze"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON for CI/CD"),
):
    """Compute blast radius and change risk for a target symbol."""
    if not as_json:
        print_banner()
    run_impact(symbol=symbol, repo_id=repo_id, model=model, as_json=as_json)


@app.command(name="git-why")
def git_why(
    target: str = typer.Argument(..., help="File:line or question explaining historical change rationale"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON for CI/CD"),
):
    """Trace historical Git commits, author blame, and architectural rationale."""
    if not as_json:
        print_banner()
    run_git_why(target_or_query=target, repo_id=repo_id, model=model, as_json=as_json)


@app.command(name="eval")
def eval_cmd(
    level: Optional[int] = typer.Option(None, "--level", "-l", help="Specific complexity level (1 to 8)"),
    max_cases: Optional[int] = typer.Option(None, "--max-cases", "-c", help="Max cases per level"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
    as_json: bool = typer.Option(False, "--json", help="Output results as structured JSON"),
    output_markdown: Optional[str] = typer.Option(None, "--output-markdown", "-o", help="Save markdown scorecard to file"),
):
    """Run the 8-Level RAG Evaluation Suite and generate performance scorecards."""
    if not as_json:
        print_banner()
    run_eval(
        level=level,
        max_cases=max_cases,
        repo_id=repo_id,
        model=model,
        as_json=as_json,
        output_markdown=output_markdown,
    )


@app.command(name="open")
def open_cmd(
    target: str = typer.Argument(..., help="File path with optional line number (e.g. app/main.py:42)"),
    editor: Optional[str] = typer.Option(None, "--editor", "-e", help="Editor key (code, cursor, nvim, vim, sublime, pycharm, idea)"),
):
    """Open file directly at line in your configured code editor."""
    success = open_in_editor(target, editor=editor)
    if success:
        console.print(f"[green]Opened {target} in editor.[/green]")


@app.command()
def theme(
    name: Optional[str] = typer.Argument(None, help="Theme name to activate"),
):
    """View or switch syntax highlighting color theme."""
    if not name:
        current = get_active_theme()
        console.print(f"[bold cyan]Current Active Theme:[/bold cyan] [green]{current}[/green]")
        table = Table(title="Available Syntax Highlighting Themes", header_style="bold cyan")
        table.add_column("Theme Name", style="white")
        table.add_column("Status", style="bold")
        for t in AVAILABLE_THEMES:
            is_active = "[green]Active[/green]" if t == current else "[dim]-[/dim]"
            table.add_row(t, is_active)
        console.print(table)
        console.print("[dim]Switch theme with: codetracex theme <theme_name>[/dim]")
    else:
        if set_active_theme(name):
            console.print(f"[green]Theme updated to:[/green] [bold]{name}[/bold]")
        else:
            console.print(f"[red]Unknown theme '{name}'. Available: {', '.join(AVAILABLE_THEMES)}[/red]")


@app.command()
def doctor():
    """Check hardware, GPU/VRAM acceleration, Ollama daemon, and provider configuration."""
    print_banner()
    run_doctor()


@app.command()
def benchmark(
    models: Optional[List[str]] = typer.Option(
        None, "--model", "-m", help="Specific model(s) to benchmark (e.g. qwen2.5-coder:3b)"
    ),
    skip_embeddings: bool = typer.Option(
        False, "--skip-embeddings", help="Skip embedding model benchmark"
    )
):
    """Run performance, token throughput (tokens/sec), and latency benchmarks."""
    print_banner()
    run_benchmark_suite(models=models, include_embeddings=not skip_embeddings)


@app.command()
def models():
    """List available local Ollama models and cloud fallback providers."""
    print_banner()
    settings = get_settings()
    ollama = OllamaProvider(base_url=settings.ollama_base_url)

    table = Table(title="Available Model Catalog", header_style="bold cyan")
    table.add_column("Provider", style="cyan")
    table.add_column("Model Identifier", style="white")
    table.add_column("Type / Role", style="yellow")
    table.add_column("Status", style="bold")

    # Local Ollama Models
    if ollama.is_available():
        installed = ollama.list_models()
        for m in installed:
            role = "Primary LLM" if m == settings.default_model else ("Reasoning LLM" if m == settings.reasoning_model else "General LLM")
            table.add_row("Ollama (Local)", m, role, "[green]Installed & Ready[/green]")
        if not installed:
            table.add_row("Ollama (Local)", "No models installed", "-", "[yellow]Run `ollama pull qwen2.5-coder:3b`[/yellow]")
    else:
        table.add_row("Ollama (Local)", "Daemon unreachable", "-", "[red]Offline[/red]")

    # Cloud Providers
    if settings.groq_api_key:
        table.add_row("Groq (Cloud)", "llama-3.3-70b-versatile", "High-speed Cloud LLM", "[green]API Key Configured[/green]")
    if settings.gemini_api_key:
        table.add_row("Gemini (Cloud)", "gemini-2.0-flash", "Long-context Cloud LLM", "[green]API Key Configured[/green]")
    if settings.openai_api_key:
        table.add_row("OpenAI (Cloud)", "gpt-4o-mini", "Cloud Fallback", "[green]API Key Configured[/green]")

    console.print(table)


@app.command()
def chat(
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Single prompt to execute directly"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Target model identifier"),
):
    """Interact with the configured LLM directly in your terminal with streaming output."""
    settings = get_settings()
    llm_client = LLMClient()
    selected_model = model or settings.default_model

    if prompt:
        console.print(f"[bold cyan]Model:[/bold cyan] {selected_model}")
        console.print(f"[bold yellow]Query:[/bold yellow] {prompt}\n")
        console.print("[bold green]Response:[/bold green]")
        messages = [ChatMessage(role="user", content=prompt)]
        for chunk in llm_client.stream_chat(messages, model=selected_model):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        console.print("\n")
        return

    # Interactive REPL mode
    print_banner()
    console.print(f"[bold cyan]Interactive Terminal Session[/bold cyan] using [green]{selected_model}[/green]")
    console.print("[dim]Type 'exit' or 'quit' to end session.[/dim]\n")

    history: List[ChatMessage] = [
        ChatMessage(role="system", content="You are CodeTraceX, an elite software engineering and codebase intelligence assistant.")
    ]

    while True:
        try:
            user_input = console.input("[bold cyan]codetracex > [/bold cyan]").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                console.print("[yellow]Exiting CodeTraceX session. Goodbye![/yellow]")
                break

            history.append(ChatMessage(role="user", content=user_input))
            console.print("\n[bold green]Assistant:[/bold green]")
            full_response = []
            for chunk in llm_client.stream_chat(history, model=selected_model):
                sys.stdout.write(chunk)
                sys.stdout.flush()
                full_response.append(chunk)
            console.print("\n")
            history.append(ChatMessage(role="assistant", content="".join(full_response)))
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Session interrupted.[/yellow]")
            break


@app.command()
def ingest(
    path: str = typer.Argument(".", help="Path to repository root to ingest"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Custom identifier for repository"),
    include_git: bool = typer.Option(True, "--git/--no-git", help="Extract Git commit history and churn stats"),
    max_commits: int = typer.Option(50, "--max-commits", "-c", help="Max commits to extract from Git log"),
    skip_embeddings: bool = typer.Option(False, "--skip-embeddings", help="Skip vector embeddings generation"),
    skip_graph: bool = typer.Option(False, "--skip-graph", help="Skip building Knowledge Graph"),
    output_json: Optional[str] = typer.Option(None, "--output-json", "-o", help="Save extracted symbols and stats to a JSON file"),
):
    """Scan and ingest repository codebase into AST symbol chunks & build Knowledge Graph."""
    print_banner()
    run_ingest(
        path=path,
        repo_id=repo_id,
        include_git=include_git,
        max_commits=max_commits,
        build_graph=not skip_graph,
        skip_embeddings=skip_embeddings,
        output_json=output_json,
    )


@app.command()
def index(
    path: str = typer.Argument(".", help="Path to repository root to index"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Custom identifier for repository"),
    skip_embeddings: bool = typer.Option(False, "--skip-embeddings", help="Skip vector embeddings generation"),
):
    """Index repository into Knowledge Graph (AST Symbols + SQLite BM25 + LanceDB + KùzuDB)."""
    print_banner()
    run_ingest(
        path=path,
        repo_id=repo_id,
        include_git=True,
        build_graph=True,
        skip_embeddings=skip_embeddings,
    )


@app.command()
def trace(
    symbol: str = typer.Argument(..., help="Function name or API route to trace"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    depth: int = typer.Option(3, "--depth", "-d", help="Max traversal depth"),
):
    """Deterministically trace call hierarchy tree (upstream callers & downstream callees)."""
    print_banner()
    from codetracex.graph.graph_engine import GraphEngine
    from rich.tree import Tree

    engine = GraphEngine()
    tree_item = engine.trace_call_hierarchy(symbol_name=symbol, repo_id=repo_id, max_depth=depth)

    if not tree_item:
        console.print(f"[bold yellow]No call hierarchy found for symbol:[/bold yellow] [red]{symbol}[/red]")
        return

    root_tree = Tree(f"[bold cyan]{tree_item.qualified_name}[/bold cyan] [dim]({tree_item.file_path}:L{tree_item.start_line})[/dim]")

    if tree_item.callees:
        callees_branch = root_tree.add("[bold green]Downstream Calls (Callees)[/bold green]")
        for c in tree_item.callees:
            c_node = callees_branch.add(f"[green]{c.qualified_name}[/green] [dim]({c.file_path}:L{c.start_line})[/dim]")
            for sub in c.callees:
                c_node.add(f"[dim green]{sub.qualified_name}[/dim green] [dim]({sub.file_path}:L{sub.start_line})[/dim]")

    if tree_item.callers:
        callers_branch = root_tree.add("[bold magenta]Upstream Callers[/bold magenta]")
        for c in tree_item.callers:
            c_node = callers_branch.add(f"[magenta]{c.qualified_name}[/magenta] [dim]({c.file_path}:L{c.start_line})[/dim]")
            for sub in c.callers:
                c_node.add(f"[dim magenta]{sub.qualified_name}[/dim magenta] [dim]({sub.file_path}:L{sub.start_line})[/dim]")

    console.print(Panel(root_tree, title=f"Deterministic Call Hierarchy: {symbol}", border_style="cyan"))


@app.command()
def graph(
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    show_routes: bool = typer.Option(False, "--routes", help="List all resolved API routes"),
    show_tables: bool = typer.Option(False, "--tables", help="List database table impacts"),
):
    """Display Knowledge Graph statistics, API routes, or database table relationships."""
    print_banner()
    from codetracex.graph.graph_engine import GraphEngine

    engine = GraphEngine()

    if show_routes:
        routes = engine.get_route_mappings(repo_id=repo_id)
        table = Table(title="[Resolved API Endpoints & Route Mappings]", header_style="bold cyan")
        table.add_column("HTTP Method", style="bold green")
        table.add_column("Route Path", style="bold white")
        table.add_column("Handler Function", style="yellow")
        table.add_column("Location", style="dim")
        table.add_column("Downstream Calls", style="cyan")

        for r in routes:
            calls_str = ", ".join(r.downstream_calls[:3]) if r.downstream_calls else "-"
            table.add_row(r.http_method, r.route_path, r.handler_qualified_name, f"{r.file_path}:{r.start_line}", calls_str)
        console.print(table)
        return

    if show_tables:
        impacts = engine.get_table_impact(repo_id=repo_id)
        table = Table(title="[Database Table Side-Effects & Modifiers]", header_style="bold yellow")
        table.add_column("Table Name", style="bold yellow")
        table.add_column("Modifying Functions", style="white")
        table.add_column("Triggering Routes", style="cyan")

        for imp in impacts:
            funcs_str = ", ".join([f"{f['name']} ({f['operation']})" for f in imp.modifying_functions[:4]]) or "-"
            routes_str = ", ".join([f"{r.http_method} {r.route_path}" for r in imp.exposing_routes[:3]]) or "-"
            table.add_row(imp.table_name, funcs_str, routes_str)
        console.print(table)
        return

    # Default: Show Graph Statistics
    stats = engine.get_repository_stats(repo_id=repo_id)
    table = Table(title=f"[Code Knowledge Graph Statistics: {stats['repo_id']}]", header_style="bold green")
    table.add_column("Subsystem / Entity", style="cyan")
    table.add_column("Count", justify="right", style="bold white")

    table.add_row("SQLite FTS5 Indexed Symbols", str(stats["lexical_symbols_count"]))
    table.add_row("LanceDB Vector Embeddings", str(stats["vector_embeddings_count"]))
    table.add_row("KùzuDB Total Graph Nodes", str(stats["graph_nodes_total"]))
    table.add_row("  ├── Files", str(stats["files_count"]))
    table.add_row("  ├── Functions / Methods", str(stats["functions_count"]))
    table.add_row("  ├── Classes / Interfaces", str(stats["classes_count"]))
    table.add_row("  ├── API Endpoints", str(stats["routes_count"]))
    table.add_row("  ├── Database Tables", str(stats["tables_count"]))
    table.add_row("  └── Git Commits", str(stats["commits_count"]))
    table.add_row("KùzuDB Total Relationships (Edges)", str(stats["graph_edges_total"]))

    console.print(table)


@app.command()
def retrieve(
    query_str: str = typer.Argument(..., help="Query string or symbol/route to retrieve context for"),
    repo_id: Optional[str] = typer.Option(None, "--repo-id", "-r", help="Repository identifier"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of top candidates to retrieve"),
    no_graph: bool = typer.Option(False, "--no-graph", help="Disable KùzuDB graph expansion"),
    no_rerank: bool = typer.Option(False, "--no-rerank", help="Disable cross-encoder reranker"),
    max_tokens: int = typer.Option(4096, "--max-tokens", help="Maximum context token budget"),
    as_json: bool = typer.Option(False, "--json", help="Output retrieved results as structured JSON"),
):
    """Retrieve grounded codebase context using Hybrid Multi-Stage Retrieval & Graph Expansion."""
    if not as_json:
        print_banner()
    run_retrieve(
        query=query_str,
        repo_id=repo_id,
        top_k=top_k,
        enable_graph_expansion=not no_graph,
        enable_reranking=not no_rerank,
        max_tokens=max_tokens,
        as_json=as_json,
    )


@app.command()
def version():
    """Display CodeTraceX version and runtime information."""
    console.print(f"[bold cyan]CodeTraceX[/bold cyan] version [green]{__version__}[/green]")


if __name__ == "__main__":
    app()

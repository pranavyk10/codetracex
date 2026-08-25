"""
Interactive Terminal REPL for CodeTraceX.
Provides a rich developer-native prompt with auto-completion, slash commands,
syntax highlighting, and seamless editor integration.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import List, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style as PtStyle
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codetracex import __version__
from codetracex.cli.doctor import run_doctor
from codetracex.cli.editor import (
    SUPPORTED_EDITORS,
    detect_installed_editors,
    get_preferred_editor,
    open_in_editor,
    set_preferred_editor,
)
from codetracex.cli.eval_cmd import run_eval
from codetracex.cli.git_why_cmd import run_git_why
from codetracex.cli.impact_cmd import run_impact
from codetracex.cli.ingest_cmd import run_ingest
from codetracex.cli.investigate_cmd import run_investigate
from codetracex.cli.query_cmd import run_query
from codetracex.cli.retrieve_cmd import run_retrieve
from codetracex.cli.theme import (
    AVAILABLE_THEMES,
    get_active_theme,
    set_active_theme,
)
from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger
from codetracex.graph.graph_engine import GraphEngine
from codetracex.models.llm_client import LLMClient, OllamaProvider

# History and config directory
_CONFIG_DIR = Path.home() / ".codetracex"
_HISTORY_FILE = _CONFIG_DIR / "history"

# Slash command definitions with documentation
COMMANDS_HELP = {
    "/ask": "Grounded question answering with strict citations (/ask <query>)",
    "/query": "Alias for /ask",
    "/investigate": "Autonomous ReAct agent investigation (/investigate <query>)",
    "/trace": "Trace call hierarchy tree for a symbol or route (/trace <symbol>)",
    "/impact": "Compute blast radius and change risk (/impact <symbol>)",
    "/git-why": "Temporal Git reasoning for a file or decision (/git-why <file:line>)",
    "/retrieve": "Retrieve raw context snippets using hybrid search (/retrieve <query>)",
    "/index": "Ingest & index repository into Knowledge Graph (/index [path])",
    "/graph": "Show Knowledge Graph statistics or API routes (/graph [--routes/--tables])",
    "/eval": "Run RAG evaluation suite across complexity levels (/eval [level])",
    "/benchmark": "Run hardware throughput and latency benchmark (/benchmark)",
    "/open": "Open file at line in your code editor (/open <file:line>)",
    "/editor": "View or switch preferred editor (/editor [code|cursor|nvim|vim|sublime])",
    "/theme": "View or switch syntax highlighting theme (/theme [dracula|monokai|etc])",
    "/models": "List available LLM models and change active model (/models [name])",
    "/doctor": "Check system hardware, VRAM, and provider connections",
    "/clear": "Clear the terminal screen",
    "/help": "Show this command reference table",
    "/exit": "Exit CodeTraceX interactive REPL",
    "/quit": "Exit CodeTraceX interactive REPL",
}


class SlashCommandCompleter(Completer):
    """Auto-completer for CodeTraceX slash commands and parameters."""

    def get_completions(self, document: Document, complete_event):
        text = document.text_before_cursor
        stripped = text.strip()

        if text.startswith("/"):
            # Completing slash command
            words = text.split()
            if len(words) == 1 and not text.endswith(" "):
                prefix = words[0].lower()
                for cmd, desc in COMMANDS_HELP.items():
                    if cmd.startswith(prefix):
                        yield Completion(cmd, start_position=-len(prefix), display_meta=desc)
            elif len(words) >= 1:
                cmd = words[0].lower()
                # Secondary completion for theme
                if cmd == "/theme" and (len(words) == 1 or (len(words) == 2 and not text.endswith(" "))):
                    sub = words[1].lower() if len(words) == 2 else ""
                    for th in AVAILABLE_THEMES:
                        if th.startswith(sub):
                            yield Completion(th, start_position=-len(sub), display_meta="theme")
                # Secondary completion for editor
                elif cmd == "/editor" and (len(words) == 1 or (len(words) == 2 and not text.endswith(" "))):
                    sub = words[1].lower() if len(words) == 2 else ""
                    for ed in SUPPORTED_EDITORS.keys():
                        if ed.startswith(sub):
                            yield Completion(ed, start_position=-len(sub), display_meta="editor")


def print_repl_banner(active_model: str):
    """Render startup banner for REPL."""
    theme = get_active_theme()
    editor = get_preferred_editor() or "auto"
    banner_text = Text()
    banner_text.append("[CodeTraceX] ", style="bold cyan")
    banner_text.append(f"v{__version__} Interactive REPL\n", style="bold white")
    banner_text.append(f"Active Model: {active_model} | Theme: {theme} | Editor: {editor}\n", style="dim")
    banner_text.append("Type any query to ask codebase, or /help for slash commands.", style="italic green")
    console.print(Panel(banner_text, border_style="cyan"))


def print_help_table():
    """Render rich help table with slash commands."""
    table = Table(title="[CodeTraceX Slash Command Reference]", header_style="bold cyan")
    table.add_column("Command", style="bold yellow", width=18)
    table.add_column("Description & Usage", style="white")

    for cmd, desc in COMMANDS_HELP.items():
        if cmd in ("/quit", "/query"):
            continue
        table.add_row(cmd, desc)

    console.print(table)
    console.print("\n[dim italic]Tip: You can also type natural language questions directly without a leading slash.[/dim italic]\n")


def run_repl(
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
):
    """
    Launch interactive REPL session powered by Prompt Toolkit and Rich.
    """
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    active_model = model or settings.default_model

    print_repl_banner(active_model)

    history = FileHistory(str(_HISTORY_FILE))
    completer = SlashCommandCompleter()

    pt_style = PtStyle.from_dict({
        "prompt": "ansicyan bold",
        "model": "ansigreen",
    })

    session = PromptSession(
        history=history,
        completer=completer,
        style=pt_style,
    )

    while True:
        try:
            prompt_text = [
                ("class:prompt", "codetracex "),
                ("class:model", f"({active_model})"),
                ("class:prompt", " > "),
            ]
            user_input = session.prompt(prompt_text).strip()

            if not user_input:
                continue

            # Check exit
            if user_input.lower() in ("/exit", "/quit", "exit", "quit", "q"):
                console.print("[yellow]Exiting CodeTraceX. Happy hacking![/yellow]")
                break

            # Handle Slash Commands
            if user_input.startswith("/"):
                parts = shlex.split(user_input)
                cmd = parts[0].lower()
                args = parts[1:]

                if cmd in ("/help", "/?"):
                    print_help_table()

                elif cmd in ("/ask", "/query"):
                    if not args:
                        console.print("[yellow]Usage: /ask <your question>[/yellow]")
                    else:
                        run_query(" ".join(args), repo_id=repo_id, model=active_model)

                elif cmd == "/investigate":
                    if not args:
                        console.print("[yellow]Usage: /investigate <target query>[/yellow]")
                    else:
                        run_investigate(" ".join(args), repo_id=repo_id, model=active_model)

                elif cmd == "/trace":
                    if not args:
                        console.print("[yellow]Usage: /trace <symbol_name_or_route>[/yellow]")
                    else:
                        from rich.tree import Tree
                        engine = GraphEngine()
                        symbol = args[0]
                        tree_item = engine.trace_call_hierarchy(symbol_name=symbol, repo_id=repo_id)
                        if not tree_item:
                            console.print(f"[yellow]No call hierarchy found for symbol:[/yellow] [red]{symbol}[/red]")
                        else:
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

                elif cmd == "/impact":
                    if not args:
                        console.print("[yellow]Usage: /impact <symbol_name>[/yellow]")
                    else:
                        run_impact(args[0], repo_id=repo_id, model=active_model)

                elif cmd == "/git-why":
                    if not args:
                        console.print("[yellow]Usage: /git-why <file:line | query>[/yellow]")
                    else:
                        run_git_why(" ".join(args), repo_id=repo_id, model=active_model)

                elif cmd == "/retrieve":
                    if not args:
                        console.print("[yellow]Usage: /retrieve <query>[/yellow]")
                    else:
                        run_retrieve(" ".join(args), repo_id=repo_id)

                elif cmd == "/index":
                    target_path = args[0] if args else "."
                    run_ingest(path=target_path, repo_id=repo_id, build_graph=True)

                elif cmd == "/graph":
                    engine = GraphEngine()
                    show_routes = "--routes" in args
                    show_tables = "--tables" in args
                    if show_routes:
                        routes = engine.get_route_mappings(repo_id=repo_id)
                        table = Table(title="[Resolved API Endpoints & Route Mappings]", header_style="bold cyan")
                        table.add_column("Method", style="bold green")
                        table.add_column("Route", style="bold white")
                        table.add_column("Handler", style="yellow")
                        table.add_column("Location", style="dim")
                        for r in routes:
                            table.add_row(r.http_method, r.route_path, r.handler_qualified_name, f"{r.file_path}:{r.start_line}")
                        console.print(table)
                    elif show_tables:
                        impacts = engine.get_table_impact(repo_id=repo_id)
                        table = Table(title="[Database Table Side-Effects]", header_style="bold yellow")
                        table.add_column("Table Name", style="bold yellow")
                        table.add_column("Modifying Functions", style="white")
                        for imp in impacts:
                            funcs_str = ", ".join([f"{f['name']} ({f['operation']})" for f in imp.modifying_functions[:4]]) or "-"
                            table.add_row(imp.table_name, funcs_str)
                        console.print(table)
                    else:
                        stats = engine.get_repository_stats(repo_id=repo_id)
                        table = Table(title=f"[Code Knowledge Graph: {stats['repo_id']}]", header_style="bold green")
                        table.add_column("Entity", style="cyan")
                        table.add_column("Count", justify="right", style="bold white")
                        table.add_row("SQLite FTS5 Symbols", str(stats["lexical_symbols_count"]))
                        table.add_row("LanceDB Vectors", str(stats["vector_embeddings_count"]))
                        table.add_row("KùzuDB Nodes", str(stats["graph_nodes_total"]))
                        table.add_row("KùzuDB Edges", str(stats["graph_edges_total"]))
                        console.print(table)

                elif cmd == "/eval":
                    lvl = int(args[0]) if args and args[0].isdigit() else None
                    run_eval(level=lvl, repo_id=repo_id, model=active_model)

                elif cmd == "/benchmark":
                    from codetracex.cli.benchmark_cmd import run_benchmark_suite
                    run_benchmark_suite(models=[active_model])

                elif cmd == "/open":
                    if not args:
                        console.print("[yellow]Usage: /open <file_path:line_number>[/yellow]")
                    else:
                        target = args[0]
                        if open_in_editor(target):
                            console.print(f"[green]Opened {target} in editor.[/green]")

                elif cmd == "/editor":
                    if not args:
                        installed = detect_installed_editors()
                        current = get_preferred_editor() or "auto"
                        console.print(f"[bold cyan]Current Preferred Editor:[/bold cyan] [green]{current}[/green]")
                        console.print(f"[dim]Available on system: {', '.join(installed.keys()) or 'none'}[/dim]")
                        console.print("[dim]Change with: /editor <code|cursor|nvim|vim|sublime|pycharm|idea>[/dim]")
                    else:
                        ed = args[0].lower()
                        set_preferred_editor(ed)
                        console.print(f"[green]Preferred editor updated to:[/green] [bold]{ed}[/bold]")

                elif cmd == "/theme":
                    if not args:
                        current = get_active_theme()
                        console.print(f"[bold cyan]Current Syntax Theme:[/bold cyan] [green]{current}[/green]")
                        console.print(f"[dim]Available themes: {', '.join(AVAILABLE_THEMES)}[/dim]")
                        console.print("[dim]Change with: /theme <name>[/dim]")
                    else:
                        th = args[0].lower()
                        if set_active_theme(th):
                            console.print(f"[green]Theme updated to:[/green] [bold]{th}[/bold]")
                        else:
                            console.print(f"[red]Unknown theme '{th}'. Choose from: {', '.join(AVAILABLE_THEMES)}[/red]")

                elif cmd == "/models":
                    if not args:
                        ollama = OllamaProvider(base_url=settings.ollama_base_url)
                        table = Table(title="[Model Catalog]", header_style="bold cyan")
                        table.add_column("Provider", style="cyan")
                        table.add_column("Model Identifier", style="white")
                        table.add_column("Active", style="bold green")

                        if ollama.is_available():
                            for m in ollama.list_models():
                                is_act = "[bold green]YES[/bold green]" if m == active_model else "-"
                                table.add_row("Ollama (Local)", m, is_act)
                        if settings.groq_api_key:
                            table.add_row("Groq (Cloud)", "llama-3.3-70b-versatile", "[bold green]YES[/bold green]" if active_model == "llama-3.3-70b-versatile" else "-")
                        if settings.gemini_api_key:
                            table.add_row("Gemini (Cloud)", "gemini-2.0-flash", "[bold green]YES[/bold green]" if active_model == "gemini-2.0-flash" else "-")
                        if settings.openai_api_key:
                            table.add_row("OpenAI (Cloud)", "gpt-4o-mini", "[bold green]YES[/bold green]" if active_model == "gpt-4o-mini" else "-")
                        console.print(table)
                        console.print("[dim]Switch active model with: /models <model_name>[/dim]")
                    else:
                        active_model = args[0]
                        console.print(f"[green]Switched active model to:[/green] [bold]{active_model}[/bold]")

                elif cmd == "/doctor":
                    run_doctor()

                elif cmd == "/clear":
                    os.system("cls" if os.name == "nt" else "clear")

                else:
                    console.print(f"[red]Unknown command '{cmd}'. Type /help for available commands.[/red]")

            else:
                # Natural language query entered directly -> Execute Grounded QA / Investigation
                run_query(user_input, repo_id=repo_id, model=active_model)

        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Session interrupted. Exiting CodeTraceX.[/yellow]")
            break
        except Exception as e:
            logger.error(f"Error in REPL loop: {e}", exc_info=True)
            console.print(f"[red]Error executing command:[/red] {e}")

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
from codetracex.core.hardware import detect_hardware
from codetracex.models.base import ChatMessage
from codetracex.models.llm_client import LLMClient, OllamaProvider
from codetracex.cli.doctor import run_doctor
from codetracex.cli.benchmark_cmd import run_benchmark_suite
from codetracex.cli.ingest_cmd import run_ingest

app = typer.Typer(
    name="codetracex",
    help="CodeTraceX: Production Codebase Intelligence & Software Engineering Graph-RAG Platform",
    add_completion=False,
)


def print_banner():
    """Print clean ASCII / Rich Banner."""
    banner_text = Text()
    banner_text.append("[CodeTraceX] ", style="bold cyan")
    banner_text.append(f"v{__version__} ", style="bold white")
    banner_text.append("-- Codebase Intelligence & Graph RAG Engine\n", style="dim")
    banner_text.append("Engineered for 100% Local GPU Inference (RTX 3050 4GB / 16GB RAM)", style="italic green")
    console.print(Panel(banner_text, border_style="cyan"))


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
    output_json: Optional[str] = typer.Option(None, "--output-json", "-o", help="Save extracted symbols and stats to a JSON file"),
):
    """Scan and ingest repository codebase into AST symbol chunks & Git metadata."""
    print_banner()
    run_ingest(
        path=path,
        repo_id=repo_id,
        include_git=include_git,
        max_commits=max_commits,
        output_json=output_json,
    )


@app.command()
def version():
    """Display CodeTraceX version and runtime information."""
    console.print(f"[bold cyan]CodeTraceX[/bold cyan] version [green]{__version__}[/green]")


if __name__ == "__main__":
    app()

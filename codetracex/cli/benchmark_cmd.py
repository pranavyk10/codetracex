"""Benchmark CLI command executing latency and throughput verification."""

from typing import Optional, List
from rich.panel import Panel

from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger
from codetracex.models.llm_client import LLMClient
from codetracex.models.embedding_client import EmbeddingClient
from codetracex.evaluation.benchmark_runner import (
    BenchmarkReport,
    run_llm_benchmark,
    run_embedding_benchmark,
    print_benchmark_report,
)


def run_benchmark_suite(
    models: Optional[List[str]] = None,
    include_embeddings: bool = True
) -> BenchmarkReport:
    """Execute end-to-end performance benchmark on configured or specified models."""
    settings = get_settings()
    llm_client = LLMClient()
    embedding_client = EmbeddingClient()

    target_models = models or [settings.default_model]

    console.print(Panel(
        f"[bold cyan]Running CodeTraceX Performance Benchmark[/bold cyan]\n"
        f"[dim]Testing LLMs: {', '.join(target_models)} | Embeddings: {settings.embedding_model}[/dim]",
        border_style="magenta"
    ))

    report = BenchmarkReport()

    # 1. Run LLM benchmarks
    for m in target_models:
        console.print(f"[dim]Benchmarking LLM model '{m}'...[/dim]")
        res = run_llm_benchmark(llm_client, model_name=m)
        report.llm_results.append(res)

    # 2. Run Embedding benchmarks
    if include_embeddings:
        console.print(f"[dim]Benchmarking Embedding model '{settings.embedding_model}'...[/dim]")
        emb_res = run_embedding_benchmark(embedding_client, model_name=settings.embedding_model)
        report.embedding_results.append(emb_res)

    # Render summary tables
    print_benchmark_report(report)
    return report

"""Automated performance, throughput (tokens/sec), and latency benchmarking engine."""

import time
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from rich.table import Table
from rich.panel import Panel

from codetracex.core.logger import console, logger
from codetracex.core.hardware import detect_hardware, _query_nvidia_smi
from codetracex.models.base import ChatMessage
from codetracex.models.llm_client import LLMClient
from codetracex.models.embedding_client import EmbeddingClient


class ModelBenchmarkResult(BaseModel):
    """Metrics from a single model benchmark run."""
    model_name: str
    provider: str
    task_type: str = "llm_generation"
    success: bool
    error_message: Optional[str] = None
    time_to_first_token_ms: float = 0.0
    total_time_seconds: float = 0.0
    tokens_generated: int = 0
    tokens_per_second: float = 0.0
    initial_vram_mb: float = 0.0
    peak_vram_mb: float = 0.0


class EmbeddingBenchmarkResult(BaseModel):
    """Metrics from an embedding model benchmark run."""
    model_name: str
    provider: str
    success: bool
    error_message: Optional[str] = None
    single_query_latency_ms: float = 0.0
    batch_latency_ms: float = 0.0
    batch_size: int = 0
    throughput_items_per_sec: float = 0.0
    dimension: int = 0


class BenchmarkReport(BaseModel):
    """Comprehensive benchmark execution report."""
    timestamp: float = Field(default_factory=time.time)
    llm_results: List[ModelBenchmarkResult] = Field(default_factory=list)
    embedding_results: List[EmbeddingBenchmarkResult] = Field(default_factory=list)


def run_llm_benchmark(
    llm_client: LLMClient,
    model_name: Optional[str] = None,
    test_prompt: str = "Write an optimized Python function with type hints to invert a binary tree and explain its time complexity."
) -> ModelBenchmarkResult:
    """Benchmark first token latency and generation throughput for an LLM."""
    resolved_provider, resolved_model = llm_client._resolve_provider_and_model(model_name)
    provider_name = getattr(resolved_provider, "provider_name", "ollama")

    # Initial VRAM
    gpus_before = _query_nvidia_smi()
    init_vram = gpus_before[0].used_memory_mb if gpus_before else 0.0

    messages = [
        ChatMessage(role="system", content="You are an expert software engineering assistant. Respond concisely."),
        ChatMessage(role="user", content=test_prompt)
    ]

    # Measure TTFT (Time to First Token) using streaming
    start_time = time.perf_counter()
    first_token_time = 0.0
    token_count = 0
    full_text = []

    try:
        stream = llm_client.stream_chat(messages, model=model_name, max_tokens=256)
        for chunk in stream:
            if first_token_time == 0.0:
                first_token_time = time.perf_counter() - start_time
            full_text.append(chunk)
            # Estimate token count if not provided directly
            token_count += max(1, len(chunk.split()))

        total_time = time.perf_counter() - start_time
        ttft_ms = round(first_token_time * 1000, 2) if first_token_time > 0 else round(total_time * 1000, 2)
        
        # Measure VRAM after generation
        gpus_after = _query_nvidia_smi()
        peak_vram = gpus_after[0].used_memory_mb if gpus_after else 0.0

        gen_time = max(0.001, total_time - first_token_time)
        tps = round(token_count / gen_time, 2) if gen_time > 0 else 0.0

        return ModelBenchmarkResult(
            model_name=resolved_model,
            provider=provider_name,
            success=True,
            time_to_first_token_ms=ttft_ms,
            total_time_seconds=round(total_time, 3),
            tokens_generated=token_count,
            tokens_per_second=tps,
            initial_vram_mb=init_vram,
            peak_vram_mb=peak_vram,
        )
    except Exception as e:
        return ModelBenchmarkResult(
            model_name=resolved_model,
            provider=provider_name,
            success=False,
            error_message=str(e),
            initial_vram_mb=init_vram,
        )


def run_embedding_benchmark(
    embedding_client: EmbeddingClient,
    model_name: Optional[str] = None,
    provider: Optional[str] = None
) -> EmbeddingBenchmarkResult:
    """Benchmark single and batch embedding latency."""
    sample_queries = [
        "async def get_user_by_id(db: Session, user_id: int) -> User:",
        "SELECT * FROM orders WHERE status = 'COMPLETED' ORDER BY created_at DESC;",
        "export const authenticateUser = async (token: string): Promise<UserSession> => {",
        "class CodeGraphEngine:\n    def build_call_graph(self, repo_path: str):",
        "def test_jwt_token_validation_with_expired_signature():",
    ]

    try:
        # Single query latency
        t0 = time.perf_counter()
        single_vec = embedding_client.embed_query("where is authentication handled?", model=model_name, provider=provider)
        single_ms = round((time.perf_counter() - t0) * 1000, 2)
        dim = len(single_vec)

        # Batch embedding latency
        t1 = time.perf_counter()
        batch_res = embedding_client.embed_texts(sample_queries * 2, model=model_name, provider=provider)
        batch_ms = round((time.perf_counter() - t1) * 1000, 2)
        items_per_sec = round((len(sample_queries) * 2) / max(0.001, (time.perf_counter() - t1)), 1)

        return EmbeddingBenchmarkResult(
            model_name=batch_res.model,
            provider=batch_res.provider,
            success=True,
            single_query_latency_ms=single_ms,
            batch_latency_ms=batch_ms,
            batch_size=len(sample_queries) * 2,
            throughput_items_per_sec=items_per_sec,
            dimension=dim,
        )
    except Exception as e:
        return EmbeddingBenchmarkResult(
            model_name=model_name or "unknown",
            provider=provider or "unknown",
            success=False,
            error_message=str(e),
        )


def print_benchmark_report(report: BenchmarkReport) -> None:
    """Render rich console tables summarizing the benchmark."""
    # LLM Results Table
    llm_table = Table(title="[LLM Inference Performance Benchmark]", header_style="bold magenta")
    llm_table.add_column("Model", style="cyan")
    llm_table.add_column("Provider", style="blue")
    llm_table.add_column("Status", style="bold")
    llm_table.add_column("TTFT", justify="right")
    llm_table.add_column("Speed (t/s)", justify="right", style="bold green")
    llm_table.add_column("Total Time", justify="right")
    llm_table.add_column("VRAM Delta", justify="right")

    for res in report.llm_results:
        status = "[green][PASS][/green]" if res.success else "[red][FAIL][/red]"
        ttft = f"{res.time_to_first_token_ms:.0f} ms" if res.success else "-"
        speed = f"{res.tokens_per_second:.1f} t/s" if res.success else "-"
        total = f"{res.total_time_seconds:.2f} s" if res.success else "-"
        vram = f"+{res.peak_vram_mb - res.initial_vram_mb:.0f} MB" if res.success and res.peak_vram_mb > 0 else "-"
        llm_table.add_row(res.model_name, res.provider, status, ttft, speed, total, vram)

    console.print(llm_table)
    console.print()

    # Embedding Results Table
    emb_table = Table(title="[Dense Embedding Latency & Throughput]", header_style="bold cyan")
    emb_table.add_column("Model", style="cyan")
    emb_table.add_column("Provider", style="blue")
    emb_table.add_column("Status", style="bold")
    emb_table.add_column("Dimension", justify="right")
    emb_table.add_column("Query Latency", justify="right")
    emb_table.add_column("Batch Throughput", justify="right", style="bold green")

    for res in report.embedding_results:
        status = "[green][PASS][/green]" if res.success else "[red][FAIL][/red]"
        dim = str(res.dimension) if res.success else "-"
        lat = f"{res.single_query_latency_ms:.1f} ms" if res.success else "-"
        tp = f"{res.throughput_items_per_sec:.0f} items/s" if res.success else "-"
        emb_table.add_row(res.model_name, res.provider, status, dim, lat, tp)

    console.print(emb_table)

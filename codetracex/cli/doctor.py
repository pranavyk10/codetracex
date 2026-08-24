"""Diagnostic health-check and environment doctor for CodeTraceX."""

import platform
import sys
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from codetracex.config.settings import get_settings
from codetracex.core.logger import console
from codetracex.core.hardware import detect_hardware
from codetracex.models.llm_client import OllamaProvider


def run_doctor() -> None:
    """Run full diagnostic checks and print a structured system health report."""
    settings = get_settings()
    hardware = detect_hardware()

    console.print(Panel(
        "[bold cyan]CodeTraceX System Doctor & Hardware Inspector[/bold cyan]\n"
        "[dim]Validating local GPU offload, Ollama runtime, and environment configuration[/dim]",
        border_style="cyan"
    ))

    # 1. Environment & Hardware Table
    hw_table = Table(title="[System Hardware & Runtime]", header_style="bold blue")
    hw_table.add_column("Component", style="cyan")
    hw_table.add_column("Detected Specification", style="white")
    hw_table.add_column("Status", style="bold")

    # Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} ({platform.python_implementation()})"
    py_ok = sys.version_info >= (3, 10)
    hw_table.add_row(
        "Python Runtime",
        py_ver,
        "[green][PASS] OK[/green]" if py_ok else "[red][FAIL] Requires Python >= 3.10[/red]"
    )

    # OS & CPU
    hw_table.add_row(
        "Operating System",
        f"{hardware.os_name} {hardware.os_version} ({hardware.cpu_model})",
        "[green][PASS] OK[/green]"
    )
    hw_table.add_row(
        "CPU Cores",
        f"{hardware.cpu_cores_physical} Physical, {hardware.cpu_cores_logical} Logical",
        "[green][PASS] OK[/green]"
    )
    hw_table.add_row(
        "System RAM",
        f"{hardware.ram_available_gb} GB free / {hardware.ram_total_gb} GB total",
        "[green][PASS] OK[/green]" if hardware.ram_total_gb >= 8 else "[yellow][WARN] < 8GB RAM[/yellow]"
    )

    # GPU / CUDA
    if hardware.has_nvidia_gpu:
        for gpu in hardware.gpus:
            hw_table.add_row(
                f"GPU #{gpu.index}",
                f"{gpu.name} ({round(gpu.total_memory_mb/1024, 2)} GB VRAM, Driver {gpu.driver_version})",
                "[bold green][PASS] CUDA GPU DETECTED[/bold green]"
            )
    else:
        hw_table.add_row(
            "GPU Acceleration",
            "No NVIDIA GPU detected (CPU mode active)",
            "[yellow][WARN] CPU FALLBACK[/yellow]"
        )

    console.print(hw_table)
    console.print()

    # 2. Local Ollama & Models Table
    ollama = OllamaProvider(base_url=settings.ollama_base_url)
    ollama_ok = ollama.is_available()
    installed_models = ollama.list_models() if ollama_ok else []

    llm_table = Table(title="[Model Providers & Inference Engine]", header_style="bold green")
    llm_table.add_column("Provider / Endpoint", style="cyan")
    llm_table.add_column("Configured Target", style="white")
    llm_table.add_column("Status / Installed Models", style="bold")

    llm_table.add_row(
        "Ollama Local Daemon",
        settings.ollama_base_url,
        "[green][PASS] CONNECTED[/green]" if ollama_ok else "[red][FAIL] NOT REACHABLE[/red]"
    )
    if installed_models:
        model_str = ", ".join(installed_models[:5]) + (f" (+{len(installed_models)-5} more)" if len(installed_models) > 5 else "")
        llm_table.add_row("Installed Ollama Models", f"{len(installed_models)} available", f"[cyan]{model_str}[/cyan]")
    else:
        llm_table.add_row("Installed Ollama Models", "0 models found", "[yellow][WARN] Run `ollama pull qwen2.5-coder:3b`[/yellow]")

    # Cloud Providers
    groq_status = "[green][PASS] CONFIGURED[/green]" if settings.groq_api_key else "[dim]Optional (Not set)[/dim]"
    gemini_status = "[green][PASS] CONFIGURED[/green]" if settings.gemini_api_key else "[dim]Optional (Not set)[/dim]"
    openai_status = "[green][PASS] CONFIGURED[/green]" if settings.openai_api_key else "[dim]Optional (Not set)[/dim]"
    deepseek_status = "[green][PASS] CONFIGURED[/green]" if settings.deepseek_api_key else "[dim]Optional (Not set)[/dim]"

    llm_table.add_row("Cloud Fallback: Groq", "Groq API Key", groq_status)
    llm_table.add_row("Cloud Fallback: Gemini", "Gemini API Key", gemini_status)
    llm_table.add_row("Cloud Fallback: OpenAI", "OpenAI API Key", openai_status)
    llm_table.add_row("Cloud Fallback: DeepSeek", "DeepSeek API Key", deepseek_status)

    console.print(llm_table)
    console.print()

    # 3. Recommendations Panel
    rec_text = (
        f"[bold cyan]Hardware Tier Analysis:[/bold cyan] {hardware.gpu_tier_summary}\n\n"
        f"  * [bold green]Fast Primary LLM:[/bold green] [yellow]{hardware.recommended_primary_llm}[/yellow] (Ideal for AST parsing & 50+ tokens/sec generation)\n"
        f"  * [bold magenta]Reasoning LLM:[/bold magenta] [yellow]{hardware.recommended_reasoning_llm}[/yellow] (Ideal for multi-file deep architectural analysis)\n"
        f"  * [bold blue]Dense Embeddings:[/bold blue] [yellow]{hardware.recommended_embedding_model}[/yellow] ({hardware.recommended_embedding_provider})\n"
    )
    console.print(Panel(rec_text, title="[Recommended Configuration for this Machine]", border_style="green"))

"""
Evaluation CLI command execution for the 8-Level RAG Evaluation Suite.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from rich.panel import Panel

from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger
from codetracex.evaluation.eval_schema import EvalComplexityLevel
from codetracex.evaluation.rag_evaluator import RAGEvaluator


def run_eval(
    level: Optional[int] = None,
    max_cases: Optional[int] = None,
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
    as_json: bool = False,
    output_markdown: Optional[str] = None,
):
    """Execute the comprehensive 8-level RAG evaluation suite."""
    settings = get_settings()
    evaluator = RAGEvaluator(settings=settings)

    target_level = None
    if level is not None:
        try:
            target_level = EvalComplexityLevel(f"level_{level}")
        except ValueError:
            console.print(f"[bold red]Invalid level {level}. Choose between 1 and 8.[/bold red]")
            return

    if not as_json:
        console.print(Panel(
            "[bold cyan]CodeTraceX 8-Level RAG Evaluation Suite[/bold cyan]\n"
            f"[dim]Running Level: {target_level.value if target_level else 'All (Levels 1-8)'} | Max cases per level: {max_cases or 'Unlimited'}[/dim]",
            border_style="magenta",
        ))

    report = evaluator.run_suite(
        target_level=target_level,
        max_cases_per_level=max_cases,
        repo_id=repo_id,
        model=model,
    )

    if as_json:
        # Serialise EvalSuiteReport
        print(report.model_dump_json(indent=2))
        return

    # Render rich console tables
    evaluator.render_report(report)

    if output_markdown:
        md_path = Path(output_markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        # Generate markdown report
        md_content = f"# CodeTraceX Evaluation Report\n\n"
        md_content += f"- **Date**: {report.timestamp}\n"
        md_content += f"- **Model**: {report.model_name}\n"
        md_content += f"- **Total Cases**: {report.total_cases}\n"
        md_content += f"- **Passed Cases**: {report.passed_cases} ({report.pass_rate:.1%})\n"
        md_content += f"- **Mean Latency**: {report.avg_performance.mean_latency_seconds:.3f}s\n\n"
        md_content += "## Level Breakdown\n\n"
        md_content += "| Level | Cases | Pass Rate | Recall@5 | NDCG@10 | Precision | Citation Acc | Faithfulness |\n"
        md_content += "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
        for sc in report.level_scorecards:
            md_content += (
                f"| {sc.level_name} | {sc.total_cases} | {sc.pass_rate:.1%} | "
                f"{sc.avg_retrieval.recall_at_5:.2f} | {sc.avg_retrieval.ndcg_at_10:.2f} | "
                f"{sc.avg_retrieval.symbol_precision:.2f} | {sc.avg_generation.citation_accuracy:.2f} | "
                f"{sc.avg_generation.faithfulness_score:.2f} |\n"
            )
        md_path.write_text(md_content, encoding="utf-8")
        console.print(f"\n[green]Saved Markdown scorecard to:[/green] [bold]{output_markdown}[/bold]")

"""
CodeTraceX - RAG Evaluation Runner (Phase 6)
Orchestrates the end-to-end evaluation pipeline: loads test cases, executes them
through the retrieval + reasoning engine, computes metrics, aggregates by level,
and renders rich console reports.

Pipeline:
    1. Load ground-truth test cases (304 cases × 8 levels)
    2. For each case: run retrieval → generation → metric computation
    3. Aggregate metrics per complexity level into LevelScorecards
    4. Produce a full EvalSuiteReport with global averages
    5. Render rich console tables with color-coded pass/fail and metric breakdowns

Design Decisions:
- Cases are run sequentially by default to avoid GPU memory pressure from
  concurrent LLM/embedding calls. A `max_cases_per_level` parameter limits
  execution time during development.
- The evaluator catches all exceptions per case (never crashes the full suite),
  recording errors in EvalCaseResult.error for post-mortem analysis.
- Rich console output uses color-coded pass rates: green ≥ 80%, yellow ≥ 50%, red < 50%.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.config.settings import Settings, get_settings
from codetracex.core.hardware import _query_nvidia_smi
from codetracex.core.logger import console, logger
from codetracex.evaluation.eval_schema import (
    EvalCaseResult,
    EvalComplexityLevel,
    EvalSuiteReport,
    EvalTestCase,
    GenerationMetrics,
    LevelScorecard,
    PerformanceMetrics,
    RetrievalMetrics,
)
from codetracex.evaluation.metrics import (
    compute_generation_metrics,
    compute_pass_verdict,
    compute_retrieval_metrics,
)
from codetracex.evaluation.test_cases import (
    get_all_test_cases,
    get_test_cases_by_level,
)
from codetracex.graph.graph_engine import GraphEngine
from codetracex.retrieval.retriever import HybridRetriever


# ---------------------------------------------------------------------------
# Level Label Mapping
# ---------------------------------------------------------------------------

_LEVEL_LABELS = {
    EvalComplexityLevel.LEVEL_1_DIRECT_SYMBOL: "L1: Direct Symbol Retrieval",
    EvalComplexityLevel.LEVEL_2_SEMANTIC: "L2: Semantic Question",
    EvalComplexityLevel.LEVEL_3_MULTI_HOP: "L3: Multi-Hop Flow",
    EvalComplexityLevel.LEVEL_4_STRUCTURAL: "L4: Structural Dependency",
    EvalComplexityLevel.LEVEL_5_CROSS_FILE: "L5: Cross-File / ORM Mapping",
    EvalComplexityLevel.LEVEL_6_REASONING: "L6: Codebase Reasoning",
    EvalComplexityLevel.LEVEL_7_MODIFICATION: "L7: Modification Planning",
    EvalComplexityLevel.LEVEL_8_ANTI_HALLUCINATION: "L8: Anti-Hallucination",
}


class RAGEvaluator:
    """
    Comprehensive RAG evaluation pipeline for CodeTraceX.

    Runs ground-truth test cases through the full retrieval + reasoning stack,
    measures retrieval quality (Recall, MRR, NDCG), generation quality
    (Citation Accuracy, Faithfulness, Hallucination Rate), and performance
    (latency, VRAM), then renders rich console reports.
    """

    def __init__(
        self,
        graph_engine: Optional[GraphEngine] = None,
        retriever: Optional[HybridRetriever] = None,
        reasoning_engine: Optional[ReasoningEngine] = None,
        settings: Optional[Settings] = None,
        repo_id: Optional[str] = None,
        repo_root: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        self.graph_engine = graph_engine or GraphEngine(settings=self.settings)
        self.retriever = retriever or HybridRetriever(
            graph_engine=self.graph_engine, settings=self.settings
        )
        self.reasoning_engine = reasoning_engine or ReasoningEngine(
            graph_engine=self.graph_engine,
            retriever=self.retriever,
            settings=self.settings,
            repo_root=repo_root,
        )
        self.repo_id = repo_id

    # ===================================================================
    # Main Evaluation Entry Points
    # ===================================================================

    def run_full_suite(
        self,
        max_cases_per_level: Optional[int] = None,
        levels: Optional[List[EvalComplexityLevel]] = None,
        model: Optional[str] = None,
    ) -> EvalSuiteReport:
        """
        Run the complete 8-level evaluation suite.

        Args:
            max_cases_per_level: Limit cases per level (for development/testing)
            levels: Run only specific levels (default: all 8)
            model: Override LLM model for generation

        Returns:
            EvalSuiteReport with per-level scorecards and global metrics
        """
        t0 = time.perf_counter()

        target_levels = levels or list(EvalComplexityLevel)
        all_results: List[EvalCaseResult] = []

        for level in target_levels:
            level_label = _LEVEL_LABELS.get(level, level.value)
            cases = get_test_cases_by_level(level)

            if max_cases_per_level:
                cases = cases[:max_cases_per_level]

            console.print(f"\n[bold cyan]▶ {level_label}[/bold cyan] — {len(cases)} test cases")

            for i, case in enumerate(cases, 1):
                console.print(f"  [{i}/{len(cases)}] {case.case_id}: {case.query[:60]}...", style="dim")
                result = self._evaluate_single_case(case, model=model)
                all_results.append(result)

                # Print inline pass/fail
                if result.error:
                    console.print(f"         [red]ERROR[/red]: {result.error[:80]}")
                elif result.passed:
                    console.print(f"         [green]PASS[/green] — {', '.join(result.pass_reasons[:2])}")
                else:
                    console.print(f"         [red]FAIL[/red] — {', '.join(result.fail_reasons[:2])}")

        # Aggregate into level scorecards
        scorecards = self._aggregate_level_scorecards(all_results)

        # Compute global averages
        total_cases = len(all_results)
        total_passed = sum(1 for r in all_results if r.passed)

        # Safe mean computation
        def _safe_mean(values: List[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        report = EvalSuiteReport(
            repo_id=self.repo_id,
            model_used=model or self.settings.default_model,
            total_cases=total_cases,
            total_passed=total_passed,
            overall_pass_rate=round(total_passed / total_cases, 4) if total_cases else 0.0,
            level_scorecards=scorecards,
            global_avg_recall_at_5=round(_safe_mean([r.retrieval_metrics.recall_at_5 for r in all_results]), 4),
            global_avg_recall_at_10=round(_safe_mean([r.retrieval_metrics.recall_at_10 for r in all_results]), 4),
            global_avg_mrr=round(_safe_mean([r.retrieval_metrics.mrr for r in all_results]), 4),
            global_avg_ndcg_at_10=round(_safe_mean([r.retrieval_metrics.ndcg_at_10 for r in all_results]), 4),
            global_avg_citation_accuracy=round(_safe_mean([r.generation_metrics.citation_accuracy for r in all_results]), 4),
            global_avg_faithfulness=round(_safe_mean([r.generation_metrics.faithfulness_score for r in all_results]), 4),
            global_avg_hallucination_rate=round(_safe_mean([r.generation_metrics.hallucination_rate for r in all_results]), 4),
            global_avg_latency_seconds=round(_safe_mean([r.performance_metrics.end_to_end_latency_seconds for r in all_results]), 4),
            case_results=all_results,
            total_duration_seconds=round(time.perf_counter() - t0, 2),
        )

        return report

    def run_single_level(
        self,
        level: EvalComplexityLevel,
        max_cases: Optional[int] = None,
        model: Optional[str] = None,
    ) -> EvalSuiteReport:
        """Run evaluation for a single complexity level."""
        return self.run_full_suite(
            max_cases_per_level=max_cases,
            levels=[level],
            model=model,
        )

    def run_single_case(
        self,
        case_id: str,
        model: Optional[str] = None,
    ) -> EvalCaseResult:
        """Run a single test case by ID."""
        from codetracex.evaluation.test_cases import get_test_case_by_id
        case = get_test_case_by_id(case_id)
        return self._evaluate_single_case(case, model=model)

    # ===================================================================
    # Core Case Evaluator
    # ===================================================================

    def _evaluate_single_case(
        self,
        test_case: EvalTestCase,
        model: Optional[str] = None,
    ) -> EvalCaseResult:
        """
        Evaluate a single test case end-to-end.

        Pipeline:
        1. Run the retrieval pipeline (hybrid search) to get candidates.
        2. Run the appropriate reasoning mode to generate an answer.
        3. Compute retrieval metrics (Recall, MRR, NDCG).
        4. Compute generation metrics (Citation Accuracy, Faithfulness).
        5. Determine pass/fail verdict.

        Why separate retrieval + generation: We need to evaluate both the
        retrieval quality (did we find the right code?) AND the generation
        quality (did we generate a grounded answer?). Measuring them separately
        lets us diagnose whether failures are in retrieval or reasoning.
        """
        t_start = time.perf_counter()

        try:
            # --- Stage 1: Retrieval ---
            t_ret = time.perf_counter()
            retrieval_result = self.retriever.retrieve(
                query=test_case.query,
                repo_id=self.repo_id,
            )
            retrieval_latency = time.perf_counter() - t_ret

            candidates = retrieval_result.candidates
            packed_context = retrieval_result.packed_context

            # --- Stage 2: Generation ---
            t_gen = time.perf_counter()
            generated_answer = self._generate_answer(test_case, model=model)
            generation_latency = time.perf_counter() - t_gen

            # --- Stage 3: Compute Metrics ---
            retrieval_metrics = compute_retrieval_metrics(test_case, candidates)
            generation_metrics = compute_generation_metrics(
                test_case,
                generated_answer,
                context_text=packed_context.formatted_context,
            )

            # VRAM snapshot
            gpus = _query_nvidia_smi()
            vram_peak = gpus[0].used_memory_mb if gpus else 0.0

            performance_metrics = PerformanceMetrics(
                end_to_end_latency_seconds=round(time.perf_counter() - t_start, 3),
                retrieval_latency_seconds=round(retrieval_latency, 3),
                generation_latency_seconds=round(generation_latency, 3),
                vram_peak_mb=vram_peak,
                tokens_generated=len(generated_answer.split()),
            )

            # --- Stage 4: Pass/Fail Verdict ---
            passed, pass_reasons, fail_reasons = compute_pass_verdict(
                test_case, retrieval_metrics, generation_metrics
            )

            return EvalCaseResult(
                case_id=test_case.case_id,
                level=test_case.level,
                query=test_case.query,
                passed=passed,
                pass_reasons=pass_reasons,
                fail_reasons=fail_reasons,
                generated_answer=generated_answer[:2000],  # Truncate for storage
                retrieval_metrics=retrieval_metrics,
                generation_metrics=generation_metrics,
                performance_metrics=performance_metrics,
            )

        except Exception as e:
            logger.warning(f"Case {test_case.case_id} failed with error: {e}")
            return EvalCaseResult(
                case_id=test_case.case_id,
                level=test_case.level,
                query=test_case.query,
                passed=False,
                fail_reasons=[f"Execution error: {str(e)}"],
                error=str(e),
                performance_metrics=PerformanceMetrics(
                    end_to_end_latency_seconds=round(time.perf_counter() - t_start, 3)
                ),
            )

    def _generate_answer(
        self,
        test_case: EvalTestCase,
        model: Optional[str] = None,
    ) -> str:
        """
        Generate an answer using the appropriate reasoning mode.

        Mode selection logic:
        - If test_case.expected_mode is specified, use that mode.
        - For L1-L2 (simple queries): Use grounded_qa (single-shot)
        - For L3-L5 (multi-hop/structural): Use investigation agent
        - For L6-L7 (reasoning/planning): Use investigation agent
        - For L8 (anti-hallucination): Use grounded_qa (should refuse)

        Why not always use investigation: The investigation agent has 8 ReAct
        steps and is 5-10× slower than grounded_qa. For simple symbol lookups
        (L1) or semantic questions (L2), the single-shot retrieve-then-generate
        pattern is sufficient and much faster.
        """
        mode = test_case.expected_mode
        level = test_case.level

        if mode == "investigation" or level in (
            EvalComplexityLevel.LEVEL_3_MULTI_HOP,
            EvalComplexityLevel.LEVEL_4_STRUCTURAL,
        ):
            result = self.reasoning_engine.investigate(
                query=test_case.query,
                repo_id=self.repo_id,
                model=model,
                max_steps=5,  # Limited for benchmark speed
            )
            return result.answer

        elif mode == "impact_analysis" and level == EvalComplexityLevel.LEVEL_5_CROSS_FILE:
            # Extract table or symbol name from query for impact analysis
            result = self.reasoning_engine.grounded_qa(
                query=test_case.query,
                repo_id=self.repo_id,
                model=model,
            )
            return result.answer

        else:
            # Default: grounded QA (L1, L2, L5-L8)
            result = self.reasoning_engine.grounded_qa(
                query=test_case.query,
                repo_id=self.repo_id,
                model=model,
            )
            return result.answer

    # ===================================================================
    # Aggregation
    # ===================================================================

    def _aggregate_level_scorecards(
        self,
        all_results: List[EvalCaseResult],
    ) -> List[LevelScorecard]:
        """
        Aggregate individual case results into per-level scorecards.
        Computes mean, min, max for each metric across all cases in a level.
        """
        scorecards = []

        # Group results by level
        level_groups: Dict[EvalComplexityLevel, List[EvalCaseResult]] = {}
        for result in all_results:
            level_groups.setdefault(result.level, []).append(result)

        for level in EvalComplexityLevel:
            results = level_groups.get(level, [])
            if not results:
                continue

            total = len(results)
            passed = sum(1 for r in results if r.passed)

            def _mean(vals: List[float]) -> float:
                return sum(vals) / len(vals) if vals else 0.0

            def _p95(vals: List[float]) -> float:
                if not vals:
                    return 0.0
                sorted_vals = sorted(vals)
                idx = int(len(sorted_vals) * 0.95)
                return sorted_vals[min(idx, len(sorted_vals) - 1)]

            latencies = [r.performance_metrics.end_to_end_latency_seconds for r in results]

            scorecard = LevelScorecard(
                level=level,
                level_label=_LEVEL_LABELS.get(level, level.value),
                total_cases=total,
                passed_cases=passed,
                pass_rate=round(passed / total, 4) if total else 0.0,
                avg_recall_at_5=round(_mean([r.retrieval_metrics.recall_at_5 for r in results]), 4),
                avg_recall_at_10=round(_mean([r.retrieval_metrics.recall_at_10 for r in results]), 4),
                avg_mrr=round(_mean([r.retrieval_metrics.mrr for r in results]), 4),
                avg_ndcg_at_10=round(_mean([r.retrieval_metrics.ndcg_at_10 for r in results]), 4),
                avg_symbol_precision=round(_mean([r.retrieval_metrics.symbol_precision for r in results]), 4),
                avg_citation_accuracy=round(_mean([r.generation_metrics.citation_accuracy for r in results]), 4),
                avg_faithfulness=round(_mean([r.generation_metrics.faithfulness_score for r in results]), 4),
                avg_hallucination_rate=round(_mean([r.generation_metrics.hallucination_rate for r in results]), 4),
                avg_latency_seconds=round(_mean(latencies), 4),
                p95_latency_seconds=round(_p95(latencies), 4),
            )
            scorecards.append(scorecard)

        return scorecards


# ---------------------------------------------------------------------------
# Rich Console Report Printer
# ---------------------------------------------------------------------------

def print_eval_report(report: EvalSuiteReport) -> None:
    """
    Render a comprehensive evaluation report as rich console tables.

    Output includes:
    1. Summary header with overall pass rate
    2. Per-level scorecard table with color-coded pass rates
    3. Retrieval metrics table (Recall@5, Recall@10, MRR, NDCG)
    4. Generation metrics table (Citation Accuracy, Faithfulness, Hallucination)
    5. Performance metrics table (Latency, VRAM)
    """
    # --- Summary Header ---
    pass_color = "green" if report.overall_pass_rate >= 0.8 else ("yellow" if report.overall_pass_rate >= 0.5 else "red")
    summary_text = (
        f"[bold]Model:[/bold] {report.model_used}  |  "
        f"[bold]Repo:[/bold] {report.repo_id or 'N/A'}  |  "
        f"[bold]Cases:[/bold] {report.total_cases}  |  "
        f"[bold]Passed:[/bold] [{pass_color}]{report.total_passed}/{report.total_cases} "
        f"({report.overall_pass_rate:.0%})[/{pass_color}]  |  "
        f"[bold]Duration:[/bold] {report.total_duration_seconds:.1f}s"
    )
    console.print(Panel(summary_text, title="[bold magenta]CodeTraceX Benchmark Report[/bold magenta]", border_style="magenta"))
    console.print()

    # --- Level Scorecard Table ---
    level_table = Table(title="[bold]8-Level Evaluation Scorecard[/bold]", header_style="bold cyan", show_lines=True)
    level_table.add_column("Level", style="bold", width=32)
    level_table.add_column("Cases", justify="center", width=7)
    level_table.add_column("Pass Rate", justify="center", width=10)
    level_table.add_column("Recall@5", justify="right", width=9)
    level_table.add_column("Recall@10", justify="right", width=9)
    level_table.add_column("MRR", justify="right", width=7)
    level_table.add_column("NDCG@10", justify="right", width=9)
    level_table.add_column("Faithful", justify="right", width=9)
    level_table.add_column("Halluc.", justify="right", width=8)
    level_table.add_column("Latency", justify="right", width=9)

    for sc in report.level_scorecards:
        pr = sc.pass_rate
        pr_color = "green" if pr >= 0.8 else ("yellow" if pr >= 0.5 else "red")
        pass_rate_str = f"[{pr_color}]{sc.passed_cases}/{sc.total_cases} ({pr:.0%})[/{pr_color}]"

        hall_color = "green" if sc.avg_hallucination_rate <= 0.2 else ("yellow" if sc.avg_hallucination_rate <= 0.5 else "red")

        level_table.add_row(
            sc.level_label,
            str(sc.total_cases),
            pass_rate_str,
            f"{sc.avg_recall_at_5:.2f}",
            f"{sc.avg_recall_at_10:.2f}",
            f"{sc.avg_mrr:.2f}",
            f"{sc.avg_ndcg_at_10:.2f}",
            f"{sc.avg_faithfulness:.2f}",
            f"[{hall_color}]{sc.avg_hallucination_rate:.2f}[/{hall_color}]",
            f"{sc.avg_latency_seconds:.2f}s",
        )

    console.print(level_table)
    console.print()

    # --- Global Metrics Summary ---
    global_table = Table(title="[bold]Global Aggregate Metrics[/bold]", header_style="bold green")
    global_table.add_column("Metric", style="cyan", width=25)
    global_table.add_column("Value", justify="right", style="bold", width=12)

    metrics = [
        ("Recall@5 (avg)", f"{report.global_avg_recall_at_5:.4f}"),
        ("Recall@10 (avg)", f"{report.global_avg_recall_at_10:.4f}"),
        ("MRR (avg)", f"{report.global_avg_mrr:.4f}"),
        ("NDCG@10 (avg)", f"{report.global_avg_ndcg_at_10:.4f}"),
        ("Citation Accuracy (avg)", f"{report.global_avg_citation_accuracy:.4f}"),
        ("Faithfulness (avg)", f"{report.global_avg_faithfulness:.4f}"),
        ("Hallucination Rate (avg)", f"{report.global_avg_hallucination_rate:.4f}"),
        ("End-to-End Latency (avg)", f"{report.global_avg_latency_seconds:.3f}s"),
    ]

    for name, value in metrics:
        global_table.add_row(name, value)

    console.print(global_table)
    console.print()

    # --- Failed Cases Summary ---
    failed_cases = [r for r in report.case_results if not r.passed]
    if failed_cases:
        fail_table = Table(
            title=f"[bold red]Failed Cases ({len(failed_cases)})[/bold red]",
            header_style="bold red",
            show_lines=True,
        )
        fail_table.add_column("Case ID", style="bold", width=10)
        fail_table.add_column("Level", width=10)
        fail_table.add_column("Query", width=45)
        fail_table.add_column("Reason", width=50)

        for fc in failed_cases[:20]:  # Show top 20 failures
            reasons = "; ".join(fc.fail_reasons[:2]) if fc.fail_reasons else (fc.error or "Unknown")
            level_short = fc.level.value.split("_")[0].upper()
            fail_table.add_row(
                fc.case_id,
                level_short,
                fc.query[:42] + "..." if len(fc.query) > 42 else fc.query,
                reasons[:48] + "..." if len(reasons) > 48 else reasons,
            )

        console.print(fail_table)

        if len(failed_cases) > 20:
            console.print(f"  [dim]... and {len(failed_cases) - 20} more failed cases[/dim]")

    console.print()

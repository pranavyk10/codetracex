"""
Impact Analysis and Blast Radius CLI command execution.
"""

from __future__ import annotations

import json
from typing import Optional

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.agent.schema import RiskLevel
from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger


def _get_risk_style(risk: RiskLevel) -> str:
    if risk == RiskLevel.CRITICAL:
        return "bold white on red"
    elif risk == RiskLevel.HIGH:
        return "bold red"
    elif risk == RiskLevel.MEDIUM:
        return "bold yellow"
    elif risk == RiskLevel.LOW:
        return "bold blue"
    return "dim green"


def run_impact(
    symbol: str,
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
    as_json: bool = False,
):
    """Execute blast radius and risk impact computation for a target code symbol."""
    settings = get_settings()
    engine = ReasoningEngine(settings=settings)

    if not as_json:
        console.print(f"[bold red]Impact Analysis & Blast Radius Engine[/bold red]")
        console.print(f"[bold white]Target Symbol:[/bold white] {symbol}\n")

    with console.status("[bold yellow]Tracing call chains and blast radius...[/bold yellow]", spinner="arc"):
        result = engine.analyze_impact(
            target_symbol=symbol,
            repo_id=repo_id,
            model=model,
        )

    if as_json:
        out = {
            "target_symbol": result.target_symbol,
            "overall_risk": result.overall_risk.value,
            "total_blast_radius": result.total_blast_radius,
            "summary": result.summary,
            "upstream_callers_count": len(result.upstream_callers),
            "affected_routes_count": len(result.affected_routes),
            "affected_tests_count": len(result.affected_tests),
            "affected_tables": result.affected_tables,
            "latency_seconds": result.latency_seconds,
            "impacted_symbols": [
                {
                    "name": s.symbol_name,
                    "type": s.symbol_type,
                    "file": s.file_path,
                    "line": s.start_line,
                    "relationship": s.relationship,
                    "risk_level": s.risk_level.value,
                    "risk_reason": s.risk_reason,
                }
                for s in result.impacted_symbols
            ],
        }
        print(json.dumps(out, indent=2))
        return

    # Render Overall Risk Badge
    risk_style = _get_risk_style(result.overall_risk)
    badge_text = Text()
    badge_text.append("Overall Blast Radius Risk: ", style="bold white")
    badge_text.append(f" {result.overall_risk.value.upper()} ", style=risk_style)
    badge_text.append(f"  (Total Impacted Entities: {result.total_blast_radius})", style="bold cyan")
    console.print(Panel(badge_text, border_style="red" if result.overall_risk in (RiskLevel.CRITICAL, RiskLevel.HIGH) else "yellow"))

    # Render Summary
    console.print(Panel(
        result.summary,
        title="[bold yellow]Impact Assessment & Change Recommendations[/bold yellow]",
        border_style="yellow",
        subtitle=f"[dim]Latency: {result.latency_seconds:.2f}s[/dim]",
        subtitle_align="right",
    ))

    # Render Breakdown Tables
    if result.affected_routes:
        t_routes = Table(title="[Exposed API Routes Impacted]", header_style="bold red")
        t_routes.add_column("Route / Endpoint", style="bold white")
        t_routes.add_column("Location", style="dim")
        t_routes.add_column("Risk Reason", style="yellow")
        for r in result.affected_routes:
            t_routes.add_row(r.symbol_name, f"{r.file_path}:{r.start_line}", r.risk_reason or "-")
        console.print(t_routes)

    if result.upstream_callers:
        t_callers = Table(title="[Upstream Callers Requiring Regression Testing]", header_style="bold magenta")
        t_callers.add_column("Symbol Name", style="bold white")
        t_callers.add_column("Location", style="dim")
        t_callers.add_column("Risk Level", style="yellow")
        t_callers.add_column("Reason", style="dim white")
        for c in result.upstream_callers[:15]:
            r_style = _get_risk_style(c.risk_level)
            t_callers.add_row(c.symbol_name, f"{c.file_path}:{c.start_line}", f"[{r_style}]{c.risk_level.value.upper()}[/{r_style}]", c.risk_reason or "-")
        console.print(t_callers)

    if result.affected_tests:
        t_tests = Table(title="[Affected Test Suites]", header_style="bold green")
        t_tests.add_column("Test Symbol", style="bold white")
        t_tests.add_column("File", style="dim")
        for t in result.affected_tests:
            t_tests.add_row(t.symbol_name, f"{t.file_path}:{t.start_line}")
        console.print(t_tests)

    if result.affected_tables:
        console.print(f"[bold yellow]Database Tables Affected:[/bold yellow] [cyan]{', '.join(result.affected_tables)}[/cyan]")

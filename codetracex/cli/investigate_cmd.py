"""
Autonomous Investigation Agent CLI command execution.
"""

from __future__ import annotations

import json
from typing import Optional

from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.config.settings import get_settings
from codetracex.core.logger import console, logger


def run_investigate(
    query: str,
    repo_id: Optional[str] = None,
    model: Optional[str] = None,
    max_steps: Optional[int] = 8,
    as_json: bool = False,
):
    """Execute Autonomous Investigation Agent with step-by-step reasoning and tool call logs."""
    settings = get_settings()
    engine = ReasoningEngine(settings=settings)

    if not as_json:
        console.print(f"[bold magenta]Autonomous Investigation Agent[/bold magenta]")
        console.print(f"[bold white]Target Query:[/bold white] {query}\n")

    with console.status("[bold cyan]Agent is investigating repository...[/bold cyan]", spinner="bouncingBar"):
        result = engine.investigate(
            query=query,
            repo_id=repo_id,
            model=model,
            max_steps=max_steps,
        )

    if as_json:
        out = {
            "query": result.query,
            "answer": result.answer,
            "total_steps": result.total_steps,
            "tools_used": result.tools_used,
            "latency_seconds": result.latency_seconds,
            "model_used": result.model_used,
            "steps": [
                {
                    "step_number": s.step_number,
                    "thought": s.thought,
                    "tool": s.tool_call.tool_name if s.tool_call else None,
                    "arguments": s.tool_call.arguments if s.tool_call else None,
                    "observation": s.observation,
                    "is_final": s.is_final,
                }
                for s in result.steps
            ],
            "citations": [
                {
                    "file_path": c.file_path,
                    "symbol_name": c.symbol_name,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                }
                for c in result.citations
            ],
        }
        print(json.dumps(out, indent=2))
        return

    # Render Step-by-Step Trajectory
    root_tree = Tree(f"[bold magenta]Investigation Trajectory ({len(result.steps)} steps)[/bold magenta]")
    for step in result.steps:
        step_header = f"[bold cyan]Step {step.step_number}[/bold cyan]"
        step_branch = root_tree.add(step_header)
        
        if step.thought:
            step_branch.add(f"[dim italic]Thought:[/dim italic] {step.thought}")

        if step.tool_call:
            tool_name = step.tool_call.tool_name
            args_str = json.dumps(step.tool_call.arguments)
            step_branch.add(f"[bold yellow]Tool Call:[/bold yellow] [green]{tool_name}[/green]({args_str})")

        if step.observation and not step.is_final:
            obs_preview = step.observation[:300] + ("..." if len(step.observation) > 300 else "")
            step_branch.add(f"[dim]Observation: {obs_preview}[/dim]")

    console.print(Panel(root_tree, title="Agent ReAct Execution Trace", border_style="magenta"))

    # Render Final Synthesis Panel
    console.print(Panel(
        result.answer,
        title="[bold green]Investigation Findings & Conclusion[/bold green]",
        border_style="green",
        subtitle=f"[dim]Tools: {', '.join(result.tools_used) or 'none'} | Latency: {result.latency_seconds:.2f}s[/dim]",
        subtitle_align="right",
    ))

    # Render Citations Table
    if result.citations:
        table = Table(title="[Referenced Source Citations]", header_style="bold cyan")
        table.add_column("#", justify="right", style="dim", width=3)
        table.add_column("File & Line", style="bold white")
        table.add_column("Symbol", style="cyan")

        for idx, c in enumerate(result.citations, 1):
            line_str = f"{c.file_path}:{c.start_line}" if c.start_line == c.end_line else f"{c.file_path}:{c.start_line}-{c.end_line}"
            table.add_row(str(idx), line_str, c.symbol_name or "-")
        console.print(table)

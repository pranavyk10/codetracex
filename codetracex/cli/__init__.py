"""CLI package for CodeTraceX (Phase 7)."""

from codetracex.cli.editor import (
    detect_installed_editors,
    get_preferred_editor,
    open_in_editor,
    parse_file_target,
    set_preferred_editor,
)
from codetracex.cli.eval_cmd import run_eval
from codetracex.cli.git_why_cmd import run_git_why
from codetracex.cli.impact_cmd import run_impact
from codetracex.cli.investigate_cmd import run_investigate
from codetracex.cli.query_cmd import run_query
from codetracex.cli.repl import run_repl
from codetracex.cli.theme import (
    AVAILABLE_THEMES,
    get_active_theme,
    render_code_snippet,
    set_active_theme,
)


def get_app():
    from codetracex.cli.main import app
    return app


__all__ = [
    "get_app",
    "run_repl",
    "run_query",
    "run_investigate",
    "run_impact",
    "run_git_why",
    "run_eval",
    "open_in_editor",
    "parse_file_target",
    "detect_installed_editors",
    "get_preferred_editor",
    "set_preferred_editor",
    "get_active_theme",
    "set_active_theme",
    "render_code_snippet",
    "AVAILABLE_THEMES",
]

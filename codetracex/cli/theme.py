"""
Theme and Syntax Highlighting Manager for CodeTraceX CLI.
Provides customizable color schemes, bounded line number displays,
and rich syntax rendering.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from codetracex.core.logger import console

AVAILABLE_THEMES = [
    "dracula",
    "monokai",
    "github-dark",
    "one-dark",
    "nord",
    "solarized-dark",
    "fruity",
    "material",
    "native",
    "ansi_dark",
]

_CONFIG_DIR = Path.home() / ".codetracex"
_PREFS_FILE = _CONFIG_DIR / "preferences.json"

DEFAULT_THEME = "dracula"

# File extension to syntax lexer language mapping
EXT_TO_LANG: Dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".toml": "toml",
    ".md": "markdown",
    ".rs": "rust",
    ".go": "go",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".java": "java",
    ".html": "html",
    ".css": "css",
    ".dockerfile": "dockerfile",
}


def get_active_theme() -> str:
    """Retrieve active Pygments/Rich theme name."""
    env_theme = os.environ.get("CODETRACEX_THEME")
    if env_theme and env_theme.lower() in AVAILABLE_THEMES:
        return env_theme.lower()

    if _PREFS_FILE.exists():
        try:
            prefs = json.loads(_PREFS_FILE.read_text(encoding="utf-8"))
            theme = prefs.get("theme", "").lower()
            if theme in AVAILABLE_THEMES:
                return theme
        except Exception:
            pass

    return DEFAULT_THEME


def set_active_theme(theme_name: str) -> bool:
    """Save active theme to preferences."""
    theme_key = theme_name.strip().lower()
    if theme_key not in AVAILABLE_THEMES:
        return False

    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    prefs = {}
    if _PREFS_FILE.exists():
        try:
            prefs = json.loads(_PREFS_FILE.read_text(encoding="utf-8"))
        except Exception:
            prefs = {}
    prefs["theme"] = theme_key
    _PREFS_FILE.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    return True


def detect_language(file_path: str, fallback: str = "python") -> str:
    """Detect language syntax from file path extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if path.name.lower() in ("dockerfile", "dockerfile.dev", "dockerfile.prod"):
        return "dockerfile"
    return EXT_TO_LANG.get(ext, fallback)


def render_code_snippet(
    code: str,
    file_path: str,
    start_line: int = 1,
    end_line: Optional[int] = None,
    language: Optional[str] = None,
    highlight_lines: Optional[Sequence[int]] = None,
    symbol_name: Optional[str] = None,
    theme: Optional[str] = None,
) -> Panel:
    """
    Render a syntax-highlighted code block with line numbers and breadcrumbs.
    """
    active_theme = theme or get_active_theme()
    lang = language or detect_language(file_path)
    
    # Calculate end line if not provided
    lines = code.splitlines()
    computed_end_line = end_line or (start_line + max(0, len(lines) - 1))

    syntax = Syntax(
        code=code,
        lexer=lang,
        theme=active_theme,
        line_numbers=True,
        start_line=start_line,
        highlight_lines=set(highlight_lines or []),
        word_wrap=True,
        background_color="default",
    )

    title_text = Text()
    title_text.append(file_path, style="bold cyan")
    title_text.append(f":L{start_line}-L{computed_end_line}", style="bold yellow")
    if symbol_name:
        title_text.append(f"  [{symbol_name}]", style="italic green")

    return Panel(
        syntax,
        title=title_text,
        title_align="left",
        border_style="dim cyan",
        subtitle=f"[dim]theme: {active_theme} | {lang}[/dim]",
        subtitle_align="right",
    )

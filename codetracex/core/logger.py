"""Console logging and status utilities for CodeTraceX."""

import sys
import logging
from typing import Optional
from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# Ensure Windows terminal handles UTF-8 gracefully
if sys.platform == "win32":
    try:
        if sys.stdout and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if sys.stderr and hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "highlight": "bold magenta",
    "dim": "dim white",
})

console = Console(theme=custom_theme, legacy_windows=False)


def setup_logger(name: str = "codetracex", level: int = logging.INFO) -> logging.Logger:
    """Configure rich-enabled structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
        )
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def get_logger(name: str = "codetracex", level: int = logging.INFO) -> logging.Logger:
    """Convenience alias for setup_logger."""
    return setup_logger(name=name, level=level)


logger = setup_logger()

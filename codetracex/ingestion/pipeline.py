"""
CodeTraceX - Repository Ingestion Pipeline
Scans repository directory trees, applies ignore rules, parses multi-language AST symbols,
and extracts Git version control history.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Set
from codetracex.core.logger import get_logger
from codetracex.ingestion.git_extractor import GitHistoryExtractor
from codetracex.ingestion.parsers import detect_language, get_parser
from codetracex.ingestion.schema import (
    FileIngestResult,
    Language,
    RepositoryIngestResult,
    SymbolChunk,
)

logger = get_logger("codetracex.pipeline")

# Standard directory names to always ignore during ingestion
DEFAULT_IGNORE_DIRS: Set[str] = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "env",
    "ENV",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".codetracex",
    "dist",
    "build",
    "develop-eggs",
    "downloads",
    "eggs",
    ".eggs",
    "lib",
    "lib64",
    "parts",
    "sdist",
    "var",
    "wheels",
    "htmlcov",
    ".tox",
    ".idea",
    ".vscode",
    ".plans",
    ".cache",
    "target",
}

# File extensions to ignore (binary, archives, compiled, media)
IGNORE_EXTENSIONS: Set[str] = {
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".pdf",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".lock",
    ".db", ".sqlite", ".sqlite3", ".kuzu", ".lancedb",
    ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".mp3",
}


class IngestionPipeline:
    """
    Orchestrates repository scanning, multi-language AST extraction, and Git metadata capture.
    """

    def __init__(
        self,
        root_path: str | Path,
        repo_id: Optional[str] = None,
        custom_ignore_dirs: Optional[Set[str]] = None,
    ):
        self.root_path = Path(root_path).resolve()
        self.repo_id = repo_id or self.root_path.name
        self.ignore_dirs = DEFAULT_IGNORE_DIRS.union(custom_ignore_dirs or set())
        self.gitignore_patterns = self._load_gitignore()

    def _load_gitignore(self) -> List[str]:
        """Load and parse .gitignore rules if present."""
        gitignore_path = self.root_path / ".gitignore"
        patterns: List[str] = []
        if gitignore_path.exists():
            try:
                for line in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        patterns.append(stripped.rstrip("/"))
            except Exception as e:
                logger.debug(f"Failed reading .gitignore: {e}")
        return patterns

    def should_ignore(self, file_or_dir_path: Path) -> bool:
        """Check if file or directory should be excluded from ingestion."""
        rel_str = str(file_or_dir_path.relative_to(self.root_path)).replace("\\", "/")
        name = file_or_dir_path.name

        # Check default ignore directory names
        if file_or_dir_path.is_dir() and name in self.ignore_dirs:
            return True

        # Check if any parent folder is ignored
        for parent in file_or_dir_path.parents:
            if parent == self.root_path:
                break
            if parent.name in self.ignore_dirs:
                return True

        # Check binary/media extension
        if file_or_dir_path.is_file():
            ext = file_or_dir_path.suffix.lower()
            if ext in IGNORE_EXTENSIONS:
                return True

        # Check .gitignore patterns
        for pat in self.gitignore_patterns:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_str, pat) or fnmatch.fnmatch(rel_str, f"*{pat}*"):
                return True

        return False

    def scan_files(self) -> List[Path]:
        """Discover all eligible source files in the repository."""
        discovered: List[Path] = []

        for root, dirs, files in os.walk(self.root_path, topdown=True):
            # Prune ignored directories in-place
            dirs[:] = [d for d in dirs if d not in self.ignore_dirs and not self.should_ignore(Path(root) / d)]

            for file in files:
                file_path = Path(root) / file
                if not self.should_ignore(file_path):
                    # Check if file is text/supported
                    lang = detect_language(str(file_path))
                    if lang != Language.UNKNOWN or file_path.suffix in {".txt", ".json", ".md", ".toml"}:
                        discovered.append(file_path)

        return sorted(discovered)

    def ingest_file(self, file_path: Path) -> FileIngestResult:
        """Parse an individual source file and extract SymbolChunks."""
        rel_path = str(file_path.relative_to(self.root_path)).replace("\\", "/")
        lang = detect_language(rel_path)

        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            lines = content.splitlines()
            size_bytes = file_path.stat().st_size

            parser = get_parser(rel_path, lang)
            if parser:
                symbols = parser.parse(content, rel_path, self.repo_id)
            else:
                symbols = []

            return FileIngestResult(
                file_path=rel_path,
                language=lang,
                symbols=symbols,
                total_lines=len(lines),
                size_bytes=size_bytes,
                error=None,
            )

        except Exception as e:
            logger.warning(f"Error ingesting file {rel_path}: {e}")
            return FileIngestResult(
                file_path=rel_path,
                language=lang,
                symbols=[],
                total_lines=0,
                size_bytes=0,
                error=str(e),
            )

    def run(
        self,
        include_git: bool = True,
        max_commits: int = 100,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> RepositoryIngestResult:
        """
        Execute full repository ingestion.

        Args:
            include_git: Whether to extract Git history and commit logs.
            max_commits: Max number of recent commits to ingest.
            progress_callback: Optional callback(current, total, filename) for UI progress bars.
        """
        start_time = time.time()
        files = self.scan_files()
        total_files = len(files)

        ingested_files: List[FileIngestResult] = []
        symbols_by_type: Dict[str, int] = {}
        symbols_by_lang: Dict[str, int] = {}
        total_symbols = 0

        for i, file_path in enumerate(files):
            rel_name = str(file_path.relative_to(self.root_path)).replace("\\", "/")
            if progress_callback:
                progress_callback(i + 1, total_files, rel_name)

            res = self.ingest_file(file_path)
            ingested_files.append(res)

            for sym in res.symbols:
                total_symbols += 1
                sym_type = sym.symbol_type.value
                symbols_by_type[sym_type] = symbols_by_type.get(sym_type, 0) + 1

                lang_str = sym.language.value
                symbols_by_lang[lang_str] = symbols_by_lang.get(lang_str, 0) + 1

        # Git History Ingestion
        git_commits = []
        git_avail = False
        if include_git:
            git_extractor = GitHistoryExtractor(self.root_path)
            if git_extractor.is_git_repo:
                git_avail = True
                git_commits = git_extractor.extract_commits(max_commits=max_commits)

        duration = time.time() - start_time

        return RepositoryIngestResult(
            repo_id=self.repo_id,
            root_path=str(self.root_path),
            total_files_scanned=total_files,
            total_files_parsed=len(ingested_files),
            total_symbols=total_symbols,
            symbols_by_type=symbols_by_type,
            symbols_by_language=symbols_by_lang,
            duration_seconds=round(duration, 3),
            files=ingested_files,
            git_commits=git_commits,
            git_available=git_avail,
        )

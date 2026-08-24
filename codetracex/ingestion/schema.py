"""
CodeTraceX - AST-Aware Ingestion Schemas
Data models for structural symbol chunks, git history, blame, and ingestion results.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict


class SymbolType(str, Enum):
    """Types of code symbols extracted by AST parsers."""
    FUNCTION = "function"
    ASYNC_FUNCTION = "async_function"
    METHOD = "method"
    ASYNC_METHOD = "async_method"
    CLASS = "class"
    INTERFACE = "interface"
    TYPE_ALIAS = "type_alias"
    VARIABLE = "variable"
    API_ENDPOINT = "api_endpoint"
    SQL_TABLE = "sql_table"
    SQL_VIEW = "sql_view"
    CONFIG_BLOCK = "config_block"
    DOC_SECTION = "doc_section"
    MODULE = "module"
    OTHER = "other"


class Language(str, Enum):
    """Supported programming and markup languages."""
    PYTHON = "python"
    TYPESCRIPT = "typescript"
    JAVASCRIPT = "javascript"
    SQL = "sql"
    YAML = "yaml"
    DOCKERFILE = "dockerfile"
    MARKDOWN = "markdown"
    JSON = "json"
    ENV = "env"
    UNKNOWN = "unknown"


class SymbolChunk(BaseModel):
    """
    AST-aware structural code chunk.
    Represents an atomic semantic code unit with rich metadata, call sites, and relationships.
    """
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    repo_id: str = Field(description="Unique identifier of the repository")
    file_path: str = Field(description="Normalized relative path to the file within repo")
    symbol_name: str = Field(description="Canonical name of the symbol (e.g., 'create_user', 'UserRepository')")
    symbol_type: SymbolType = Field(description="Semantic type of the symbol")
    language: Language = Field(description="Programming or config language")
    start_line: int = Field(description="1-based starting line number in source file")
    end_line: int = Field(description="1-based ending line number in source file (inclusive)")
    parent_class: Optional[str] = Field(default=None, description="Name of parent enclosing class if a method")
    signature: Optional[str] = Field(default=None, description="Full callable signature including types")
    docstring: Optional[str] = Field(default=None, description="Extracted docstring, JSDoc, or block comment")
    code_content: str = Field(description="Exact source code lines for this symbol")
    imports: List[str] = Field(default_factory=list, description="List of imported module/symbol names in file/scope")
    calls: List[str] = Field(default_factory=list, description="Downstream functions, methods, or APIs invoked")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary extra metadata (decorators, route info, etc.)")

    @property
    def line_count(self) -> int:
        """Calculate total number of lines."""
        return max(1, self.end_line - self.start_line + 1)

    @property
    def qualified_name(self) -> str:
        """Return fully qualified name (e.g. Class.method or function)."""
        if self.parent_class:
            return f"{self.parent_class}.{self.symbol_name}"
        return self.symbol_name

    @property
    def location_breadcrumb(self) -> str:
        """Formatted location header: path:Lstart-Lend [type: name]"""
        return f"{self.file_path}:L{self.start_line}-L{self.end_line} [{self.symbol_type.value}: {self.qualified_name}]"


class GitCommitInfo(BaseModel):
    """Metadata representing a single Git commit."""
    model_config = ConfigDict(extra="ignore")

    commit_sha: str = Field(description="Full 40-character commit SHA")
    short_sha: str = Field(description="Short 7-character commit SHA")
    author_name: str = Field(description="Author name")
    author_email: str = Field(description="Author email")
    authored_datetime: datetime = Field(description="Timestamp of commit")
    message: str = Field(description="Commit message")
    files_changed: List[str] = Field(default_factory=list, description="List of modified file paths")
    insertions: int = Field(default=0, description="Number of inserted lines")
    deletions: int = Field(default=0, description="Number of deleted lines")
    diff_summary: List[Dict[str, Any]] = Field(default_factory=list, description="Per-file change summaries")


class GitBlameInfo(BaseModel):
    """Line-level Git blame metadata."""
    model_config = ConfigDict(extra="ignore")

    file_path: str = Field(description="Relative path to file")
    line_number: int = Field(description="1-based line number")
    commit_sha: str = Field(description="Commit SHA modifying this line")
    author_name: str = Field(description="Author who last modified this line")
    author_email: str = Field(description="Email of author")
    authored_datetime: Optional[datetime] = Field(default=None, description="Timestamp of change")
    line_content: str = Field(default="", description="Code content of the line")


class FileIngestResult(BaseModel):
    """Outcome of scanning and parsing an individual source file."""
    model_config = ConfigDict(extra="ignore")

    file_path: str
    language: Language
    symbols: List[SymbolChunk] = Field(default_factory=list)
    total_lines: int = 0
    size_bytes: int = 0
    error: Optional[str] = None


class RepositoryIngestResult(BaseModel):
    """Summary of a full repository ingestion run."""
    model_config = ConfigDict(extra="ignore")

    repo_id: str
    root_path: str
    total_files_scanned: int = 0
    total_files_parsed: int = 0
    total_symbols: int = 0
    symbols_by_type: Dict[str, int] = Field(default_factory=dict)
    symbols_by_language: Dict[str, int] = Field(default_factory=dict)
    duration_seconds: float = 0.0
    files: List[FileIngestResult] = Field(default_factory=list)
    git_commits: List[GitCommitInfo] = Field(default_factory=list)
    git_available: bool = False

"""
CodeTraceX - AST Parsing and Multi-Language Ingestion Package (Phase 2).
"""

from codetracex.ingestion.schema import (
    SymbolType,
    Language,
    SymbolChunk,
    GitCommitInfo,
    GitBlameInfo,
    FileIngestResult,
    RepositoryIngestResult,
)
from codetracex.ingestion.parsers import (
    BaseParser,
    PythonASTParser,
    JavaScriptASTParser,
    SQLSchemaParser,
    ConfigAndDocParser,
    detect_language,
    get_parser,
    parse_file_symbols,
)
from codetracex.ingestion.git_extractor import GitHistoryExtractor
from codetracex.ingestion.pipeline import IngestionPipeline

__all__ = [
    "SymbolType",
    "Language",
    "SymbolChunk",
    "GitCommitInfo",
    "GitBlameInfo",
    "FileIngestResult",
    "RepositoryIngestResult",
    "BaseParser",
    "PythonASTParser",
    "JavaScriptASTParser",
    "SQLSchemaParser",
    "ConfigAndDocParser",
    "detect_language",
    "get_parser",
    "parse_file_symbols",
    "GitHistoryExtractor",
    "IngestionPipeline",
]

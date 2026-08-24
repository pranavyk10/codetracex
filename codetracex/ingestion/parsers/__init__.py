"""
CodeTraceX - Parser Registry & Language Detection
"""

from __future__ import annotations

from typing import List, Optional
from codetracex.ingestion.parsers.base import BaseParser
from codetracex.ingestion.parsers.config_parser import ConfigAndDocParser
from codetracex.ingestion.parsers.javascript_parser import JavaScriptASTParser
from codetracex.ingestion.parsers.python_parser import PythonASTParser
from codetracex.ingestion.parsers.sql_parser import SQLSchemaParser
from codetracex.ingestion.schema import Language, SymbolChunk

_PARSERS: List[BaseParser] = [
    PythonASTParser(),
    JavaScriptASTParser(),
    SQLSchemaParser(),
    ConfigAndDocParser(),
]


def detect_language(file_path: str) -> Language:
    """Infer the programming or markup language from a file path."""
    clean = file_path.lower().replace("\\", "/")
    filename = clean.rsplit("/", 1)[-1]
    ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""

    if ext in (".py", ".pyi", ".pyw"):
        return Language.PYTHON
    elif ext in (".ts", ".tsx", ".mts", ".cts"):
        return Language.TYPESCRIPT
    elif ext in (".js", ".jsx", ".mjs", ".cjs"):
        return Language.JAVASCRIPT
    elif ext in (".sql", ".ddl", ".prisma", ".schema"):
        return Language.SQL
    elif ext in (".yaml", ".yml"):
        return Language.YAML
    elif "dockerfile" in filename or ext == ".dockerfile":
        return Language.DOCKERFILE
    elif ext in (".md", ".markdown"):
        return Language.MARKDOWN
    elif ext == ".json":
        return Language.JSON
    elif filename.startswith(".env") or filename.endswith(".env") or filename.endswith(".env.example"):
        return Language.ENV

    return Language.UNKNOWN


def get_parser(file_path: str, language: Optional[Language] = None) -> Optional[BaseParser]:
    """Retrieve the appropriate parser instance for a given file or language."""
    target_lang = language or detect_language(file_path)
    for parser in _PARSERS:
        if parser.can_parse(file_path, target_lang):
            return parser
    return None


def parse_file_symbols(
    code_content: str,
    file_path: str,
    repo_id: str = "default_repo",
    language: Optional[Language] = None,
) -> List[SymbolChunk]:
    """
    Convenience function to parse source code into SymbolChunks using registered parsers.
    """
    parser = get_parser(file_path, language)
    if parser:
        return parser.parse(code_content, file_path, repo_id)

    # Fallback if no parser matches
    lines = code_content.splitlines()
    return [
        SymbolChunk(
            repo_id=repo_id,
            file_path=file_path,
            symbol_name=file_path.rsplit("/", 1)[-1],
            symbol_type=SymbolChunk.__annotations__["symbol_type"].OTHER,
            language=Language.UNKNOWN,
            start_line=1,
            end_line=max(1, len(lines)),
            signature=None,
            docstring=None,
            code_content=code_content,
        )
    ]


__all__ = [
    "BaseParser",
    "PythonASTParser",
    "JavaScriptASTParser",
    "SQLSchemaParser",
    "ConfigAndDocParser",
    "detect_language",
    "get_parser",
    "parse_file_symbols",
]

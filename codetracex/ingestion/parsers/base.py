"""
CodeTraceX - Base Parser Interface
Abstract base class for all language-specific AST and symbol parsers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Set
from codetracex.ingestion.schema import Language, SymbolChunk


class BaseParser(ABC):
    """
    Abstract base class for extracting structural SymbolChunks from source code.
    """

    language: Language = Language.UNKNOWN
    supported_extensions: Set[str] = set()

    def can_parse(self, file_path: str, language: Optional[Language] = None) -> bool:
        """
        Check if this parser can handle the given file or language.
        """
        if language and language == self.language:
            return True
        ext = "." + file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        return ext in self.supported_extensions

    @abstractmethod
    def parse(
        self,
        code_content: str,
        file_path: str,
        repo_id: str = "default_repo",
    ) -> List[SymbolChunk]:
        """
        Parse source code string into a list of structural SymbolChunk objects.

        Args:
            code_content: Full raw content of the source file.
            file_path: Relative path of the file within the repository.
            repo_id: Repository identifier.

        Returns:
            List of extracted SymbolChunk objects.
        """
        pass

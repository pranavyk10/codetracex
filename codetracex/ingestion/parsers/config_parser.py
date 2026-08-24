"""
CodeTraceX - Config, Container & Documentation Parser
Extracts semantic chunks from YAML configs, Dockerfiles, .env templates, Markdown docs, and JSON.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set
import yaml
from codetracex.ingestion.parsers.base import BaseParser
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class ConfigAndDocParser(BaseParser):
    """
    Parser for configuration files, Dockerfiles, environment files, and documentation.
    """

    supported_extensions: Set[str] = {
        ".yaml",
        ".yml",
        ".env",
        ".example",
        ".md",
        ".markdown",
        ".json",
        ".dockerfile",
    }

    def can_parse(self, file_path: str, language: Optional[Language] = None) -> bool:
        if language in (Language.YAML, Language.DOCKERFILE, Language.MARKDOWN, Language.JSON, Language.ENV):
            return True
        filename = file_path.rsplit("/", 1)[-1].lower()
        if "dockerfile" in filename or filename.startswith(".env"):
            return True
        ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""
        return ext in self.supported_extensions

    def parse(
        self,
        code_content: str,
        file_path: str,
        repo_id: str = "default_repo",
    ) -> List[SymbolChunk]:
        """Route to appropriate config or doc parser."""
        if not code_content.strip():
            return []

        filename = file_path.rsplit("/", 1)[-1].lower()
        lines = code_content.splitlines(keepends=True)

        if "dockerfile" in filename:
            return self._parse_dockerfile(code_content, lines, file_path, repo_id)
        elif filename.startswith(".env") or filename.endswith(".env") or filename.endswith(".env.example"):
            return self._parse_env(code_content, lines, file_path, repo_id)
        elif filename.endswith(".md") or filename.endswith(".markdown"):
            return self._parse_markdown(code_content, lines, file_path, repo_id)
        elif filename.endswith(".yaml") or filename.endswith(".yml"):
            return self._parse_yaml(code_content, lines, file_path, repo_id)
        elif filename.endswith(".json"):
            return self._parse_json(code_content, lines, file_path, repo_id)

        # Generic config fallback
        return [
            SymbolChunk(
                repo_id=repo_id,
                file_path=file_path,
                symbol_name=filename,
                symbol_type=SymbolType.CONFIG_BLOCK,
                language=Language.UNKNOWN,
                start_line=1,
                end_line=max(1, len(lines)),
                signature=f"Config {filename}",
                docstring=None,
                code_content=code_content,
            )
        ]

    def _parse_yaml(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse YAML files into top-level key blocks or services."""
        chunks: List[SymbolChunk] = []

        try:
            parsed = yaml.safe_load(code_content)
        except Exception:
            parsed = None

        # Find top-level unindented keys (e.g. `services:`, `version:`, `jobs:`)
        top_level_regex = re.compile(r"^([a-zA-Z0-9_-]+):", re.MULTILINE)
        matches = list(top_level_regex.finditer(code_content))

        if matches:
            for i, match in enumerate(matches):
                key = match.group(1)
                start_pos = match.start()
                start_line = code_content[:start_pos].count("\n") + 1

                if i + 1 < len(matches):
                    next_start_pos = matches[i + 1].start()
                    end_line = code_content[:next_start_pos].count("\n")
                else:
                    end_line = len(lines)

                content = "".join(lines[start_line - 1 : end_line])

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=key,
                        symbol_type=SymbolType.CONFIG_BLOCK,
                        language=Language.YAML,
                        start_line=start_line,
                        end_line=max(start_line, end_line),
                        signature=f"yaml: {key}",
                        docstring=None,
                        code_content=content,
                        metadata={"key": key},
                    )
                )
        else:
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=file_path.rsplit("/", 1)[-1],
                    symbol_type=SymbolType.CONFIG_BLOCK,
                    language=Language.YAML,
                    start_line=1,
                    end_line=max(1, len(lines)),
                    signature="YAML Document",
                    docstring=None,
                    code_content=code_content,
                )
            )

        return chunks

    def _parse_dockerfile(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse Dockerfile stages and major instructions."""
        chunks: List[SymbolChunk] = []

        # Find FROM stages: FROM base AS stage
        from_regex = re.compile(
            r"^FROM\s+([^\s]+)(?:\s+AS\s+([a-zA-Z0-9_-]+))?",
            re.IGNORECASE | re.MULTILINE,
        )
        matches = list(from_regex.finditer(code_content))

        if matches:
            for i, match in enumerate(matches):
                base_image, stage_name = match.groups()
                name = stage_name or f"stage_{i+1}({base_image})"
                start_pos = match.start()
                start_line = code_content[:start_pos].count("\n") + 1

                if i + 1 < len(matches):
                    next_start_pos = matches[i + 1].start()
                    end_line = code_content[:next_start_pos].count("\n")
                else:
                    end_line = len(lines)

                content = "".join(lines[start_line - 1 : end_line])

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.CONFIG_BLOCK,
                        language=Language.DOCKERFILE,
                        start_line=start_line,
                        end_line=max(start_line, end_line),
                        signature=f"FROM {base_image}" + (f" AS {stage_name}" if stage_name else ""),
                        docstring=None,
                        code_content=content,
                        metadata={"base_image": base_image, "stage": stage_name},
                    )
                )
        else:
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name="Dockerfile",
                    symbol_type=SymbolType.CONFIG_BLOCK,
                    language=Language.DOCKERFILE,
                    start_line=1,
                    end_line=max(1, len(lines)),
                    signature="Dockerfile",
                    docstring=None,
                    code_content=code_content,
                )
            )

        return chunks

    def _parse_env(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse .env environment variables into a structured chunk."""
        env_keys = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key = stripped.split("=", 1)[0].strip()
                env_keys.append(key)

        return [
            SymbolChunk(
                repo_id=repo_id,
                file_path=file_path,
                symbol_name=file_path.rsplit("/", 1)[-1],
                symbol_type=SymbolType.CONFIG_BLOCK,
                language=Language.ENV,
                start_line=1,
                end_line=max(1, len(lines)),
                signature=f"Environment Variables ({len(env_keys)} keys)",
                docstring=None,
                code_content=code_content,
                metadata={"keys": env_keys},
            )
        ]

    def _parse_markdown(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse Markdown documents into heading sections."""
        chunks: List[SymbolChunk] = []

        # Find # Heading 1, ## Heading 2, ### Heading 3
        heading_regex = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
        matches = list(heading_regex.finditer(code_content))

        if matches:
            for i, match in enumerate(matches):
                hashes, title = match.groups()
                level = len(hashes)
                title = title.strip()
                start_pos = match.start()
                start_line = code_content[:start_pos].count("\n") + 1

                if i + 1 < len(matches):
                    next_start_pos = matches[i + 1].start()
                    end_line = code_content[:next_start_pos].count("\n")
                else:
                    end_line = len(lines)

                content = "".join(lines[start_line - 1 : end_line])

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=title,
                        symbol_type=SymbolType.DOC_SECTION,
                        language=Language.MARKDOWN,
                        start_line=start_line,
                        end_line=max(start_line, end_line),
                        signature=f"{'#' * level} {title}",
                        docstring=None,
                        code_content=content,
                        metadata={"level": level, "heading": title},
                    )
                )
        else:
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=file_path.rsplit("/", 1)[-1],
                    symbol_type=SymbolType.DOC_SECTION,
                    language=Language.MARKDOWN,
                    start_line=1,
                    end_line=max(1, len(lines)),
                    signature="Markdown Document",
                    docstring=None,
                    code_content=code_content,
                )
            )

        return chunks

    def _parse_json(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse JSON files (package.json, tsconfig.json, configs)."""
        filename = file_path.rsplit("/", 1)[-1]
        return [
            SymbolChunk(
                repo_id=repo_id,
                file_path=file_path,
                symbol_name=filename,
                symbol_type=SymbolType.CONFIG_BLOCK,
                language=Language.JSON,
                start_line=1,
                end_line=max(1, len(lines)),
                signature=f"JSON Config {filename}",
                docstring=None,
                code_content=code_content,
            )
        ]

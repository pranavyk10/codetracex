"""
CodeTraceX - SQL and Schema Symbol Parser
Extracts tables, views, columns, constraints, foreign keys, indexes, and Prisma schema models.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set
from codetracex.ingestion.parsers.base import BaseParser
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class SQLSchemaParser(BaseParser):
    """
    Parser for SQL scripts, DDL statements, migrations, and Prisma schemas.
    """

    language: Language = Language.SQL
    supported_extensions: Set[str] = {".sql", ".ddl", ".prisma", ".schema"}

    def parse(
        self,
        code_content: str,
        file_path: str,
        repo_id: str = "default_repo",
    ) -> List[SymbolChunk]:
        """Parse SQL / Prisma file into structural table and view chunks."""
        if not code_content.strip():
            return []

        lines = code_content.splitlines(keepends=True)

        if file_path.endswith(".prisma"):
            return self._parse_prisma(code_content, lines, file_path, repo_id)

        return self._parse_sql(code_content, lines, file_path, repo_id)

    def _parse_sql(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse standard SQL DDL statements with nested parenthesis balance."""
        chunks: List[SymbolChunk] = []

        # 1. Parse CREATE TABLE with balanced parentheses
        header_regex = re.compile(
            r"""CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[`"\[]?([a-zA-Z0-9_]+)[`"\]]?\.)?[`"\[]?([a-zA-Z0-9_]+)[`"\]]?\s*\(""",
            re.IGNORECASE,
        )

        for match in header_regex.finditer(code_content):
            schema_name, table_name = match.groups()
            full_table_name = f"{schema_name}.{table_name}" if schema_name else table_name
            open_pos = match.end() - 1  # Index of '('

            # Find matching ')'
            depth = 0
            close_pos = -1
            in_single_quote = False
            in_double_quote = False

            for i in range(open_pos, len(code_content)):
                char = code_content[i]
                if char == "'" and not in_double_quote:
                    in_single_quote = not in_single_quote
                elif char == '"' and not in_single_quote:
                    in_double_quote = not in_double_quote
                elif not in_single_quote and not in_double_quote:
                    if char == "(":
                        depth += 1
                    elif char == ")":
                        depth -= 1
                        if depth == 0:
                            close_pos = i
                            break

            if close_pos != -1:
                # Include optional trailing semicolon
                end_pos = close_pos + 1
                if end_pos < len(code_content) and code_content[end_pos] == ";":
                    end_pos += 1

                body = code_content[open_pos + 1 : close_pos]
                start_line = code_content[: match.start()].count("\n") + 1
                end_line = code_content[:end_pos].count("\n") + 1
                content = "".join(lines[start_line - 1 : end_line])

                columns, foreign_keys = self._parse_columns_and_fks(body)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=full_table_name,
                        symbol_type=SymbolType.SQL_TABLE,
                        language=Language.SQL,
                        start_line=start_line,
                        end_line=end_line,
                        parent_class=None,
                        signature=f"CREATE TABLE {full_table_name}",
                        docstring=None,
                        code_content=content,
                        imports=[],
                        calls=[f"table:{fk}" for fk in foreign_keys],
                        metadata={
                            "table_name": full_table_name,
                            "columns": columns,
                            "foreign_keys": foreign_keys,
                        },
                    )
                )

        # 2. Parse CREATE VIEW statements
        create_view_regex = re.compile(
            r"""CREATE\s+(?:OR\s+REPLACE\s+)?(?:MATERIALIZED\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[`"\[]?([a-zA-Z0-9_]+)[`"\]]?\.)?[`"\[]?([a-zA-Z0-9_]+)[`"\]]?\s+AS\s+(.*?)(?:;\s*$|(?=\n\s*CREATE)|\Z)""",
            re.IGNORECASE | re.DOTALL | re.MULTILINE,
        )

        for match in create_view_regex.finditer(code_content):
            schema_name, view_name, view_body = match.groups()
            full_view_name = f"{schema_name}.{view_name}" if schema_name else view_name

            start_pos = match.start()
            end_pos = match.end()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = code_content[:end_pos].count("\n") + 1
            content = "".join(lines[start_line - 1 : end_line])

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=full_view_name,
                    symbol_type=SymbolType.SQL_VIEW,
                    language=Language.SQL,
                    start_line=start_line,
                    end_line=end_line,
                    parent_class=None,
                    signature=f"CREATE VIEW {full_view_name}",
                    docstring=None,
                    code_content=content,
                    imports=[],
                    calls=[],
                    metadata={"view_name": full_view_name},
                )
            )

        # Fallback if no tables/views matched
        if not chunks:
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=file_path.rsplit("/", 1)[-1].replace(".sql", ""),
                    symbol_type=SymbolType.MODULE,
                    language=Language.SQL,
                    start_line=1,
                    end_line=max(1, len(lines)),
                    signature=f"SQL Script ({len(lines)} lines)",
                    docstring=None,
                    code_content=code_content,
                    imports=[],
                    calls=[],
                )
            )

        return chunks

    def _parse_columns_and_fks(self, body: str) -> tuple[List[Dict[str, str]], List[str]]:
        """Parse columns, types, and foreign key references from table body."""
        columns: List[Dict[str, str]] = []
        foreign_keys: List[str] = []

        lines = [line.strip().rstrip(",") for line in body.split("\n") if line.strip()]
        for line in lines:
            upper = line.upper()
            if upper.startswith("CONSTRAINT") or upper.startswith("PRIMARY KEY") or upper.startswith("UNIQUE") or upper.startswith("INDEX"):
                if "FOREIGN KEY" in upper and "REFERENCES" in upper:
                    fk_match = re.search(r"REFERENCES\s+[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?", line, re.IGNORECASE)
                    if fk_match:
                        foreign_keys.append(fk_match.group(1))
                continue

            if "FOREIGN KEY" in upper and "REFERENCES" in upper:
                fk_match = re.search(r"REFERENCES\s+[`\"\[]?([a-zA-Z0-9_]+)[`\"\]]?", line, re.IGNORECASE)
                if fk_match:
                    foreign_keys.append(fk_match.group(1))
                continue

            # Standard column: name type [constraints]
            parts = line.split()
            if len(parts) >= 2:
                col_name = parts[0].strip('`"[]')
                col_type = parts[1].strip(",")
                if col_name.upper() not in ("PRIMARY", "FOREIGN", "KEY", "CONSTRAINT", "CHECK", "INDEX"):
                    columns.append({"name": col_name, "type": col_type, "raw": line})

        return columns, foreign_keys

    def _parse_prisma(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
    ) -> List[SymbolChunk]:
        """Parse Prisma schema models and enums."""
        chunks: List[SymbolChunk] = []

        model_regex = re.compile(
            r"""model\s+([a-zA-Z0-9_]+)\s*\{(.*?)\}""", re.DOTALL
        )
        for match in model_regex.finditer(code_content):
            model_name, body = match.groups()
            start_pos = match.start()
            end_pos = match.end()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = code_content[:end_pos].count("\n") + 1
            content = "".join(lines[start_line - 1 : end_line])

            relations = []
            for line in body.split("\n"):
                if "@relation" in line:
                    rel_match = re.search(r"@relation\(.*?references:\s*\[(.*?)\]", line)
                    if rel_match:
                        relations.append(rel_match.group(1))

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=model_name,
                    symbol_type=SymbolType.SQL_TABLE,
                    language=Language.SQL,
                    start_line=start_line,
                    end_line=end_line,
                    signature=f"model {model_name}",
                    docstring=None,
                    code_content=content,
                    imports=[],
                    calls=[f"relation:{r}" for r in relations],
                    metadata={"prisma_model": model_name},
                )
            )

        enum_regex = re.compile(
            r"""enum\s+([a-zA-Z0-9_]+)\s*\{(.*?)\}""", re.DOTALL
        )
        for match in enum_regex.finditer(code_content):
            enum_name, _ = match.groups()
            start_pos = match.start()
            end_pos = match.end()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = code_content[:end_pos].count("\n") + 1
            content = "".join(lines[start_line - 1 : end_line])

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=enum_name,
                    symbol_type=SymbolType.TYPE_ALIAS,
                    language=Language.SQL,
                    start_line=start_line,
                    end_line=end_line,
                    signature=f"enum {enum_name}",
                    docstring=None,
                    code_content=content,
                    imports=[],
                    calls=[],
                    metadata={"prisma_enum": enum_name},
                )
            )

        return chunks

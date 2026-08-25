"""
CodeTraceX - BM25 Lexical Store (SQLite FTS5)
High-performance local code symbol indexing and BM25 full-text retrieval with code-aware tokenization.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from codetracex.config.settings import Settings, get_settings
from codetracex.core.exceptions import LexicalStoreError
from codetracex.core.logger import logger
from codetracex.graph.schema import LexicalSearchResult
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class CodeTokenizer:
    """
    Code-aware text tokenizer.
    Splits camelCase, PascalCase, snake_case, and kebab-case into individual search tokens
    while preserving original identifiers.
    """

    @staticmethod
    def split_identifier(ident: str) -> List[str]:
        """Split a code identifier into subwords and lowercase tokens."""
        if not ident:
            return []

        # Replace non-alphanumeric with spaces
        cleaned = re.sub(r"[^a-zA-Z0-9_]", " ", ident)
        parts = cleaned.split()

        subwords: Set[str] = set()
        subwords.add(ident.lower())

        for part in parts:
            if not part:
                continue
            subwords.add(part.lower())
            # Split camelCase / PascalCase
            camel_split = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)", part)
            for token in camel_split:
                if token:
                    subwords.add(token.lower())
            # Split snake_case
            snake_split = part.split("_")
            for token in snake_split:
                if token:
                    subwords.add(token.lower())

        return sorted(list(subwords))

    @classmethod
    def generate_tokenized_content(cls, chunk: SymbolChunk) -> str:
        """Construct full tokenized search string from a SymbolChunk."""
        tokens: List[str] = []

        # Symbol name and qualified name tokens
        tokens.extend(cls.split_identifier(chunk.symbol_name))
        if chunk.parent_class:
            tokens.extend(cls.split_identifier(chunk.parent_class))

        # File path tokens
        tokens.extend(cls.split_identifier(chunk.file_path))

        # Signature tokens
        if chunk.signature:
            tokens.extend(cls.split_identifier(chunk.signature))

        # Docstring tokens
        if chunk.docstring:
            words = re.findall(r"\b[a-zA-Z0-9_]{2,}\b", chunk.docstring)
            for w in words:
                tokens.extend(cls.split_identifier(w))

        # Imports & Calls tokens
        for imp in chunk.imports:
            tokens.extend(cls.split_identifier(imp))
        for call in chunk.calls:
            tokens.extend(cls.split_identifier(call))

        return " ".join(tokens)


class BM25LexicalStore:
    """
    Embedded SQLite FTS5 Lexical Search Engine with BM25 ranking.
    Provides sub-millisecond keyword and identifier search across repositories.
    """

    def __init__(self, db_path: Optional[Path | str] = None, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = self.settings.sqlite_path

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        """Create a configured SQLite connection and ensure clean closure."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initialize relational metadata tables and FTS5 full-text index."""
        try:
            with self._get_connection() as conn:
                # 1. Structural symbol metadata table
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS symbols_meta (
                        symbol_id TEXT PRIMARY KEY,
                        repo_id TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        symbol_name TEXT NOT NULL,
                        qualified_name TEXT NOT NULL,
                        symbol_type TEXT NOT NULL,
                        language TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        parent_class TEXT,
                        signature TEXT,
                        docstring TEXT,
                        code_content TEXT NOT NULL,
                        imports_json TEXT,
                        calls_json TEXT,
                        metadata_json TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_symbols_repo_name ON symbols_meta (repo_id, symbol_name);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols_meta (repo_id, file_path);"
                )

                # 2. Virtual FTS5 BM25 Table
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
                        symbol_id UNINDEXED,
                        repo_id UNINDEXED,
                        symbol_name,
                        qualified_name,
                        signature,
                        docstring,
                        code_content,
                        tokenized_content,
                        tokenize = 'porter unicode61'
                    );
                    """
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize BM25 SQLite DB at {self.db_path}: {e}")
            raise LexicalStoreError(f"Database initialization failed: {e}") from e

    def _generate_symbol_id(self, chunk: SymbolChunk) -> str:
        """Generate deterministic, unique ID for a symbol chunk."""
        return f"{chunk.repo_id}:{chunk.file_path}:{chunk.qualified_name}:{chunk.start_line}"

    def index_symbols(self, symbols: List[SymbolChunk], clear_existing_repo: bool = False) -> int:
        """
        Batch index symbol chunks into SQLite FTS5.
        Uses atomic transaction for high ingestion throughput.
        """
        if not symbols:
            return 0

        repo_id = symbols[0].repo_id

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if clear_existing_repo:
                    cursor.execute("DELETE FROM symbols_fts WHERE repo_id = ?", (repo_id,))
                    cursor.execute("DELETE FROM symbols_meta WHERE repo_id = ?", (repo_id,))

                meta_rows = []
                fts_rows = []

                for chunk in symbols:
                    sym_id = self._generate_symbol_id(chunk)
                    tokenized = CodeTokenizer.generate_tokenized_content(chunk)

                    meta_rows.append((
                        sym_id,
                        chunk.repo_id,
                        chunk.file_path,
                        chunk.symbol_name,
                        chunk.qualified_name,
                        chunk.symbol_type.value,
                        chunk.language.value,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.parent_class or "",
                        chunk.signature or "",
                        chunk.docstring or "",
                        chunk.code_content,
                        json.dumps(chunk.imports),
                        json.dumps(chunk.calls),
                        json.dumps(chunk.metadata),
                    ))

                    fts_rows.append((
                        sym_id,
                        chunk.repo_id,
                        chunk.symbol_name,
                        chunk.qualified_name,
                        chunk.signature or "",
                        chunk.docstring or "",
                        chunk.code_content,
                        tokenized,
                    ))

                # Batch upsert into metadata
                cursor.executemany(
                    """
                    INSERT OR REPLACE INTO symbols_meta (
                        symbol_id, repo_id, file_path, symbol_name, qualified_name,
                        symbol_type, language, start_line, end_line, parent_class,
                        signature, docstring, code_content, imports_json, calls_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    meta_rows,
                )

                # Delete existing FTS entries for these symbol IDs then insert
                sym_ids = [(r[0],) for r in meta_rows]
                cursor.executemany("DELETE FROM symbols_fts WHERE symbol_id = ?;", sym_ids)

                cursor.executemany(
                    """
                    INSERT INTO symbols_fts (
                        symbol_id, repo_id, symbol_name, qualified_name,
                        signature, docstring, code_content, tokenized_content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    fts_rows,
                )

                conn.commit()
                return len(symbols)
        except Exception as e:
            logger.error(f"Error indexing {len(symbols)} symbols into BM25 store: {e}")
            raise LexicalStoreError(f"Failed to index symbols: {e}") from e

    def search(
        self,
        query: str,
        repo_id: Optional[str] = None,
        limit: int = 20,
        symbol_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[LexicalSearchResult]:
        """
        Execute BM25 ranked full-text query with exact symbol boosting and column weighting.
        """
        if not query or not query.strip():
            return []

        # Prepare tokens for FTS query
        raw_tokens = CodeTokenizer.split_identifier(query.strip())
        if not raw_tokens:
            raw_tokens = [query.strip()]

        # Construct sanitized FTS match expression
        # E.g. "getUserById" OR (get* AND user* AND id*)
        safe_tokens = [re.sub(r'["\']', '', t) for t in raw_tokens if t]
        if not safe_tokens:
            return []

        prefix_terms = " OR ".join([f'"{t}"*' for t in safe_tokens])
        exact_terms = " OR ".join([f'"{t}"' for t in safe_tokens])
        fts_query = f"({exact_terms}) OR ({prefix_terms})"

        # Column weights for BM25:
        # symbol_name (10.0), qualified_name (8.0), signature (4.0), docstring (2.0), code_content (1.0), tokenized_content (5.0)
        # Note: In FTS5, bm25(weights...) takes weights for all index columns.
        sql = """
            SELECT
                m.symbol_id, m.repo_id, m.file_path, m.symbol_name, m.qualified_name,
                m.symbol_type, m.language, m.start_line, m.end_line, m.parent_class,
                m.signature, m.docstring, m.code_content, m.imports_json, m.calls_json, m.metadata_json,
                bm25(symbols_fts, 10.0, 8.0, 4.0, 2.0, 1.0, 5.0) AS bm25_rank,
                snippet(symbols_fts, 6, '[match]', '[/match]', '...', 12) AS code_snippet
            FROM symbols_fts f
            JOIN symbols_meta m ON f.symbol_id = m.symbol_id
            WHERE symbols_fts MATCH ?
        """
        params: List[Any] = [fts_query]

        if repo_id:
            sql += " AND m.repo_id = ?"
            params.append(repo_id)

        if symbol_type:
            sql += " AND m.symbol_type = ?"
            params.append(symbol_type)

        if language:
            sql += " AND m.language = ?"
            params.append(language)

        sql += " ORDER BY bm25_rank ASC LIMIT ?"
        params.append(limit * 2)  # retrieve extra for post-scoring exact match boost

        results: List[LexicalSearchResult] = []

        try:
            with self._get_connection() as conn:
                rows = conn.execute(sql, params).fetchall()

                for row in rows:
                    chunk = self._row_to_symbol_chunk(row)
                    # Convert negative bm25 score to positive relevance score
                    raw_rank = float(row["bm25_rank"])
                    base_score = 1.0 / (1.0 + max(0.0, -raw_rank))

                    # Exact name match boost
                    query_norm = query.strip().lower()
                    if chunk.symbol_name.lower() == query_norm:
                        base_score += 0.5
                    elif chunk.qualified_name.lower() == query_norm:
                        base_score += 0.4
                    elif query_norm in chunk.symbol_name.lower():
                        base_score += 0.2

                    results.append(
                        LexicalSearchResult(
                            symbol_chunk=chunk,
                            bm25_score=round(base_score, 4),
                            matched_field="fts5_composite",
                            highlight_snippet=row["code_snippet"],
                        )
                    )
        except sqlite3.OperationalError as e:
            logger.warning(f"FTS5 query failed with '{fts_query}': {e}. Retrying simple phrase search.")
            try:
                # Fallback to simple quoted query
                simple_fts = f'"{query.strip()}"'
                with self._get_connection() as conn:
                    fallback_sql = """
                        SELECT m.*, bm25(symbols_fts) as bm25_rank, snippet(symbols_fts, 6, '[match]', '[/match]', '...', 12) as code_snippet
                        FROM symbols_fts f
                        JOIN symbols_meta m ON f.symbol_id = m.symbol_id
                        WHERE symbols_fts MATCH ?
                        ORDER BY bm25_rank ASC LIMIT ?
                    """
                    rows = conn.execute(fallback_sql, [simple_fts, limit]).fetchall()
                    for row in rows:
                        chunk = self._row_to_symbol_chunk(row)
                        results.append(
                            LexicalSearchResult(
                                symbol_chunk=chunk,
                                bm25_score=round(1.0 / (1.0 + abs(float(row["bm25_rank"]))), 4),
                                highlight_snippet=row["code_snippet"],
                            )
                        )
            except Exception as inner_e:
                logger.error(f"Fallback FTS search also failed: {inner_e}")
                return []
        except Exception as e:
            logger.error(f"BM25 search failed for query '{query}': {e}")
            raise LexicalStoreError(f"Search query error: {e}") from e

        # Sort by boosted score descending and slice to limit
        results.sort(key=lambda r: r.bm25_score, reverse=True)
        return results[:limit]

    def get_by_symbol_name(
        self, symbol_name: str, repo_id: Optional[str] = None, limit: int = 10
    ) -> List[SymbolChunk]:
        """Retrieve symbol chunks matching exact symbol name."""
        sql = "SELECT * FROM symbols_meta WHERE (symbol_name = ? OR qualified_name = ?)"
        params: List[Any] = [symbol_name, symbol_name]
        if repo_id:
            sql += " AND repo_id = ?"
            params.append(repo_id)
        sql += " LIMIT ?"
        params.append(limit)

        try:
            with self._get_connection() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_symbol_chunk(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to lookup symbol '{symbol_name}': {e}")
            return []

    def get_by_id(self, symbol_id: str) -> Optional[SymbolChunk]:
        """Fetch single symbol chunk by unique ID."""
        sql = "SELECT * FROM symbols_meta WHERE symbol_id = ? LIMIT 1"
        try:
            with self._get_connection() as conn:
                row = conn.execute(sql, (symbol_id,)).fetchone()
                if row:
                    return self._row_to_symbol_chunk(row)
                return None
        except Exception as e:
            logger.error(f"Failed to fetch symbol_id '{symbol_id}': {e}")
            return None

    def get_file_symbols(self, file_path: str, repo_id: Optional[str] = None) -> List[SymbolChunk]:
        """Retrieve all symbols in a given file ordered by start_line."""
        sql = "SELECT * FROM symbols_meta WHERE file_path = ?"
        params: List[Any] = [file_path]
        if repo_id:
            sql += " AND repo_id = ?"
            params.append(repo_id)
        sql += " ORDER BY start_line ASC"

        try:
            with self._get_connection() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_symbol_chunk(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to fetch symbols for file '{file_path}': {e}")
            return []

    def clear_repo(self, repo_id: str) -> None:
        """Remove all indexed symbols for a specific repository."""
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM symbols_fts WHERE repo_id = ?", (repo_id,))
                conn.execute("DELETE FROM symbols_meta WHERE repo_id = ?", (repo_id,))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to clear repository '{repo_id}' from BM25 store: {e}")
            raise LexicalStoreError(f"Failed to clear repo: {e}") from e

    def count(self, repo_id: Optional[str] = None) -> int:
        """Count total indexed symbols in store."""
        sql = "SELECT COUNT(*) as total FROM symbols_meta"
        params: List[Any] = []
        if repo_id:
            sql += " WHERE repo_id = ?"
            params.append(repo_id)
        try:
            with self._get_connection() as conn:
                row = conn.execute(sql, params).fetchone()
                return int(row["total"]) if row else 0
        except Exception as e:
            logger.error(f"Failed to count symbols: {e}")
            return 0

    def _row_to_symbol_chunk(self, row: sqlite3.Row) -> SymbolChunk:
        """Convert SQLite Row to SymbolChunk Pydantic instance."""
        imports = json.loads(row["imports_json"]) if row["imports_json"] else []
        calls = json.loads(row["calls_json"]) if row["calls_json"] else []
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}

        return SymbolChunk(
            repo_id=row["repo_id"],
            file_path=row["file_path"],
            symbol_name=row["symbol_name"],
            symbol_type=SymbolType(row["symbol_type"]),
            language=Language(row["language"]),
            start_line=row["start_line"],
            end_line=row["end_line"],
            parent_class=row["parent_class"] or None,
            signature=row["signature"] or None,
            docstring=row["docstring"] or None,
            code_content=row["code_content"],
            imports=imports,
            calls=calls,
            metadata=metadata,
        )

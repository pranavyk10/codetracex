"""
CodeTraceX - LanceDB Dense Vector Store
Embedded Rust vector database with zero background daemon for dense code symbol retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import lancedb

from codetracex.config.settings import Settings, get_settings
from codetracex.core.exceptions import VectorStoreError
from codetracex.core.logger import logger
from codetracex.graph.schema import VectorSearchResult
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.models.embedding_client import EmbeddingClient


class LanceVectorStore:
    """
    Embedded vector store powered by LanceDB.
    Stores semantic vector representations of AST symbols for dense similarity search.
    """

    TABLE_NAME = "symbols_v1"

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = self.settings.lancedb_dir

        self.db_path.mkdir(parents=True, exist_ok=True)
        self.embedding_client = embedding_client or EmbeddingClient(settings=self.settings)
        self._db = None

    @property
    def db(self) -> lancedb.DBConnection:
        """Lazy-loaded LanceDB connection."""
        if self._db is None:
            self._db = lancedb.connect(str(self.db_path))
        return self._db

    def _get_table(self) -> Optional[lancedb.table.Table]:
        """Retrieve symbols table if it exists."""
        try:
            tables: List[str] = []
            if hasattr(self.db, "list_tables"):
                res = self.db.list_tables()
                if hasattr(res, "tables"):
                    tables = res.tables
                elif isinstance(res, list):
                    tables = [t if isinstance(t, str) else getattr(t, "name", str(t)) for t in res]
                else:
                    tables = [t if isinstance(t, str) else getattr(t, "name", str(t)) for t in list(res)]
            elif hasattr(self.db, "table_names"):
                tables = self.db.table_names()

            if self.TABLE_NAME in tables:
                return self.db.open_table(self.TABLE_NAME)
            return None
        except Exception as e:
            logger.debug(f"Could not open table {self.TABLE_NAME}: {e}")
            return None

    def _prepare_text_to_embed(self, chunk: SymbolChunk) -> str:
        """
        Create dense semantic text representation for code symbol embedding.
        Combines symbol type, qualified name, signature, docstring, and code body.
        """
        parts = [
            f"Symbol: {chunk.symbol_type.value} {chunk.qualified_name}",
            f"File: {chunk.file_path} (Lines {chunk.start_line}-{chunk.end_line})",
        ]
        if chunk.signature:
            parts.append(f"Signature: {chunk.signature}")
        if chunk.docstring:
            parts.append(f"Documentation: {chunk.docstring}")

        # Add truncated code snippet for semantic body matching (max ~800 chars)
        code_snip = chunk.code_content.strip()
        if len(code_snip) > 800:
            code_snip = code_snip[:800] + "..."
        parts.append(f"Code:\n{code_snip}")

        return "\n".join(parts)

    def _generate_chunk_id(self, chunk: SymbolChunk) -> str:
        """Generate deterministic ID for a chunk."""
        return f"{chunk.repo_id}:{chunk.file_path}:{chunk.qualified_name}:{chunk.start_line}"

    def index_symbols(
        self,
        symbols: List[SymbolChunk],
        batch_size: int = 32,
        clear_existing_repo: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> int:
        """
        Embed and persist symbol chunks in LanceDB.
        """
        if not symbols:
            return 0

        repo_id = symbols[0].repo_id

        # Delete existing entries for this repo if requested
        if clear_existing_repo:
            self.clear_repo(repo_id)

        total_symbols = len(symbols)
        logger.info(f"Generating embeddings and indexing {total_symbols} symbols in LanceDB...")

        all_records: List[Dict[str, Any]] = []

        for i in range(0, total_symbols, batch_size):
            batch = symbols[i : i + batch_size]
            batch_texts = [self._prepare_text_to_embed(c) for c in batch]

            try:
                emb_res = self.embedding_client.embed_texts(batch_texts)
                vectors = emb_res.embeddings
            except Exception as e:
                logger.error(f"Failed to generate embeddings for batch {i//batch_size}: {e}")
                raise VectorStoreError(f"Embedding generation failed: {e}") from e

            for chunk, vector in zip(batch, vectors):
                record = {
                    "id": self._generate_chunk_id(chunk),
                    "vector": vector,
                    "repo_id": chunk.repo_id,
                    "file_path": chunk.file_path,
                    "symbol_name": chunk.symbol_name,
                    "qualified_name": chunk.qualified_name,
                    "symbol_type": chunk.symbol_type.value,
                    "language": chunk.language.value,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "parent_class": chunk.parent_class or "",
                    "signature": chunk.signature or "",
                    "docstring": chunk.docstring or "",
                    "code_content": chunk.code_content,
                    "imports_json": json.dumps(chunk.imports),
                    "calls_json": json.dumps(chunk.calls),
                    "metadata_json": json.dumps(chunk.metadata),
                    "location_breadcrumb": chunk.location_breadcrumb,
                }
                all_records.append(record)

            if progress_callback:
                current_count = min(i + batch_size, total_symbols)
                progress_callback(current_count, total_symbols, batch[-1].file_path)

        if not all_records:
            return 0

        try:
            table = self._get_table()
            if table is None:
                # Create table
                self.db.create_table(self.TABLE_NAME, data=all_records, mode="overwrite")
            else:
                table.add(all_records)
            return len(all_records)
        except Exception as e:
            logger.error(f"Failed to write records to LanceDB: {e}")
            raise VectorStoreError(f"LanceDB write failure: {e}") from e

    def search(
        self,
        query: str,
        repo_id: Optional[str] = None,
        limit: int = 20,
        symbol_type: Optional[str] = None,
        language: Optional[str] = None,
    ) -> List[VectorSearchResult]:
        """
        Search symbols by dense vector similarity.
        """
        table = self._get_table()
        if table is None or table.count_rows() == 0:
            return []

        try:
            query_vector = self.embedding_client.embed_query(query)
        except Exception as e:
            logger.error(f"Failed to embed search query '{query}': {e}")
            raise VectorStoreError(f"Query embedding failed: {e}") from e

        try:
            search_query = table.search(query_vector).limit(limit)

            # Build where clause if filters are present
            where_clauses = []
            if repo_id:
                safe_repo = repo_id.replace("'", "''")
                where_clauses.append(f"repo_id = '{safe_repo}'")
            if symbol_type:
                safe_type = symbol_type.replace("'", "''")
                where_clauses.append(f"symbol_type = '{safe_type}'")
            if language:
                safe_lang = language.replace("'", "''")
                where_clauses.append(f"language = '{safe_lang}'")

            if where_clauses:
                search_query = search_query.where(" AND ".join(where_clauses))

            raw_results = search_query.to_list()
        except Exception as e:
            logger.error(f"LanceDB vector search query failed: {e}")
            raise VectorStoreError(f"Vector search failed: {e}") from e

        results: List[VectorSearchResult] = []
        for r in raw_results:
            chunk = self._record_to_symbol_chunk(r)
            distance = float(r.get("_distance", 1.0))
            # Calculate cosine similarity score (distance is L2 or cosine distance)
            similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))

            results.append(
                VectorSearchResult(
                    symbol_chunk=chunk,
                    distance=round(distance, 4),
                    similarity=round(similarity, 4),
                )
            )

        return results

    def clear_repo(self, repo_id: str) -> None:
        """Delete all vectors belonging to repo_id."""
        table = self._get_table()
        if table is not None:
            try:
                safe_repo = repo_id.replace("'", "''")
                table.delete(f"repo_id = '{safe_repo}'")
            except Exception as e:
                logger.warning(f"Error clearing repo '{repo_id}' from LanceDB: {e}")

    def count(self, repo_id: Optional[str] = None) -> int:
        """Count total vectors in store."""
        table = self._get_table()
        if table is None:
            return 0
        try:
            if repo_id:
                try:
                    arrow_tbl = table.to_arrow()
                    import pyarrow.compute as pc
                    filtered = arrow_tbl.filter(pc.equal(arrow_tbl["repo_id"], repo_id))
                    return len(filtered)
                except Exception:
                    return table.count_rows()
            return table.count_rows()
        except Exception:
            return 0

    def _record_to_symbol_chunk(self, record: Dict[str, Any]) -> SymbolChunk:
        """Convert a LanceDB record dict back to SymbolChunk."""
        imports = json.loads(record.get("imports_json", "[]")) if record.get("imports_json") else []
        calls = json.loads(record.get("calls_json", "[]")) if record.get("calls_json") else []
        metadata = json.loads(record.get("metadata_json", "{}")) if record.get("metadata_json") else {}

        return SymbolChunk(
            repo_id=record["repo_id"],
            file_path=record["file_path"],
            symbol_name=record["symbol_name"],
            symbol_type=SymbolType(record["symbol_type"]),
            language=Language(record["language"]),
            start_line=int(record["start_line"]),
            end_line=int(record["end_line"]),
            parent_class=record.get("parent_class") or None,
            signature=record.get("signature") or None,
            docstring=record.get("docstring") or None,
            code_content=record["code_content"],
            imports=imports,
            calls=calls,
            metadata=metadata,
        )

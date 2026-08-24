"""
Tests for IngestionPipeline end-to-end repository ingestion.
"""

from pathlib import Path
import tempfile
import pytest
from codetracex.ingestion.pipeline import IngestionPipeline
from codetracex.ingestion.schema import Language, SymbolType


def test_pipeline_on_temp_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # Create Python file
        py_file = tmp_path / "calculator.py"
        py_file.write_text("""
def add(a: int, b: int) -> int:
    '''Add two numbers.'''
    return a + b

class MathEngine:
    def multiply(self, x: int, y: int) -> int:
        return x * y
""", encoding="utf-8")

        # Create SQL file
        sql_file = tmp_path / "schema.sql"
        sql_file.write_text("""
CREATE TABLE items (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL
);
""", encoding="utf-8")

        # Create ignored dir
        ignored_dir = tmp_path / "node_modules"
        ignored_dir.mkdir()
        (ignored_dir / "bad.js").write_text("const x = 1;", encoding="utf-8")

        # Create .gitignore
        (tmp_path / ".gitignore").write_text("*.log\nsecret/\n", encoding="utf-8")
        (tmp_path / "test.log").write_text("some logs", encoding="utf-8")

        pipeline = IngestionPipeline(root_path=tmp_path, repo_id="temp_test_repo")
        result = pipeline.run(include_git=False)

        assert result.repo_id == "temp_test_repo"
        assert result.total_files_parsed == 2  # calculator.py and schema.sql
        assert result.total_symbols >= 3

        sym_names = [s.symbol_name for f in result.files for s in f.symbols]
        assert "add" in sym_names
        assert "MathEngine" in sym_names
        assert "multiply" in sym_names
        assert "items" in sym_names

        assert result.symbols_by_language.get("python", 0) >= 3
        assert result.symbols_by_language.get("sql", 0) >= 1


def test_pipeline_on_active_codebase():
    root = Path(__file__).parent.parent
    pipeline = IngestionPipeline(root_path=root, repo_id="codetracex")
    result = pipeline.run(include_git=True, max_commits=5)

    assert result.total_files_parsed > 0
    assert result.total_symbols > 0
    assert "python" in result.symbols_by_language

"""
CodeTraceX - Python AST Symbol Parser
Extracts semantic symbols (classes, functions, async methods, signatures, docstrings, decorators, calls, and imports).
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Set
from codetracex.ingestion.parsers.base import BaseParser
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class PythonASTParser(BaseParser):
    """
    High-fidelity AST-aware Python parser.
    Uses native ast and AST node visitors to extract structured symbols, call graphs, and metadata.
    """

    language: Language = Language.PYTHON
    supported_extensions: Set[str] = {".py", ".pyi", ".pyw"}

    def parse(
        self,
        code_content: str,
        file_path: str,
        repo_id: str = "default_repo",
    ) -> List[SymbolChunk]:
        """
        Parse Python source code into structural SymbolChunk units.
        """
        if not code_content.strip():
            return []

        lines = code_content.splitlines(keepends=True)
        total_lines = len(lines)

        try:
            tree = ast.parse(code_content, filename=file_path)
        except SyntaxError:
            # If ast fails due to syntax error in incomplete/invalid file, fallback to basic module chunk
            return [
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name="<module_syntax_error>",
                    symbol_type=SymbolType.MODULE,
                    language=self.language,
                    start_line=1,
                    end_line=total_lines,
                    code_content=code_content,
                    docstring="Failed to parse Python syntax",
                )
            ]

        # Extract file-level imports
        file_imports = self._extract_imports(tree)

        chunks: List[SymbolChunk] = []

        # Iterate over top-level statements
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                chunks.extend(
                    self._parse_class(node, lines, file_path, repo_id, file_imports)
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.append(
                    self._parse_function(
                        node, lines, file_path, repo_id, file_imports, parent_class=None
                    )
                )
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                chunk = self._parse_top_level_var(
                    node, lines, file_path, repo_id, file_imports
                )
                if chunk:
                    chunks.append(chunk)

        # If no symbols were found (e.g. script with only top-level code or docstring), create a module chunk
        if not chunks:
            module_doc = ast.get_docstring(tree)
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=file_path.rsplit("/", 1)[-1].replace(".py", ""),
                    symbol_type=SymbolType.MODULE,
                    language=self.language,
                    start_line=1,
                    end_line=max(1, total_lines),
                    signature=None,
                    docstring=module_doc,
                    code_content=code_content,
                    imports=file_imports,
                    calls=self._extract_calls(tree),
                )
            )

        return chunks

    def _extract_imports(self, tree: ast.AST) -> List[str]:
        """Extract all imported module and symbol names."""
        imports: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name
                    if name not in imports:
                        imports.append(name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    full_name = f"{module}.{alias.name}" if module else alias.name
                    as_name = alias.asname or alias.name
                    if as_name not in imports:
                        imports.append(as_name)
                    if full_name not in imports and module:
                        imports.append(full_name)
        return imports

    def _extract_calls(self, node: ast.AST) -> List[str]:
        """Extract all function/method call names made inside the AST node."""
        calls: List[str] = []

        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                call_name = self._resolve_call_name(child.func)
                if call_name and call_name not in calls:
                    calls.append(call_name)

        return calls

    def _resolve_call_name(self, func_node: ast.AST) -> Optional[str]:
        """Recursively resolve expression name of a Call node (e.g. self.db.save or hash_password)."""
        if isinstance(func_node, ast.Name):
            return func_node.id
        elif isinstance(func_node, ast.Attribute):
            base = self._resolve_call_name(func_node.value)
            if base:
                return f"{base}.{func_node.attr}"
            return func_node.attr
        return None

    def _get_node_lines(
        self, node: ast.AST, lines: List[str]
    ) -> tuple[int, int, str]:
        """Extract start line, end line, and exact text content for an AST node."""
        start_line = getattr(node, "lineno", 1)
        end_line = getattr(node, "end_lineno", start_line)

        # Include preceding decorators if any
        if hasattr(node, "decorator_list") and node.decorator_list:
            first_dec = node.decorator_list[0]
            if hasattr(first_dec, "lineno") and first_dec.lineno < start_line:
                start_line = first_dec.lineno

        content = "".join(lines[start_line - 1 : end_line])
        return start_line, end_line, content

    def _extract_decorators(self, node: ast.AST) -> List[str]:
        """Extract decorator string representations."""
        decorators: List[str] = []
        if hasattr(node, "decorator_list"):
            for dec in node.decorator_list:
                try:
                    dec_str = "@" + ast.unparse(dec)
                    decorators.append(dec_str)
                except Exception:
                    pass
        return decorators

    def _build_signature(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> str:
        """Construct full callable signature string."""
        prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
        try:
            # In Python 3.9+, ast.unparse(node.args) generates clean argument list
            args_str = ast.unparse(node.args)
        except Exception:
            args_str = "..."

        return_annotation = ""
        if node.returns:
            try:
                return_annotation = f" -> {ast.unparse(node.returns)}"
            except Exception:
                pass

        return f"{prefix}{node.name}({args_str}){return_annotation}"

    def _parse_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: List[str],
        file_path: str,
        repo_id: str,
        file_imports: List[str],
        parent_class: Optional[str] = None,
    ) -> SymbolChunk:
        """Parse function or method AST node."""
        is_async = isinstance(node, ast.AsyncFunctionDef)
        if parent_class:
            sym_type = SymbolType.ASYNC_METHOD if is_async else SymbolType.METHOD
        else:
            sym_type = SymbolType.ASYNC_FUNCTION if is_async else SymbolType.FUNCTION

        start_line, end_line, content = self._get_node_lines(node, lines)
        docstring = ast.get_docstring(node)
        signature = self._build_signature(node)
        decorators = self._extract_decorators(node)
        calls = self._extract_calls(node)

        # Check for web routes / API endpoints in decorators
        api_route = None
        for dec in decorators:
            if any(
                method in dec.lower()
                for method in ["@app.get", "@app.post", "@app.put", "@app.delete", "@router.get", "@router.post", "@router.put", "@router.delete", "@route"]
            ):
                api_route = dec
                break

        metadata: Dict[str, Any] = {
            "async": is_async,
            "decorators": decorators,
        }
        if api_route:
            metadata["api_route"] = api_route

        return SymbolChunk(
            repo_id=repo_id,
            file_path=file_path,
            symbol_name=node.name,
            symbol_type=sym_type,
            language=self.language,
            start_line=start_line,
            end_line=end_line,
            parent_class=parent_class,
            signature=signature,
            docstring=docstring,
            code_content=content,
            imports=file_imports,
            calls=calls,
            metadata=metadata,
        )

    def _parse_class(
        self,
        node: ast.ClassDef,
        lines: List[str],
        file_path: str,
        repo_id: str,
        file_imports: List[str],
    ) -> List[SymbolChunk]:
        """Parse class AST node and its enclosed methods."""
        chunks: List[SymbolChunk] = []

        start_line, end_line, content = self._get_node_lines(node, lines)
        docstring = ast.get_docstring(node)
        decorators = self._extract_decorators(node)

        # Extract base classes
        bases: List[str] = []
        for base in node.bases:
            try:
                bases.append(ast.unparse(base))
            except Exception:
                pass

        bases_str = f"({', '.join(bases)})" if bases else ""
        class_signature = f"class {node.name}{bases_str}"

        # Class symbol chunk
        class_chunk = SymbolChunk(
            repo_id=repo_id,
            file_path=file_path,
            symbol_name=node.name,
            symbol_type=SymbolType.CLASS,
            language=self.language,
            start_line=start_line,
            end_line=end_line,
            parent_class=None,
            signature=class_signature,
            docstring=docstring,
            code_content=content,
            imports=file_imports,
            calls=self._extract_calls(node),
            metadata={
                "bases": bases,
                "decorators": decorators,
            },
        )
        chunks.append(class_chunk)

        # Parse nested methods inside class body
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.append(
                    self._parse_function(
                        item,
                        lines,
                        file_path,
                        repo_id,
                        file_imports,
                        parent_class=node.name,
                    )
                )

        return chunks

    def _parse_top_level_var(
        self,
        node: ast.Assign | ast.AnnAssign,
        lines: List[str],
        file_path: str,
        repo_id: str,
        file_imports: List[str],
    ) -> Optional[SymbolChunk]:
        """Parse significant top-level variable definitions (e.g. router = APIRouter(), DB_URL = ...)."""
        var_name = None
        if isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                var_name = target.id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            var_name = node.target.id

        if not var_name or var_name.startswith("__"):
            return None

        # Filter out trivial 1-line literals unless all uppercase (constants) or instances
        start_line, end_line, content = self._get_node_lines(node, lines)

        return SymbolChunk(
            repo_id=repo_id,
            file_path=file_path,
            symbol_name=var_name,
            symbol_type=SymbolType.VARIABLE,
            language=self.language,
            start_line=start_line,
            end_line=end_line,
            parent_class=None,
            signature=content.strip().split("\n")[0],
            docstring=None,
            code_content=content,
            imports=file_imports,
            calls=self._extract_calls(node),
            metadata={},
        )

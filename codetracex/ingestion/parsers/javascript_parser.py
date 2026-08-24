"""
CodeTraceX - JavaScript & TypeScript AST Symbol Parser
Extracts functions, arrow functions, classes, methods, interfaces, types, routes, imports, and call sites.
Supports Tree-Sitter with high-performance AST regex/lexer fallback.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set
from codetracex.ingestion.parsers.base import BaseParser
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class JavaScriptASTParser(BaseParser):
    """
    Parser for JavaScript, TypeScript, JSX, and TSX files.
    """

    language: Language = Language.TYPESCRIPT
    supported_extensions: Set[str] = {
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".mts",
        ".cts",
    }

    def __init__(self):
        self._tree_sitter_ts = None
        self._tree_sitter_js = None
        self._init_tree_sitter()

    def _init_tree_sitter(self):
        """Try loading tree-sitter language parsers if installed."""
        try:
            import tree_sitter  # type: ignore
            try:
                import tree_sitter_typescript as tstypescript  # type: ignore
                ts_lang = tree_sitter.Language(tstypescript.language_typescript())
                parser_ts = tree_sitter.Parser(ts_lang)
                self._tree_sitter_ts = parser_ts
            except Exception:
                pass

            try:
                import tree_sitter_javascript as tsjavascript  # type: ignore
                js_lang = tree_sitter.Language(tsjavascript.language())
                parser_js = tree_sitter.Parser(js_lang)
                self._tree_sitter_js = parser_js
            except Exception:
                pass
        except Exception:
            pass

    def can_parse(self, file_path: str, language: Optional[Language] = None) -> bool:
        if language in (Language.JAVASCRIPT, Language.TYPESCRIPT):
            return True
        ext = "." + file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        return ext in self.supported_extensions

    def parse(
        self,
        code_content: str,
        file_path: str,
        repo_id: str = "default_repo",
    ) -> List[SymbolChunk]:
        """Parse JS/TS content into structural SymbolChunks."""
        if not code_content.strip():
            return []

        is_ts = any(
            file_path.endswith(ext)
            for ext in [".ts", ".tsx", ".mts", ".cts"]
        )
        lang = Language.TYPESCRIPT if is_ts else Language.JAVASCRIPT

        file_imports = self._extract_imports(code_content)
        lines = code_content.splitlines(keepends=True)

        chunks: List[SymbolChunk] = []

        # Attempt Tree-Sitter AST parsing if available
        ts_parser = self._tree_sitter_ts if is_ts else (self._tree_sitter_js or self._tree_sitter_ts)
        if ts_parser is not None:
            try:
                chunks = self._parse_with_tree_sitter(
                    ts_parser, code_content, lines, file_path, repo_id, lang, file_imports
                )
            except Exception:
                chunks = []

        # If Tree-Sitter returned nothing, run structural AST lexer
        if not chunks:
            chunks = self._parse_with_lexer(
                code_content, lines, file_path, repo_id, lang, file_imports
            )

        # Fallback if still empty
        if not chunks:
            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=file_path.rsplit("/", 1)[-1].split(".")[0],
                    symbol_type=SymbolType.MODULE,
                    language=lang,
                    start_line=1,
                    end_line=max(1, len(lines)),
                    code_content=code_content,
                    imports=file_imports,
                    calls=self._extract_calls_from_text(code_content),
                )
            )

        return chunks

    def _extract_imports(self, text: str) -> List[str]:
        """Extract imported module names and symbols."""
        imports: List[str] = []

        import_from_regex = re.compile(
            r"""import\s+(?:(?:\{([^}]+)\}|\*\s+as\s+([a-zA-Z0-9_$]+)|([a-zA-Z0-9_$]+))\s*,?\s*(?:\{([^}]+)\})?\s+from\s+)?['"]([^'"]+)['"]""",
            re.MULTILINE,
        )
        for match in import_from_regex.finditer(text):
            named1, star, default_name, named2, module = match.groups()
            if module and module not in imports:
                imports.append(module)
            if default_name and default_name not in imports:
                imports.append(default_name)
            if star and star not in imports:
                imports.append(star)
            for named in [named1, named2]:
                if named:
                    for item in named.split(","):
                        sym = item.strip().split(" as ")[-1].strip()
                        if sym and sym not in imports:
                            imports.append(sym)

        require_regex = re.compile(
            r"""(?:const|let|var)\s+(?:\{([^}]+)\}|([a-zA-Z0-9_$]+))\s*=\s*require\(\s*['"]([^'"]+)['"]\s*\)""",
            re.MULTILINE,
        )
        for match in require_regex.finditer(text):
            named, var_name, module = match.groups()
            if module and module not in imports:
                imports.append(module)
            if var_name and var_name not in imports:
                imports.append(var_name)
            if named:
                for item in named.split(","):
                    sym = item.strip().split(":")[0].strip()
                    if sym and sym not in imports:
                        imports.append(sym)

        return imports

    def _extract_calls_from_text(self, text: str) -> List[str]:
        """Extract function and method invocations from text block."""
        calls: List[str] = []
        call_regex = re.compile(
            r"""\b([a-zA-Z0-9_$]+(?:\.[a-zA-Z0-9_$]+)*)\s*\(""", re.MULTILINE
        )
        keywords = {
            "if", "for", "while", "switch", "catch", "function", "return",
            "import", "require", "typeof", "instanceof", "new", "super",
        }
        for match in call_regex.finditer(text):
            name = match.group(1).strip()
            if name and name not in keywords and not name.startswith("console."):
                if name not in calls:
                    calls.append(name)
        return calls[:25]

    def _extract_jsdoc(self, lines: List[str], start_line_0idx: int) -> Optional[str]:
        """Extract JSDoc / block comment directly preceding start line."""
        doc_lines: List[str] = []
        idx = start_line_0idx - 1
        while idx >= 0:
            line = lines[idx].strip()
            if line.endswith("*/"):
                doc_lines.insert(0, line)
                idx -= 1
                while idx >= 0:
                    prev_line = lines[idx].strip()
                    doc_lines.insert(0, prev_line)
                    if prev_line.startswith("/*") or prev_line.startswith("/**"):
                        return "\n".join(doc_lines)
                    idx -= 1
            elif line.startswith("//"):
                doc_lines.insert(0, line)
                idx -= 1
            elif not line:
                break
            else:
                break
        return "\n".join(doc_lines) if doc_lines else None

    def _parse_with_tree_sitter(
        self,
        parser: Any,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
        lang: Language,
        file_imports: List[str],
    ) -> List[SymbolChunk]:
        """Extract symbols using Tree-Sitter AST."""
        tree = parser.parse(bytes(code_content, "utf8"))
        root = tree.root_node
        chunks: List[SymbolChunk] = []

        def traverse(node: Any, parent_class: Optional[str] = None):
            node_type = node.type

            # Export statements: unwrap and continue
            if node_type in ("export_statement", "export_declaration"):
                for child in node.children:
                    traverse(child, parent_class)
                return

            # Classes
            if node_type in ("class_declaration", "class"):
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf8") if name_node else "AnonymousClass"
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.CLASS,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        parent_class=None,
                        signature=f"class {name}",
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                        calls=self._extract_calls_from_text(content),
                    )
                )

                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        traverse(child, parent_class=name)
                return

            # Interfaces & Types (TypeScript)
            elif node_type == "interface_declaration":
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf8") if name_node else "AnonymousInterface"
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.INTERFACE,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"interface {name}",
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                    )
                )
                return

            elif node_type == "type_alias_declaration":
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf8") if name_node else "AnonymousType"
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.TYPE_ALIAS,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"type {name}",
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                    )
                )
                return

            # Function Declarations & Methods
            elif node_type in ("function_declaration", "method_definition"):
                name_node = node.child_by_field_name("name")
                name = name_node.text.decode("utf8") if name_node else "anonymous"
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                is_async = b"async" in node.text[:50]
                if parent_class:
                    sym_type = SymbolType.ASYNC_METHOD if is_async else SymbolType.METHOD
                else:
                    sym_type = SymbolType.ASYNC_FUNCTION if is_async else SymbolType.FUNCTION

                sig_line = content.strip().split("\n")[0].rstrip(" {")

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=sym_type,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        parent_class=parent_class,
                        signature=sig_line,
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                        calls=self._extract_calls_from_text(content),
                        metadata={"async": is_async},
                    )
                )
                return

            # Lexical / Variable Declarations (e.g. const registerHandler = async (...) => ...)
            elif node_type in ("lexical_declaration", "variable_declaration"):
                for child in node.children:
                    if child.type == "variable_declarator":
                        name_node = child.child_by_field_name("name")
                        value_node = child.child_by_field_name("value")
                        if name_node and value_node:
                            var_name = name_node.text.decode("utf8")
                            val_type = value_node.type
                            is_fn = val_type in ("arrow_function", "function_expression", "function")
                            if is_fn or not parent_class:
                                start_line = node.start_point[0] + 1
                                end_line = node.end_point[0] + 1
                                content = "".join(lines[start_line - 1 : end_line])
                                doc = self._extract_jsdoc(lines, start_line - 1)
                                is_async = b"async" in value_node.text[:50] or b"async" in node.text[:50]

                                chunks.append(
                                    SymbolChunk(
                                        repo_id=repo_id,
                                        file_path=file_path,
                                        symbol_name=var_name,
                                        symbol_type=SymbolType.ASYNC_FUNCTION if (is_fn and is_async) else (SymbolType.FUNCTION if is_fn else SymbolType.VARIABLE),
                                        language=lang,
                                        start_line=start_line,
                                        end_line=end_line,
                                        parent_class=None,
                                        signature=content.strip().split("\n")[0].rstrip(" {"),
                                        docstring=doc,
                                        code_content=content,
                                        imports=file_imports,
                                        calls=self._extract_calls_from_text(content),
                                        metadata={"async": is_async, "arrow": is_fn},
                                    )
                                )
                return

            # API Routes in Expression Statements
            elif node_type in ("expression_statement", "call_expression"):
                call_text = node.text.decode("utf8")
                route_match = re.search(r"""\b(app|router)\.(get|post|put|delete|patch|options)\(\s*['"]([^'"]+)['"]""", call_text)
                if route_match:
                    obj, method, path = route_match.groups()
                    start_line = node.start_point[0] + 1
                    end_line = node.end_point[0] + 1
                    content = "".join(lines[start_line - 1 : end_line])

                    chunks.append(
                        SymbolChunk(
                            repo_id=repo_id,
                            file_path=file_path,
                            symbol_name=f"{method.upper()} {path}",
                            symbol_type=SymbolType.API_ENDPOINT,
                            language=lang,
                            start_line=start_line,
                            end_line=end_line,
                            parent_class=None,
                            signature=f"{obj}.{method}('{path}')",
                            docstring=None,
                            code_content=content,
                            imports=file_imports,
                            calls=self._extract_calls_from_text(content),
                            metadata={"http_method": method.upper(), "path": path},
                        )
                    )
                    return

            # Recurse for remaining nodes
            for child in node.children:
                traverse(child, parent_class)

        traverse(root)
        return chunks

    def _parse_with_lexer(
        self,
        code_content: str,
        lines: List[str],
        file_path: str,
        repo_id: str,
        lang: Language,
        file_imports: List[str],
    ) -> List[SymbolChunk]:
        """
        Robust stateful regex and block delimiter parser for JS/TS.
        Handles classes, functions, arrow functions, interfaces, type aliases, and route declarations.
        """
        chunks: List[SymbolChunk] = []

        def find_block_end(start_line_idx: int) -> int:
            open_braces = 0
            found_first = False
            for i in range(start_line_idx, len(lines)):
                line = lines[i]
                for char in line:
                    if char == "{":
                        open_braces += 1
                        found_first = True
                    elif char == "}":
                        open_braces -= 1
                        if found_first and open_braces <= 0:
                            return i + 1
            return min(len(lines), start_line_idx + 30)

        # 1. Functions & Async functions
        func_regex = re.compile(
            r"""^(?:export\s+(?:default\s+)?)?(async\s+)?function(?:\s+([a-zA-Z0-9_$]+))?\s*\(([^)]*)\)""",
            re.MULTILINE,
        )
        for match in func_regex.finditer(code_content):
            is_async, name, params = match.groups()
            name = name or "anonymous"
            start_pos = match.start()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = find_block_end(start_line - 1)
            content = "".join(lines[start_line - 1 : end_line])
            doc = self._extract_jsdoc(lines, start_line - 1)
            sig = f"{'async ' if is_async else ''}function {name}({params or ''})"

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=name,
                    symbol_type=SymbolType.ASYNC_FUNCTION if is_async else SymbolType.FUNCTION,
                    language=lang,
                    start_line=start_line,
                    end_line=end_line,
                    parent_class=None,
                    signature=sig,
                    docstring=doc,
                    code_content=content,
                    imports=file_imports,
                    calls=self._extract_calls_from_text(content),
                    metadata={"async": bool(is_async)},
                )
            )

        # 2. Arrow functions
        arrow_regex = re.compile(
            r"""^(?:export\s+)?(?:const|let|var)\s+([a-zA-Z0-9_$]+)\s*=\s*(async\s+)?(?:\(([^)]*)\)|[a-zA-Z0-9_$]+)\s*=>""",
            re.MULTILINE,
        )
        for match in arrow_regex.finditer(code_content):
            name, is_async, params = match.groups()
            start_pos = match.start()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = find_block_end(start_line - 1)
            content = "".join(lines[start_line - 1 : end_line])
            doc = self._extract_jsdoc(lines, start_line - 1)
            sig = f"const {name} = {'async ' if is_async else ''}({params or ''}) =>"

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=name,
                    symbol_type=SymbolType.ASYNC_FUNCTION if is_async else SymbolType.FUNCTION,
                    language=lang,
                    start_line=start_line,
                    end_line=end_line,
                    parent_class=None,
                    signature=sig,
                    docstring=doc,
                    code_content=content,
                    imports=file_imports,
                    calls=self._extract_calls_from_text(content),
                    metadata={"async": bool(is_async), "arrow": True},
                )
            )

        # 3. Classes
        class_regex = re.compile(
            r"""^(?:export\s+(?:default\s+)?)?class\s+([a-zA-Z0-9_$]+)(?:\s+extends\s+([a-zA-Z0-9_$.]+))?""",
            re.MULTILINE,
        )
        for match in class_regex.finditer(code_content):
            name, base_class = match.groups()
            start_pos = match.start()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = find_block_end(start_line - 1)
            content = "".join(lines[start_line - 1 : end_line])
            doc = self._extract_jsdoc(lines, start_line - 1)
            sig = f"class {name}{' extends ' + base_class if base_class else ''}"

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=name,
                    symbol_type=SymbolType.CLASS,
                    language=lang,
                    start_line=start_line,
                    end_line=end_line,
                    parent_class=None,
                    signature=sig,
                    docstring=doc,
                    code_content=content,
                    imports=file_imports,
                    calls=self._extract_calls_from_text(content),
                    metadata={"base_class": base_class} if base_class else {},
                )
            )

        # 4. Interfaces & Type Aliases
        if lang == Language.TYPESCRIPT:
            interface_regex = re.compile(
                r"""^(?:export\s+)?interface\s+([a-zA-Z0-9_$]+)(?:\s+extends\s+([a-zA-Z0-9_$,\s]+))?""",
                re.MULTILINE,
            )
            for match in interface_regex.finditer(code_content):
                name, extends_info = match.groups()
                start_pos = match.start()
                start_line = code_content[:start_pos].count("\n") + 1
                end_line = find_block_end(start_line - 1)
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.INTERFACE,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"interface {name}",
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                    )
                )

            type_regex = re.compile(
                r"""^(?:export\s+)?type\s+([a-zA-Z0-9_$]+)\s*=""", re.MULTILINE
            )
            for match in type_regex.finditer(code_content):
                name = match.group(1)
                start_pos = match.start()
                start_line = code_content[:start_pos].count("\n") + 1
                end_line = find_block_end(start_line - 1)
                content = "".join(lines[start_line - 1 : end_line])
                doc = self._extract_jsdoc(lines, start_line - 1)

                chunks.append(
                    SymbolChunk(
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=name,
                        symbol_type=SymbolType.TYPE_ALIAS,
                        language=lang,
                        start_line=start_line,
                        end_line=end_line,
                        signature=f"type {name}",
                        docstring=doc,
                        code_content=content,
                        imports=file_imports,
                    )
                )

        # 5. Express / API Route Endpoints
        route_regex = re.compile(
            r"""\b(app|router)\.(get|post|put|delete|patch|options)\(\s*['"]([^'"]+)['"]""",
            re.MULTILINE,
        )
        for match in route_regex.finditer(code_content):
            obj, method, path = match.groups()
            start_pos = match.start()
            start_line = code_content[:start_pos].count("\n") + 1
            end_line = find_block_end(start_line - 1)
            content = "".join(lines[start_line - 1 : end_line])
            endpoint_name = f"{method.upper()} {path}"

            chunks.append(
                SymbolChunk(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_name=endpoint_name,
                    symbol_type=SymbolType.API_ENDPOINT,
                    language=lang,
                    start_line=start_line,
                    end_line=end_line,
                    parent_class=None,
                    signature=f"{obj}.{method}('{path}')",
                    docstring=None,
                    code_content=content,
                    imports=file_imports,
                    calls=self._extract_calls_from_text(content),
                    metadata={"http_method": method.upper(), "path": path},
                )
            )

        return chunks

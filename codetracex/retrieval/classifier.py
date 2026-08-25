"""
CodeTraceX - Query Intent Classifier (Stage 1)
Classifies user queries into distinct retrieval strategies: Symbol Lookup, Flow Trace,
Semantic Search, Temporal Git History, or Table Impact.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from codetracex.core.logger import logger
from codetracex.retrieval.schema import QueryIntent, QueryIntentType


class QueryClassifier:
    """
    Fast rule-based & heuristic query intent classifier.
    Analyzes code patterns, HTTP route definitions, git keywords, and symbol syntax.
    """

    # HTTP Methods regex
    HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"}
    HTTP_METHOD_PATTERN = re.compile(r"\b(GET|POST|PUT|DELETE|PATCH|OPTIONS|HEAD)\b", re.IGNORECASE)
    ROUTE_PATH_PATTERN = re.compile(r"(/[a-zA-Z0-9_\-\{\}\:\/]+)")

    # Flow / Trace directive keywords (longest first for greedy matching)
    TRACE_KEYWORDS = sorted([
        "trace call chain of", "trace call chain", "trace call graph of", "trace call graph",
        "trace flow of", "trace flow", "trace", "call chain of", "call chain",
        "call graph of", "call graph", "callees of", "callees", "callers of", "callers",
        "who calls", "called by", "upstream calls of", "upstream of", "upstream",
        "downstream calls of", "downstream of", "downstream",
        "workflow of", "execution flow of", "execution flow", "flow of",
        "what happens when", "request path of", "request path", "how does data flow"
    ], key=len, reverse=True)

    # Temporal / Git keywords
    GIT_KEYWORDS = [
        "why was", "why did", "who changed", "who modified", "who wrote",
        "git blame", "git history", "commit history", "commit message",
        "recent commits", "when was", "author of", "git log", "pr context",
        "pull request", "refactor reason", "why is there"
    ]

    # Database / Table keywords
    TABLE_KEYWORDS = [
        "table", "tables", "database table", "modifies table", "schema for",
        "side effect on table", "table impact", "table schema", "database schema",
        "modifies the table", "updates the table", "inserts into"
    ]

    # Common English stop words / question starters to distinguish conversational queries
    QUESTION_WORDS = {
        "how", "where", "what", "why", "which", "when", "who", "can", "is", "are",
        "does", "do", "explain", "describe", "find", "show", "tell", "summarize",
        "implement", "overview", "help", "check", "locate"
    }

    def classify(self, query: str) -> QueryIntent:
        """
        Classify a query string into a structured QueryIntent object.
        """
        if not query or not query.strip():
            return QueryIntent(
                raw_query="",
                intent_type=QueryIntentType.SEMANTIC_SEARCH,
                confidence=0.5,
                reasoning="Empty query defaulted to semantic search",
            )

        cleaned_query = query.strip()
        lower_query = cleaned_query.lower()

        # 1. Check for Route / Flow Trace (e.g. "POST /users", "trace POST /api/v1/auth", "trace calculate_score")
        flow_intent = self._check_flow_or_route_intent(cleaned_query, lower_query)
        if flow_intent:
            return flow_intent

        # 2. Check for Table Impact Intent (e.g. "which endpoints modify orders table?", "table users")
        table_intent = self._check_table_intent(cleaned_query, lower_query)
        if table_intent:
            return table_intent

        # 3. Check for Temporal / Git Intent (e.g. "why was Redis caching added?", "git blame on auth.py")
        git_intent = self._check_git_intent(cleaned_query, lower_query)
        if git_intent:
            return git_intent

        # 4. Check for Direct Symbol Lookup (e.g. "calculate_score()", "class UserRepository", "get_user_by_id")
        symbol_intent = self._check_symbol_lookup(cleaned_query, lower_query)
        if symbol_intent:
            return symbol_intent

        # 5. Default to Semantic Search
        keywords = self._extract_keywords(cleaned_query)
        return QueryIntent(
            raw_query=cleaned_query,
            intent_type=QueryIntentType.SEMANTIC_SEARCH,
            keywords=keywords,
            confidence=0.85,
            reasoning="Query phrased as general conceptual question or semantic codebase search",
        )

    def _check_flow_or_route_intent(self, query: str, lower_query: str) -> Optional[QueryIntent]:
        """Detect API route mapping or call chain flow tracing intent."""
        method_match = self.HTTP_METHOD_PATTERN.search(query)
        route_match = self.ROUTE_PATH_PATTERN.search(query)

        # Explicit HTTP Method + Route Path (e.g. "POST /api/v1/users" or "trace GET /health")
        if method_match and route_match:
            method = method_match.group(1).upper()
            route = route_match.group(1)
            return QueryIntent(
                raw_query=query,
                intent_type=QueryIntentType.FLOW_TRACE,
                target_method=method,
                target_route=route,
                keywords=[method, route],
                confidence=0.98,
                reasoning=f"Detected HTTP route trace for {method} {route}",
            )

        # Route path alone without explicit method if starting with / (e.g. "/api/v1/users")
        if route_match and route_match.group(1).count("/") >= 1 and not lower_query.endswith((".py", ".ts", ".js", ".sql")):
            route = route_match.group(1)
            # Default to GET if no method specified or search all methods
            return QueryIntent(
                raw_query=query,
                intent_type=QueryIntentType.FLOW_TRACE,
                target_route=route,
                keywords=[route],
                confidence=0.90,
                reasoning=f"Detected API route path {route}",
            )

        # Check for trace directive on a specific function or class (e.g. "trace calculate_score", "call chain of process_payment")
        for kw in self.TRACE_KEYWORDS:
            if kw in lower_query:
                # Extract potential symbol target following the keyword
                pattern = rf"{re.escape(kw)}\s+(?:of\s+|for\s+|on\s+|the\s+|function\s+|method\s+)*([a-zA-Z0-9_\.:]+)"
                match = re.search(pattern, query, re.IGNORECASE)
                target_sym = None
                filler = {"call", "chain", "graph", "flow", "trace", "upstream", "downstream", "workflow", "execution", "the", "function", "method"}
                if match:
                    cand = match.group(1).strip("()").strip(":")
                    if cand.lower() not in filler and cand.lower() not in self.QUESTION_WORDS:
                        target_sym = cand

                # If no direct match after keyword, extract isolated identifier
                if not target_sym:
                    identifiers = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b", query)
                    kw_tokens = set(kw.split()) | filler | self.QUESTION_WORDS
                    candidates = [i for i in identifiers if i.lower() not in kw_tokens]
                    if candidates:
                        target_sym = candidates[0]

                return QueryIntent(
                    raw_query=query,
                    intent_type=QueryIntentType.FLOW_TRACE,
                    target_symbol=target_sym,
                    keywords=self._extract_keywords(query),
                    confidence=0.92,
                    reasoning=f"Detected flow trace directive: '{kw}' targeting symbol '{target_sym}'",
                )

        return None

    def _check_table_intent(self, query: str, lower_query: str) -> Optional[QueryIntent]:
        """Detect database schema and table impact queries."""
        for kw in self.TABLE_KEYWORDS:
            if kw in lower_query:
                # Extract potential table name following table keyword
                pattern = rf"(?:table|tables|schema for)\s+([a-zA-Z0-9_]+)"
                match = re.search(pattern, query, re.IGNORECASE)
                table_name = match.group(1) if match else None

                if not table_name:
                    # Look for plural nouns or identifiers near keywords
                    words = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]+\b", query)
                    table_candidates = [w for w in words if w.lower() not in self.QUESTION_WORDS and w.lower() not in kw.split()]
                    if table_candidates:
                        table_name = table_candidates[-1]

                return QueryIntent(
                    raw_query=query,
                    intent_type=QueryIntentType.TABLE_IMPACT,
                    target_table=table_name,
                    keywords=self._extract_keywords(query),
                    confidence=0.90,
                    reasoning=f"Detected database table impact query targeting table '{table_name}'",
                )
        return None

    def _check_git_intent(self, query: str, lower_query: str) -> Optional[QueryIntent]:
        """Detect git history, commit log, or author reasoning questions."""
        for kw in self.GIT_KEYWORDS:
            if kw in lower_query:
                # Extract any file path or symbol mentioned
                file_match = re.search(r"([a-zA-Z0-9_\-\/]+\.(?:py|ts|js|sql|yml|yaml|json|md))", query, re.IGNORECASE)
                target_file = file_match.group(1) if file_match else None

                return QueryIntent(
                    raw_query=query,
                    intent_type=QueryIntentType.TEMPORAL_GIT,
                    target_file=target_file,
                    keywords=self._extract_keywords(query),
                    confidence=0.92,
                    reasoning=f"Detected git history/temporal reasoning query with keyword '{kw}'",
                )
        return None

    def _check_symbol_lookup(self, query: str, lower_query: str) -> Optional[QueryIntent]:
        """
        Detect direct code symbol lookups (e.g. `calculate_tax()`, `def process_order`, `Class.method`, or isolated identifiers).
        """
        # Exact function call syntax: foo(), foo_bar(), bar(x, y)
        func_match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?)\s*\([^\)]*\)\s*$", query.strip())
        if func_match:
            symbol = func_match.group(1)
            return QueryIntent(
                raw_query=query,
                intent_type=QueryIntentType.SYMBOL_LOOKUP,
                target_symbol=symbol,
                keywords=[symbol],
                confidence=0.98,
                reasoning=f"Direct function invocation signature: {symbol}",
            )

        # Definition keywords: "def foo", "class Bar", "function baz", "interface IUser"
        def_match = re.match(r"^(?:def|class|function|async def|interface|type)\s+([a-zA-Z_][a-zA-Z0-9_]*)", query.strip(), re.IGNORECASE)
        if def_match:
            symbol = def_match.group(1)
            return QueryIntent(
                raw_query=query,
                intent_type=QueryIntentType.SYMBOL_LOOKUP,
                target_symbol=symbol,
                keywords=[symbol],
                confidence=0.96,
                reasoning=f"Direct definition prefix: {symbol}",
            )

        # Isolated identifier (snake_case, camelCase, PascalCase, or qualified name) with 1-2 words
        tokens = query.strip().split()
        if len(tokens) == 1:
            token = tokens[0].strip("():;,.")
            # Check if valid identifier or qualified name
            if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*$", token):
                if token.lower() not in self.QUESTION_WORDS:
                    return QueryIntent(
                        raw_query=query,
                        intent_type=QueryIntentType.SYMBOL_LOOKUP,
                        target_symbol=token,
                        keywords=[token],
                        confidence=0.92,
                        reasoning=f"Single isolated identifier query: {token}",
                    )

        # 2-word queries like "UserRepository class" or "calculate_score function"
        if len(tokens) == 2:
            specifiers = {"class", "function", "method", "service", "model", "schema", "controller", "endpoint"}
            t0, t1 = tokens[0].strip("():;,"), tokens[1].strip("():;,")
            if t1.lower() in specifiers and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", t0):
                return QueryIntent(
                    raw_query=query,
                    intent_type=QueryIntentType.SYMBOL_LOOKUP,
                    target_symbol=t0,
                    keywords=[t0],
                    confidence=0.90,
                    reasoning=f"Symbol with specifier: {t0} ({t1})",
                )
            if t0.lower() in specifiers and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", t1):
                return QueryIntent(
                    raw_query=query,
                    intent_type=QueryIntentType.SYMBOL_LOOKUP,
                    target_symbol=t1,
                    keywords=[t1],
                    confidence=0.90,
                    reasoning=f"Specifier with symbol: {t1} ({t0})",
                )

        return None

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful code identifiers and search tokens, filtering stop words."""
        # Find identifiers (letters, digits, underscores)
        words = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_\-\.]{1,}\b", query)
        filtered = []
        for w in words:
            low = w.lower()
            if low not in self.QUESTION_WORDS and len(w) > 1:
                filtered.append(w)
        return filtered or [query.strip()]

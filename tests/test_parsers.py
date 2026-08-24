"""
Tests for Phase 2 AST Parsers (Python, JS/TS, SQL, Config/Docs).
"""

import pytest
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType
from codetracex.ingestion.parsers import (
    ConfigAndDocParser,
    JavaScriptASTParser,
    PythonASTParser,
    SQLSchemaParser,
    detect_language,
    get_parser,
    parse_file_symbols,
)


def test_detect_language():
    assert detect_language("app/main.py") == Language.PYTHON
    assert detect_language("src/index.ts") == Language.TYPESCRIPT
    assert detect_language("src/App.tsx") == Language.TYPESCRIPT
    assert detect_language("client/utils.js") == Language.JAVASCRIPT
    assert detect_language("schema/init.sql") == Language.SQL
    assert detect_language("prisma/schema.prisma") == Language.SQL
    assert detect_language("docker-compose.yml") == Language.YAML
    assert detect_language("Dockerfile") == Language.DOCKERFILE
    assert detect_language("README.md") == Language.MARKDOWN
    assert detect_language(".env.example") == Language.ENV


def test_python_ast_parser_functions_and_classes():
    code = '''"""Module docstring."""
import os
from typing import Optional
from app.db import DatabaseSession

class UserService:
    """Handles user operations."""
    
    def __init__(self, db: DatabaseSession):
        self.db = db

    async def get_user_by_id(self, user_id: str) -> Optional[dict]:
        """Fetch user by id."""
        user = await self.db.find_one("users", {"id": user_id})
        return user

@router.post("/users")
async def create_user(payload: dict) -> dict:
    """Create user endpoint."""
    hashed = hash_password(payload["password"])
    result = await UserService.create(payload)
    return result
'''
    parser = PythonASTParser()
    symbols = parser.parse(code, "services/user_service.py", "test_repo")

    assert len(symbols) >= 3

    # Check class
    class_symbols = [s for s in symbols if s.symbol_type == SymbolType.CLASS]
    assert len(class_symbols) == 1
    assert class_symbols[0].symbol_name == "UserService"
    assert "Handles user operations" in (class_symbols[0].docstring or "")

    # Check method
    method_symbols = [s for s in symbols if s.symbol_type in (SymbolType.METHOD, SymbolType.ASYNC_METHOD)]
    assert len(method_symbols) == 2
    get_user = next(s for s in method_symbols if s.symbol_name == "get_user_by_id")
    assert get_user.parent_class == "UserService"
    assert get_user.symbol_type == SymbolType.ASYNC_METHOD
    assert "async def get_user_by_id" in (get_user.signature or "")

    # Check standalone async function with decorator
    func_symbols = [s for s in symbols if s.symbol_name == "create_user"]
    assert len(func_symbols) == 1
    create_func = func_symbols[0]
    assert create_func.symbol_type == SymbolType.ASYNC_FUNCTION
    assert create_func.parent_class is None
    assert "hash_password" in create_func.calls
    assert any("UserService" in c for c in create_func.calls)
    assert any("@router.post" in d for d in create_func.metadata.get("decorators", []))
    assert create_func.location_breadcrumb.startswith("services/user_service.py:L")


def test_javascript_ts_parser():
    code = '''import { Request, Response } from 'express';
import bcrypt from 'bcrypt';

export interface UserDTO {
    id: string;
    username: string;
}

export class AuthController {
    async login(req: Request, res: Response) {
        const hash = await bcrypt.hash(req.body.password, 10);
        return res.json({ status: "ok" });
    }
}

export const registerHandler = async (req: Request, res: Response) => {
    validateInput(req.body);
    await db.save(req.body);
};

router.get('/api/v1/users', listUsers);
'''
    parser = JavaScriptASTParser()
    symbols = parser.parse(code, "src/auth/auth_controller.ts", "test_repo")

    sym_names = [s.symbol_name for s in symbols]
    assert "UserDTO" in sym_names
    assert "AuthController" in sym_names
    assert "registerHandler" in sym_names

    # Check interface
    dto = next(s for s in symbols if s.symbol_name == "UserDTO")
    assert dto.symbol_type == SymbolType.INTERFACE

    # Check arrow function
    handler = next(s for s in symbols if s.symbol_name == "registerHandler")
    assert handler.symbol_type == SymbolType.ASYNC_FUNCTION
    assert "validateInput" in handler.calls or "db.save" in handler.calls

    # Check API route
    routes = [s for s in symbols if s.symbol_type == SymbolType.API_ENDPOINT]
    if routes:
        assert routes[0].symbol_name == "GET /api/v1/users"


def test_sql_schema_parser():
    sql_code = '''
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(100) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE orders (
    order_id UUID PRIMARY KEY,
    user_id INT NOT NULL,
    total_amount DECIMAL(10, 2) NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE VIEW active_users_view AS
SELECT id, username FROM users WHERE is_active = true;
'''
    parser = SQLSchemaParser()
    symbols = parser.parse(sql_code, "db/migrations/001_init.sql", "test_repo")

    assert len(symbols) == 3
    tables = [s for s in symbols if s.symbol_type == SymbolType.SQL_TABLE]
    views = [s for s in symbols if s.symbol_type == SymbolType.SQL_VIEW]

    assert len(tables) == 2
    assert {t.symbol_name for t in tables} == {"users", "orders"}
    orders = next(t for t in tables if t.symbol_name == "orders")
    assert "table:users" in orders.calls

    assert len(views) == 1
    assert views[0].symbol_name == "active_users_view"


def test_config_and_doc_parser():
    yaml_code = '''version: '3.8'
services:
  api:
    image: python:3.12-slim
    ports:
      - "8000:8000"
  database:
    image: postgres:15
    environment:
      POSTGRES_DB: codetracex
'''
    parser = ConfigAndDocParser()
    yaml_symbols = parser.parse(yaml_code, "docker-compose.yml", "test_repo")
    assert len(yaml_symbols) >= 2
    names = [s.symbol_name for s in yaml_symbols]
    assert "services" in names or "version" in names

    md_code = '''# CodeTraceX Platform

Welcome to CodeTraceX.

## Architecture

This section describes the Graph-RAG pipeline.

## Installation

Run pip install -e .
'''
    md_symbols = parser.parse(md_code, "docs/README.md", "test_repo")
    assert len(md_symbols) == 3
    md_names = [s.symbol_name for s in md_symbols]
    assert "CodeTraceX Platform" in md_names
    assert "Architecture" in md_names
    assert "Installation" in md_names

"""
CodeTraceX - Knowledge Graph Schemas
Data models for graph nodes, edges, search results, call hierarchies, routes, and statistics.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict
from codetracex.ingestion.schema import Language, SymbolChunk, SymbolType


class GraphNodeType(str, Enum):
    """Types of nodes represented in the knowledge graph."""
    FILE = "File"
    MODULE = "Module"
    CLASS = "Class"
    FUNCTION = "Function"
    API_ENDPOINT = "APIEndpoint"
    DATABASE_TABLE = "DatabaseTable"
    COMMIT = "Commit"


class GraphRelationType(str, Enum):
    """Types of relationships/edges represented in the knowledge graph."""
    DEFINES = "DEFINES"
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    INHERITS = "INHERITS"
    EXPOSES_ROUTE = "EXPOSES_ROUTE"
    MODIFIES_TABLE = "MODIFIES_TABLE"
    TESTED_BY = "TESTED_BY"
    COMMITTED_IN = "COMMITTED_IN"


class GraphNode(BaseModel):
    """Generic representation of a graph node."""
    model_config = ConfigDict(extra="ignore")

    id: str = Field(description="Unique node identifier across graph")
    repo_id: str = Field(description="Repository identifier")
    node_type: GraphNodeType = Field(description="Type of graph node")
    name: str = Field(description="Identifier or name of node")
    file_path: Optional[str] = Field(default=None, description="File path if tied to code location")
    start_line: Optional[int] = Field(default=None, description="1-based start line")
    end_line: Optional[int] = Field(default=None, description="1-based end line")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary node properties")


class GraphEdge(BaseModel):
    """Generic representation of a directed graph relationship."""
    model_config = ConfigDict(extra="ignore")

    source_id: str = Field(description="Source node ID")
    target_id: str = Field(description="Target node ID")
    relation_type: GraphRelationType = Field(description="Type of relationship")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Edge properties (e.g. call line, operation)")


class LexicalSearchResult(BaseModel):
    """Search hit from the SQLite FTS5 BM25 store."""
    model_config = ConfigDict(extra="ignore")

    symbol_chunk: SymbolChunk = Field(description="The matching structural symbol chunk")
    bm25_score: float = Field(description="BM25 rank score (higher is more relevant)")
    matched_field: Optional[str] = Field(default=None, description="Field where match was found")
    highlight_snippet: Optional[str] = Field(default=None, description="Snippet highlighting matching tokens")


class VectorSearchResult(BaseModel):
    """Search hit from the LanceDB vector store."""
    model_config = ConfigDict(extra="ignore")

    symbol_chunk: SymbolChunk = Field(description="The matching structural symbol chunk")
    distance: float = Field(description="Vector distance score (lower is closer for L2/cosine distance)")
    similarity: float = Field(description="Cosine similarity score (0.0 to 1.0, higher is closer)")


class CallHierarchyItem(BaseModel):
    """An element in a multi-level call hierarchy tree."""
    model_config = ConfigDict(extra="ignore")

    symbol_id: str
    symbol_name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    depth: int = 0
    call_line: Optional[int] = None
    callees: List[CallHierarchyItem] = Field(default_factory=list)
    callers: List[CallHierarchyItem] = Field(default_factory=list)


class RouteMapping(BaseModel):
    """Resolved API route mapping to controller function and downstream actions."""
    model_config = ConfigDict(extra="ignore")

    endpoint_id: str
    repo_id: str
    http_method: str = Field(description="HTTP method, e.g. GET, POST, PUT, DELETE")
    route_path: str = Field(description="URL path, e.g. /api/v1/users")
    handler_name: str = Field(description="Controller or handler function name")
    handler_qualified_name: str
    file_path: str
    start_line: int
    downstream_calls: List[str] = Field(default_factory=list, description="Downstream service/repository calls")
    tables_modified: List[str] = Field(default_factory=list, description="Database tables impacted")


class TableImpactResult(BaseModel):
    """Impact summary of a database table."""
    model_config = ConfigDict(extra="ignore")

    table_name: str
    repo_id: str
    schema_file: Optional[str] = None
    schema_line: Optional[int] = None
    modifying_functions: List[Dict[str, Any]] = Field(default_factory=list, description="Functions that insert/update/delete")
    exposing_routes: List[RouteMapping] = Field(default_factory=list, description="API endpoints that trigger table changes")


class GraphStats(BaseModel):
    """Aggregated statistics of the Code Knowledge Graph."""
    model_config = ConfigDict(extra="ignore")

    repo_id: Optional[str] = None
    total_nodes: int = 0
    nodes_by_type: Dict[str, int] = Field(default_factory=dict)
    total_edges: int = 0
    edges_by_type: Dict[str, int] = Field(default_factory=dict)
    total_files: int = 0
    total_functions: int = 0
    total_classes: int = 0
    total_routes: int = 0
    total_tables: int = 0
    total_commits: int = 0

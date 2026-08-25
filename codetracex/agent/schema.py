"""
CodeTraceX - Agent Schemas (Phase 5)
Data models for the Grounded Reasoning, Investigation Agent, and Impact Analysis Engine.
Defines tool definitions, agent steps, investigation results, impact reports, and temporal insights.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from codetracex.retrieval.schema import Citation, PackedContext


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ReasoningMode(str, Enum):
    """Available reasoning modes in the agent."""
    GROUNDED_QA = "grounded_qa"
    INVESTIGATION = "investigation"
    IMPACT_ANALYSIS = "impact_analysis"
    TEMPORAL_GIT = "temporal_git"


class RiskLevel(str, Enum):
    """Risk severity for impact analysis."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"


# ---------------------------------------------------------------------------
# Tool Framework Models
# ---------------------------------------------------------------------------

class ToolParameter(BaseModel):
    """Schema for a single tool parameter."""
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="Parameter name")
    param_type: str = Field(default="string", description="Parameter type: string, int, bool")
    description: str = Field(default="", description="Human-readable description")
    required: bool = Field(default=True, description="Whether this parameter is required")


class AgentTool(BaseModel):
    """Definition of a tool available to the investigation agent."""
    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="Unique tool identifier, e.g. 'search_symbols'")
    description: str = Field(description="What the tool does, shown to the LLM")
    parameters: List[ToolParameter] = Field(default_factory=list, description="Ordered parameter definitions")

    @property
    def signature(self) -> str:
        """Human-readable tool signature for prompt injection."""
        params = ", ".join(
            f"{p.name}: {p.param_type}" + ("" if p.required else " (optional)")
            for p in self.parameters
        )
        return f"{self.name}({params})"


class ToolCall(BaseModel):
    """Record of a single tool invocation during investigation."""
    model_config = ConfigDict(extra="ignore")

    tool_name: str = Field(description="Name of tool invoked")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the tool")
    result: Optional[str] = Field(default=None, description="String result returned by the tool")
    error: Optional[str] = Field(default=None, description="Error message if tool execution failed")
    latency_seconds: float = Field(default=0.0, description="Execution time in seconds")


class AgentStep(BaseModel):
    """One reasoning → tool → observation step in the investigation loop."""
    model_config = ConfigDict(extra="ignore")

    step_number: int = Field(description="1-based step index in the investigation")
    thought: str = Field(default="", description="Agent's reasoning about what to do next")
    tool_call: Optional[ToolCall] = Field(default=None, description="Tool invocation if any")
    observation: str = Field(default="", description="Result observed after tool execution")
    is_final: bool = Field(default=False, description="Whether this is the final answer step")


# ---------------------------------------------------------------------------
# Grounded QA Result
# ---------------------------------------------------------------------------

class GroundedAnswer(BaseModel):
    """
    Result from Mode 1: Grounded QA & Architecture Tracing.
    Every claim in the answer is backed by a file:line citation.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(description="Original user query")
    answer: str = Field(description="Generated answer with inline citations")
    citations: List[Citation] = Field(default_factory=list, description="Grounded file/line citations")
    context_used: Optional[PackedContext] = Field(default=None, description="Packed context that was fed to the LLM")
    confidence: float = Field(default=0.0, description="Answer confidence (0.0 - 1.0)")
    model_used: str = Field(default="", description="LLM model identifier used for generation")
    latency_seconds: float = Field(default=0.0, description="Total end-to-end latency")


# ---------------------------------------------------------------------------
# Investigation Agent Result
# ---------------------------------------------------------------------------

class InvestigationResult(BaseModel):
    """
    Result from Mode 2: Autonomous Repository Investigation Agent.
    Contains the full reasoning trace with all tool calls and the final synthesized answer.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(description="Original investigation query")
    answer: str = Field(description="Final synthesized answer with citations")
    steps: List[AgentStep] = Field(default_factory=list, description="Full step-by-step reasoning trace")
    citations: List[Citation] = Field(default_factory=list, description="All citations discovered during investigation")
    tools_used: List[str] = Field(default_factory=list, description="Unique tool names invoked")
    total_steps: int = Field(default=0, description="Total number of reasoning steps")
    model_used: str = Field(default="", description="LLM model identifier")
    latency_seconds: float = Field(default=0.0, description="Total investigation latency")


# ---------------------------------------------------------------------------
# Impact Analysis Result
# ---------------------------------------------------------------------------

class ImpactedSymbol(BaseModel):
    """A symbol affected by a modification, with its risk assessment."""
    model_config = ConfigDict(extra="ignore")

    symbol_name: str = Field(description="Fully qualified symbol name")
    symbol_type: str = Field(description="function, class, method, etc.")
    file_path: str = Field(description="File containing this symbol")
    start_line: int = Field(description="Start line of the symbol")
    end_line: int = Field(description="End line of the symbol")
    relationship: str = Field(description="How it's related: 'direct_caller', 'transitive_caller', 'test', 'route_handler'")
    risk_level: RiskLevel = Field(default=RiskLevel.MEDIUM, description="Risk severity")
    risk_reason: str = Field(default="", description="Why this risk level was assigned")


class ImpactResult(BaseModel):
    """
    Result from Mode 3: Impact Analysis & Blast Radius Engine.
    Given a target symbol or file modification, computes upstream callers,
    dependent tests, database side-effects, and generates risk assessment.
    """
    model_config = ConfigDict(extra="ignore")

    target_symbol: str = Field(description="Symbol or file being analyzed for impact")
    overall_risk: RiskLevel = Field(default=RiskLevel.MEDIUM, description="Aggregate risk level")
    summary: str = Field(default="", description="Human-readable impact summary")
    impacted_symbols: List[ImpactedSymbol] = Field(default_factory=list, description="All symbols in blast radius")
    upstream_callers: List[ImpactedSymbol] = Field(default_factory=list, description="Direct and transitive callers")
    affected_tests: List[ImpactedSymbol] = Field(default_factory=list, description="Test functions that exercise this symbol")
    affected_routes: List[ImpactedSymbol] = Field(default_factory=list, description="API endpoints exposed through this symbol")
    affected_tables: List[str] = Field(default_factory=list, description="Database tables potentially impacted")
    total_blast_radius: int = Field(default=0, description="Total count of impacted symbols")
    latency_seconds: float = Field(default=0.0, description="Analysis latency")


# ---------------------------------------------------------------------------
# Temporal Git Reasoning Result
# ---------------------------------------------------------------------------

class CommitInsight(BaseModel):
    """A single commit with its relevance to the temporal query."""
    model_config = ConfigDict(extra="ignore")

    commit_sha: str = Field(description="Short commit SHA")
    author: str = Field(description="Commit author name")
    date: str = Field(description="ISO-formatted commit date")
    message: str = Field(description="Commit message")
    files_changed: List[str] = Field(default_factory=list, description="Files modified in this commit")
    relevance: str = Field(default="", description="Why this commit is relevant to the query")


class TemporalInsight(BaseModel):
    """
    Result from Mode 4: Temporal Git History Reasoning.
    Traces why a particular architecture decision, bugfix, or refactor occurred.
    """
    model_config = ConfigDict(extra="ignore")

    query: str = Field(description="Original temporal query")
    answer: str = Field(description="Synthesized historical reasoning with commit evidence")
    relevant_commits: List[CommitInsight] = Field(default_factory=list, description="Commits relevant to the query")
    blame_insights: List[Dict[str, Any]] = Field(default_factory=list, description="Line-level blame data")
    citations: List[Citation] = Field(default_factory=list, description="Code citations referenced")
    model_used: str = Field(default="", description="LLM model identifier")
    latency_seconds: float = Field(default=0.0, description="Total latency")

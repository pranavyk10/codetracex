"""
CodeTraceX - Autonomous Codebase Investigation and Reasoning Agent (Phase 5)

Provides 4 production-grade reasoning modes:
- Mode 1: Grounded QA & Architecture Tracing
- Mode 2: Autonomous Repository Investigation Agent (ReAct)
- Mode 3: Impact Analysis & Blast Radius Engine
- Mode 4: Temporal Git History Reasoning
"""

from codetracex.agent.reasoning import ReasoningEngine
from codetracex.agent.schema import (
    AgentStep,
    AgentTool,
    CommitInsight,
    GroundedAnswer,
    ImpactedSymbol,
    ImpactResult,
    InvestigationResult,
    ReasoningMode,
    RiskLevel,
    TemporalInsight,
    ToolCall,
)
from codetracex.agent.tools import AgentToolRegistry

__all__ = [
    "ReasoningEngine",
    "AgentToolRegistry",
    "AgentStep",
    "AgentTool",
    "CommitInsight",
    "GroundedAnswer",
    "ImpactedSymbol",
    "ImpactResult",
    "InvestigationResult",
    "ReasoningMode",
    "RiskLevel",
    "TemporalInsight",
    "ToolCall",
]

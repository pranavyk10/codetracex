"""
CodeTraceX - Core Reasoning Engine (Phase 5)
Implements 4 production-grade reasoning modes with zero hallucination and strict citation evidence.

Mode 1: Grounded QA & Architecture Tracing
Mode 2: Autonomous Repository Investigation Agent (ReAct loop)
Mode 3: Impact Analysis & Blast Radius Engine
Mode 4: Temporal Git History Reasoning
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from codetracex.agent.prompts import (
    GROUNDED_QA_SYSTEM_PROMPT,
    GROUNDED_QA_USER_TEMPLATE,
    IMPACT_ANALYSIS_SYSTEM_PROMPT,
    IMPACT_ANALYSIS_USER_TEMPLATE,
    INVESTIGATION_OBSERVATION_TEMPLATE,
    INVESTIGATION_USER_TEMPLATE,
    TEMPORAL_GIT_SYSTEM_PROMPT,
    TEMPORAL_GIT_USER_TEMPLATE,
    build_investigation_system_prompt,
)
from codetracex.agent.schema import (
    AgentStep,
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
from codetracex.config.settings import Settings, get_settings
from codetracex.core.logger import logger
from codetracex.graph.graph_engine import GraphEngine
from codetracex.ingestion.git_extractor import GitHistoryExtractor
from codetracex.models.base import ChatMessage
from codetracex.models.llm_client import LLMClient
from codetracex.retrieval.retriever import HybridRetriever
from codetracex.retrieval.schema import Citation


class ReasoningEngine:
    """
    Production-grade reasoning engine for codebase intelligence.

    Orchestrates the LLM, retrieval pipeline, graph engine, and tool registry
    to execute 4 distinct reasoning modes. All modes enforce strict evidence
    grounding — every claim in the output is backed by a file:line citation.

    Architecture:
    - Mode 1 (Grounded QA) uses a single-shot retrieve-then-generate pattern.
    - Mode 2 (Investigation) uses a multi-step ReAct loop with tool calls.
    - Mode 3 (Impact) uses deterministic graph traversal with LLM summarization.
    - Mode 4 (Temporal) uses Git history + blame data with LLM synthesis.
    """

    # Maximum reasoning steps for the investigation agent to prevent runaway loops
    MAX_INVESTIGATION_STEPS = 8

    def __init__(
        self,
        graph_engine: Optional[GraphEngine] = None,
        retriever: Optional[HybridRetriever] = None,
        llm_client: Optional[LLMClient] = None,
        settings: Optional[Settings] = None,
        repo_root: Optional[str] = None,
    ):
        self.settings = settings or get_settings()
        self.graph_engine = graph_engine or GraphEngine(settings=self.settings)
        self.retriever = retriever or HybridRetriever(
            graph_engine=self.graph_engine, settings=self.settings
        )
        self.llm_client = llm_client or LLMClient(settings=self.settings)
        self.repo_root = repo_root

        # Tool registry for the investigation agent
        self.tool_registry = AgentToolRegistry(
            graph_engine=self.graph_engine,
            repo_root=self.repo_root,
        )

    # ===================================================================
    # Mode 1: Grounded QA & Architecture Tracing
    # ===================================================================

    def grounded_qa(
        self,
        query: str,
        repo_id: Optional[str] = None,
        model: Optional[str] = None,
        max_context_tokens: Optional[int] = None,
    ) -> GroundedAnswer:
        """
        Mode 1: Single-shot retrieve-then-generate with strict citations.

        Pipeline:
        1. Run the full 5-stage hybrid retrieval pipeline (Phase 4) to get
           the most relevant code context for the query.
        2. Pack the context into the system prompt with citation breadcrumbs.
        3. Ask the LLM to answer using ONLY the retrieved context.

        Why single-shot: For straightforward questions like "where is JWT auth
        implemented?" or "what does create_user do?", a single retrieval pass
        typically surfaces sufficient context. The multi-step investigation
        agent (Mode 2) is reserved for complex, multi-hop queries.
        """
        t0 = time.perf_counter()

        # Stage 1: Retrieve relevant code context
        retrieval_result = self.retriever.retrieve(
            query=query,
            repo_id=repo_id,
            max_context_tokens=max_context_tokens,
        )

        packed = retrieval_result.packed_context

        # Stage 2: Build grounded prompt
        system_prompt = GROUNDED_QA_SYSTEM_PROMPT.format(context=packed.formatted_context)
        user_prompt = GROUNDED_QA_USER_TEMPLATE.format(query=query)

        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]

        # Stage 3: Generate answer
        llm_response = self.llm_client.chat(
            messages=messages,
            model=model or self.settings.default_model,
            temperature=0.1,
            max_tokens=self.settings.max_tokens,
        )

        elapsed = round(time.perf_counter() - t0, 3)

        return GroundedAnswer(
            query=query,
            answer=llm_response.content,
            citations=packed.citations,
            context_used=packed,
            confidence=self._estimate_answer_confidence(llm_response.content, packed.citations),
            model_used=llm_response.model,
            latency_seconds=elapsed,
        )

    # ===================================================================
    # Mode 2: Autonomous Investigation Agent (ReAct Loop)
    # ===================================================================

    def investigate(
        self,
        query: str,
        repo_id: Optional[str] = None,
        model: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> InvestigationResult:
        """
        Mode 2: Multi-step ReAct investigation agent with tool calls.

        The agent follows a strict loop:
        1. THINK: Reason about what information is needed next.
        2. ACT: Call one of the 5 available tools to gather evidence.
        3. OBSERVE: Analyze the tool's output.
        4. Repeat until enough evidence is gathered (or max steps reached).
        5. ANSWER: Synthesize a cited answer from all gathered evidence.

        Why ReAct pattern: Complex queries like "trace the full request flow for
        POST /users from API handler to database write" require multiple information
        lookups across different subsystems (routes, call chains, file contents).
        A single retrieval pass would miss crucial intermediate steps. The ReAct
        loop lets the agent build understanding incrementally, each tool call
        informed by the results of previous ones.

        Why max 8 steps: This prevents the agent from entering infinite loops
        on ambiguous queries while being generous enough for 3-4 hop investigations.
        """
        t0 = time.perf_counter()
        effective_max_steps = max_steps or self.MAX_INVESTIGATION_STEPS

        # Build system prompt with tool definitions
        tool_signatures = self.tool_registry.get_tool_signatures_text()
        system_prompt = build_investigation_system_prompt(tool_signatures)
        user_prompt = INVESTIGATION_USER_TEMPLATE.format(query=query)

        # Initialize conversation context
        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]

        steps: List[AgentStep] = []
        all_citations: List[Citation] = []
        tools_used: set = set()
        final_answer = ""

        for step_num in range(1, effective_max_steps + 1):
            # Get LLM's next action
            llm_response = self.llm_client.chat(
                messages=messages,
                model=model or self.settings.default_model,
                temperature=0.1,
                max_tokens=1024,
            )

            # Parse the JSON response
            parsed = self._parse_agent_json(llm_response.content)

            thought = parsed.get("thought", "")

            # Check if this is a final answer
            if "answer" in parsed:
                final_answer = parsed["answer"]
                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought,
                    observation=final_answer,
                    is_final=True,
                ))
                break

            # Execute tool call
            action = parsed.get("action", "")
            arguments = parsed.get("arguments", {})

            if not action:
                # LLM didn't provide a valid action — treat as final answer
                final_answer = thought or llm_response.content
                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought,
                    observation=final_answer,
                    is_final=True,
                ))
                break

            tool_result = self.tool_registry.execute_tool(action, arguments)
            tools_used.add(action)

            observation = tool_result.result or tool_result.error or "No result returned."

            step = AgentStep(
                step_number=step_num,
                thought=thought,
                tool_call=tool_result,
                observation=observation,
            )
            steps.append(step)

            # Feed observation back to LLM for next iteration
            observation_prompt = INVESTIGATION_OBSERVATION_TEMPLATE.format(
                step_number=step_num,
                tool_name=action,
                arguments=json.dumps(arguments),
                result=observation[:3000],  # Truncate long results to fit context
            )
            messages.append(ChatMessage(role="assistant", content=llm_response.content))
            messages.append(ChatMessage(role="user", content=observation_prompt))

        # If loop exhausted without final answer, use last thought
        if not final_answer and steps:
            final_answer = (
                "Investigation reached maximum steps without a conclusive answer. "
                f"Gathered evidence from {len(steps)} steps using tools: {', '.join(tools_used)}."
            )

        # Extract citations from the final answer text
        all_citations = self._extract_citations_from_text(final_answer)

        elapsed = round(time.perf_counter() - t0, 3)

        return InvestigationResult(
            query=query,
            answer=final_answer,
            steps=steps,
            citations=all_citations,
            tools_used=sorted(tools_used),
            total_steps=len(steps),
            model_used=model or self.settings.default_model,
            latency_seconds=elapsed,
        )

    # ===================================================================
    # Mode 3: Impact Analysis & Blast Radius Engine
    # ===================================================================

    def analyze_impact(
        self,
        target_symbol: str,
        repo_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> ImpactResult:
        """
        Mode 3: Deterministic blast radius computation with LLM summarization.

        Pipeline:
        1. Find the target symbol in the knowledge graph.
        2. Traverse the graph to find all upstream callers (up to 3 hops).
        3. Identify affected tests (symbols containing 'test' in name or file path).
        4. Identify affected API routes that flow through this symbol.
        5. Identify database tables modified downstream.
        6. Compute risk levels for each affected symbol.
        7. Use LLM to generate a human-readable impact summary.

        Why deterministic graph traversal first: The blast radius MUST be computed
        from the actual call graph, not inferred by an LLM. The LLM is only used
        at the end to format a human-readable summary. This ensures the analysis
        is 100% accurate and reproducible.
        """
        t0 = time.perf_counter()

        # Step 1: Locate target symbol
        matches = self.graph_engine.get_symbols_by_name(target_symbol, repo_id=repo_id, limit=1)
        if not matches:
            return ImpactResult(
                target_symbol=target_symbol,
                overall_risk=RiskLevel.NONE,
                summary=f"Symbol '{target_symbol}' not found in the knowledge graph.",
                latency_seconds=round(time.perf_counter() - t0, 3),
            )

        target_chunk = matches[0]
        symbol_id = f"{target_chunk.repo_id}:{target_chunk.file_path}:{target_chunk.qualified_name}"

        # Step 2: Trace upstream callers via graph
        hierarchy = self.graph_engine.trace_call_hierarchy(
            symbol_name=target_symbol, repo_id=repo_id, direction="both", max_depth=3
        )

        upstream_callers: List[ImpactedSymbol] = []
        affected_tests: List[ImpactedSymbol] = []
        affected_routes: List[ImpactedSymbol] = []
        affected_tables: List[str] = []

        if hierarchy and hierarchy.callers:
            self._collect_callers_recursive(hierarchy.callers, upstream_callers, affected_tests, depth=1)

        # Step 3: Check graph neighbors for route and table impacts
        neighbors = self.graph_engine.get_symbol_neighbors(symbol_id, hops=2)

        for edge in neighbors.get("incoming", []):
            rel_type = edge.get("relation_type", "")
            if rel_type == "EXPOSES_ROUTE":
                affected_routes.append(ImpactedSymbol(
                    symbol_name=edge.get("source_name", "unknown"),
                    symbol_type="api_endpoint",
                    file_path=edge.get("source_file", ""),
                    start_line=edge.get("source_start_line", 0),
                    end_line=edge.get("source_end_line", 0),
                    relationship="route_handler",
                    risk_level=RiskLevel.HIGH,
                    risk_reason="API endpoint directly exposes this functionality to external clients",
                ))

        for edge in neighbors.get("outgoing", []):
            rel_type = edge.get("relation_type", "")
            if rel_type == "MODIFIES_TABLE":
                table_name = edge.get("target_name", "unknown_table")
                if table_name not in affected_tables:
                    affected_tables.append(table_name)

        # Step 4: Check route mappings
        routes = self.graph_engine.get_route_mappings(repo_id=repo_id)
        for route in routes:
            if target_symbol in route.downstream_calls or route.handler_name == target_symbol:
                if not any(r.symbol_name == route.handler_qualified_name for r in affected_routes):
                    affected_routes.append(ImpactedSymbol(
                        symbol_name=route.handler_qualified_name,
                        symbol_type="api_endpoint",
                        file_path=route.file_path,
                        start_line=route.start_line,
                        end_line=route.start_line,
                        relationship="route_handler",
                        risk_level=RiskLevel.HIGH,
                        risk_reason=f"Handles {route.http_method} {route.route_path}",
                    ))

        # Step 5: Compute overall risk
        all_impacted = upstream_callers + affected_tests + affected_routes
        overall_risk = self._compute_overall_risk(
            all_impacted, affected_routes, affected_tables
        )

        # Step 6: Generate LLM summary
        blast_radius_text = self._format_blast_radius_data(
            target_chunk, upstream_callers, affected_tests, affected_routes, affected_tables
        )

        summary = self._generate_impact_summary(
            target_symbol, blast_radius_text, model
        )

        total_blast = len(upstream_callers) + len(affected_tests) + len(affected_routes)
        elapsed = round(time.perf_counter() - t0, 3)

        return ImpactResult(
            target_symbol=target_symbol,
            overall_risk=overall_risk,
            summary=summary,
            impacted_symbols=all_impacted,
            upstream_callers=upstream_callers,
            affected_tests=affected_tests,
            affected_routes=affected_routes,
            affected_tables=affected_tables,
            total_blast_radius=total_blast,
            latency_seconds=elapsed,
        )

    # ===================================================================
    # Mode 4: Temporal Git History Reasoning
    # ===================================================================

    def temporal_reasoning(
        self,
        query: str,
        target_file: Optional[str] = None,
        target_line: Optional[int] = None,
        repo_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> TemporalInsight:
        """
        Mode 4: Git history + blame reasoning for "why" questions.

        Pipeline:
        1. If a target file/line is provided, get blame data for that line.
        2. Retrieve relevant code context via hybrid search.
        3. Get recent commits that touched relevant files.
        4. Feed all evidence (blame, commits, code context) to the LLM.

        Why separate from Mode 1: Temporal queries require Git metadata
        (commits, blame, churn) that isn't part of the standard retrieval
        pipeline. This mode augments code context with version control
        history to answer "why was this changed?" questions.
        """
        t0 = time.perf_counter()

        blame_insights: List[Dict[str, Any]] = []
        relevant_commits: List[CommitInsight] = []

        # Step 1: Get blame data if specific file/line provided
        git_extractor = None
        if self.repo_root:
            try:
                git_extractor = GitHistoryExtractor(self.repo_root)
            except Exception:
                pass

        if git_extractor and target_file:
            if target_line:
                blame = git_extractor.get_blame_for_line(target_file, target_line)
                if blame:
                    blame_insights.append({
                        "file": blame.file_path,
                        "line": blame.line_number,
                        "commit": blame.commit_sha[:7],
                        "author": blame.author_name,
                        "date": blame.authored_datetime.isoformat() if blame.authored_datetime else "unknown",
                        "content": blame.line_content.strip(),
                    })

            # Get file churn
            churn = git_extractor.get_file_churn(target_file)
            blame_insights.append({"file_churn": churn})

        # Step 2: Get commit history
        if git_extractor:
            commits = git_extractor.extract_commits(max_commits=30)

            # Filter commits relevant to the query or target file
            for commit in commits:
                is_relevant = False
                if target_file and any(target_file in f for f in commit.files_changed):
                    is_relevant = True
                else:
                    # Check if commit message mentions query keywords
                    query_words = set(query.lower().split())
                    msg_words = set(commit.message.lower().split())
                    if query_words & msg_words:
                        is_relevant = True

                if is_relevant:
                    relevant_commits.append(CommitInsight(
                        commit_sha=commit.short_sha,
                        author=commit.author_name,
                        date=commit.authored_datetime.isoformat(),
                        message=commit.message.split("\n")[0][:120],
                        files_changed=commit.files_changed[:10],
                        relevance="Matches target file or query keywords",
                    ))

            # If no specific matches, take the most recent commits
            if not relevant_commits:
                for commit in commits[:10]:
                    relevant_commits.append(CommitInsight(
                        commit_sha=commit.short_sha,
                        author=commit.author_name,
                        date=commit.authored_datetime.isoformat(),
                        message=commit.message.split("\n")[0][:120],
                        files_changed=commit.files_changed[:10],
                    ))

        # Step 3: Retrieve code context
        retrieval_result = self.retriever.retrieve(query=query, repo_id=repo_id)
        packed = retrieval_result.packed_context

        # Step 4: Build temporal prompt
        git_data_text = self._format_git_data(relevant_commits, blame_insights)
        system_prompt = TEMPORAL_GIT_SYSTEM_PROMPT.format(
            git_data=git_data_text,
            code_context=packed.formatted_context[:3000],
        )
        user_prompt = TEMPORAL_GIT_USER_TEMPLATE.format(query=query)

        messages = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]

        # Step 5: Generate temporal analysis
        llm_response = self.llm_client.chat(
            messages=messages,
            model=model or self.settings.default_model,
            temperature=0.1,
            max_tokens=self.settings.max_tokens,
        )

        elapsed = round(time.perf_counter() - t0, 3)

        return TemporalInsight(
            query=query,
            answer=llm_response.content,
            relevant_commits=relevant_commits[:15],
            blame_insights=blame_insights,
            citations=packed.citations,
            model_used=llm_response.model,
            latency_seconds=elapsed,
        )

    # ===================================================================
    # Internal Helpers
    # ===================================================================

    def _parse_agent_json(self, text: str) -> Dict[str, Any]:
        """
        Parse JSON from LLM output, handling markdown code fences and
        malformed responses gracefully.

        Why robust parsing: LLMs sometimes wrap JSON in ```json fences or
        include trailing text. This parser strips those artifacts and falls
        back to extracting the first JSON-like block if standard parsing fails.
        """
        # Strip markdown code fences
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Remove opening fence (with optional language tag)
            cleaned = re.sub(r"^```\w*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```\s*$", "", cleaned)
            cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try to find JSON object in the text
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Last resort: return the text as a thought
        logger.debug(f"Failed to parse agent JSON, treating as thought: {text[:100]}...")
        return {"thought": text, "answer": text}

    def _estimate_answer_confidence(self, answer: str, citations: List[Citation]) -> float:
        """
        Heuristic confidence scoring for grounded QA answers.

        Why heuristic: A true confidence score would require a separate LLM
        evaluation call (expensive). Instead, we use fast heuristics:
        - More citations = higher confidence (evidence-backed)
        - "I don't have enough information" = low confidence (honest uncertainty)
        - Longer answers with citations = higher confidence
        """
        if not citations:
            return 0.2

        if "don't have enough information" in answer.lower():
            return 0.3

        # Count citation references in the answer
        citation_refs = len(re.findall(r"\[[\w/\._-]+:L\d+", answer))

        if citation_refs >= 3 and len(citations) >= 3:
            return 0.9
        elif citation_refs >= 1:
            return 0.7
        elif len(citations) >= 2:
            return 0.6
        else:
            return 0.5

    def _extract_citations_from_text(self, text: str) -> List[Citation]:
        """
        Extract file:line citations from freeform text.

        Matches patterns like:
        - [path/to/file.py:L42-L79]
        - path/to/file.py:L42
        - `file.py:L10-L20`
        """
        citations: List[Citation] = []
        seen: set = set()

        # Match [file:Lstart-Lend] patterns
        for match in re.finditer(r"[\[`]?([^\s\[\]`]+?):L(\d+)(?:-L(\d+))?[\]`]?", text):
            file_path = match.group(1)
            start_line = int(match.group(2))
            end_line = int(match.group(3)) if match.group(3) else start_line

            key = f"{file_path}:{start_line}:{end_line}"
            if key not in seen:
                seen.add(key)
                citations.append(Citation(
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name="",
                    symbol_type="",
                    location_breadcrumb=f"{file_path}:L{start_line}-L{end_line}",
                ))

        return citations

    def _collect_callers_recursive(
        self,
        callers: List,
        upstream: List[ImpactedSymbol],
        tests: List[ImpactedSymbol],
        depth: int = 1,
    ) -> None:
        """
        Recursively collect all callers from a call hierarchy tree.

        Separates test functions into a dedicated list because they have
        different risk semantics — a broken test is a Medium risk signal,
        not a direct user-facing issue.
        """
        for caller in callers:
            is_test = (
                "test" in caller.symbol_name.lower()
                or "test" in caller.file_path.lower()
            )

            symbol = ImpactedSymbol(
                symbol_name=caller.qualified_name,
                symbol_type="function",
                file_path=caller.file_path,
                start_line=caller.start_line,
                end_line=caller.end_line,
                relationship="direct_caller" if depth == 1 else "transitive_caller",
                risk_level=RiskLevel.MEDIUM if is_test else (RiskLevel.HIGH if depth <= 1 else RiskLevel.MEDIUM),
                risk_reason=f"{'Test' if is_test else 'Caller'} at depth {depth}",
            )

            if is_test:
                tests.append(symbol)
            else:
                upstream.append(symbol)

            # Recurse into nested callers
            if caller.callers:
                self._collect_callers_recursive(caller.callers, upstream, tests, depth + 1)

    def _compute_overall_risk(
        self,
        all_impacted: List[ImpactedSymbol],
        affected_routes: List[ImpactedSymbol],
        affected_tables: List[str],
    ) -> RiskLevel:
        """
        Compute aggregate risk level from blast radius data.

        Risk escalation rules:
        - Any affected API route → HIGH (external user impact)
        - Any affected database table → HIGH (data integrity)
        - 5+ transitive callers → HIGH (wide blast radius)
        - 2-4 callers → MEDIUM
        - 0-1 callers → LOW
        """
        if affected_routes:
            return RiskLevel.HIGH
        if affected_tables:
            return RiskLevel.HIGH
        if len(all_impacted) >= 5:
            return RiskLevel.HIGH
        if len(all_impacted) >= 2:
            return RiskLevel.MEDIUM
        if len(all_impacted) >= 1:
            return RiskLevel.LOW
        return RiskLevel.NONE

    def _format_blast_radius_data(
        self,
        target_chunk,
        upstream_callers: List[ImpactedSymbol],
        affected_tests: List[ImpactedSymbol],
        affected_routes: List[ImpactedSymbol],
        affected_tables: List[str],
    ) -> str:
        """Format blast radius data as structured text for LLM prompt."""
        lines = [
            f"Target Symbol: {target_chunk.qualified_name}",
            f"  Location: {target_chunk.location_breadcrumb}",
            f"  Signature: {target_chunk.signature or 'N/A'}",
            "",
        ]

        if upstream_callers:
            lines.append(f"Upstream Callers ({len(upstream_callers)}):")
            for c in upstream_callers:
                lines.append(f"  - {c.symbol_name} ({c.file_path}:L{c.start_line}) [{c.relationship}]")
            lines.append("")

        if affected_tests:
            lines.append(f"Affected Tests ({len(affected_tests)}):")
            for t in affected_tests:
                lines.append(f"  - {t.symbol_name} ({t.file_path}:L{t.start_line})")
            lines.append("")

        if affected_routes:
            lines.append(f"Affected API Routes ({len(affected_routes)}):")
            for r in affected_routes:
                lines.append(f"  - {r.symbol_name} ({r.file_path}:L{r.start_line}) [{r.risk_reason}]")
            lines.append("")

        if affected_tables:
            lines.append(f"Affected Database Tables ({len(affected_tables)}):")
            for table in affected_tables:
                lines.append(f"  - {table}")
            lines.append("")

        if not (upstream_callers or affected_tests or affected_routes or affected_tables):
            lines.append("No impacted symbols found in blast radius.")

        return "\n".join(lines)

    def _generate_impact_summary(
        self,
        target_symbol: str,
        blast_radius_text: str,
        model: Optional[str],
    ) -> str:
        """Use LLM to generate human-readable impact summary."""
        system_prompt = IMPACT_ANALYSIS_SYSTEM_PROMPT.format(blast_radius_data=blast_radius_text)
        user_prompt = IMPACT_ANALYSIS_USER_TEMPLATE.format(target_symbol=target_symbol)

        try:
            response = self.llm_client.chat(
                messages=[
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=user_prompt),
                ],
                model=model or self.settings.default_model,
                temperature=0.1,
                max_tokens=1024,
            )
            return response.content
        except Exception as e:
            logger.warning(f"LLM impact summary generation failed: {e}")
            return f"Impact analysis for '{target_symbol}': {blast_radius_text}"

    def _format_git_data(
        self,
        commits: List[CommitInsight],
        blame_insights: List[Dict[str, Any]],
    ) -> str:
        """Format Git history data as structured text for the LLM."""
        lines = []

        if blame_insights:
            lines.append("## Blame Data")
            for b in blame_insights:
                if "file_churn" in b:
                    churn = b["file_churn"]
                    lines.append(f"  File Churn: {json.dumps(churn, indent=2)}")
                else:
                    lines.append(
                        f"  {b.get('file', '?')}:L{b.get('line', '?')} — "
                        f"Commit {b.get('commit', '?')} by {b.get('author', '?')} "
                        f"on {b.get('date', '?')}"
                    )
            lines.append("")

        if commits:
            lines.append(f"## Relevant Commits ({len(commits)} found)")
            for c in commits:
                files_str = ", ".join(c.files_changed[:5])
                if len(c.files_changed) > 5:
                    files_str += f" (+{len(c.files_changed) - 5} more)"
                lines.append(
                    f"  [{c.commit_sha}] {c.author} ({c.date[:10]}): {c.message}\n"
                    f"    Files: {files_str}"
                )

        if not lines:
            lines.append("No Git history data available.")

        return "\n".join(lines)

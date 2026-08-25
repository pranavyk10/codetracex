"""
Comprehensive tests for Phase 7: Developer-Native Terminal CLI & Interactive REPL.
"""

import json
from unittest.mock import MagicMock, patch
import pytest
from prompt_toolkit.document import Document
from typer.testing import CliRunner

from codetracex.agent.schema import (
    AgentStep,
    GroundedAnswer,
    ImpactResult,
    InvestigationResult,
    RiskLevel,
    TemporalInsight,
)
from codetracex.cli.editor import (
    detect_installed_editors,
    get_preferred_editor,
    open_in_editor,
    parse_file_target,
    set_preferred_editor,
)
from codetracex.cli.main import app
from codetracex.cli.repl import SlashCommandCompleter
from codetracex.cli.theme import (
    AVAILABLE_THEMES,
    get_active_theme,
    render_code_snippet,
    set_active_theme,
)
from codetracex.retrieval.schema import Citation, PackedContext

runner = CliRunner()


# ===========================================================================
# 1. Editor Integration Tests
# ===========================================================================

def test_parse_file_target():
    """Test parsing file targets with various line number formats."""
    # Standard colon syntax
    f, l = parse_file_target("app/services/user.py:42")
    assert f == "app/services/user.py"
    assert l == 42

    # Colon with column number
    f, l = parse_file_target("app/services/user.py:42:10")
    assert f == "app/services/user.py"
    assert l == 42

    # Hash tag syntax
    f, l = parse_file_target("app/services/user.py#L99")
    assert f == "app/services/user.py"
    assert l == 99

    # Hash tag with number only
    f, l = parse_file_target("app/services/user.py#99")
    assert f == "app/services/user.py"
    assert l == 99

    # No line number
    f, l = parse_file_target("app/services/user.py")
    assert f == "app/services/user.py"
    assert l is None


def test_preferred_editor_get_and_set(tmp_path):
    """Test setting and getting preferred editor."""
    with patch("codetracex.cli.editor._PREFS_FILE", tmp_path / "prefs.json"):
        assert set_preferred_editor("cursor") is True
        assert get_preferred_editor() == "cursor"
        assert set_preferred_editor("nvim") is True
        assert get_preferred_editor() == "nvim"


def test_open_in_editor_dry_run():
    """Test dry_run mode of open_in_editor."""
    assert open_in_editor("app/main.py:10", editor="code", dry_run=True) is True
    assert open_in_editor("app/main.py#L20", editor="nvim", dry_run=True) is True
    assert open_in_editor("app/main.py", editor="cursor", dry_run=True) is True


def test_detect_installed_editors():
    """Test scanning system for installed editors returns dictionary."""
    editors = detect_installed_editors()
    assert isinstance(editors, dict)


# ===========================================================================
# 2. Theme and Syntax Highlighting Tests
# ===========================================================================

def test_theme_switcher(tmp_path):
    """Test switching and persisting syntax highlighting themes."""
    with patch("codetracex.cli.theme._PREFS_FILE", tmp_path / "prefs.json"):
        assert "dracula" in AVAILABLE_THEMES
        assert "monokai" in AVAILABLE_THEMES
        assert "github-dark" in AVAILABLE_THEMES

        assert set_active_theme("monokai") is True
        assert get_active_theme() == "monokai"

        # Invalid theme
        assert set_active_theme("non_existent_color_scheme") is False
        assert get_active_theme() == "monokai"


def test_render_code_snippet():
    """Test rendering a bounded code snippet."""
    code = "def authenticate_user(username: str):\n    return verify(username)\n"
    panel = render_code_snippet(
        code=code,
        file_path="app/auth.py",
        start_line=15,
        end_line=17,
        symbol_name="authenticate_user",
        theme="dracula",
    )
    assert panel is not None


# ===========================================================================
# 3. Slash Command Auto-Completer Tests
# ===========================================================================

def test_slash_command_completer():
    """Test SlashCommandCompleter completions."""
    completer = SlashCommandCompleter()

    # Test root slash
    doc = Document("/", 1)
    completions = list(completer.get_completions(doc, None))
    comp_texts = [c.text for c in completions]
    assert "/ask" in comp_texts
    assert "/trace" in comp_texts
    assert "/investigate" in comp_texts
    assert "/impact" in comp_texts
    assert "/git-why" in comp_texts
    assert "/eval" in comp_texts

    # Test prefix matching
    doc = Document("/inv", 4)
    completions = list(completer.get_completions(doc, None))
    comp_texts = [c.text for c in completions]
    assert "/investigate" in comp_texts
    assert "/trace" not in comp_texts

    # Test theme completions
    doc = Document("/theme dra", 10)
    completions = list(completer.get_completions(doc, None))
    comp_texts = [c.text for c in completions]
    assert "dracula" in comp_texts

    # Test editor completions
    doc = Document("/editor cur", 11)
    completions = list(completer.get_completions(doc, None))
    comp_texts = [c.text for c in completions]
    assert "cursor" in comp_texts


# ===========================================================================
# 4. CLI Subcommand Execution Tests (Headless & JSON Mode)
# ===========================================================================

@patch("codetracex.cli.query_cmd.ReasoningEngine")
def test_cli_query_json(mock_engine_cls):
    """Test `codetracex query --json` command."""
    mock_instance = MagicMock()
    mock_engine_cls.return_value = mock_instance

    mock_instance.grounded_qa.return_value = GroundedAnswer(
        query="where is JWT auth?",
        answer="JWT auth is in app/services/auth.py",
        confidence=0.95,
        citations=[
            Citation(file_path="app/services/auth.py", symbol_name="create_token", symbol_type="function", location_breadcrumb="app/services/auth.py:L12-L30", start_line=12, end_line=30)
        ],
        model_used="qwen2.5-coder:3b",
        latency_seconds=0.12,
    )

    result = runner.invoke(app, ["query", "where is JWT auth?", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["query"] == "where is JWT auth?"
    assert "JWT auth is in app/services/auth.py" in data["answer"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["file_path"] == "app/services/auth.py"


@patch("codetracex.cli.investigate_cmd.ReasoningEngine")
def test_cli_investigate_json(mock_engine_cls):
    """Test `codetracex investigate --json` command."""
    mock_instance = MagicMock()
    mock_engine_cls.return_value = mock_instance

    mock_instance.investigate.return_value = InvestigationResult(
        query="trace user creation flow",
        answer="Flow starts at POST /users and writes to users table.",
        total_steps=2,
        tools_used=["search_symbols", "read_file_lines"],
        latency_seconds=0.45,
        model_used="qwen2.5-coder:3b",
        steps=[
            AgentStep(step_number=1, thought="Look for create_user symbol", observation="Found create_user"),
            AgentStep(step_number=2, thought="Conclude investigation", observation="Done", is_final=True),
        ],
        citations=[Citation(file_path="app/routers/user.py", symbol_name="create_user", symbol_type="function", location_breadcrumb="app/routers/user.py:L10-L25", start_line=10, end_line=25)],
    )

    result = runner.invoke(app, ["investigate", "trace user creation flow", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["query"] == "trace user creation flow"
    assert data["total_steps"] == 2
    assert "search_symbols" in data["tools_used"]


@patch("codetracex.cli.impact_cmd.ReasoningEngine")
def test_cli_impact_json(mock_engine_cls):
    """Test `codetracex impact --json` command."""
    mock_instance = MagicMock()
    mock_engine_cls.return_value = mock_instance

    mock_instance.analyze_impact.return_value = ImpactResult(
        target_symbol="hash_password",
        overall_risk=RiskLevel.HIGH,
        total_blast_radius=3,
        summary="Modifying hash_password affects user registration and authentication endpoints.",
        upstream_callers=[],
        affected_routes=[],
        affected_tests=[],
        affected_tables=["users"],
        latency_seconds=0.08,
        impacted_symbols=[],
    )

    result = runner.invoke(app, ["impact", "hash_password", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["target_symbol"] == "hash_password"
    assert data["overall_risk"] in ("high", "HIGH")
    assert data["total_blast_radius"] == 3


@patch("codetracex.cli.git_why_cmd.ReasoningEngine")
def test_cli_git_why_json(mock_engine_cls):
    """Test `codetracex git-why --json` command."""
    mock_instance = MagicMock()
    mock_engine_cls.return_value = mock_instance

    mock_instance.temporal_reasoning.return_value = TemporalInsight(
        query="Why was Redis caching added?",
        answer="Redis caching was introduced in commit a1b2c3d to alleviate DB load on /products.",
        target_file="app/cache.py",
        target_line=15,
        relevant_commits=[],
        latency_seconds=0.15,
    )

    result = runner.invoke(app, ["git-why", "app/cache.py:15", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["query"] == "Why was Redis caching added?"
    assert "Redis caching was introduced" in data["answer"]


def test_cli_version():
    """Test `codetracex version` and `--version` flag."""
    res1 = runner.invoke(app, ["version"])
    assert res1.exit_code == 0
    assert "CodeTraceX" in res1.output

    res2 = runner.invoke(app, ["--version"])
    assert res2.exit_code == 0
    assert "CodeTraceX" in res2.output


def test_cli_theme_command():
    """Test `codetracex theme` command."""
    res = runner.invoke(app, ["theme"])
    assert res.exit_code == 0
    assert "Current Active Theme" in res.output
    assert "dracula" in res.output

    res_set = runner.invoke(app, ["theme", "dracula"])
    assert res_set.exit_code == 0
    assert "Theme updated to" in res_set.output

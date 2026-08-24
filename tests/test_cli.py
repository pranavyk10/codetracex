"""Unit tests for CodeTraceX CLI application."""

import pytest
from typer.testing import CliRunner
from codetracex.cli.main import app
from codetracex import __version__

runner = CliRunner()


def test_cli_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_cli_doctor():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "CodeTraceX System Doctor" in result.stdout
    assert "System Hardware & Runtime" in result.stdout


def test_cli_models():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "Available Model Catalog" in result.stdout

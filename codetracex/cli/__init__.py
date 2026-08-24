"""CLI package for CodeTraceX."""

def get_app():
    from codetracex.cli.main import app
    return app

__all__ = ["get_app"]

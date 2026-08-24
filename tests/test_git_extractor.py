"""
Tests for Git History, Blame & Churn Extractor.
"""

from pathlib import Path
import pytest
from codetracex.ingestion.git_extractor import GitHistoryExtractor
from codetracex.ingestion.schema import GitCommitInfo


def test_git_extractor_on_current_repo():
    root = Path(__file__).parent.parent
    extractor = GitHistoryExtractor(root)

    # In our local environment, this directory is a git repo
    if extractor.is_git_repo:
        commits = extractor.extract_commits(max_commits=10)
        assert isinstance(commits, list)
        if commits:
            first = commits[0]
            assert isinstance(first, GitCommitInfo)
            assert len(first.commit_sha) == 40
            assert len(first.short_sha) == 7
            assert first.author_name != ""

        # Test blame on README.md
        readme = root / "README.md"
        if readme.exists():
            blames = extractor.extract_blame("README.md")
            assert isinstance(blames, list)
            if blames:
                assert blames[0].line_number == 1
                assert blames[0].commit_sha != ""

        # Test churn
        churn = extractor.get_file_churn("README.md")
        assert isinstance(churn, dict)
        assert "commits_count" in churn
    else:
        # Fallback assertion if run in unversioned tarball
        assert extractor.extract_commits() == []

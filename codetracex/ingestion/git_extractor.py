"""
CodeTraceX - Git History, Blame & Churn Extractor
Extracts commit history, file diff summaries, churn metrics, and line-level blame.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from codetracex.core.logger import get_logger
from codetracex.ingestion.schema import GitBlameInfo, GitCommitInfo

logger = get_logger("codetracex.git_extractor")


class GitHistoryExtractor:
    """
    Extracts temporal version control data from local Git repositories.
    Uses GitPython with fallback handling for unversioned directories.
    """

    def __init__(self, repo_path: str | Path):
        self.repo_path = Path(repo_path).resolve()
        self._repo = None
        self._init_repo()

    def _init_repo(self):
        """Safely initialize GitPython Repo instance."""
        try:
            import git
            self._repo = git.Repo(self.repo_path, search_parent_directories=True)
        except Exception as e:
            logger.debug(f"Path '{self.repo_path}' is not a Git repository: {e}")
            self._repo = None

    @property
    def is_git_repo(self) -> bool:
        """Return True if path is within a valid git repository."""
        return self._repo is not None

    def extract_commits(
        self,
        max_commits: int = 100,
        branch: Optional[str] = None,
    ) -> List[GitCommitInfo]:
        """
        Extract recent commit history with file diffs and churn statistics.
        """
        if not self.is_git_repo:
            return []

        commits: List[GitCommitInfo] = []

        try:
            rev = branch or "HEAD"
            commit_iter = self._repo.iter_commits(rev, max_count=max_commits)

            for commit in commit_iter:
                files_changed = []
                insertions = 0
                deletions = 0
                diff_summary = []

                try:
                    stats = commit.stats
                    insertions = stats.total.get("insertions", 0)
                    deletions = stats.total.get("deletions", 0)
                    files_changed = list(stats.files.keys())

                    for file_name, file_stat in stats.files.items():
                        diff_summary.append({
                            "file": file_name,
                            "insertions": file_stat.get("insertions", 0),
                            "deletions": file_stat.get("deletions", 0),
                            "lines": file_stat.get("lines", 0),
                        })
                except Exception:
                    pass

                authored_dt = datetime.fromtimestamp(
                    commit.authored_date, tz=timezone.utc
                )

                commit_info = GitCommitInfo(
                    commit_sha=commit.hexsha,
                    short_sha=commit.hexsha[:7],
                    author_name=commit.author.name or "Unknown",
                    author_email=commit.author.email or "unknown@example.com",
                    authored_datetime=authored_dt,
                    message=commit.message.strip(),
                    files_changed=files_changed,
                    insertions=insertions,
                    deletions=deletions,
                    diff_summary=diff_summary,
                )
                commits.append(commit_info)

        except Exception as e:
            logger.warning(f"Failed extracting commits from {self.repo_path}: {e}")

        return commits

    def extract_blame(self, file_path: str) -> List[GitBlameInfo]:
        """
        Extract line-by-line blame metadata for a given file.
        """
        if not self.is_git_repo:
            return []

        blame_entries: List[GitBlameInfo] = []

        try:
            # Normalize relative path
            rel_path = file_path.replace("\\", "/")
            if os.path.isabs(rel_path):
                rel_path = os.path.relpath(rel_path, self._repo.working_tree_dir).replace("\\", "/")

            blame_data = self._repo.blame("HEAD", rel_path)
            line_idx = 1

            for commit, lines in blame_data:
                authored_dt = datetime.fromtimestamp(
                    commit.authored_date, tz=timezone.utc
                )
                for line in lines:
                    blame_entries.append(
                        GitBlameInfo(
                            file_path=rel_path,
                            line_number=line_idx,
                            commit_sha=commit.hexsha,
                            author_name=commit.author.name or "Unknown",
                            author_email=commit.author.email or "unknown@example.com",
                            authored_datetime=authored_dt,
                            line_content=line if isinstance(line, str) else str(line),
                        )
                    )
                    line_idx += 1

        except Exception as e:
            logger.debug(f"Git blame unavailable for {file_path}: {e}")

        return blame_entries

    def get_blame_for_line(
        self, file_path: str, line_number: int
    ) -> Optional[GitBlameInfo]:
        """Get blame info for a specific line number."""
        blames = self.extract_blame(file_path)
        for b in blames:
            if b.line_number == line_number:
                return b
        return None

    def get_file_churn(self, file_path: str) -> Dict[str, Any]:
        """
        Calculate total commits and churn metrics touching a specific file.
        """
        if not self.is_git_repo:
            return {"commits_count": 0, "churn_lines": 0, "last_modified": None}

        try:
            rel_path = file_path.replace("\\", "/")
            if os.path.isabs(rel_path):
                rel_path = os.path.relpath(rel_path, self._repo.working_tree_dir).replace("\\", "/")

            commits = list(self._repo.iter_commits(paths=rel_path))
            commits_count = len(commits)

            if not commits:
                return {"commits_count": 0, "churn_lines": 0, "last_modified": None}

            last_commit = commits[0]
            last_modified = datetime.fromtimestamp(
                last_commit.authored_date, tz=timezone.utc
            ).isoformat()

            return {
                "file_path": rel_path,
                "commits_count": commits_count,
                "last_modified": last_modified,
                "last_author": last_commit.author.name,
                "last_commit_sha": last_commit.hexsha[:7],
                "last_commit_msg": last_commit.message.strip().split("\n")[0],
            }

        except Exception as e:
            logger.debug(f"Failed getting file churn for {file_path}: {e}")
            return {"commits_count": 0, "churn_lines": 0, "last_modified": None}

"""
Editor integration module for CodeTraceX CLI.
Supports launching VS Code, Cursor, Neovim, Vim, Sublime Text, PyCharm, and system editors
with direct line number navigation.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from codetracex.core.logger import console, logger

# Supported editor command configurations
# Format: (binary_name, args_formatter_lambda)
SUPPORTED_EDITORS = {
    "code": {
        "name": "Visual Studio Code",
        "binaries": ["code", "code.cmd", "code.exe"],
        "cmd_format": lambda file, line: ["code", "-g", f"{file}:{line}" if line else file],
    },
    "cursor": {
        "name": "Cursor Editor",
        "binaries": ["cursor", "cursor.cmd", "cursor.exe"],
        "cmd_format": lambda file, line: ["cursor", "-g", f"{file}:{line}" if line else file],
    },
    "nvim": {
        "name": "Neovim",
        "binaries": ["nvim", "nvim.exe"],
        "cmd_format": lambda file, line: ["nvim", f"+{line}", file] if line else ["nvim", file],
    },
    "vim": {
        "name": "Vim",
        "binaries": ["vim", "vim.exe"],
        "cmd_format": lambda file, line: ["vim", f"+{line}", file] if line else ["vim", file],
    },
    "sublime": {
        "name": "Sublime Text",
        "binaries": ["subl", "subl.exe", "sublime_text.exe"],
        "cmd_format": lambda file, line: ["subl", f"{file}:{line}" if line else file],
    },
    "pycharm": {
        "name": "PyCharm",
        "binaries": ["pycharm", "pycharm64.exe", "pycharm.exe", "charm"],
        "cmd_format": lambda file, line: ["pycharm", "--line", str(line), file] if line else ["pycharm", file],
    },
    "idea": {
        "name": "IntelliJ IDEA",
        "binaries": ["idea", "idea64.exe", "idea.exe"],
        "cmd_format": lambda file, line: ["idea", "--line", str(line), file] if line else ["idea", file],
    },
}

_CONFIG_DIR = Path.home() / ".codetracex"
_PREFS_FILE = _CONFIG_DIR / "preferences.json"


def parse_file_target(target: str) -> Tuple[str, Optional[int]]:
    """
    Parse target string into (file_path, line_number).
    
    Examples:
        'app/services/auth.py:42' -> ('app/services/auth.py', 42)
        'app/services/auth.py#L42' -> ('app/services/auth.py', 42)
        'app/services/auth.py:42:10' -> ('app/services/auth.py', 42)
        'app/services/auth.py' -> ('app/services/auth.py', None)
    """
    target = target.strip()
    # Match #L42 or #42
    hash_match = re.search(r"#L?(\d+)$", target)
    if hash_match:
        file_path = target[:hash_match.start()]
        line_num = int(hash_match.group(1))
        return file_path, line_num

    # Match :line or :line:col
    colon_match = re.search(r":(\d+)(?::\d+)?$", target)
    if colon_match:
        file_path = target[:colon_match.start()]
        line_num = int(colon_match.group(1))
        return file_path, line_num

    return target, None


def detect_installed_editors() -> Dict[str, str]:
    """Scan the system PATH for available editors."""
    found = {}
    for key, spec in SUPPORTED_EDITORS.items():
        for b in spec["binaries"]:
            resolved = shutil.which(b)
            if resolved:
                found[key] = resolved
                break
    return found


def get_preferred_editor() -> Optional[str]:
    """
    Get user's configured editor or detect the best available default.
    Priority:
    1. Environment variable CODETRACEX_EDITOR
    2. Preferences file (~/.codetracex/preferences.json)
    3. Environment variable VISUAL or EDITOR
    4. Auto-detected (code -> cursor -> nvim -> vim -> subl -> etc.)
    """
    env_custom = os.environ.get("CODETRACEX_EDITOR")
    if env_custom:
        return env_custom.lower()

    if _PREFS_FILE.exists():
        try:
            import json
            data = json.loads(_PREFS_FILE.read_text(encoding="utf-8"))
            if "editor" in data:
                return data["editor"].lower()
        except Exception:
            pass

    env_editor = os.environ.get("VISUAL") or os.environ.get("EDITOR")
    if env_editor:
        base = Path(env_editor).stem.lower()
        for k in SUPPORTED_EDITORS:
            if k in base:
                return k

    installed = detect_installed_editors()
    # Preference order: code > cursor > nvim > vim > sublime > pycharm > idea
    for pref in ["code", "cursor", "nvim", "vim", "sublime", "pycharm", "idea"]:
        if pref in installed:
            return pref

    if installed:
        return next(iter(installed.keys()))

    return None


def set_preferred_editor(editor_name: str) -> bool:
    """Save preferred editor in ~/.codetracex/preferences.json."""
    editor_key = editor_name.strip().lower()
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    import json
    prefs = {}
    if _PREFS_FILE.exists():
        try:
            prefs = json.loads(_PREFS_FILE.read_text(encoding="utf-8"))
        except Exception:
            prefs = {}
    prefs["editor"] = editor_key
    _PREFS_FILE.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    return True


def open_in_editor(
    target: str,
    editor: Optional[str] = None,
    dry_run: bool = False,
) -> bool:
    """
    Open a file at a specific line in the configured or requested code editor.
    
    Args:
        target: File path with optional line number (e.g. 'app/main.py:42')
        editor: Explicit editor key (e.g. 'code', 'nvim', 'cursor')
        dry_run: If True, do not spawn process; return True if command resolved
    """
    file_path, line_num = parse_file_target(target)
    active_editor = (editor or get_preferred_editor() or "code").lower()

    if active_editor not in SUPPORTED_EDITORS:
        # Generic fallback
        cmd = [active_editor, file_path]
    else:
        spec = SUPPORTED_EDITORS[active_editor]
        cmd = spec["cmd_format"](file_path, line_num)

    if dry_run:
        return True

    try:
        # Check if editor binary exists
        bin_name = cmd[0]
        if not shutil.which(bin_name):
            # Try to resolve full binary path if possible
            installed = detect_installed_editors()
            if active_editor in installed:
                cmd[0] = installed[active_editor]
            else:
                console.print(f"[yellow]Editor binary '{bin_name}' not found on system PATH.[/yellow]")
                return False

        # Launch non-blocking background process for GUI editors, blocking for terminal editors
        is_terminal_editor = active_editor in ("nvim", "vim", "nano", "emacs")
        if is_terminal_editor:
            subprocess.run(cmd)
        else:
            if os.name == "nt":
                # Windows background process
                subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        logger.error(f"Failed to open editor: {e}")
        console.print(f"[red]Failed to open {target} in {active_editor}: {e}[/red]")
        return False

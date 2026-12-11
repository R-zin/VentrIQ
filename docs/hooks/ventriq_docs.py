"""MkDocs build hooks for the VentriQ documentation site.

1. Publishes ``reports/figures/*.png`` at ``assets/figures/`` so pages can show the
   pipeline's real output figures without committing a second copy of them.
2. Replaces ``<!-- cli-help: scripts/<name>.py -->`` markers with the live ``--help``
   output of that script, so the CLI reference can never drift from the code.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from mkdocs.structure.files import File, Files

ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "figures"
# Only whole-line markers, so examples inside inline code are left alone.
CLI_MARKER = re.compile(r"^<!--\s*cli-help:\s*(scripts/[\w\-]+\.py)\s*-->[ \t]*$", re.MULTILINE)


def on_files(files: Files, config, **kwargs) -> Files:
    for png in sorted(FIGURES_DIR.glob("*.png")):
        files.append(File.generated(config, f"assets/figures/{png.name}", abs_src_path=str(png)))
    return files


@lru_cache(maxsize=None)
def _script_help(script: str) -> str:
    result = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "COLUMNS": "100"},
    )
    if result.returncode != 0:
        raise RuntimeError(f"`{script} --help` failed:\n{result.stderr}")
    return result.stdout.rstrip()


def on_page_markdown(markdown: str, page, config, files, **kwargs) -> str:
    def _replace(match: re.Match) -> str:
        return f"```text\n{_script_help(match.group(1))}\n```"

    return CLI_MARKER.sub(_replace, markdown)

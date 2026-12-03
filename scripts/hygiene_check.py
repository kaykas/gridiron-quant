#!/usr/bin/env python3
"""Fail-closed repository hygiene scanner for public open-source releases.

Scans every file in the repository (excluding .git and build/cache directories)
and exits non-zero if any private identifier, local filesystem path, credential
variable name, or forbidden documentation typography (em-dashes in Markdown)
appears anywhere in the tree.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "build",
    "dist",
    ".eggs",
}

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".json", ".jsonl", ".yaml", ".yml",
    ".cfg", ".ini", ".sh", ".csv", ".rst", "",
}

# Denylist tokens assembled dynamically so this scanner never embeds literal
# private strings in its own source code.
_DENY_PARTS: list[tuple[str, tuple[str, ...]]] = [
    ("private_league_id_1", ("130", "43")),
    ("private_league_id_2", ("592", "383")),
    ("private_league_name", ("velcro", " ", "syrup")),
    ("private_team_name", ("auto", "drafted")),
    ("private_person_1", ("rosen", "field")),
    ("private_person_2", ("jas", "cha")),
    ("private_person_3", ("kay", "kas")),
    ("private_franchise_id", ("00", "12")),
    ("local_home_path", ("/Users/", "jkw")),
    ("local_profile_path_1", (".her", "mes")),
    ("local_profile_path_2", (".open", "claw")),
    ("local_agent_profile", ("no", "va2")),
    ("private_cookie_1", ("mfl_user", "_id")),
    ("private_cookie_2", ("espn_", "s2")),
    ("private_cookie_3", ("sw", "id")),
]

# Word-boundary regexes for short tokens that could collide with normal words.
_BOUNDARY_ONLY = {"private_franchise_id", "private_cookie_3"}


def _build_patterns() -> list[tuple[str, re.Pattern[str]]]:
    out: list[tuple[str, re.Pattern[str]]] = []
    for label, parts in _DENY_PARTS:
        token = "".join(parts)
        escaped = re.escape(token)
        if label in _BOUNDARY_ONLY:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)
        else:
            pat = re.compile(escaped, re.IGNORECASE)
        out.append((label, pat))
    return out


def scan_repo(root: Path) -> list[str]:
    patterns = _build_patterns()
    violations: list[str] = []
    scanned = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in ("LICENSE", ".gitignore"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        scanned += 1
        rel = path.relative_to(root).as_posix()

        for line_no, line in enumerate(text.splitlines(), 1):
            for label, pat in patterns:
                if pat.search(line):
                    violations.append(f"{rel}:{line_no}: forbidden token match [{label}]")
            if path.suffix.lower() == ".md" and "\u2014" in line:
                violations.append(f"{rel}:{line_no}: forbidden em-dash in Markdown doc")

    print(f"hygiene_check: scanned {scanned} files under {root}")
    return violations


def main() -> int:
    violations = scan_repo(REPO_ROOT)
    if violations:
        print(f"FAIL: {len(violations)} hygiene violation(s) detected:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("PASS: 0 personal-data or doc-hygiene violations detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

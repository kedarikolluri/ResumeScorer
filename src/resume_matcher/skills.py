"""Skills taxonomy loading and alias-aware boundary-safe matching."""

from __future__ import annotations

import json
import re
from pathlib import Path

DEFAULT_SKILLS_PATH = Path(__file__).parent / "data" / "skills.json"

_BOUNDARY_PREFIX = r"(?<![A-Za-z0-9_+#.])"
_BOUNDARY_SUFFIX = r"(?![A-Za-z0-9_+#])"


def load_skills(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load and validate a canonical skill-to-aliases JSON taxonomy."""
    skills_path = DEFAULT_SKILLS_PATH if path is None else Path(path)
    if not skills_path.exists():
        raise FileNotFoundError(f"Skills taxonomy file not found: {skills_path}")

    try:
        raw = skills_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in skills taxonomy file {skills_path}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Skills taxonomy in {skills_path} must be a JSON object mapping skill names to alias lists."
        )

    validated: dict[str, list[str]] = {}
    for canonical, aliases in data.items():
        if not isinstance(canonical, str) or not canonical.strip():
            raise ValueError(
                f"Skills taxonomy keys must be non-empty strings, got: {canonical!r}"
            )
        if not isinstance(aliases, list):
            raise ValueError(
                f"Aliases for skill {canonical!r} must be a list of non-empty strings, got: {type(aliases).__name__}"
            )
        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(
                    f"Aliases for skill {canonical!r} must be non-empty strings, got: {alias!r}"
                )
        validated[canonical] = list(aliases)

    return validated


def _compile_skill_patterns(
    skills_map: dict[str, list[str]],
) -> dict[str, re.Pattern[str]]:
    """Compile case-insensitive, boundary-aware regex patterns per canonical skill."""
    patterns: dict[str, re.Pattern[str]] = {}
    for canonical, aliases in skills_map.items():
        terms = sorted({canonical, *aliases}, key=len, reverse=True)
        alternation = "|".join(re.escape(term) for term in terms)
        pattern = f"{_BOUNDARY_PREFIX}(?:{alternation}){_BOUNDARY_SUFFIX}"
        patterns[canonical] = re.compile(pattern, re.IGNORECASE)
    return patterns


def extract_skills_from_lines(
    lines: list[str], skills_map: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Match skills across lines, returning verbatim deduplicated supporting lines.

    Each canonical skill maps to the unique verbatim lines from ``lines`` that
    matched it, preserving first-seen order. Skills with no matches are omitted.
    """
    patterns = _compile_skill_patterns(skills_map)
    matches: dict[str, list[str]] = {}

    for canonical, pattern in patterns.items():
        seen: set[str] = set()
        supporting_lines: list[str] = []
        for line in lines:
            if line in seen:
                continue
            if pattern.search(line):
                seen.add(line)
                supporting_lines.append(line)
        if supporting_lines:
            matches[canonical] = supporting_lines

    return matches


def extract_skills_from_text(text: str, skills_map: dict[str, list[str]]) -> set[str]:
    """Return the set of canonical skill names matched anywhere in ``text``."""
    patterns = _compile_skill_patterns(skills_map)
    return {
        canonical
        for canonical, pattern in patterns.items()
        if pattern.search(text)
    }

"""profile.md builder -- onboarding questionnaire -> four-dimension developer
profile (CAP-02 / D-08).

YAML frontmatter (dev_id, updated_at) is emitted via `yaml.safe_dump` --
the zero-dependency fallback for frontmatter that 01-RESEARCH.md
recommends in place of the SUS-flagged `python-frontmatter` package.
PyYAML is already installed (pulled in transitively by transformers/torch),
so no new dependency is introduced.
"""

from __future__ import annotations

from datetime import datetime, timezone

import yaml

DIMENSIONS = ["decision_making", "tech_tooling", "domains", "communication"]

_SECTION_TITLES = {
    "decision_making": "Decision-making style",
    "tech_tooling": "Tech & tooling preferences",
    "domains": "Domains of expertise",
    "communication": "Communication style",
}

_PLACEHOLDER = "Not yet answered."


def build_profile_markdown(dev_id: str, answers: dict | None) -> str:
    """Build profile.md: YAML frontmatter (dev_id, updated_at) + the four
    D-08 dimension sections, in DIMENSIONS order.

    `answers` maps a dimension key (see DIMENSIONS) to a free-text answer.
    A missing or blank dimension renders as a placeholder rather than being
    silently omitted, so the document always has all four headings (D-08).
    """
    frontmatter = {
        "dev_id": dev_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    lines = ["---", yaml.safe_dump(frontmatter, sort_keys=False).strip(), "---", ""]

    answers = answers or {}
    for dim in DIMENSIONS:
        value = answers.get(dim) or _PLACEHOLDER
        lines.append(f"## {_SECTION_TITLES[dim]}")
        lines.append("")
        lines.append(str(value))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"

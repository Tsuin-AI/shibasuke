"""Anthropic Agent Skills SKILL.md frontmatter validation (CAP-05 / D-12).

Exact rules per 01-RESEARCH.md's Code Example (agentskills.io/specification
+ Anthropic's "Equipping agents for the real world with Agent Skills",
verified 2026-07-09): `name` must be lowercase letters/numbers/hyphens only
(no leading/trailing hyphen), <=64 chars, and match its parent folder name
exactly; `description` <=1024 chars. This is the single shared validator
(01-RESEARCH's "Don't Hand-Roll" table) so the save endpoint doesn't diverge
from ad hoc checks scattered elsewhere.
"""

from __future__ import annotations

import re

_NAME_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def validate_skill_frontmatter(name: str, description: str, folder_name: str) -> list[str]:
    errors: list[str] = []
    if not re.fullmatch(_NAME_RE, name):
        errors.append("name must be lowercase letters/numbers/hyphens only, no leading/trailing hyphen")
    if len(name) > 64:
        errors.append("name must be <= 64 characters")
    if name != folder_name:
        errors.append("name must exactly match the skill's parent folder name")
    if len(description) > 1024:
        errors.append("description must be <= 1024 characters")
    return errors

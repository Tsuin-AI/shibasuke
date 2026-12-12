"""Tests for capture/profile.py -- build_profile_markdown (pure function, no
model needed). CAP-02 / D-08: YAML frontmatter (dev_id, updated_at) followed
by the four H2 dimension sections."""

from __future__ import annotations

import yaml

from capture.profile import DIMENSIONS, build_profile_markdown


def test_frontmatter_has_dev_id_and_updated_at():
    md = build_profile_markdown("dev@example.com", {})
    assert md.startswith("---")
    frontmatter_block = md.split("---")[1]
    parsed = yaml.safe_load(frontmatter_block)
    assert parsed["dev_id"] == "dev@example.com"
    assert "updated_at" in parsed


def test_all_four_dimension_headings_and_answers_present():
    answers = {
        "decision_making": "data-driven",
        "tech_tooling": "python",
        "domains": "ml",
        "communication": "concise",
    }
    md = build_profile_markdown("dev@example.com", answers)
    assert "Decision-making style" in md
    assert "Tech & tooling preferences" in md
    assert "Domains of expertise" in md
    assert "Communication style" in md
    for dim in DIMENSIONS:
        assert answers[dim] in md


def test_missing_dimension_renders_placeholder_not_blank():
    md = build_profile_markdown("dev@example.com", {"decision_making": "data-driven"})
    assert "Not yet answered." in md

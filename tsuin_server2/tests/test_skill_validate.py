"""Tests for capture/skill_validate.py -- validate_skill_frontmatter (CAP-05
/ D-12). Exact rules per 01-RESEARCH.md's Code Example: lowercase-hyphen
name matching its parent folder, <=64 chars; description <=1024 chars."""

from __future__ import annotations

from capture.skill_validate import validate_skill_frontmatter


def test_valid_name_matching_folder_returns_no_errors():
    assert validate_skill_frontmatter("deploy-checklist", "Steps for deploying.", "deploy-checklist") == []


def test_uppercase_or_spaces_in_name_is_rejected():
    errors = validate_skill_frontmatter("Deploy Checklist", "ok", "Deploy Checklist")
    assert errors


def test_name_over_64_chars_is_rejected():
    long_name = "x" * 65
    errors = validate_skill_frontmatter(long_name, "ok", long_name)
    assert errors


def test_name_not_matching_folder_is_rejected():
    errors = validate_skill_frontmatter("deploy-checklist", "ok", "other-folder")
    assert errors


def test_description_over_1024_chars_is_rejected():
    errors = validate_skill_frontmatter("a", "y" * 2000, "a")
    assert errors

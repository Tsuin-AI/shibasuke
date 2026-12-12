"""Tests for twin.fastweights.query.build_query -- the CW-02 diff-only
retrieval query builder."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from twin.fastweights.query import _MAX_QUERY_CHARS, _MAX_SYMBOLS, build_query

_REALISTIC_DIFF = """\
diff --git a/src/main/java/org/demo-sim/DemoRepoSerializer.java b/src/main/java/org/demo-sim/DemoRepoSerializer.java
index 1234567..89abcde 100644
--- a/src/main/java/org/demo-sim/DemoRepoSerializer.java
+++ b/src/main/java/org/demo-sim/DemoRepoSerializer.java
@@ -135,6 +135,12 @@ public class DemoRepoSerializer {
     private void writeHeader() {
-        // old code
+        // new code
     }
+
+    private void writeFooter() {
+    }
diff --git a/src/main/java/org/demo-sim/GeneticController.java b/src/main/java/org/demo-sim/GeneticController.java
index abcdef0..0fedcba 100644
--- a/src/main/java/org/demo-sim/GeneticController.java
+++ b/src/main/java/org/demo-sim/GeneticController.java
@@ -118,15 +117,15 @@ public void step() {
-        int x = 1;
+        int x = 2;
@@ -200,3 +200,3 @@
-        return;
+        return null;
"""

_PATHS_ONLY_DIFF = """\
diff --git a/README.md b/README.md
index 1111111..2222222 100644
--- a/README.md
+++ b/README.md
@@ -1,3 +1,3 @@
-old
+new
"""


def test_build_query_on_realistic_diff_returns_paths_and_symbols():
    query = build_query(_REALISTIC_DIFF)
    assert "src/main/java/org/demo-sim/DemoRepoSerializer.java" in query
    assert "src/main/java/org/demo-sim/GeneticController.java" in query
    assert "public class DemoRepoSerializer {" in query
    assert "public void step() {" in query


def test_hunk_context_capped_at_ten_non_empty_entries():
    lines = ["diff --git a/A.java b/A.java", "index 0..1 100644", "--- a/A.java", "+++ b/A.java"]
    for i in range(15):
        lines.append(f"@@ -{i},1 +{i},1 @@ context_{i}")
        lines.append("-old")
        lines.append("+new")
    diff = "\n".join(lines) + "\n"
    query = build_query(diff)
    included = sum(1 for i in range(15) if f"context_{i}" in query)
    assert included == _MAX_SYMBOLS == 10


def test_total_query_capped_at_max_chars():
    oversized = build_query(_REALISTIC_DIFF * 500)
    assert len(oversized) <= _MAX_QUERY_CHARS


def test_diff_with_no_hunk_context_yields_nonempty_paths_only_query():
    query = build_query(_PATHS_ONLY_DIFF)
    assert query != ""
    assert "README.md" in query


def test_empty_string_returns_empty_string():
    assert build_query("") == ""


def test_none_returns_empty_string():
    assert build_query(None) == ""


def test_duplicate_changed_paths_deduplicated_first_seen_order():
    diff = (
        "diff --git a/A.java b/A.java\n"
        "index 0..1 100644\n"
        "--- a/A.java\n+++ a/A.java\n"
        "@@ -1,1 +1,1 @@ public class A {\n-x\n+y\n"
        "diff --git a/A.java b/A.java\n"
        "index 1..2 100644\n"
        "--- a/A.java\n+++ a/A.java\n"
        "@@ -5,1 +5,1 @@ public void foo() {\n-x\n+y\n"
    )
    query = build_query(diff)
    assert query.count("A.java") == 1


def test_query_never_contains_diff_noise():
    query = build_query(_REALISTIC_DIFF)
    assert "@@" not in query
    assert "diff --git" not in query
    assert "index " not in query
    for line in query.split():
        assert not line.startswith("+")
        assert not line.startswith("-")


def test_build_query_is_a_pure_function():
    assert build_query(_REALISTIC_DIFF) == build_query(_REALISTIC_DIFF)


def test_anti_leak_no_commit_message_token_survives_into_query():
    """The commit message is ground truth and must never reach the query
    -- construct a diff plus a distinctive message sharing no token with
    the diff, and assert no message token appears in the built query."""
    distinctive_tokens = ["zzflibbertigibbet", "quixotically9182", "purpleaardvark"]
    commit_message = " ".join(distinctive_tokens)
    query = build_query(_REALISTIC_DIFF)
    for token in commit_message.split():
        assert token not in query


def test_build_query_signature_accepts_only_diff_text():
    import inspect

    sig = inspect.signature(build_query)
    assert list(sig.parameters) == ["diff_text"]


def test_importing_query_module_pulls_no_torch_or_sentence_transformers():
    """Mirrors tests/test_fastweights_facade.py's own subprocess-isolated
    import check. Deliberately does NOT assert numpy's absence: the
    parent package `twin/fastweights/__init__.py` already imports numpy
    unconditionally at its own top level (its documented FW-07 contract
    permits numpy as "already a light, declared dependency", excluding
    only torch/sentence_transformers/the concrete embedder+form modules)
    -- so `import twin.fastweights.query` necessarily pulls numpy in via
    the package `__init__`, regardless of this module's own contents.
    query.py's OWN stdlib-only-ness (no numpy/torch import of its own) is
    verified separately by the `grep -cE '^(import|from) '` acceptance
    check, not by sys.modules inspection at the package level."""
    script = (
        "import sys\n"
        "import twin.fastweights.query as q\n"
        "assert 'torch' not in sys.modules, 'torch leaked'\n"
        "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers leaked'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert result.returncode == 0, (
        f"subprocess import check failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "OK" in result.stdout

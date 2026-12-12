"""build_query -- the CW-02 retrieval query builder for CodeWeights.

Builds the text Path A retrieves against from a commit's DIFF ALONE --
never the commit message, never conversational history, never the
harness's own question-query variable. The commit message is the
ground-truth intent the CodeWeights A/B experiment scores against;
admitting it here, even indirectly, would leak the answer into the
retrieval input and invalidate every arm's measurement (06-CONTEXT.md's
HARD INDEPENDENCE rule; 06-RESEARCH.md Pitfall 5).

`_DIFF_HEADER_RE` is a module-local copy of the diff-header regex from
`training/build_commit_corpus.py` (same pattern, same `re.MULTILINE`
flag) -- reused per this codebase's stated "no private cross-module
import" convention (`build_commit_corpus.py`'s own docstring states it),
not imported.

Stdlib-only (`re`) to honor `twin.fastweights`'s import-light contract
(FW-07): this module must never pull numpy, torch, or an embedder into
`sys.modules` just by being imported.
"""

import re

# Reused verbatim (pattern + flag) from training/build_commit_corpus.py's
# _DIFF_HEADER_RE -- a private, module-local copy per this codebase's
# no-private-cross-module-import convention.
_DIFF_HEADER_RE = re.compile(r"^diff --git a/(?:.+?) b/(.+)$", re.MULTILINE)

# Matches a unified-diff hunk header and captures its trailing context
# (git's built-in "funcname" heuristic, which surfaces the enclosing
# Java class/method signature for most hunks in demo-repo's real history --
# live-verified in 06-RESEARCH.md, zero .gitattributes configuration
# needed). Anchored: leading @@ marker, the line-range payload, the
# closing @@ marker, one optional space/tab, then the rest of the line.
_HUNK_CONTEXT_RE = re.compile(r"^@@[^@]*@@[ \t]?(.*)$", re.MULTILINE)

# Matches the sentence-transformer embedder's own _MAX_INPUT_CHARS input
# ceiling (twin/fastweights/embedders/sentence_transformer.py) so a query
# this builder returns is never silently truncated a SECOND time, later,
# by the embedder itself.
_MAX_QUERY_CHARS = 2000

# Caps how many hunk-header symbol strings are folded into the query, so
# one large diff can't spend the whole character budget repeating hunk
# context instead of leaving room for changed-file paths.
_MAX_SYMBOLS = 10


def build_query(diff_text: str) -> str:
    """Build a deterministic retrieval query from a unified diff alone.

    Returns every changed (post-change) file path, deduplicated in
    first-seen order, followed by up to `_MAX_SYMBOLS` non-empty hunk-
    header context strings, joined with single spaces and capped at
    `_MAX_QUERY_CHARS` characters.

    A diff with no changed-file headers or no recoverable hunk-header
    symbols still yields a usable (possibly paths-only) query -- never an
    exception. A falsy `diff_text` (None or "") returns "" immediately.
    """
    if not diff_text:
        return ""

    seen: set[str] = set()
    paths: list[str] = []
    for path in _DIFF_HEADER_RE.findall(diff_text):
        if path not in seen:
            seen.add(path)
            paths.append(path)

    symbols = [m.strip() for m in _HUNK_CONTEXT_RE.findall(diff_text) if m.strip()]
    symbols = symbols[:_MAX_SYMBOLS]

    return " ".join(paths + symbols)[:_MAX_QUERY_CHARS]

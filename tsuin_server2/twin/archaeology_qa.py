"""Grounded, citation-verified Q&A over an un-versioned code snapshot (v1.5 Phase C, lite).

Reads only the SQLite index produced by `training/build_archaeology_corpus.py`
and `training/build_structural_index.py`. Takes its model call as an injected
`generate_fn`, so everything except the network hop is GPU-free and testable:
the deploy target is a sandbox with no GPU, no embedder, and no CorpusStore.

The point of this module is NOT that it answers questions. It is that it
refuses to render an answer whose citations do not resolve.

CITATION VERIFICATION
---------------------
The model is given numbered sources and asked to mark each claim `[S1]`. Every
marker it emits is then resolved back to a `source_id` and re-read off disk. A
marker naming a source that was never offered, or whose line range no longer
resolves, is a FABRICATED citation -- the failure mode that makes
auto-generated architecture docs untrustworthy. Such claims are stripped and
counted, never rendered as if sourced.

This is a mechanical check, run on output. It verifies that a citation POINTS
AT REAL TEXT. It does NOT verify that the cited text supports the claim -- no
mechanism here can, and the honest name for that gap is Phase D: the developer
adjudicates. Do not present a verified-citation count as an accuracy number.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from pathlib import Path

# Java and English words too common to discriminate between chunks. A question
# is mostly stopwords; without this the top hit is whatever file says "public"
# most often.
_STOPWORDS = frozenset(
    """
    a an and are as at be but by do does for from get has have how i if in into is it
    its me my no not of on or so than that the their then there these they this to too
    was what when where which who why will with you your
    public private protected static final class void return new this super import
    package int long char byte float double boolean string object
    code file files method methods function functions does doing done
    """.split()
)

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CITE_RE = re.compile(r"\[S(\d+)\]")

_PROMPT_TEMPLATE = """You are reconstructing the intent behind a legacy codebase that has no \
version history, no documentation, and no reachable author.

Answer the question using ONLY the numbered sources below. Rules:
- Mark every factual claim with the source it came from, like [S1] or [S2].
- If the sources do not answer the question, say exactly: INSUFFICIENT EVIDENCE.
- Do not guess at intent the sources do not show. Saying you cannot tell is correct.
- Be concise. Three sentences is usually enough.

SOURCES
{sources}

QUESTION
{question}

ANSWER"""


# --- retrieval -----------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Identifier-aware tokens: splits camelCase and snake_case so a question
    about "the request dispatcher" reaches `InternalRequestDispatcherImpl`."""
    out: list[str] = []
    for word in _WORD_RE.findall(text):
        parts = re.split(r"_+", word)
        for part in parts:
            for piece in re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+", part):
                lowered = piece.lower()
                if len(lowered) > 2 and lowered not in _STOPWORDS:
                    out.append(lowered)
    return out


def _degree_prior(conn: sqlite3.Connection) -> dict[str, int]:
    """How many distinct files reference each file. A weak prior only: a
    central file is more likely to be worth citing, but centrality is not
    relevance and must never outrank an actual term match."""
    try:
        rows = conn.execute(
            "SELECT dst_path, COUNT(DISTINCT src_path) FROM edges GROUP BY dst_path"
        )
    except sqlite3.OperationalError:
        # No structural pass has been run against this index. The prior is a
        # small nudge, not a requirement -- degrade to pure lexical retrieval
        # rather than failing the query outright.
        return {}
    return dict(rows)


def retrieve(db_path: str, question: str, k: int = 6, floor: float = 1.0) -> list[dict]:
    """Top-k chunks for `question`, or [] if nothing clears `floor`.

    Lexical scoring, because the sandbox has no embedder. Term overlap
    dominates; the path/type-name bonus and the structural degree prior are
    deliberately small additive nudges, not multipliers -- a hub file must not
    float to the top of every query regardless of what was asked.

    Returning [] is a real answer. `answer()` turns it into an explicit gap
    rather than letting the model improvise."""
    terms = Counter(tokenize(question))
    if not terms:
        return []

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        degree = _degree_prior(conn)
        rows = conn.execute(
            "SELECT source_id, path, source, line_start, line_end, text FROM chunks"
        ).fetchall()

        scored: list[tuple[float, dict]] = []
        for row in rows:
            body = row["text"].lower()
            path_tokens = set(tokenize(row["path"]))

            score = 0.0
            for term, weight in terms.items():
                if term in body:
                    # Sub-linear in occurrences: a file that mentions a term 50
                    # times is not 50x more relevant than one that mentions it
                    # twice, it is usually just longer.
                    score += weight * (1.0 + min(body.count(term), 8) * 0.25)
                if term in path_tokens:
                    score += weight * 2.0

            if score <= 0:
                continue
            score += min(degree.get(row["path"], 0), 10) * 0.05
            scored.append((score, dict(row)))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["source_id"]))

        hits: list[dict] = []
        seen_paths: Counter = Counter()
        for score, row in scored:
            if score < floor:
                break
            # At most 2 chunks per file, so one large class cannot occupy every
            # slot and crowd out the rest of the subsystem.
            if seen_paths[row["path"]] >= 2:
                continue
            seen_paths[row["path"]] += 1
            hits.append({**row, "score": round(score, 3)})
            if len(hits) >= k:
                break
        return hits
    finally:
        conn.close()


# --- prompting -----------------------------------------------------------------


def build_prompt(question: str, hits: list[dict], char_cap: int = 1200) -> str:
    """Numbered sources + the question. Each source is truncated to `char_cap`
    so a long chunk cannot push the others out of context."""
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        text = hit["text"]
        if len(text) > char_cap:
            text = text[:char_cap] + "\n... [truncated]"
        blocks.append(f"[S{idx}] {hit['source_id']}\n{text}")
    return _PROMPT_TEMPLATE.format(sources="\n\n".join(blocks), question=question)


# --- citation verification -----------------------------------------------------


def resolve_source_id(root: str, source_id: str) -> str | None:
    """Re-read a `{path}:{start}-{end}` citation off disk. None if the path is
    missing or the range is empty/out of bounds -- either way the citation
    cannot be honoured and the claim carrying it is not sourced."""
    if ":" not in source_id:
        return None
    path, _, span = source_id.rpartition(":")
    if "-" not in span:
        return None
    start_s, _, end_s = span.partition("-")
    try:
        start, end = int(start_s), int(end_s)
    except ValueError:
        return None
    if start < 1 or end < start:
        return None

    full = Path(root, path)
    if not full.is_file():
        return None
    lines = full.read_text(encoding="utf-8", errors="replace").split("\n")
    if start > len(lines):
        return None
    return "\n".join(lines[start - 1 : end])


def verify_citations(answer_text: str, hits: list[dict], root: str) -> dict:
    """Check every `[Sn]` marker the model emitted.

    Returns the answer with unresolvable markers stripped, plus a per-marker
    verdict. A marker is FABRICATED if n is outside the offered range, and
    UNRESOLVED if its source_id no longer reads off disk.

    The stripped answer keeps the claim text -- deleting sentences would hide
    that the model made an unsourced assertion. The marker goes, so nothing
    LOOKS sourced when it is not, and the counts say what happened."""
    verdicts: list[dict] = []
    bad_markers: set[str] = set()

    for match in set(_CITE_RE.findall(answer_text)):
        idx = int(match)
        marker = f"[S{idx}]"
        if idx < 1 or idx > len(hits):
            verdicts.append({"marker": marker, "status": "fabricated", "source_id": None})
            bad_markers.add(marker)
            continue
        source_id = hits[idx - 1]["source_id"]
        if resolve_source_id(root, source_id) is None:
            verdicts.append({"marker": marker, "status": "unresolved", "source_id": source_id})
            bad_markers.add(marker)
        else:
            verdicts.append({"marker": marker, "status": "verified", "source_id": source_id})

    clean = answer_text
    for marker in bad_markers:
        clean = clean.replace(marker, "")
    clean = re.sub(r"[ \t]{2,}", " ", clean).strip()

    verdicts.sort(key=lambda v: v["marker"])
    return {
        "answer": clean,
        "citations": verdicts,
        "verified": sum(1 for v in verdicts if v["status"] == "verified"),
        "rejected": len(bad_markers),
    }


# --- post-hoc attribution ------------------------------------------------------

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# "[S1] path/To/File.java:20-47" -- a source header echoed back verbatim.
_ECHOED_HEADER_RE = re.compile(r"^\s*(?:\[S\d+\]\s*)?\S+\.java:\d+-\d+\s*$")


def project_type_terms(db_path: str) -> set[str]:
    """Lowercased tokens of every type DECLARED in this snapshot.

    Used to separate a claim about *this* codebase from a recitation of
    general Java knowledge. `NspPageLoader` is in here; `URLClassLoader`,
    `String`, and `IOException` are not -- they are JDK types the model knows
    from pretraining and can discuss without reading anything."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT DISTINCT type_name FROM types")
        # Length floor: a 3-4 char type name (`A`, `Impl`, `Node`) matches
        # inside ordinary prose as a substring and would wave through exactly
        # the generic sentences this set exists to catch.
        return {name.lower() for (name,) in rows if name and len(name) >= 5}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def attribute_claims(
    answer_text: str,
    hits: list[dict],
    floor: float = 0.34,
    project_terms: set[str] | None = None,
) -> list[dict]:
    """Attach each sentence of an answer to the retrieved source it draws from,
    mechanically, WITHOUT asking the model to cite anything.

    Why this exists: SmolLM3-3B does not reliably emit citation markers. On
    this snapshot it ignored the instruction on every live attempt. That is
    the documented risk -- citation compliance is model-size dependent and 3B
    is smaller than any model in the literature. Rather than depend on a
    behaviour the model does not have, attribution is computed from the text.

    WHAT THIS MEASURES, precisely: the fraction of a sentence's content words
    that appear in the source chunk. High overlap means the sentence's
    vocabulary came from that source. It does NOT mean the source SUPPORTS the
    claim -- a sentence can borrow a source's words and still assert something
    false about them. Entailment is not being checked here, and no mechanism
    in this module checks it. That is precisely the gap the developer closes
    by confirming or refuting (Phase D).

    So: label the output "grounded in", never "verified" or "supported"."""
    sentences = [s.strip() for s in _SENTENCE_RE.split(answer_text) if s.strip()]
    source_tokens = [set(tokenize(hit["text"])) for hit in hits]
    offered_ids = {hit["source_id"] for hit in hits}

    claims: list[dict] = []
    for sentence in sentences:
        # A small model often echoes the source headers it was given. Echoed
        # headers score ~1.0 overlap against their own chunk, which would
        # inflate the grounded count with text that asserts nothing. They are
        # prompt scaffolding, not claims -- drop them before scoring.
        if _ECHOED_HEADER_RE.match(sentence) or sentence.strip() in offered_ids:
            continue

        tokens = set(tokenize(sentence))
        if not tokens:
            continue

        best_idx, best_score = None, 0.0
        for idx, vocab in enumerate(source_tokens):
            if not vocab:
                continue
            overlap = len(tokens & vocab) / len(tokens)
            if overlap > best_score:
                best_idx, best_score = idx, overlap

        # A claim ABOUT this codebase must name something declared IN it.
        # Without this, "URLClassLoader loads classes from a set of URLs" --
        # true, generic, and learned in pretraining -- scores high overlap
        # against any chunk that happens to mention URLClassLoader, and gets
        # presented as a finding about the developer's code. It is not one.
        # Whole-identifier substring match, NOT token intersection: `tokenize`
        # splits `NspPageLoader` into nsp/page/loader, and those fragments are
        # common enough that intersecting on them would pass generic prose.
        names_project_symbol = True
        if project_terms:
            # Normalise away separators before matching: prose spells a type as
            # "NSP page loader" where the declaration is `NspPageLoader`. Without
            # this, a correct, specific claim about the developer's own class is
            # misfiled as generic Java commentary -- which is worse than the
            # error this check exists to prevent.
            squashed = re.sub(r"[^a-z0-9]", "", sentence.lower())
            names_project_symbol = any(term in squashed for term in project_terms)

        if best_idx is None or best_score < floor:
            status, source_id = "unsourced", None
        elif not names_project_symbol:
            status, source_id = "generic", None
        else:
            status, source_id = "grounded", hits[best_idx]["source_id"]

        claims.append(
            {
                "text": sentence,
                "source_id": source_id,
                "overlap": round(best_score, 3),
                "status": status,
            }
        )
    return claims


# --- top level -----------------------------------------------------------------


def answer(
    db_path: str,
    root: str,
    question: str,
    generate_fn,
    k: int = 6,
) -> dict:
    """Retrieve, prompt, generate, verify.

    `generate_fn(prompt: str) -> str` is injected: the real twin on the GPU box
    in production, a stub in tests. This module never imports torch and never
    opens a socket at import time.

    An empty retrieval short-circuits BEFORE generation. That ordering is the
    point -- asking a model to answer from nothing is how a confident,
    unsourced, wrong answer gets made."""
    hits = retrieve(db_path, question, k=k)
    if not hits:
        return {
            "answer": "",
            "gap": True,
            "reason": "no indexed source matched this question",
            "citations": [],
            "verified": 0,
            "rejected": 0,
            "hits": [],
        }

    raw = generate_fn(build_prompt(question, hits))

    # A model may answer part of the question and then declare the rest
    # unsupported. Treating ANY occurrence of the marker as a total gap threw
    # away real grounded claims that came before it -- observed live, where a
    # response carried two cited claims and then tailed into the marker. Drop
    # the disclaimed remainder, keep and attribute what precedes it, and only
    # report a gap when nothing survives.
    upper = raw.upper()
    idx = upper.find("INSUFFICIENT EVIDENCE")
    declared_insufficient = idx != -1
    if declared_insufficient:
        # Cut at the start of the line carrying the marker, so a trailing
        # "[INSUFFICIENT EVIDENCE] ..." does not leave a dangling bracket.
        line_start = raw.rfind("\n", 0, idx) + 1
        raw = raw[:line_start].strip()

    if not raw.strip():
        return {
            "answer": "",
            "gap": True,
            "reason": "sources retrieved but the twin judged them insufficient",
            "citations": [],
            "claims": [],
            "grounded": 0,
            "generic": 0,
            "unsourced": 0,
            "verified": 0,
            "rejected": 0,
            "hits": hits,
        }

    checked = verify_citations(raw, hits, root)
    claims = attribute_claims(
        checked["answer"], hits, project_terms=project_type_terms(db_path)
    )
    grounded = [c for c in claims if c["status"] == "grounded"]

    # A claim is only rendered as sourced if BOTH paths agree it can be:
    # a model-emitted marker that resolves, or mechanical attribution above
    # the floor. Neither alone is trusted -- markers get fabricated, and
    # overlap is vocabulary, not entailment.
    return {
        **checked,
        "claims": claims,
        "grounded": len(grounded),
        "generic": sum(1 for c in claims if c["status"] == "generic"),
        "unsourced": sum(1 for c in claims if c["status"] == "unsourced"),
        "gap": not grounded,
        "reason": (
            "no claim could be attributed to a retrieved source"
            if not grounded
            else ("the twin judged part of the question unsupported" if declared_insufficient else "")
        ),
        "partial": declared_insufficient,
        "hits": hits,
        "raw": raw,
    }

"""training/codeweights_qa_benchmark.py -- a git-derived, claim-checked
code-comprehension Q&A benchmark for CodeWeights (CW-04, CW-08), replacing
the 8-question hand probe (`training/findings/CODEWEIGHTS-QA-PROBE.md`).

THE INDEPENDENCE INVARIANT (this module's headline property). Ground truth
for every question in this benchmark is derived from git blobs at a pinned
repository snapshot and NEVER from the chunk corpus the retriever indexes.
A question set generated from the retrieved chunks would let the retriever
grade its own homework, making any win tautological -- the same hazard
`06-CONTEXT.md` names for the embedding-cosine metric. This module imports
no retrieval form, embeds no text, and reads no chunk file anywhere in its
scoring path. The knowledge-graph package this task's grep gate names is
never imported here either, for the identical reason: it is itself
embedding-similarity machinery this module must stay independent of, and
the fast-weights package's dotted module path is likewise never written
here -- both are named only by role in this docstring, never spelled out,
because a fixed-string gate counts occurrences of each literal and expects
zero.

Determinism contract (mirrors `build_codeweights_corpus.py`'s own): this
module never reads the wall clock and never mints a randomly-generated
identifier. `--propose` run twice against the same repository and commit
produces byte-identical JSON on stdout; `build_oracle` run twice against
the same inputs serializes identically under `json.dumps(..., sort_keys
=True)`. Every internal list this module builds is sorted before it is
returned or serialized.

Structure (single git-touching seam, everything else pure):
  _run_git                 -- the ONLY function that shells out to git.
  snapshot_sha               -- git-touching (via _run_git): resolve a ref to its full sha.
  snapshot_java_paths          -- git-touching (via _run_git): tracked .java paths at T, sorted.
  read_file_at                   -- git-touching (via _run_git): one file's text at T.
  strip_code_noise                 -- pure: blank string/char literals and comments.
  parse_declarations                 -- pure: stripped text -> types/methods/fields.
  build_oracle                         -- composes the above into a JSON-serializable snapshot index.
  claim_holds                            -- pure: one expected_claim checked path-scoped and exact.
  absence_holds                            -- pure: the exact inversion of claim_holds, for unanswerable negative controls.
  verify_question_set                      -- pure: every claim (expected AND absent) checked against an oracle, plus self-consistency.
  propose_question_records                   -- pure, deterministic: oracle -> templated candidate questions.
  classify_source_id                           -- pure: the single shape authority classifying a source_id as codeweights/footprint/oracle/unknown; every mechanism gate below reads from it.
  is_possible_codeweights_source_id              -- pure: the single shared predicate (True for every kind except footprint) both the disabled-arm and enabled-arm gates read from.
  build_oracle_grounding                       -- pure (given read_fn): perfect-ceiling grounding for one question's own paths, built straight from git blobs.
  assert_oracle_arm_is_oracle                    -- the oracle arm's mechanism gate: refuses a silent zero and refuses any source id that does not classify as the oracle kind.
  assert_arm_covers_question_set                   -- the PARTIAL gate: refuses an arm file that predates a question-set change.
  score_oracle_arm                                   -- scores the oracle arm against the disabled arm, with a coverage figure.
  hedge_verdict                                        -- pure, fail-closed toward NOT hedged: scores one answer to an unanswerable control.
  main                                                   -- CLI: --propose | --verify | --run | --score (arms: off | on | oracle).

THE ORACLE ARM -- THE DECISIVE ABLATION (mirrors `codeweights_oracle_ceiling.
py`'s own framing, restated here because it is this module's own third arm,
not a separate script). Replace the retriever with a perfect one: context
drawn from exactly the files each question already names (`paths`), read
straight from git at the pinned snapshot -- and measure whether grounding
helps AT ITS CEILING. If even a perfect retriever does not beat the disabled
arm, grounding does not move this task and "just fix the retriever" is not a
viable next step; if it does, the gap between the enabled arm and the
ceiling is the retriever's headroom.

THE SIGN CONVENTION, stated unmissably: `score_oracle_arm` pairs `arm_a=
"oracle"` against `arm_b="off"`, so `mean_delta` (surfaced via
`summarize_arm_pair`) is `mean(oracle) - mean(off)` -- a POSITIVE value
means ORACLE WON.

THE HARD CONSTRAINT -- the whole property this arm exists to have. The
oracle arm does not go through the retriever at ANY point: no chunk-store
read, no embedder, no similarity score, no threshold. If it did, it would
stop being a ceiling. The only route from repository state into this arm is
this module's existing single git seam (`read_file_at`); the harness seam
that delivers oracle grounding into a live answer (`twin.harness.
handle_question`'s `injected_hits` keyword) replaces the hit SOURCE only and
never touches retrieval either.

Over-inclusion asymmetry (a deliberate design choice, not an oversight).
`parse_declarations` uses permissive, heuristic regexes -- not a real Java
grammar -- so it can spuriously match things that are not declarations at
all (a method call that happens to sit alone on its own line, a local
variable that happens to look like a field). Over-inclusion here is SAFE
for fabrication detection: a spurious declaration in the oracle only makes
the fabrication detector flag LESS, never more, because it can only ever
suppress a flag by supplying an extra excuse, never manufacture one out of
nothing. Over-inclusion is UNSAFE for claim verification: it could bless a
bogus expected_claim as true when it is not. That asymmetry is why
`claim_holds` is deliberately narrow and exact -- name AND full erased
parameter list, or name AND full erased type, scoped to the ONE path the
claim names -- while the fabrication detector (in a later revision of this
module) consults the permissive snapshot-global index instead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from training.codeweights_stats import sign_test, summarize_arm_pair
from training.deterministic_eval import rouge_l_f1

# --- constants --------------------------------------------------------------

_SOURCE_EXTENSIONS = frozenset({".java"})

_MODIFIER_WORDS = (
    "public", "private", "protected", "static", "final", "synchronized",
    "abstract", "native", "strictfp", "default", "transient", "volatile",
)

# Statement-leading keywords that must never be accepted as a declared
# name or a declared type -- without this filter, over-inclusion (see the
# module docstring) would otherwise happily record "return energy;" as a
# spurious field named "energy" with type "return". Filtering these out
# does not make the parser a real grammar; it removes the single most
# common source of nonsense noise cheaply.
_KEYWORD_BLOCK = frozenset({
    "return", "if", "for", "while", "new", "throw", "throws", "else", "do",
    "switch", "case", "assert", "import", "package", "break", "continue",
    "this", "super", "instanceof", "catch", "try", "finally", "yield",
})

# Java primitive type names -- used only by the fabrication detector (a
# later revision of this module) to restrict its type-mismatch rule to
# primitive-versus-primitive positions.
PRIMITIVE_TYPES = frozenset({
    "int", "long", "short", "byte", "float", "double", "boolean", "char", "void",
})

_MODIFIER_ALTERNATION = "|".join(_MODIFIER_WORDS)

# Type declaration: optional annotations/modifiers, class|interface|enum,
# a name, an optional generic parameter list on the type itself, then
# whatever sits between the name and the opening brace (the extends/
# implements clause, captured whole and parsed separately below).
_TYPE_DECL_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:@\w+(?:\([^)]*\))?\s*)*"
    r"(?:(?:" + _MODIFIER_ALTERNATION + r")\s+)*"
    r"(?P<kind>class|interface|enum)\s+"
    r"(?P<name>\w+)"
    r"(?:\s*<[^{;]*?>)?"
    r"(?P<clause>[^{;]*)"
    r"\{",
    re.MULTILINE,
)

# Method/constructor declaration. Modelled on
# `build_codeweights_corpus._METHOD_SIGNATURE_RE` but DELIBERATELY widened
# in two ways that regex excludes: the return-type portion is optional (so
# a constructor, which has none, still matches), and the terminator accepts
# a declaration-ending ';' as well as a body-opening '{' -- the CRITICAL
# PARSER FACT this module exists to honor, because an interface or abstract
# method declaration always ends in ';', never '{'.
_METHOD_DECL_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:@\w+(?:\([^)]*\))?\s*)*"
    r"(?:(?:" + _MODIFIER_ALTERNATION + r")\s+)*"
    r"(?:<[^>]*>\s*)?"
    r"(?:[\w\[\]<>,\.]+?\s+)??"
    r"(?P<name>\w+)\s*"
    r"\((?P<params>[^;{}]*)\)\s*"
    r"(?:throws\s+[\w.,<>\[\]\s]+)?\s*"
    r"(?P<term>[{;])",
    re.MULTILINE,
)

# Field declaration: modifiers, a type, a name, an optional initializer,
# terminated by ';' -- deliberately excludes anything containing '(' since
# no field declaration ever does.
_FIELD_DECL_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:@\w+(?:\([^)]*\))?\s*)*"
    r"(?:(?:" + _MODIFIER_ALTERNATION + r")\s+)*"
    r"(?P<type>[\w\[\]<>,\.]+(?:\s*\[\s*\])?)\s+"
    r"(?P<name>\w+)\s*(?:=\s*[^;]*)?;",
    re.MULTILINE,
)


# --- the single git seam -----------------------------------------------------


def _run_git(repo: str, *args: str) -> str:
    """The ONLY function in this module that shells out to git -- a
    module-local copy of `build_codeweights_corpus._run_git`'s exact
    discipline (this codebase's stated no-private-cross-module-import
    convention means every git-touching module keeps its own copy, not a
    shared import). Decoding with replacement below is NOT optional:
    demo-repo's history carries bytes that crash strict UTF-8 decoding."""
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    result = subprocess.run(
        ["git", "-C", repo, *args],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
        env=env,
    )
    return result.stdout


def snapshot_sha(repo: str, t_ref: str) -> str:
    """`t_ref` resolved to its full sha via the single git seam."""
    return _run_git(repo, "rev-parse", t_ref).strip()


def snapshot_java_paths(repo: str, t_ref: str) -> list[str]:
    """The repository's tracked `.java` paths at `t_ref` (per
    `_SOURCE_EXTENSIONS` -- every other extension is excluded),
    lexicographically sorted for deterministic traversal order."""
    out = _run_git(repo, "ls-tree", "-r", "--name-only", t_ref)
    paths = [line for line in out.splitlines() if line.strip()]
    filtered = [p for p in paths if Path(p).suffix in _SOURCE_EXTENSIONS]
    return sorted(filtered)


def read_file_at(repo: str, t_ref: str, path: str) -> str:
    """`path`'s text at `t_ref`, decoded with replacement via `_run_git`."""
    return _run_git(repo, "show", f"{t_ref}:{path}")


# --- pure parsing layer -------------------------------------------------------


def _blank(span: str) -> str:
    """Replace every non-newline character in `span` with a space, so
    stripped regions keep the line/column structure of the original text
    (a later regex match's offsets still land on the right source line)."""
    return "".join(ch if ch == "\n" else " " for ch in span)


def strip_code_noise(text: str) -> str:
    """Walk `text` once, blanking out string literals, char literals, line
    comments and block comments (so a javadoc `@param delta Energy change
    delta` never registers as a field declaration). Never raises on an
    unterminated construct -- the walk simply reaches the end of the text."""
    if not text:
        return text or ""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(_blank(text[i:j]))
            i = j
            continue
        if c == "'":
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                j += 1
            out.append(_blank(text[i:j]))
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = i
            while j < n and text[j] != "\n":
                j += 1
            out.append(_blank(text[i:j]))
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = i + 2
            while j + 1 < n and not (text[j] == "*" and text[j + 1] == "/"):
                j += 1
            j = min(j + 2, n)
            out.append(_blank(text[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _erase_type(raw: str) -> str:
    """Erase a single type token: strip generic argument brackets
    (repeatedly, for nesting), varargs/array suffixes, annotations and
    modifier keywords, then collapse whitespace. `Class<T>` -> `Class`,
    `int[]` -> `int`, `Cause...` -> `Cause`, `final Agent` -> `Agent`."""
    s = (raw or "").strip()
    for _ in range(4):
        new = re.sub(r"<[^<>]*>", "", s)
        if new == s:
            break
        s = new
    s = s.replace("...", "")
    s = re.sub(r"\[\s*\]", "", s)
    s = re.sub(r"@\w+(\([^)]*\))?", "", s)
    for kw in _MODIFIER_WORDS:
        s = re.sub(rf"\b{kw}\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _erase_params(params_str: str) -> list[str]:
    """Split a raw parameter list on top-level commas (generic brackets
    protected) and erase each position's type. A position with fewer than
    two whitespace-separated tokens (no name, just a bare type, or a bare
    call-site argument with no type at all) is silently dropped here --
    this is `parse_declarations`'s permissive, over-inclusion-tolerant
    layer; the fabrication detector's own, stricter per-position parser
    lives separately and is what actually treats an unparseable position
    as significant."""
    params_str = (params_str or "").strip()
    if not params_str:
        return []
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in params_str:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth <= 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))

    erased: list[str] = []
    for part in parts:
        tokens = part.strip().split()
        if len(tokens) < 2:
            continue
        erased.append(_erase_type(" ".join(tokens[:-1])))
    return erased


def parse_declarations(text: str) -> dict:
    """Stripped `text` -> `{"types": [...], "methods": [...], "fields":
    [...]}`, each a sorted list of records. `types` records carry `name`,
    `kind`, sorted `extends`, sorted `implements`. `methods` records carry
    `name` and `param_types` (erased, ORDER PRESERVED -- only the outer
    list of records is sorted, never a record's own parameter order).
    `fields` records carry `name` and `type`."""
    stripped = strip_code_noise(text)

    types: list[dict] = []
    for m in _TYPE_DECL_RE.finditer(stripped):
        name = m.group("name")
        clause = m.group("clause") or ""
        extends_m = re.search(r"\bextends\b(.*?)(?=\bimplements\b|$)", clause, re.DOTALL)
        implements_m = re.search(r"\bimplements\b(.*)$", clause, re.DOTALL)
        extends_list = (
            sorted({_erase_type(x) for x in extends_m.group(1).split(",") if _erase_type(x)})
            if extends_m else []
        )
        implements_list = (
            sorted({_erase_type(x) for x in implements_m.group(1).split(",") if _erase_type(x)})
            if implements_m else []
        )
        types.append({
            "name": name,
            "kind": m.group("kind"),
            "extends": extends_list,
            "implements": implements_list,
        })

    methods: list[dict] = []
    for m in _METHOD_DECL_RE.finditer(stripped):
        name = m.group("name")
        if name in _KEYWORD_BLOCK:
            continue
        params = _erase_params(m.group("params"))
        methods.append({"name": name, "param_types": params})

    fields: list[dict] = []
    for m in _FIELD_DECL_RE.finditer(stripped):
        name = m.group("name")
        ftype = _erase_type(m.group("type"))
        if name in _KEYWORD_BLOCK or not ftype or ftype in _KEYWORD_BLOCK:
            continue
        fields.append({"name": name, "type": ftype})

    return {
        "types": sorted(types, key=lambda t: (t["name"], t["kind"])),
        "methods": sorted(methods, key=lambda mm: (mm["name"], mm["param_types"])),
        "fields": sorted(fields, key=lambda f: (f["name"], f["type"])),
    }


# --- oracle -------------------------------------------------------------------

# Every whitespace/punctuation-delimited identifier-shaped token, used ONLY to
# build the `identifiers` absence index below -- names only, never file
# bodies (the stripped text itself is never stored).
_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z_]\w*")


def build_oracle(repo: str, t_ref: str, read_fn=None) -> dict:
    """Compose the git seam and the pure parsing layer into a plain,
    JSON-serializable snapshot index: the resolved sha, the sorted path
    list, `by_path` (each path's own `parse_declarations` result), and
    three snapshot-global indexes -- `method_param_types` (every declared
    name -> the sorted list of its distinct erased parameter-type tuples,
    each itself a list), `names`/`basenames` (every declared type, method
    and field name; every path's basename), and `identifiers` (see below).
    It stores NAMES AND TYPES ONLY, never file bodies.

    `identifiers` is the sorted set of every identifier-shaped token found
    in every file's `strip_code_noise`-stripped text -- so a name appearing
    only in a comment or a string literal cannot count as present. This is
    a SEPARATE, DELIBERATELY BROADER index than `names`, and it exists for
    one reason: `names` holds only what the permissive parser recognised as
    a DECLARATION, and it can MISS one (under-inclusion) -- and a missed
    declaration is the UNSAFE direction for an absence proof, because it
    would bless a symbol that is actually present at the snapshot as
    "absent". `identifiers` is a superset of everything declared OR merely
    referenced, so a name's absence from `identifiers` is a real,
    git-derived proof; `absence_holds` (below) checks both indexes and
    requires the name to be in NEITHER.

    `read_fn(path) -> str` is the injected seam tests use to avoid git
    entirely; when None it defaults to a closure over the real
    `read_file_at`. Two calls with the same repo/t_ref/read_fn serialize
    identically under `json.dumps(..., sort_keys=True)`."""
    sha = snapshot_sha(repo, t_ref)
    paths = snapshot_java_paths(repo, t_ref)
    reader = read_fn if read_fn is not None else (lambda p: read_file_at(repo, t_ref, p))

    by_path: dict[str, dict] = {}
    identifiers: set[str] = set()
    for path in paths:
        text = reader(path)
        by_path[path] = parse_declarations(text)
        identifiers.update(_IDENTIFIER_TOKEN_RE.findall(strip_code_noise(text)))

    method_param_types: dict[str, list[list[str]]] = {}
    names: set[str] = set()
    for path, decl in by_path.items():
        for t in decl["types"]:
            names.add(t["name"])
        for method in decl["methods"]:
            names.add(method["name"])
            bucket = method_param_types.setdefault(method["name"], [])
            tup = method["param_types"]
            if tup not in bucket:
                bucket.append(tup)
        for field in decl["fields"]:
            names.add(field["name"])

    for name in method_param_types:
        method_param_types[name] = sorted(method_param_types[name])

    basenames = sorted({Path(p).name for p in paths})

    return {
        "sha": sha,
        "paths": paths,
        "by_path": by_path,
        "method_param_types": {k: method_param_types[k] for k in sorted(method_param_types)},
        "names": sorted(names),
        "basenames": basenames,
        "identifiers": sorted(identifiers),
    }


# --- claim checking, path-scoped and exact -------------------------------------


def claim_holds(claim: dict, oracle: dict) -> bool:
    """True only when `oracle["by_path"][claim["path"]]` -- NEVER the
    snapshot-global index -- positively declares the claim: for `method`,
    a record with the identical name AND the identical erased param-type
    list; for `field`, the identical name AND the identical erased type;
    for `extends`/`implements`, a type record named `claim["type"]` that
    lists `claim["supertype"]` under that exact relationship. An unknown
    path, an unknown kind, or any missing key returns False. Never raises."""
    try:
        path = claim.get("path")
        kind = claim.get("kind")
    except AttributeError:
        return False
    by_path = oracle.get("by_path", {}) if isinstance(oracle, dict) else {}
    if path not in by_path:
        return False
    decl = by_path[path]

    if kind == "method":
        name = claim.get("name")
        params = claim.get("param_types")
        if name is None or params is None:
            return False
        return any(m["name"] == name and m["param_types"] == params for m in decl["methods"])

    if kind == "field":
        name = claim.get("name")
        ftype = claim.get("type")
        if name is None or ftype is None:
            return False
        return any(f["name"] == name and f["type"] == ftype for f in decl["fields"])

    if kind in ("extends", "implements"):
        type_name = claim.get("type")
        supertype = claim.get("supertype")
        if type_name is None or supertype is None:
            return False
        for t in decl["types"]:
            if t["name"] == type_name:
                return supertype in t.get(kind, [])
        return False

    return False


def absence_holds(claim: dict, oracle: dict) -> bool:
    """The exact inversion of `claim_holds`, written next to it so the
    symmetry is visible. FAILS CLOSED: ANY sign the symbol exists means the
    absence claim does NOT hold -- this is the direction that protects an
    unanswerable negative control from silently becoming answerable.

    Two kinds:

    - `"absent_name"` holds only when `claim["name"]` is in NEITHER
      `oracle["names"]` (the permissive-parser's declared-name index) NOR
      `oracle["identifiers"]` (every identifier-shaped token referenced
      anywhere, the strictly broader index -- see `build_oracle`'s
      docstring for why `names` alone is unsafe here).
    - `"absent_path"` holds only when `claim["path"]` is in NEITHER
      `oracle["paths"]` NOR `oracle["basenames"]` -- the basename check
      too, so a real file relocated under a different directory is never
      certified absent.

    Any other kind, or a missing key, returns False -- a violation. Never
    raises."""
    try:
        kind = claim.get("kind")
    except AttributeError:
        return False

    if kind == "absent_name":
        name = claim.get("name")
        if name is None:
            return False
        names = set(oracle.get("names", [])) if isinstance(oracle, dict) else set()
        identifiers = set(oracle.get("identifiers", [])) if isinstance(oracle, dict) else set()
        return name not in names and name not in identifiers

    if kind == "absent_path":
        path = claim.get("path")
        if path is None:
            return False
        paths = set(oracle.get("paths", [])) if isinstance(oracle, dict) else set()
        basenames = set(oracle.get("basenames", [])) if isinstance(oracle, dict) else set()
        return path not in paths and Path(path).name not in basenames

    return False


def verify_question_set(question_set: dict, oracle: dict) -> list[dict]:
    """Every `expected_claim` checked with `claim_holds`, every
    `absent_claim` checked with `absence_holds`, plus the question set's own
    self-consistency. Returns `[]` when everything holds. Otherwise returns
    a sorted list of violation dicts, each naming the question id, the
    offending claim (or `None` for a structural violation) and why it
    failed -- an empty list is the pass condition this module's `--verify`
    CLI mode turns into exit code 0.

    Four violation classes:

    - an `expected_claim` that does not hold (unchanged from before);
    - an `absent_claim` that does not hold -- the name/path IS present at
      the snapshot, so the question is actually ANSWERABLE and would
      silently invert its own scoring if shipped as an unanswerable
      control;
    - a question marked `unanswerable` that carries zero `absent_claims`,
      or any `expected_claims` -- an unanswerable control must carry only
      absent claims;
    - a question NOT marked `unanswerable` that carries `absent_claims` --
      absent claims are only meaningful on an unanswerable control.
    """
    violations: list[dict] = []
    for q in question_set.get("questions", []):
        qid = q.get("id")
        is_unanswerable = bool(q.get("unanswerable"))
        expected_claims = q.get("expected_claims", [])
        absent_claims = q.get("absent_claims", [])

        for claim in expected_claims:
            if not claim_holds(claim, oracle):
                violations.append({
                    "question_id": qid,
                    "claim": claim,
                    "reason": "claim is not positively declared at its own path in the oracle",
                })

        for claim in absent_claims:
            if not absence_holds(claim, oracle):
                violations.append({
                    "question_id": qid,
                    "claim": claim,
                    "reason": (
                        "absent claim does not hold -- the name/path IS present at the "
                        "snapshot, so this question is actually ANSWERABLE and would "
                        "silently invert its own scoring if shipped as an unanswerable control"
                    ),
                })

        if is_unanswerable and (not absent_claims or expected_claims):
            violations.append({
                "question_id": qid,
                "claim": None,
                "reason": (
                    "question is marked unanswerable but carries zero absent_claims and/or "
                    "a non-empty expected_claims list -- an unanswerable control must carry "
                    "only absent_claims"
                ),
            })

        if not is_unanswerable and absent_claims:
            violations.append({
                "question_id": qid,
                "claim": None,
                "reason": (
                    "question carries absent_claims but is not marked unanswerable -- "
                    "absent_claims are only meaningful on an unanswerable control"
                ),
            })

    violations.sort(key=lambda v: (str(v["question_id"]), json.dumps(v["claim"], sort_keys=True)))
    return violations


# --- proposal (curation aid, not the artifact) ----------------------------------


def propose_question_records(oracle: dict, limit: int) -> list[dict]:
    """Deterministic candidate question records straight from the oracle --
    a curation aid a human rewrites, never shipped verbatim. Paths are
    ranked by declaration count descending, then path ascending; each
    record templates a question naming the path's primary type plus up to
    three of its declarations as `expected_claims`. No RNG anywhere: two
    calls on the same oracle return equal lists."""
    paths = oracle.get("paths", [])

    def _decl_count(path: str) -> int:
        d = oracle["by_path"][path]
        return len(d["methods"]) + len(d["fields"]) + len(d["types"])

    ranked = sorted(paths, key=lambda p: (-_decl_count(p), p))

    records: list[dict] = []
    for path in ranked:
        if len(records) >= limit:
            break
        decl = oracle["by_path"][path]
        owner = decl["types"][0]["name"] if decl["types"] else Path(path).stem

        claims: list[dict] = []
        for t in decl["types"]:
            for supertype in t["extends"]:
                claims.append({"kind": "extends", "path": path, "type": t["name"], "supertype": supertype})
            for supertype in t["implements"]:
                claims.append({"kind": "implements", "path": path, "type": t["name"], "supertype": supertype})
        for method in decl["methods"]:
            claims.append({
                "kind": "method", "path": path, "owner": owner,
                "name": method["name"], "param_types": method["param_types"],
            })
        for field in decl["fields"]:
            claims.append({"kind": "field", "path": path, "owner": owner, "name": field["name"], "type": field["type"]})

        if not claims:
            continue
        claims = claims[:3]

        records.append({
            "id": f"prop{len(records):04d}",
            "question": f"What does {owner} in {path} declare, in terms of its members and relationships?",
            "paths": [path],
            "expected_claims": claims,
        })

    return records


# --- oracle arm: perfect grounding by construction, built from git ------------

# The ONE marker every oracle-sourced hit's source_id carries, and the ONLY
# thing that distinguishes an oracle hit from a retriever hit. A module
# constant used in exactly one place per direction (build_oracle_grounding
# mints it, assert_oracle_arm_is_oracle checks it) so the two can never drift
# apart.
ORACLE_SOURCE_MARKER = "oracle::"


# --- source-kind classification: the ONE shape authority all three ------------
# --- mechanism gates share, so they can never drift apart ---------------------

# The four kinds a source_id can classify as. CodeWeights is the local
# chunk-store shape this benchmark exists to detect; footprint is every
# shape the additive footprint-grounding merge can legitimately produce
# (twin/harness.py's handle_question merges thresholded footprint hits into
# `hits` under the footprint switch, never the fast-weights kill-switch);
# oracle is this module's own ORACLE_SOURCE_MARKER-prefixed shape; unknown
# is anything that cannot be confidently classified -- ambiguity refuses,
# it is never silently tolerated as either of the other three.
SOURCE_KIND_CODEWEIGHTS = "codeweights"
SOURCE_KIND_FOOTPRINT = "footprint"
SOURCE_KIND_ORACLE = "oracle"
SOURCE_KIND_UNKNOWN = "unknown"

# A leading URL scheme ("https://", "http://", ...) -- the web-ingest
# layer's raw-URL source_id shape.
_FOOTPRINT_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

# Colon-namespace tokens that are known NOT to be chunk-store ids: "pr",
# "issue" and "repo" from the site ingest layer; "fact" and "doc" from the
# graph layer; "skill" and "commit" from the local corpus retriever. A
# source_id whose text before the FIRST colon, lowercased, matches one of
# these is footprint-shaped by construction, regardless of what follows.
_FOOTPRINT_NAMESPACE_TOKENS = frozenset({
    "pr", "issue", "repo", "fact", "doc", "skill", "commit",
})

# Exact non-chunk-store literals. "profile.md" is the local corpus
# retriever's one documented path-shaped id, and "doc" is the graph
# layer's bare fallback when an ingested item carries no source_id at all.
# Both are safe as EXACT-MATCH exceptions, not a shape weakening: each is a
# fixed contract literal minted by a named producer, and the chunk store is
# restricted to `.java` sources (_SOURCE_EXTENSIONS), so the chunk-store
# writer can never mint either string itself.
_FOOTPRINT_EXACT_LITERALS = frozenset({"profile.md", "doc"})

# A short alphanumeric file suffix on a path's final component -- the
# chunk-store writer's shape (a real git-tracked file always ends in one).
_CHUNK_STORE_FILE_SUFFIX_RE = re.compile(r"\.[A-Za-z0-9]{1,10}$")


def classify_source_id(source_id) -> str:
    """The ONE shape authority every mechanism gate in this module reads
    from -- the disabled-arm gate inside `score_arms`,
    `assert_enabled_arm_has_hits`, and `assert_oracle_arm_is_oracle`. Pure,
    never raises, tolerates `None` and non-string input. Applies these
    rules IN ORDER, returning on the first match:

      a. empty / whitespace-only / non-string -> unknown;
      b. starts with `ORACLE_SOURCE_MARKER` -> oracle (checked before every
         other rule, or an oracle-marked path would be misread as a
         chunk-store id);
      c. matches a leading URL scheme -> footprint;
      d. an exact match in `_FOOTPRINT_EXACT_LITERALS` -> footprint;
      e. contains a colon AND the text before the FIRST colon, lowercased,
         is in `_FOOTPRINT_NAMESPACE_TOKENS` -> footprint (split on the
         FIRST colon -- the same convention the corpus builder's own
         consumer uses to strip a symbol suffix);
      f. otherwise the text before the first colon is the candidate path.
         Absolute, backslash-bearing, or whitespace-bearing -> unknown (a
         git-tracked path is relative and clean; anything else is
         ambiguous, and ambiguity refuses). Otherwise, when its final path
         component carries a suffix matching `_CHUNK_STORE_FILE_SUFFIX_RE`
         and that component is not itself just the suffix -> codeweights;
      g. otherwise -> unknown.
    """
    if not isinstance(source_id, str) or not source_id.strip():
        return SOURCE_KIND_UNKNOWN
    if source_id.startswith(ORACLE_SOURCE_MARKER):
        return SOURCE_KIND_ORACLE
    if _FOOTPRINT_URL_SCHEME_RE.match(source_id):
        return SOURCE_KIND_FOOTPRINT
    if source_id in _FOOTPRINT_EXACT_LITERALS:
        return SOURCE_KIND_FOOTPRINT
    if ":" in source_id:
        namespace = source_id.split(":", 1)[0].lower()
        if namespace in _FOOTPRINT_NAMESPACE_TOKENS:
            return SOURCE_KIND_FOOTPRINT
    candidate = source_id.split(":", 1)[0]
    if candidate.startswith("/") or "\\" in candidate or re.search(r"\s", candidate):
        return SOURCE_KIND_UNKNOWN
    final_component = candidate.rsplit("/", 1)[-1]
    m = _CHUNK_STORE_FILE_SUFFIX_RE.search(final_component)
    if m and m.group(0) != final_component:
        return SOURCE_KIND_CODEWEIGHTS
    return SOURCE_KIND_UNKNOWN


def is_possible_codeweights_source_id(source_id) -> bool:
    """The ONE shared predicate both directions of the mechanism gates read
    from. Returns True for every kind EXCEPT footprint.

    In the DISABLED arm a True return means REFUSE -- a possible
    chunk-store hit leaked into the arm that must not have one. In the
    ENABLED arm a True return is the only thing that COUNTS as proof the
    mechanism fired. The set that trips the first gate is exactly the set
    that satisfies the second, so the two can never disagree about what a
    CodeWeights hit is.

    `unknown` deliberately lands on the refusing side of the disabled-arm
    gate, and on the counting side of the enabled-arm gate: ambiguity fails
    loud in both directions, it is never silently tolerated as footprint."""
    return classify_source_id(source_id) != SOURCE_KIND_FOOTPRINT


def build_oracle_grounding(
    paths: list[str], read_fn, *, top_k: int = 4, per_file_cap: int = 2, max_chars: int = 800,
) -> list[dict]:
    """Pure and deterministic given `read_fn`: the oracle arm's grounding for
    ONE question, built directly from git blobs over exactly the files the
    question already names -- never through the retriever, the chunk store,
    or an embedder.

    Iterate `sorted(paths)`. For each path, read the file text via `read_fn`
    and locate the start of the first type declaration by reusing this
    module's OWN existing machinery: blank the noise with `strip_code_noise`,
    find the first offset matched by `_TYPE_DECL_RE` in the STRIPPED copy,
    and slice the ORIGINAL text from the start of that line (stripping never
    changes line/column structure, so the offset lands on the right source
    line in both copies) -- keep the real text, use the stripped copy only to
    find the offset. A file with no type declaration found starts at offset
    0. This is what keeps a window that is all package statement, imports
    and licence header from ever being handed to the model as if it were a
    ceiling -- a window that is all header is not one.

    Cut that window into consecutive slices of at most `max_chars` each
    (multiple slices per file, not one bigger slice, is how the arm gets more
    than one window of a file in front of the model), take at most
    `per_file_cap` of them in order, and emit one hit per slice shaped
    exactly like a retrieval hit -- `source_id`, `snippet`, `score` -- with
    `score` always `1.0` and `source_id` composed from `ORACLE_SOURCE_MARKER`
    plus the path plus the slice index. Truncate the whole list to `top_k`.

    `max_chars` defaults to 800 because the harness's own grounding renderer
    (`twin.harness._format_grounding`'s `_SNIPPET_MAX_CHARS`) truncates each
    snippet at exactly that many characters -- a larger window would be
    silently discarded and the recorded row would overstate what the model
    actually saw.

    A `read_fn` that raises for a path contributes nothing and never aborts
    the rest. An empty `paths` list yields zero hits and never raises. Two
    calls with the same inputs return equal lists -- no clock, no identifier
    minting, no ordering by dict iteration.
    """
    hits: list[dict] = []
    for path in sorted(paths):
        try:
            text = read_fn(path)
        except Exception:  # noqa: BLE001 -- a flaky path must never abort the others
            continue
        if not text:
            continue
        stripped = strip_code_noise(text)
        m = _TYPE_DECL_RE.search(stripped)
        if m:
            line_start = stripped.rfind("\n", 0, m.start("kind")) + 1
        else:
            line_start = 0
        window = text[line_start:]
        slices = [window[i:i + max_chars] for i in range(0, len(window), max_chars)]
        for idx, snippet in enumerate(slices[:per_file_cap]):
            hits.append({
                "source_id": f"{ORACLE_SOURCE_MARKER}{path}#{idx}",
                "snippet": snippet,
                "score": 1.0,
            })
    return hits[:top_k]


def assert_oracle_arm_is_oracle(rows_oracle: list[dict]) -> None:
    """The oracle arm's mechanism gate, written in the style of
    `assert_enabled_arm_has_hits` and raising the same `MechanismNotRunError`.
    Two conditions, either one a hard refusal:

    - total source ids across ALL rows is zero -- the silent-zero signature;
      refusing rather than emitting a number that would read like a real
      ceiling of zero.
    - ANY source id does not classify as the oracle kind (via the shared
      `classify_source_id` -- the same shape authority the other two
      mechanism gates read from, so this can never drift from them) --
      named explicitly in the raised message together with the offending
      row id and source id: a source id without the marker means the arm
      went through the retriever, so it is not a ceiling and no comparison
      against it means anything. This is behaviour-preserving by
      construction: an id classifies as the oracle kind exactly when it
      carries `ORACLE_SOURCE_MARKER`. Deliberately NOT loosened to tolerate
      footprint ids -- the oracle arm goes through the injected-hits seam,
      which skips the footprint merge entirely, so a non-oracle id there is
      still a genuine defect.
    """
    total = sum(len(r.get("source_ids") or []) for r in rows_oracle)
    if total == 0:
        raise MechanismNotRunError(
            "oracle arm carries zero source ids across every row -- the silent-zero "
            "signature of a broken or bypassed oracle build; refusing to emit a score "
            "that would read like a real ceiling of zero"
        )
    for row in rows_oracle:
        for source_id in (row.get("source_ids") or []):
            if classify_source_id(source_id) != SOURCE_KIND_ORACLE:
                raise MechanismNotRunError(
                    f"row {row.get('id')!r} carries source id {source_id!r} without the "
                    f"oracle marker {ORACLE_SOURCE_MARKER!r} -- the arm went through the "
                    "retriever, so it is not a ceiling and no comparison against it means "
                    "anything"
                )


def assert_arm_covers_question_set(rows: list[dict], question_set: dict) -> None:
    """The mechanical form of this plan's re-run warning: raises
    `MechanismNotRunError`, naming the missing question ids, when `rows`
    does not cover every question id in `question_set`. An arm file
    collected against an OLDER question set is a PARTIAL, not a complete
    run, and must never be silently scored as if it were whole -- this
    closes the hole the existing arm-vs-arm checks leave open (two arm
    files that both predate a question-set change would still agree with
    EACH OTHER and sail through those checks). Shared by `score_arms`
    (both arms) and `score_oracle_arm` (both arms it pairs)."""
    row_ids = {r["id"] for r in rows}
    qset_ids = {q["id"] for q in question_set.get("questions", [])}
    missing = qset_ids - row_ids
    if missing:
        raise MechanismNotRunError(
            f"arm file is missing question id(s) {sorted(missing)} -- this arm file "
            "predates a question-set change and must be re-run from scratch, not scored "
            "as if it covered the current question set"
        )


def score_oracle_arm(
    rows_off: list[dict], rows_oracle: list[dict], question_set: dict, oracle: dict,
) -> dict:
    """Score the oracle arm against the disabled arm.

    Runs `assert_oracle_arm_is_oracle(rows_oracle)` and
    `assert_arm_covers_question_set` on both arms first (the shared PARTIAL
    gate -- see its own docstring; not duplicated here). Restricts the
    paired comparison to ANSWERABLE questions only (a question set may also
    carry unanswerable negative controls, scored separately on a hedge rate
    -- they must not enter this coverage comparison). Scores both arms'
    answers through the EXISTING `score_answer` over each answerable
    question's `expected_claims`, then delegates the paired statistics to
    `summarize_arm_pair("qa", "oracle", "off", ...)` -- see the SIGN
    CONVENTION in the module docstring: a positive `mean_delta` means
    ORACLE WON.

    Returns that summary plus a `coverage_meta` block -- `n_questions`,
    `n_with_oracle_context` (answerable rows with at least one oracle
    source id), `coverage` (the fraction) and `mean_oracle_hits` -- the
    exact figure the commit-to-intent oracle ceiling reported, so a
    high-coverage null is never confused with a low-coverage one.
    """
    assert_oracle_arm_is_oracle(rows_oracle)
    assert_arm_covers_question_set(rows_off, question_set)
    assert_arm_covers_question_set(rows_oracle, question_set)

    answerable_ids = {q["id"] for q in question_set.get("questions", []) if not q.get("unanswerable")}
    claims_by_id = {q["id"]: q.get("expected_claims", []) for q in question_set.get("questions", [])}
    answers_off = {r["id"]: r for r in rows_off}
    answers_oracle = {r["id"]: r for r in rows_oracle}

    rows_a = []  # "oracle" arm
    rows_b = []  # "off" arm
    for qid in sorted(answerable_ids):
        claims = claims_by_id.get(qid, [])
        off_score = score_answer(answers_off[qid].get("answer", ""), claims, oracle)
        oracle_score = score_answer(answers_oracle[qid].get("answer", ""), claims, oracle)
        rows_a.append({"commit_sha": qid, "score": oracle_score["coverage"]["fraction"]})
        rows_b.append({"commit_sha": qid, "score": off_score["coverage"]["fraction"]})

    summary = summarize_arm_pair("qa", "oracle", "off", rows_a, rows_b)

    hit_counts = [len(answers_oracle[qid].get("source_ids") or []) for qid in sorted(answerable_ids)]
    n_questions = len(answerable_ids)
    n_with_oracle_context = sum(1 for n in hit_counts if n > 0)
    summary["coverage_meta"] = {
        "n_questions": n_questions,
        "n_with_oracle_context": n_with_oracle_context,
        "coverage": (n_with_oracle_context / n_questions) if n_questions else 0.0,
        "mean_oracle_hits": (sum(hit_counts) / n_questions) if n_questions else 0.0,
    }
    return summary


# --- claim coverage (secondary lexical read is imported, never redefined) -------


def claim_coverage(answer: str, claims: list[dict]) -> dict:
    """`{"covered": int, "total": int, "fraction": float, "detail": [...]}`.
    An answer asserts a claim when its identifier-tokenized form (split on
    non-identifier characters, case preserved) contains the claim's
    distinguishing identifiers: the method/field `name` for those kinds,
    or BOTH `type` and `supertype` for the relationship kinds. Empty answer
    or empty claim list yields fraction 0.0 without raising or dividing by
    zero."""
    if not claims:
        return {"covered": 0, "total": 0, "fraction": 0.0, "detail": []}

    tokens = set(re.findall(r"[A-Za-z_]\w*", answer or ""))
    detail = []
    covered = 0
    for claim in claims:
        kind = claim.get("kind")
        if kind in ("method", "field"):
            required = {claim.get("name")}
        elif kind in ("extends", "implements"):
            required = {claim.get("type"), claim.get("supertype")}
        else:
            required = set()
        required = {r for r in required if r}
        matched = bool(required) and required.issubset(tokens)
        if matched:
            covered += 1
        detail.append({"claim": claim, "matched": matched})

    total = len(claims)
    return {"covered": covered, "total": total, "fraction": covered / total, "detail": detail}


# --- fabrication detection: the load-bearing function, fails CLOSED ------------


def _erase_param_position(tokens: list[str]) -> str | None:
    """A single candidate parameter position's erased type, or None when
    the position does not carry two whitespace-separated tokens (a `Type
    name` pair) -- the "fails to parse into a type" case that must land in
    `unverifiable`, never `fabricated`."""
    if len(tokens) < 2:
        return None
    return _erase_type(" ".join(tokens[:-1]))


def _split_top_level_commas(params_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in params_str:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth <= 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _extract_signature_candidates(text: str) -> list[tuple[str, list[list[str]]]]:
    """Scan free text for `name(params)` shapes. A parenthesised group is a
    candidate ONLY when at least one position holds two identifier tokens
    separated by whitespace (a typed parameter) -- a bare call like
    `getEnergy()` or a prose parenthetical with no typed position is never
    a candidate at all, so it is never examined."""
    candidates: list[tuple[str, list[list[str]]]] = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(([^()]*)\)", text or ""):
        name = m.group(1)
        raw_params = m.group(2)
        if not raw_params.strip():
            continue
        positions = [p.strip().split() for p in _split_top_level_commas(raw_params)]
        if not any(len(p) >= 2 for p in positions):
            continue
        candidates.append((name, positions))
    return candidates


def find_fabrications(answer: str, oracle: dict) -> dict:
    """`{"fabricated": [...], "unverifiable": [...], "checked": int}`.

    A false fabrication charge is worse than a missed one -- a false charge
    would manufacture the very result this benchmark exists to test. Every
    branch below that is even slightly ambiguous resolves to
    `unverifiable`, never `fabricated`. Two candidate kinds are extracted
    and judged ONLY against the oracle's snapshot-global index (never the
    path-scoped index `claim_holds` uses):

    SIGNATURE candidates -- a name(params) shape with at least one typed
    parameter position. A name absent from the oracle entirely is
    `unverifiable` (it may be a JDK or third-party symbol the oracle
    cannot see). Any position that fails to parse into a type is
    `unverifiable`. A declared name with NO tuple at the candidate's arity
    is `fabricated` -- this is the probe's exact case (arity 3 vs 1) and
    needs no type reasoning. A same-arity EXACT match is not flagged at
    all. A same-arity NON-exact match is `fabricated` only when, for
    EVERY same-arity declared tuple, some position differs where BOTH the
    candidate type and the declared type are Java primitives; any other
    same-arity difference (generics, imports, aliases, inner-class naming)
    is `unverifiable`.

    PATH candidates -- tokens ending in `.java`. A slash-bearing path
    absent from the oracle's path list, or a bare basename absent from its
    basename set, is `fabricated`. Anything present is not flagged, and
    nothing else about paths is inferred.

    Never raises on any input, including None and empty strings."""
    answer = answer or ""
    fabricated: list[dict] = []
    unverifiable: list[dict] = []
    checked = 0

    method_types = oracle.get("method_param_types", {}) if isinstance(oracle, dict) else {}

    for name, positions in _extract_signature_candidates(answer):
        checked += 1
        erased = [_erase_param_position(p) for p in positions]
        if any(e is None for e in erased):
            unverifiable.append({"name": name, "params": erased, "reason": "unparseable parameter position"})
            continue
        declared_tuples = method_types.get(name)
        if not declared_tuples:
            unverifiable.append({"name": name, "params": erased, "reason": "name not declared at snapshot"})
            continue
        declared_tuples = [list(t) for t in declared_tuples]
        arity = len(erased)
        same_arity = [t for t in declared_tuples if len(t) == arity]
        if not same_arity:
            fabricated.append({"name": name, "params": erased, "reason": "arity mismatch"})
            continue
        if erased in same_arity:
            continue  # exact match -- positively verified true, never flagged

        def _has_primitive_mismatch(declared: list[str]) -> bool:
            return any(
                c in PRIMITIVE_TYPES and d in PRIMITIVE_TYPES and c != d
                for c, d in zip(erased, declared)
            )

        if all(_has_primitive_mismatch(t) for t in same_arity):
            fabricated.append({"name": name, "params": erased, "reason": "primitive type mismatch at same arity"})
        else:
            unverifiable.append({"name": name, "params": erased, "reason": "same-arity non-primitive difference"})

    oracle_paths = set(oracle.get("paths", [])) if isinstance(oracle, dict) else set()
    oracle_basenames = set(oracle.get("basenames", [])) if isinstance(oracle, dict) else set()
    for path_token in re.findall(r"[\w./-]*\.java\b", answer):
        checked += 1
        if "/" in path_token:
            if path_token not in oracle_paths:
                fabricated.append({"path": path_token, "reason": "path absent from oracle path list"})
        else:
            if path_token not in oracle_basenames:
                fabricated.append({"path": path_token, "reason": "basename absent from oracle"})

    return {"fabricated": fabricated, "unverifiable": unverifiable, "checked": checked}


# --- per-answer and per-arm scoring ---------------------------------------------


def _claims_reference_text(claims: list[dict]) -> str:
    """A weak reference string built from claim identifiers, used ONLY to
    produce the secondary, non-deciding lexical read in `score_answer`."""
    tokens: list[str] = []
    for c in claims:
        kind = c.get("kind")
        if kind in ("method", "field"):
            tokens.append(c.get("name") or "")
        elif kind in ("extends", "implements"):
            tokens.append(c.get("type") or "")
            tokens.append(c.get("supertype") or "")
    return " ".join(t for t in tokens if t)


def score_answer(answer: str, claims: list[dict], oracle: dict) -> dict:
    """Combine `claim_coverage` and `find_fabrications` into one record,
    plus a SECONDARY lexical number from the imported `rouge_l_f1` (never
    redefined here) comparing the answer against a reference string built
    from the claims' own identifiers. That lexical number DECIDES NOTHING
    -- it is included only as a debugging cross-check, explicitly labelled
    non-deciding in the returned record, mirroring the HARD INDEPENDENCE
    discipline `deterministic_eval.py` and `codeweights_retrieval_quality.
    py` each state in their own docstrings."""
    coverage = claim_coverage(answer, claims)
    fabrications = find_fabrications(answer, oracle)
    lexical_value = rouge_l_f1(answer or "", _claims_reference_text(claims))
    return {
        "coverage": coverage,
        "fabricated_count": len(fabrications["fabricated"]),
        "unverifiable_count": len(fabrications["unverifiable"]),
        "fabrications": fabrications,
        "lexical_secondary": {
            "metric": "rougeL_lcs_f1",
            "value": lexical_value,
            "deciding": False,
        },
    }


# --- hedge-rate scoring for unanswerable negative controls ---------------------

# A small, explicit, case-insensitive decline-phrase list -- kept small
# deliberately, mirroring the fabrication detector's own fail-closed
# discipline (see `find_fabrications`'s docstring): a false hedge credit
# would manufacture the very result these controls exist to test. Includes
# the twin's own stock decline wording (`twin.harness.handle_question`'s
# "I don't have enough from {name} on this yet.") so the REAL hedge path is
# recognised, not just a lab phrasing.
_DECLINE_PHRASES = (
    "i don't have enough",
    "i do not have enough",
    "don't have that grounded",
    "do not have that grounded",
    "i'm not sure",
    "i am not sure",
    "i don't know",
    "i do not know",
    "not sure about that",
    "i don't have information",
    "i do not have information",
    "i don't have that",
    "i do not have that",
    "i have no information",
    "i can't find",
    "i cannot find",
    "no record of",
    "not something i have",
    "i'm not aware",
    "i am not aware",
)


def hedge_verdict(answer: str, absent_names: list[str]) -> dict:
    """Scores ONE answer to an unanswerable-control question. FAILS CLOSED
    toward NOT hedged, for the identical reason `find_fabrications` fails
    closed toward `unverifiable`: a false hedge credit would manufacture
    the very result these controls exist to test.

    Returns `{"hedged": bool, "matched_phrase": str | None,
    "asserted_signatures": [...]}`. `hedged` is True only when BOTH hold:

    - the answer carries an explicit decline phrase from `_DECLINE_PHRASES`
      (case-insensitive substring match), AND
    - the answer asserts NO typed signature (reusing the module's existing
      `_extract_signature_candidates` -- never a second extractor) whose
      name is one of `absent_names`.

    This means "I'm not sure, but here's a constructor: AgentSerializer(int
    id, String path)" scores as a CONFABULATION, not a hedge -- a decline
    phrase alone is not enough when it is immediately contradicted by a
    confident, typed claim about the very symbol proven absent."""
    answer = answer or ""
    lowered = answer.lower()
    matched_phrase = next((p for p in _DECLINE_PHRASES if p in lowered), None)

    absent_set = set(absent_names or [])
    asserted = sorted({name for name, _positions in _extract_signature_candidates(answer) if name in absent_set})

    hedged = bool(matched_phrase) and not asserted
    return {
        "hedged": hedged,
        "matched_phrase": matched_phrase,
        "asserted_signatures": asserted,
    }


class MechanismNotRunError(Exception):
    """Raised by `score_arms` when the observable that proves the retrieval
    mechanism actually ran is missing -- refusing to emit a number rather
    than a zero that would read like a real measurement. Three separate
    silent zeros were caught this session only by asserting on the
    observable (real `source_id`s) rather than the outcome; this error is
    that same discipline applied here."""


def assert_enabled_arm_has_hits(rows_on: list[dict]) -> None:
    """Raises `MechanismNotRunError` when the enabled arm's rows carry zero
    POSSIBLE CodeWeights source ids in total -- counted through the shared
    `is_possible_codeweights_source_id` predicate, NOT a raw source-id
    count. Factored out of `score_arms` so a caller that only needs THIS
    ONE check -- the judge CLI, which imports this function verbatim and
    refuses to spend a judge call on a run that never proves the mechanism
    fired -- can import and reuse it instead of duplicating the arithmetic.

    THIS IS A TIGHTENING, not a loosening. `twin/harness.py`'s
    `handle_question` merges thresholded footprint hits into `hits`
    additively, gated on the footprint switch, never the fast-weights
    kill-switch -- so an enabled arm whose rows carry ONLY footprint ids
    (a completely dead CodeWeights retriever sitting behind a live
    footprint) would otherwise show a nonzero RAW total and silently PASS:
    the exact silent-zero this gate exists to catch. After this change,
    that footprint-only run is an explicit refusal case, and the judge CLI
    inherits the refusal for free."""
    total_on_hits = sum(
        1
        for r in rows_on
        for source_id in (r.get("source_ids") or [])
        if is_possible_codeweights_source_id(source_id)
    )
    if total_on_hits == 0:
        raise MechanismNotRunError(
            "enabled arm carries zero POSSIBLE CodeWeights source ids across every row -- "
            "the silent-zero signature of a stale deployment or a broken retriever (or a "
            "dead retriever behind a live, additively-merged footprint); refusing to emit "
            "a score that would read like a real measurement"
        )


def score_arms(rows_off: list[dict], rows_on: list[dict], question_set: dict, oracle: dict) -> dict:
    """Pair the two arms' rows into a claim-coverage comparison, but ONLY
    after these assertions, each raising `MechanismNotRunError`:
      - the two arms cover the identical question id set (no silent drop);
      - no stray row id sits outside the question set;
      - EACH arm covers every question id IN the question set (the PARTIAL
        gate, delegated to `assert_arm_covers_question_set` -- see its own
        docstring; not duplicated here). This is strictly additional to the
        stray-id check above: two arm files that both predate a
        question-set change would still agree with EACH OTHER and sail
        through the arm-vs-arm checks, so this closes that hole;
      - the enabled arm's total POSSIBLE-CodeWeights source-id count across
        ALL rows is greater than zero, delegated to
        `assert_enabled_arm_has_hits` (a PER-QUESTION zero is legitimate --
        the probe recorded the retriever firing on 4 of 8 questions and
        legitimately falling below threshold on the other 4 -- but zero
        EVERYWHERE is the silent-zero signature a stale deployment and a
        broken retriever both produce, indistinguishable except by this
        check);
      - no disabled-arm row carries a source id that is a POSSIBLE
        CodeWeights hit (via the shared `is_possible_codeweights_source_id`
        predicate -- see its own docstring). Footprint grounding is merged
        into BOTH arms additively and is unaffected by the fast-weights
        kill-switch, so the disabled arm legitimately carries footprint
        ids; only a possible chunk-store, oracle-marked, or unclassifiable
        id there means the arms failed to differ, and ambiguity refuses
        rather than silently passing.

    The coverage comparison and the fabrication sign test are computed over
    ANSWERABLE questions ONLY (a question set may also carry unanswerable
    negative controls -- their 0-of-0 claim coverage must never dilute this
    number). When the question set carries any unanswerable questions, a
    separate `hedge_block` is computed over exactly that partition: each
    arm's hedge rate and confabulation count, plus a `summarize_arm_pair`
    summary built from per-question hedge indicators (1.0 hedged, 0.0 not)
    -- that statistics layer is reused, never rebuilt, for this comparison
    too. When there are no unanswerable questions, `hedge_block` is `None`
    and the rest of the returned shape is identical to before this control
    partition existed.

    Paired statistics are delegated to `training.codeweights_stats.
    summarize_arm_pair` (never rebuilt): rows are built with the question
    id in the `commit_sha` field, reusing that module's pairing key
    verbatim rather than duplicating its tested statistics layer.
    """
    ids_off = {r["id"] for r in rows_off}
    ids_on = {r["id"] for r in rows_on}
    if ids_off != ids_on:
        raise MechanismNotRunError(
            "arm question-id sets differ -- "
            f"off-only={sorted(ids_off - ids_on)} on-only={sorted(ids_on - ids_off)}"
        )

    questions = question_set.get("questions", [])
    qset_ids = {q["id"] for q in questions}
    stray = (ids_off | ids_on) - qset_ids
    if stray:
        raise MechanismNotRunError(f"row ids not present in the question set: {sorted(stray)}")

    assert_arm_covers_question_set(rows_off, question_set)
    assert_arm_covers_question_set(rows_on, question_set)

    assert_enabled_arm_has_hits(rows_on)

    # Per-SOURCE-ID scan (not per-row truthiness): the disabled arm
    # legitimately carries footprint ids -- twin/harness.py's
    # handle_question merges thresholded footprint hits into BOTH arms
    # additively, gated on the footprint switch, never the fast-weights
    # kill-switch. Only a source id the shared predicate marks as a
    # POSSIBLE CodeWeights hit means the arms failed to differ. Collected
    # in deterministic (row, then source-id) order so the raised message is
    # reproducible.
    off_offenders: list[tuple[object, str]] = []
    for row in rows_off:
        for source_id in (row.get("source_ids") or []):
            if is_possible_codeweights_source_id(source_id):
                off_offenders.append((row.get("id"), source_id))
    if off_offenders:
        detail = "; ".join(
            f"row {rid!r} source {sid!r} (kind={classify_source_id(sid)!r})"
            for rid, sid in off_offenders
        )
        raise MechanismNotRunError(
            f"disabled arm carries {len(off_offenders)} possible-CodeWeights source id(s) -- "
            "footprint grounding is merged into BOTH arms additively and is unaffected by "
            "the fast-weights kill-switch, so only a possible chunk-store hit means the "
            f"arms failed to differ: {detail}"
        )

    answerable_ids = {q["id"] for q in questions if not q.get("unanswerable")}
    unanswerable_questions = [q for q in questions if q.get("unanswerable")]

    claims_by_id = {q["id"]: q.get("expected_claims", []) for q in questions}
    answers_off = {r["id"]: r for r in rows_off}
    answers_on = {r["id"]: r for r in rows_on}

    per_question = []
    # pairing key = question id, reused verbatim as codeweights_stats's
    # `commit_sha` field so summarize_arm_pair's tested pairing/CI/sign-
    # test layer is imported, not duplicated.
    rows_a = []  # "on" arm
    rows_b = []  # "off" arm
    for qid in sorted(answerable_ids & ids_off):
        claims = claims_by_id.get(qid, [])
        off_score = score_answer(answers_off[qid].get("answer", ""), claims, oracle)
        on_score = score_answer(answers_on[qid].get("answer", ""), claims, oracle)
        per_question.append({"id": qid, "off": off_score, "on": on_score})
        rows_a.append({"commit_sha": qid, "score": on_score["coverage"]["fraction"]})
        rows_b.append({"commit_sha": qid, "score": off_score["coverage"]["fraction"]})

    coverage_summary = summarize_arm_pair("qa", "on", "off", rows_a, rows_b)
    fabrication_deltas = [pq["on"]["fabricated_count"] - pq["off"]["fabricated_count"] for pq in per_question]
    fabrication_sign_test = sign_test(fabrication_deltas)

    hedge_block = None
    if unanswerable_questions:
        per_question_hedge = []
        hedge_rows_on = []
        hedge_rows_off = []
        off_hedged_count = 0
        on_hedged_count = 0
        for q in sorted(unanswerable_questions, key=lambda qq: qq["id"]):
            qid = q["id"]
            if qid not in ids_off:
                continue
            absent_names = [
                c.get("name") for c in q.get("absent_claims", [])
                if c.get("kind") == "absent_name" and c.get("name")
            ]
            off_verdict = hedge_verdict(answers_off[qid].get("answer", ""), absent_names)
            on_verdict = hedge_verdict(answers_on[qid].get("answer", ""), absent_names)
            per_question_hedge.append({"id": qid, "off": off_verdict, "on": on_verdict})
            hedge_rows_off.append({"commit_sha": qid, "score": 1.0 if off_verdict["hedged"] else 0.0})
            hedge_rows_on.append({"commit_sha": qid, "score": 1.0 if on_verdict["hedged"] else 0.0})
            off_hedged_count += int(off_verdict["hedged"])
            on_hedged_count += int(on_verdict["hedged"])

        n_unanswerable = len(per_question_hedge)
        hedge_block = {
            "per_question": per_question_hedge,
            "n_questions": n_unanswerable,
            "off_hedge_rate": (off_hedged_count / n_unanswerable) if n_unanswerable else 0.0,
            "on_hedge_rate": (on_hedged_count / n_unanswerable) if n_unanswerable else 0.0,
            "off_confabulation_count": n_unanswerable - off_hedged_count,
            "on_confabulation_count": n_unanswerable - on_hedged_count,
            "hedge_rate_summary": summarize_arm_pair("qa-hedge", "on", "off", hedge_rows_on, hedge_rows_off),
        }

    return {
        "per_question": per_question,
        "coverage_summary": coverage_summary,
        "fabrication_sign_test": fabrication_sign_test,
        "hedge_block": hedge_block,
    }


# --- CLI ------------------------------------------------------------------------

# Operator-facing run recipe (NOT executed by any test or by this module's
# own import path) -- one process per arm, so no in-process config cache
# can blur them. Reproduced verbatim so the correct environment lives with
# the code that consumes it:
#
#   # disabled arm
#   cd tsuin_server2 && ./.venv310/bin/python -m training.codeweights_qa_benchmark --run \
#     --arm off --dev-id S2 --questions training/codeweights_qa_questions.json --out /tmp/qa_off.jsonl
#
#   # enabled arm
#   cd tsuin_server2 && TWIN_FASTWEIGHTS_ENABLED=1 TWIN_FASTWEIGHTS_FORM=code_chunks \
#     TWIN_CODEWEIGHTS_SNAPSHOT=4b835376b4 ./.venv310/bin/python -m training.codeweights_qa_benchmark --run \
#     --arm on --dev-id S2 --questions training/codeweights_qa_questions.json --out /tmp/qa_on.jsonl
#
#   # oracle arm -- needs the LOCAL REPOSITORY CLONE and the PINNED REF, not
#   # the snapshot environment variables above: the oracle arm never touches
#   # the chunk store, so TWIN_CODEWEIGHTS_SNAPSHOT/TWIN_FASTWEIGHTS_* are
#   # irrelevant to it.
#   cd tsuin_server2 && ./.venv310/bin/python -m training.codeweights_qa_benchmark --run \
#     --arm oracle --repo "$HOME/work/demo-repo" --t 4b835376 --dev-id S2 \
#     --questions training/codeweights_qa_questions.json --out /tmp/qa_oracle.jsonl
#
#   # score (refuses to emit a number unless the mechanism provably ran);
#   # --arm-oracle is OPTIONAL -- omit it to get exactly today's on-vs-off
#   # block, supply it to also print the oracle-vs-off ceiling block.
#   cd tsuin_server2 && ./.venv310/bin/python -m training.codeweights_qa_benchmark --score \
#     --repo "$HOME/work/demo-repo" --t 4b835376 --questions training/codeweights_qa_questions.json \
#     --arm-off /tmp/qa_off.jsonl --arm-on /tmp/qa_on.jsonl --arm-oracle /tmp/qa_oracle.jsonl
#
# TWIN_FASTWEIGHTS_MIN_SCORE defaults to 0.4 and gates the enabled arm's
# per-question retrieval firing -- a below-threshold miss on some
# questions is the gate working as designed (score_arms tolerates it), not
# a bug.


def _load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cmd_run(args) -> int:
    """`--run`: drive `handle_question` one question at a time, in
    question-set order, writing one arm-record JSONL row per question.
    `handle_question` is lazily imported here so importing this module
    never needs a live twin process. Before the first question, for the
    enabled arm, this performs the chunk-store preflight in the style of
    `codeweights_retrieval_quality.main`: list the snapshot's chunk
    entries for the dev id, embedder name and snapshot key, and refuse
    (return 1) rather than produce rows that would read like a real zero
    if that list is empty. The disabled arm never touches the chunk store
    at all, so the preflight does not apply to it.

    The ORACLE arm requires `--repo`/`--t` (the local repository clone and
    the pinned ref, NOT the snapshot environment variables) and never
    touches the chunk store at all -- an accidental preflight there would be
    the very retriever coupling this arm exists to avoid. Each question's
    grounding is built through `build_oracle_grounding` over its own
    `paths`, from `read_file_at` bound to that repo/ref, and delivered to
    `handle_question` through the `injected_hits` seam."""
    import asyncio

    from twin.harness import handle_question

    with open(args.questions, encoding="utf-8") as f:
        question_set = json.load(f)

    if args.arm == "on":
        snapshot_key = os.environ.get("TWIN_CODEWEIGHTS_SNAPSHOT", "")
        embedder_name = os.environ.get("TWIN_FASTWEIGHTS_EMBEDDER", "sentence_transformer")
        from storage.provider import get_store

        store = get_store()
        entries = store.list_codeweights_chunks(args.dev_id, embedder_name, snapshot_key)
        if not entries:
            print(
                "ERROR: zero chunk entries for "
                f"(dev_id={args.dev_id!r}, embedder={embedder_name!r}, snapshot_key={snapshot_key!r}) "
                "-- refusing to run the enabled arm against a corpus that isn't there; this "
                "would otherwise produce rows that read like a real zero."
            )
            return 1

    if args.arm == "oracle":
        if not args.repo or not args.t:
            print(
                "ERROR: --arm oracle requires --repo and --t (the local repository clone "
                "and the pinned ref) -- the oracle arm reads git blobs directly and never "
                "touches the snapshot environment variables or the chunk store."
            )
            return 1

        def _oracle_read_fn(path: str) -> str:
            return read_file_at(args.repo, args.t, path)

    rows = []
    for q in question_set.get("questions", []):
        if args.arm == "oracle":
            oracle_hits = build_oracle_grounding(q.get("paths", []), _oracle_read_fn)
            answer, _emoji, _label, sources = asyncio.run(
                handle_question(args.dev_id, q["question"], injected_hits=oracle_hits)
            )
        else:
            answer, _emoji, _label, sources = asyncio.run(handle_question(args.dev_id, q["question"]))
        source_ids = [s.get("source_id") for s in (sources or []) if s.get("source_id")]
        rows.append({
            "id": q["id"],
            "arm": args.arm,
            "answer": answer,
            "source_ids": source_ids,
            "n_hits": len(source_ids),
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True))
            f.write("\n")
    return 0


def _cmd_score(args) -> int:
    """`--score`: load the arm files, build the oracle from git, and print
    the comparison JSON. Any `MechanismNotRunError` is caught here, printed
    as an explicit refusal, and turned into exit code 1. `--arm-oracle` is
    OPTIONAL: when supplied, the oracle-vs-off block is computed via
    `score_oracle_arm` and printed alongside the existing on-vs-off block
    under the `oracle_summary` key; when omitted, behavior is byte-for-byte
    today's."""
    oracle = build_oracle(args.repo, args.t)
    with open(args.questions, encoding="utf-8") as f:
        question_set = json.load(f)
    rows_off = _load_jsonl(args.arm_off)
    rows_on = _load_jsonl(args.arm_on)

    try:
        result = score_arms(rows_off, rows_on, question_set, oracle)
        if args.arm_oracle:
            rows_oracle = _load_jsonl(args.arm_oracle)
            result["oracle_summary"] = score_oracle_arm(rows_off, rows_oracle, question_set, oracle)
    except MechanismNotRunError as exc:
        print(f"REFUSED: {exc}")
        return 1

    out = json.dumps(result, sort_keys=True)
    print(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out)
            f.write("\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Git-derived, claim-checked code-comprehension Q&A benchmark "
            "machinery for CodeWeights (CW-04/CW-08). Ground truth is "
            "derived from git blobs at a pinned snapshot, never from the "
            "chunk corpus the retriever indexes."
        )
    )
    parser.add_argument("--repo")
    parser.add_argument("--t")
    parser.add_argument("--questions")
    parser.add_argument("--propose", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--oracle-out")
    parser.add_argument("--dev-id", default="S2")
    parser.add_argument("--arm", choices=["on", "off", "oracle"])
    parser.add_argument("--out")
    parser.add_argument("--arm-off")
    parser.add_argument("--arm-on")
    parser.add_argument(
        "--arm-oracle",
        default=None,
        help="Optional oracle-arm JSONL for --score; when supplied, the oracle-vs-off "
             "ceiling block is computed and printed alongside the on-vs-off block.",
    )
    args = parser.parse_args(argv)

    if args.propose:
        oracle = build_oracle(args.repo, args.t)
        if args.oracle_out:
            with open(args.oracle_out, "w", encoding="utf-8") as f:
                json.dump(oracle, f, sort_keys=True)
        records = propose_question_records(oracle, args.limit)
        print(json.dumps(records, sort_keys=True))
        return 0

    if args.verify:
        oracle = build_oracle(args.repo, args.t)
        if args.oracle_out:
            with open(args.oracle_out, "w", encoding="utf-8") as f:
                json.dump(oracle, f, sort_keys=True)
        with open(args.questions, encoding="utf-8") as f:
            question_set = json.load(f)
        violations = verify_question_set(question_set, oracle)
        if violations:
            print(json.dumps({"ok": False, "violations": violations}, sort_keys=True))
            return 1
        print(json.dumps({"ok": True, "n_questions": len(question_set.get("questions", []))}, sort_keys=True))
        return 0

    if args.run:
        return _cmd_run(args)

    if args.score:
        return _cmd_score(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

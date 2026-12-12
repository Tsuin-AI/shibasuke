"""Structural hypotheses for developer adjudication (v1.5 Phase D).

The differentiator: no surveyed tool (Cody, CodeScene, Understand,
Structure101, Sourcetrail) proactively PROPOSES structural claims for a
developer to confirm or refute. They are pull-only chat or passive dashboards.

Every hypothesis here is TEMPLATED FROM COMPUTED FACTS -- subsystem membership,
reference counts, in/out degree. The numbers come from the structural index,
not from a model. A model may later phrase a hypothesis more fluently, but it
may not invent one, because a hypothesis a developer is asked to confirm must
be traceable to something measured. That is the whole point of asking.

Each hypothesis carries `evidence`: the exact counts behind it, so the
developer adjudicates the claim rather than the phrasing, and a refutation
tells us which computed signal was misleading.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter


def _rows(conn: sqlite3.Connection, query: str, args: tuple = ()) -> list[tuple]:
    return conn.execute(query, args).fetchall()


def _short(path: str) -> str:
    """Display form: drop the layer dir and the jp/nihonsoft vendor prefix."""
    parts = [p for p in path.split("/")[1:] if p not in ("jp", "nihonsoft")]
    return "/".join(parts)


def _class_name(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".java")


def entry_point_hypotheses(db_path: str, limit: int = 5) -> list[dict]:
    """Files that reference many others but are referenced by none.

    In a reference graph that shape is characteristic of an entry point --
    something calls it from outside the indexed set (a servlet container, a
    main method, a config-driven load) so nothing inside points at it, while
    it reaches into the subsystem it drives.

    It is characteristic, NOT conclusive: dead code has the identical shape.
    Distinguishing "entry point" from "abandoned in 2015 and never deleted" is
    exactly what the author knows and static analysis cannot. That is the
    question worth his time."""
    conn = sqlite3.connect(db_path)
    try:
        out_deg = Counter(dict(_rows(conn, "SELECT src_path, COUNT(*) FROM edges GROUP BY src_path")))
        in_deg = Counter(dict(_rows(conn, "SELECT dst_path, COUNT(*) FROM edges GROUP BY dst_path")))
        subsystem = dict(_rows(conn, "SELECT path, subsystem_id FROM subsystems"))

        candidates = [
            (path, out)
            for path, out in out_deg.items()
            if in_deg.get(path, 0) == 0 and out >= 3
        ]
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))

        return [
            {
                "kind": "entry_point",
                "subject": path,
                "claim": (
                    f"`{_class_name(path)}` looks like an entry point: it references "
                    f"{out} other files in this codebase, and nothing in the codebase "
                    f"references it."
                ),
                "question": (
                    f"Is `{_class_name(path)}` an entry point called from outside "
                    f"(container, config, or script) -- or is it dead code?"
                ),
                "evidence": {
                    "references_out": out,
                    "referenced_by": 0,
                    "subsystem_id": subsystem.get(path),
                    "source_id": path,
                },
            }
            for path, out in candidates[:limit]
        ]
    finally:
        conn.close()


def hub_hypotheses(db_path: str, limit: int = 5) -> list[dict]:
    """Files many others depend on -- the load-bearing walls.

    For a modernisation plan this is the highest-value question in the
    codebase: these are the files a rewrite cannot touch casually, and the
    author is the only person who knows which of them are load-bearing by
    design versus by accident."""
    conn = sqlite3.connect(db_path)
    try:
        in_deg = Counter(dict(_rows(conn, "SELECT dst_path, COUNT(DISTINCT src_path) FROM edges GROUP BY dst_path")))
        subsystem = dict(_rows(conn, "SELECT path, subsystem_id FROM subsystems"))
        ranked = sorted(in_deg.items(), key=lambda pair: (-pair[1], pair[0]))

        return [
            {
                "kind": "hub",
                "subject": path,
                "claim": (
                    f"`{_class_name(path)}` is load-bearing: {count} other files in "
                    f"this codebase reference it."
                ),
                "question": (
                    f"Was `{_class_name(path)}` meant to be this central, or did it "
                    f"accumulate responsibilities over time?"
                ),
                "evidence": {
                    "referenced_by": count,
                    "subsystem_id": subsystem.get(path),
                    "source_id": path,
                },
            }
            for path, count in ranked[:limit]
        ]
    finally:
        conn.close()


def subsystem_hypotheses(db_path: str, limit: int = 5, min_size: int = 4) -> list[dict]:
    """A named cluster of files that reference each other more than the rest.

    The label is derived from the shared package path, so it describes WHERE
    the files live, not WHAT they are for. Purpose is precisely what has been
    lost with the author's memory, and precisely what he can restore in one
    sentence."""
    conn = sqlite3.connect(db_path)
    try:
        rows = _rows(conn, "SELECT subsystem_id, path, label FROM subsystems ORDER BY subsystem_id, path")
        by_id: dict[int, dict] = {}
        for sid, path, label in rows:
            entry = by_id.setdefault(sid, {"paths": [], "label": label})
            entry["paths"].append(path)

        internal = Counter()
        member_of = {path: sid for sid, path, _ in rows}
        for src, dst in _rows(conn, "SELECT src_path, dst_path FROM edges"):
            if member_of.get(src) is not None and member_of.get(src) == member_of.get(dst):
                internal[member_of[src]] += 1

        sized = [
            (sid, entry) for sid, entry in by_id.items() if len(entry["paths"]) >= min_size
        ]
        sized.sort(key=lambda pair: (-len(pair[1]["paths"]), pair[0]))

        out: list[dict] = []
        for sid, entry in sized[:limit]:
            paths = entry["paths"]
            examples = [_class_name(p) for p in paths[:4]]
            out.append(
                {
                    "kind": "subsystem",
                    "subject": f"subsystem-{sid}",
                    "claim": (
                        f"These {len(paths)} files form one subsystem -- they reference "
                        f"each other {internal.get(sid, 0)} times. They sit under "
                        f"`{entry['label']}` and include {', '.join(examples)}."
                    ),
                    "question": (
                        f"What was this group of {len(paths)} files FOR? The directory "
                        f"says where they live, not what job they did."
                    ),
                    "evidence": {
                        "files": len(paths),
                        "internal_references": internal.get(sid, 0),
                        "label": entry["label"],
                        "members": [_short(p) for p in paths[:12]],
                        "subsystem_id": sid,
                    },
                }
            )
        return out
    finally:
        conn.close()


def forge_hypotheses(db_path: str, findings_path: str, limit: int = 5) -> list[dict]:
    """Turn a SoftwareForge modernization finding into a question for the author.

    This is the seam between the two tools, and the reason both were run over
    the IDENTICAL file set. Forge reads the code and says what should change.
    It cannot say why the code is the way it is -- the author left in 2015 and
    the project has no history. Neither can the twin: asked "why does
    SimpleHttpsClient accept all TLS certificates", it correctly returns a gap
    rather than inventing a rationale.

    So a Forge finding is not routed to the model for an answer. It is routed
    to the ONE person who can close it, carrying the real indexed file and
    line range so the author is looking at actual source, not a path hint.

    Severity ordering is Forge's, not ours -- we are not re-scoring their
    assessment, only attaching the question they cannot answer."""
    try:
        with open(findings_path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []

    conn = sqlite3.connect(db_path)
    try:
        rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        findings = sorted(
            doc.get("findings", []),
            key=lambda f: (rank.get(str(f.get("severity", "")).upper(), 9), f.get("id", "")),
        )

        out: list[dict] = []
        for finding in findings[:limit]:
            # Prefer the exact classes Forge names in its own finding text: a
            # directory hint like jp/nihonsoft/aussiecat matches 384 files and
            # tells the author nothing about where to look.
            hint = finding.get("path_hint", "")
            named = finding.get("classes") or []
            rows = []
            for cls in named:
                rows += conn.execute(
                    "SELECT source_id, path FROM chunks WHERE path LIKE ? ORDER BY source_id",
                    (f"%/{cls}.java",),
                ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT source_id, path FROM chunks WHERE path LIKE ? ORDER BY source_id",
                    (f"%{hint}%",),
                ).fetchall()
            # Distinct files, so one large class does not fill the evidence list.
            seen: list[str] = []
            for _source_id, path in rows:
                if path not in seen:
                    seen.append(path)
            files = seen[:6]

            out.append(
                {
                    "kind": "forge_finding",
                    "subject": finding.get("id", "?"),
                    "claim": (
                        f"SoftwareForge flags this as {finding.get('severity','?')} "
                        f"({finding.get('category','?')}): {finding.get('title','?')}. "
                        + (
                            f"Named in the finding: {', '.join(named)}."
                            if named
                            else f"{len(seen)} indexed file(s) sit under {hint or 'the flagged area'}."
                        )
                    ),
                    "question": (
                        finding.get("why_the_author_matters")
                        or "Why is the code this way, and is changing it safe?"
                    ),
                    "evidence": {
                        "forge_id": finding.get("id"),
                        "severity": finding.get("severity"),
                        "category": finding.get("category"),
                        "indexed_files": len(seen),
                        "members": [_short(p) for p in files],
                    },
                }
            )
        return out
    finally:
        conn.close()


def propose(db_path: str, per_kind: int = 3, findings_path: str | None = None) -> list[dict]:
    """The full pending-claim queue, most adjudicable first.

    Ordered subsystem -> hub -> entry_point deliberately: 'what was this group
    FOR' is the question only the author can answer and the one whose answer
    is worth the most to a modernisation plan. Entry-point questions are
    cheapest to verify from the code, so they go last."""
    findings_path = findings_path or os.environ.get("ARCH_FORGE", "forge_findings.json")
    # Forge findings lead: they are the highest-stakes questions in the queue,
    # because a modernization plan is already committed to acting on them.
    # Forge findings are NOT capped at per_kind. A modernization plan is
    # already committed to acting on every one of them, so each is a question
    # the author should see -- unlike the structural hypotheses, where the
    # top few are representative of a long tail.
    queue = (
        forge_hypotheses(db_path, findings_path, limit=20)
        + subsystem_hypotheses(db_path, limit=per_kind)
        + hub_hypotheses(db_path, limit=per_kind)
        + entry_point_hypotheses(db_path, limit=per_kind)
    )
    for idx, item in enumerate(queue):
        item["id"] = f"H{idx + 1:02d}"
        item["status"] = "pending"
    return queue

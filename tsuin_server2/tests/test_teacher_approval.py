"""The SHARED approval contract: one schema, one reader, one rule about who may write it.

This module exists because the same rule was, until now, pinned only inside ONE campaign's
suite (``test_run_cmx_resume.py``), and so did not bind the next agent. On 2026-09-21 two
executors met the same malformed-approval situation an hour apart and did opposite things: the
cmx executor REFUSED to repair the record and handed it back; the g0a executor repaired its own
approval record and then ran on it. The rule must not depend on which agent draws the task.

Every behaviour here ships a NEGATIVE control beside its CLEAN POSITIVE -- a gate that cannot
fail and a gate that cannot pass are both defects.

  * **the READ gate** PASSES on a canonical record. NEGATIVES: missing words HALT; blank words
    HALT; a missing option HALTs; an option outside the campaign's own set HALTs; a prereg sha
    that is not the prereg on disk HALTs; a missing file HALTs; a file that is not an object
    HALTs; a campaign-specific licence key (``approves_resume``) missing HALTs.
  * **the WRITE check** (:func:`teacher_approval.validate`) catches each omission at the moment
    the record is written -- one negative per required field -- and returns ``[]`` on a clean
    canonical record.
  * **the ALIAS decision** is pinned BOTH ways: the reader ACCEPTS a documented legacy spelling
    and REPORTS it (never silently); the writer REJECTS it. A canonical key and an alias that
    DISAGREE HALT on both sides. ``option_chosen`` has no aliases, so a record that spells the
    option anything else HALTs even though the decision is plainly written in the file.
  * **the halt message** names the missing key, names the ORCHESTRATOR as the owner of the
    repair, and says an EXECUTOR may not do it.
  * **the one-writer rule** is enforced structurally as well as textually: the shared module
    contains NO writer, so no agent can reach for a helper that "just fixes" the record.
  * **history is not rewritten**: the finished campaigns' records are untouched, and the
    spellings the module's docstring claims history used are checked against what is on disk.

GPU-free, torch-free, network-free.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "tsuin_server2" / "training"
QUICK = REPO_ROOT / ".planning" / "quick"
CMX_DIR = QUICK / "260921-cmx-where-compaction-starts-to-cost"
G0A_DIR = QUICK / "260921-g0a-measure-the-ship-path-vs-campaign-path-w"

for _p in (str(TRAINING_DIR), str(TRAINING_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teacher_approval as ta  # noqa: E402

MODULE_SRC = (TRAINING_DIR / "teacher_approval.py").read_text(encoding="utf-8")

# The campaigns whose approvals are HISTORY and are not to be touched. oc5 recorded none.
FINISHED = {
    "260913-jo2": QUICK / "260913-jo2-teacher-dpo-layer-localization-sweep",
    "260915-d1r": QUICK / "260915-d1r-teacher-correction-mechanism-sft-vs-dpo-",
    "260915-q8i": QUICK / "260915-q8i-dpo-that-does-not-degrade-the-sft-adapte",
    "260916-mkg": QUICK / "260916-mkg-settle-gentle-vs-sft-at-n-8",
    "260917-njk": QUICK / "260917-njk-few-shot-retrieval-vs-training-at-tiny-c",
    "260918-rk8": QUICK / "260918-rk8-gentle-dpo-on-njk-sft-adapters-at-n-16-a",
    "260919-cfq": QUICK / "260919-cfq-gentle-vs-sft-at-n-64-with-8-seeds",
    "260920-t4c": QUICK / "260920-t4c-retrain-on-compact-to-fit-the-t4-budget",
    "260920-twn": QUICK / "260920-twn-wire-x64-dpo-into-the-teacher-twin-train",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture()
def prereg(tmp_path: Path) -> Path:
    p = tmp_path / "prereg.json"
    p.write_text(json.dumps({"design": "a rehearsal prereg, never a result"}), encoding="utf-8")
    return p


def record(prereg: Path, **over) -> dict:
    """A CLEAN canonical base record. Every negative below is this, minus one thing."""
    rec = {
        "schema_version": ta.SCHEMA_VERSION,
        "task": "260921-zzz",
        "checkpoint": "T3 (live GPU run)",
        "approval_words": "Let's run both",
        "option_chosen": "C",
        "option_meaning": "4 seeds per arm, ~1.8 GPU-h",
        "prereg_json_sha256": _sha(prereg),
        "cap_gpu_h": 2.1,
        "box": "tsuin-zzz (us-central1-b)",
        "approved_by": "user (relayed by orchestrator)",
        "approved_utc": "2026-09-21T20:14:05Z",
        "recorded_utc": "2026-09-21T20:14:05Z",
        "question_context": "User was shown options A/B/C/D and what each buys.",
        "corrections": [],
    }
    for k, v in over.items():
        if v is ...:
            rec.pop(k, None)
        else:
            rec[k] = v
    return rec


def write(tmp_path: Path, rec: dict, campaign: str = "260921-zzz") -> Path:
    p = tmp_path / f"{campaign}-APPROVAL.json"
    p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return p


def gate(tmp_path: Path, prereg: Path, rec: dict, **kw) -> dict:
    write(tmp_path, rec)
    return ta.load_and_gate(tmp_path, "260921-zzz", prereg, options={"A", "B", "C", "D"}, **kw)


# ===========================================================================
# the READ gate: one clean positive, and a negative per way it can be wrong
# ===========================================================================
def test_positive_a_canonical_record_passes(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg))
    assert rep["pass"] is True and rep["exit"] == 0, rep["failures"]
    assert rep["reason"] == "ok"
    assert rep["failures"] == [] and rep["warnings"] == [] and rep["aliases_used"] == []
    assert rep[ta.WORDS] == "Let's run both" and rep[ta.OPTION] == "C"
    assert rep[ta.CAP] == 2.1 and rep["source"] == "the base approval"
    assert rep["halt_message"] is None


def test_negative_missing_words_halts(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, approval_words=...))
    assert rep["pass"] is False and rep["exit"] == ta.DEFAULT_EXIT
    assert any("approval_words is missing" in f for f in rep["failures"])


def test_negative_blank_words_halt(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, approval_words="   "))
    assert rep["pass"] is False
    assert any("approval_words is empty" in f for f in rep["failures"])


def test_negative_missing_option_halts(tmp_path, prereg):
    """The 260921-cmx halt, in one line: the decision was recorded in full, the option key was
    not, and the gate had nothing to read."""
    rep = gate(tmp_path, prereg, record(prereg, option_chosen=...))
    assert rep["pass"] is False
    assert any("option_chosen is missing" in f for f in rep["failures"])


def test_negative_an_option_outside_the_campaigns_set_halts(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, option_chosen="Z"))
    assert rep["pass"] is False
    assert any("is not one of ['A', 'B', 'C', 'D']" in f for f in rep["failures"])


def test_negative_a_mismatched_prereg_sha_halts(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, prereg_json_sha256="0" * 64))
    assert rep["pass"] is False
    assert rep["reason"] == "approval_does_not_match_this_prereg"
    assert any("prereg_json_sha256" in f and "on-box prereg" in f for f in rep["failures"])


def test_negative_no_approval_file_halts(tmp_path, prereg):
    rep = ta.load_and_gate(tmp_path, "260921-zzz", prereg)
    assert rep["pass"] is False and rep["reason"] == "no_approval_file"
    assert ta.OWNER_NOTICE in rep["msg"]


def test_negative_an_approval_that_is_not_a_json_object_halts(tmp_path, prereg):
    (tmp_path / "260921-zzz-APPROVAL.json").write_text("[1, 2, 3]", encoding="utf-8")
    rep = ta.load_and_gate(tmp_path, "260921-zzz", prereg)
    assert rep["pass"] is False and rep["reason"] == "approval_is_malformed"


def test_negative_a_campaign_licence_key_that_is_absent_halts(tmp_path, prereg):
    """cmx's shape: --resume is a NEW spend shape, so the words must license it EXPLICITLY."""
    clean = gate(tmp_path, prereg, record(prereg, approves_resume=True),
                 require=("approves_resume",))
    assert clean["pass"] is True, clean["failures"]
    rep = gate(tmp_path, prereg, record(prereg), require=("approves_resume",))
    assert rep["pass"] is False
    assert any("approves_resume" in f for f in rep["failures"])


def test_negative_a_box_the_words_never_licensed_halts(tmp_path, prereg):
    assert gate(tmp_path, prereg, record(prereg), require_box="tsuin-zzz")["pass"] is True
    rep = gate(tmp_path, prereg, record(prereg), require_box="tsuin-s2")
    assert rep["pass"] is False
    assert any("the approved box is" in f for f in rep["failures"])


# ===========================================================================
# the WRITE check: the malformed record is caught when it is WRITTEN
# ===========================================================================
def test_validate_passes_a_clean_canonical_record(prereg):
    assert ta.validate(record(prereg)) == []


@pytest.mark.parametrize("field", list(ta.SCHEMA_REQUIRED_BASE) + list(ta.SCHEMA_REQUIRED_GPU))
def test_validate_catches_each_omission_at_write_time(prereg, field):
    problems = ta.validate(record(prereg, **{field: ...}))
    assert any(p.startswith(f"{field} is missing") for p in problems), problems


def test_validate_catches_blank_words_at_write_time(prereg):
    assert any("approval_words is empty" in p
               for p in ta.validate(record(prereg, approval_words="  ")))


def test_validate_catches_a_missing_corrections_array(prereg):
    assert any("corrections is missing" in p for p in ta.validate(record(prereg, corrections=...)))


def test_validate_recurses_into_corrections(prereg):
    bad = record(prereg, corrections=[{"id": 1, "approval_words": "go"}])
    problems = ta.validate(bad)
    assert any(p.startswith("corrections[0]: option_chosen is missing") for p in problems)
    assert any(p.startswith("corrections[0]: prereg_json_sha256 is missing") for p in problems)


def test_validate_drops_the_cap_and_box_for_a_gpu_free_campaign(prereg):
    rec = record(prereg, cap_gpu_h=..., box=...)
    assert ta.validate(rec, gpu=False) == []
    assert ta.validate(rec, gpu=True) != []


def test_validate_rejects_an_option_outside_the_campaigns_set(prereg):
    assert any("is not one of" in p
               for p in ta.validate(record(prereg, option_chosen="Z"), options={"A", "C"}))


def test_validate_rejects_a_sha_that_is_not_a_sha(prereg):
    assert any("is not a 64-hex sha256" in p
               for p in ta.validate(record(prereg, prereg_json_sha256="nope")))


# ===========================================================================
# the ALIAS decision, pinned in both directions
# ===========================================================================
def test_the_alias_table_is_closed_and_option_chosen_has_no_aliases():
    assert ta.OPTION not in ta.ALIASES, \
        "option_chosen has only ever had one spelling; inventing alternates would create the " \
        "disagreement this module exists to end"
    assert ta.ALIASES[ta.WORDS] == ("approval_text", "user_choice_verbatim",
                                    "orchestrators_decision_verbatim")
    assert "prereg_sha256" in ta.ALIASES[ta.PREREG_SHA]


@pytest.mark.parametrize("alias", ["approval_text", "user_choice_verbatim",
                                   "orchestrators_decision_verbatim"])
def test_the_reader_ACCEPTS_a_legacy_spelling_and_SAYS_SO(tmp_path, prereg, alias):
    """The 260921-g0a halt, in one line. The reader accepts history -- and never coerces it
    silently: the alias it used is named in `warnings` and in `aliases_used`."""
    rep = gate(tmp_path, prereg, record(prereg, approval_words=..., **{alias: "Let's run both"}))
    assert rep["pass"] is True, rep["failures"]
    assert rep[ta.WORDS] == "Let's run both"
    assert {"canonical": ta.WORDS, "found_under": alias} in rep["aliases_used"]
    assert any(alias in w for w in rep["warnings"])


def test_the_WRITER_rejects_the_same_legacy_spelling(prereg):
    problems = ta.validate(record(prereg, approval_words=..., approval_text="Let's run both"))
    assert any("legacy key 'approval_text'" in p for p in problems), problems


def test_a_canonical_key_and_an_alias_that_DISAGREE_halt_on_both_sides(tmp_path, prereg):
    rec = record(prereg, approval_words="Let's run both", approval_text="A")
    rep = gate(tmp_path, prereg, rec)
    assert rep["pass"] is False
    assert any("DISAGREE" in f for f in rep["failures"])
    assert any("DISAGREE" in p for p in ta.validate(rec))


def test_an_alias_that_AGREES_is_not_a_failure(tmp_path, prereg):
    """260921-g0a's repaired record keeps both keys with byte-identical values. That must pass
    -- the disclosure is the point, not the duplication."""
    rec = record(prereg, approval_words="Let's run both", approval_text="Let's run both")
    assert gate(tmp_path, prereg, rec)["pass"] is True
    assert ta.validate(rec) == []


def test_an_undocumented_spelling_is_NOT_accepted(tmp_path, prereg):
    """The alias table is CLOSED. A plausible-looking new spelling is not silently adopted."""
    rep = gate(tmp_path, prereg, record(prereg, approval_words=..., user_said="Let's run both"))
    assert rep["pass"] is False
    assert any("approval_words is missing" in f for f in rep["failures"])


def test_an_option_under_any_other_spelling_still_halts(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, option_chosen=..., chosen_option="C",
                                        user_choice_description="option C"))
    assert rep["pass"] is False
    assert any("option_chosen is missing" in f for f in rep["failures"])


# ===========================================================================
# the halt message names the FIX and the OWNER
# ===========================================================================
def test_the_halt_message_names_the_missing_key_the_owner_and_who_may_not(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg, option_chosen=...))
    msg = rep["halt_message"]
    assert "option_chosen is missing" in msg
    assert "the ORCHESTRATOR must repair this record" in msg
    assert "An EXECUTOR may NOT write, repair, or add a key to an approval record" in msg
    assert "not even a key name that changes no word, no option, no cap, no box and no sha" in msg
    assert "approved its own run" in msg
    assert "NO GPU work may start" in msg
    assert "260921-zzz-APPROVAL.json" in msg


def test_every_halting_shape_carries_the_owner_notice(tmp_path, prereg):
    shapes = [record(prereg, approval_words=...), record(prereg, option_chosen=...),
              record(prereg, approval_words="  "), record(prereg, prereg_json_sha256="0" * 64),
              record(prereg, option_chosen="Z")]
    for rec in shapes:
        rep = gate(tmp_path, prereg, rec)
        assert rep["pass"] is False
        assert ta.OWNER_NOTICE in rep["halt_message"]


# ===========================================================================
# the ONE-WRITER rule -- ported here so it binds every campaign, not just cmx's
# ===========================================================================
def test_the_one_writer_rule_is_stated_verbatim_in_the_shared_module():
    """Ported VERBATIM from tsuin_server2/tests/test_run_cmx_resume.py, where it was a docstring
    in one campaign's suite and therefore did not bind the next agent."""
    assert ta.ONE_WRITER_RULE == (
        "An EXECUTOR may not write or repair an approval record; the ORCHESTRATOR does. "
        "A committed guard: the executor did not, and may not, write this approval.")
    assert "the executor did not, and may not, write this approval" in ta.ONE_WRITER_RULE


def test_the_shared_module_contains_NO_writer():
    """Structural, not just textual: there is no helper an executor could reach for. The reader
    can read, validate and refuse -- it cannot create or mutate an approval file."""
    tree = ast.parse(MODULE_SRC)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in {
                    "write_text", "write_bytes", "touch", "unlink", "rename", "replace",
                    "mkdir", "dump"}:
                if not (isinstance(fn.value, ast.Name) and fn.value.id == "str"):
                    offenders.append(fn.attr)
            if isinstance(fn, ast.Name) and fn.id == "open":
                mode = [a.value for a in node.args[1:] if isinstance(a, ast.Constant)]
                if any("w" in str(m) or "a" in str(m) for m in mode):
                    offenders.append("open(mode=w)")
    assert offenders == [], f"teacher_approval must not be able to write: {offenders}"


def test_the_gate_report_carries_the_rule_so_a_runner_prints_it(tmp_path, prereg):
    rep = gate(tmp_path, prereg, record(prereg))
    assert rep["one_writer_rule"] == ta.ONE_WRITER_RULE


def test_the_reader_does_not_touch_the_record_it_reads(tmp_path, prereg):
    path = write(tmp_path, record(prereg, option_chosen=...))
    before = _sha(path)
    for _ in range(3):
        ta.load_and_gate(tmp_path, "260921-zzz", prereg, options={"C"})
    assert _sha(path) == before, "a gate that repairs what it reads has approved its own run"


# ===========================================================================
# correction selection: a post-data correction gets its OWN approval
# ===========================================================================
def test_a_correction_pinned_to_the_prereg_on_disk_is_the_record_that_is_read(tmp_path, prereg):
    base = record(prereg, prereg_json_sha256="1" * 64, approval_words="A", option_chosen="A",
                  corrections=[dict(record(prereg), approval_words="Let's run both",
                                    option_chosen="C", corrections=None)])
    base["corrections"][0].pop("corrections")
    rep = gate(tmp_path, prereg, base)
    assert rep["pass"] is True, rep["failures"]
    assert rep["source"] == "corrections[0]"
    assert rep[ta.WORDS] == "Let's run both" and rep[ta.OPTION] == "C"


def test_when_NO_record_is_pinned_to_the_prereg_on_disk_the_gate_halts(tmp_path, prereg):
    base = record(prereg, prereg_json_sha256="1" * 64,
                  corrections=[{"id": 1, "approval_words": "x", "option_chosen": "A",
                                "prereg_json_sha256": "2" * 64}])
    rep = gate(tmp_path, prereg, base)
    assert rep["pass"] is False
    assert any("correction approval(s) are recorded, none of them against this sha" in f
               for f in rep["failures"])


# ===========================================================================
# the two live records, read through the shared reader
# ===========================================================================
@pytest.mark.skipif(not (CMX_DIR / "260921-cmx-APPROVAL.json").is_file(), reason="no cmx record")
def test_the_cmx_record_is_canonical_and_still_licenses_its_resume():
    rep = ta.load_and_gate(CMX_DIR, "260921-cmx", CMX_DIR / "cmx-prereg.json",
                           options={"option-a", "A"}, require_box="tsuin-s2",
                           require=("approves_resume", "approves_drop_a4"))
    assert rep["pass"] is True, rep["failures"]
    assert rep["source"] == "corrections[0]"
    assert rep[ta.WORDS] == "Let's run both" and rep[ta.OPTION] == "option-a"
    assert rep[ta.CAP] == 3.0
    # reconciled ADDITIVELY: the legacy keys the in-flight runner reads are still there
    raw = json.loads((CMX_DIR / "260921-cmx-APPROVAL.json").read_text())
    assert raw["schema_version"] == ta.SCHEMA_VERSION
    assert raw["approval_text"] == raw["approval_words"] == "A"
    assert raw["prereg_sha256"] == raw["prereg_json_sha256"]
    c = raw["corrections"][0]
    assert c["approval_text"] == c["approval_words"] == "Let's run both"
    assert c["prereg_sha256"] == c["prereg_json_sha256"]
    assert c["option_chosen"] == "option-a" and c["cap_gpu_h"] == 3.0
    assert c["approves_resume"] is True and c["approves_drop_a4"] is True


@pytest.mark.skipif(not (G0A_DIR / "260921-g0a-APPROVAL.json").is_file(), reason="no g0a record")
def test_the_g0a_record_is_canonical():
    rep = ta.load_and_gate(G0A_DIR, "260921-g0a", G0A_DIR / "g0a-prereg.json",
                           options={"A", "B", "C", "D"}, require_box="tsuin-ada")
    assert rep["pass"] is True, rep["failures"]
    assert rep["source"] == "the base approval"
    assert rep[ta.WORDS] == "Let's run both" and rep[ta.OPTION] == "C" and rep[ta.CAP] == 2.1
    raw = json.loads((G0A_DIR / "260921-g0a-APPROVAL.json").read_text())
    assert raw["schema_version"] == ta.SCHEMA_VERSION
    assert ta.validate(raw) == []


@pytest.mark.parametrize("campaign", sorted(FINISHED))
def test_the_finished_campaigns_records_are_NOT_rewritten(campaign):
    """They are history. The module records which spellings they used; it does not edit them."""
    path = FINISHED[campaign] / f"{campaign}-APPROVAL.json"
    if not path.is_file():
        pytest.skip(f"{campaign} recorded no approval file")
    raw = json.loads(path.read_text())
    assert "schema_version" not in raw, f"{campaign} is finished history and was reconciled"
    assert "schema_reconciliation_note" not in raw



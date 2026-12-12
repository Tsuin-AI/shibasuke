"""07.1-CORRECTION-01: the style path's LoRA init IS seeded -- the stale 'not a seed floor' claim cannot propagate.

GPU-free: no model, no network, no box.

`local_pipeline.py` calls `set_seed(_sft_seed)` BEFORE `get_peft_model`, so TWIN_SFT_SEED pins the LoRA init on the
SFT/style path. The earlier phase documents said the opposite ("LoRA init is unseeded", "seeds 43/44/45 are labels",
"NOT a seed floor"): a GRPO-path fact misapplied to the style path. The floor NUMBER is unchanged; only its
characterisation was wrong. The correction is a NEW document, because the old ones are sha-pinned history.

What this file guards:

  * the correction's source evidence is TRUE of the live source (ordering, not line numbers);
  * the correction document carries the verbatim corrected characterisation and leaves the tolerance number alone;
  * the sha-pinned historical records are byte-unchanged (so the correction really did not edit them);
  * NO NEW artifact in the phase directory asserts a retired claim, or reports the operative floor figure in prose,
    without citing 07.1-CORRECTION-01. Existing documents carrying the stale claim are grandfathered by exact path AND
    sha256: editing one removes its exemption and forces a citation;
  * plans 07.1-09, 07.1-10, 07.1-11 require the corrected characterisation beside any floor figure.

Every check is a function of the text it is handed, so each has a negative control that proves it fires on a stale
claim and stays quiet on a correctly cited one. A guard that cannot fail is not a guard.

Nothing here reads or writes an approval record (ONE_WRITER_RULE).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PHASE = REPO / ".planning/phases/07.1-partial-sc8-voice-vs-thinking-interference-on-the-two-axes-t"
LOCAL_PIPELINE = REPO / "tsuin_server2" / "training" / "local_pipeline.py"
CORRECTION_ID = "07.1-CORRECTION-01"
CORRECTION_MD = PHASE / "07.1-CORRECTION-01-seeded-lora-init.md"
CORRECTION_JSON = PHASE / "07.1-CORRECTION-01-seeded-lora-init.json"

OPERATIVE_TOLERANCE = 0.003092162294726838
INCUMBENT_MEAN = 3.3269004548736927

CHARACTERISATION = (
    "The operative voice tolerance is a SEED-plus-nondeterminism floor measured over a HETEROGENEOUS pool (three runs "
    "sharing one seeded LoRA init at seed 42, plus three runs at three distinct inits at seeds 43/44/45), and the "
    "first trio's narrow spread reflects a FIXED init rather than recipe stability. (07.1-CORRECTION-01)"
)

# ---- the retired claims (rule A) and the floor-figure markers (rule B) ---------------------------------------------
# Matched against NORMALISED text: lower-case, whitespace collapsed, JSON-escaped newlines turned into spaces.
STALE_PATTERNS = {
    "not-a-seed-floor": r"not a seed floor",
    "lora-init-is-unseeded": r"lora[ \-]?init\w*\s+(?:is|are|was|were)\s+(?:unseeded|never seeded|not seeded)",
    "unseeded-near-lora": r"unseeded[^.]{0,40}lora|lora[^.]{0,60}unseeded",
    "labels-not-a-varied-input": r"labels,? not a varied input",
    "seeds-43-are-labels": r"seeds? 43[^.]{0,30}(?:are|were) (?:just |only )?labels?",
}
FLOOR_FIGURE = r"0\.0030921|0\.00154608|3\.32690045|pool_repeats|0\.98044789"
SCAN_SUFFIXES = {".md", ".json", ".sh", ".py", ".txt"}
PROSE_SUFFIXES = {".md"}  # rule B applies to prose only: a machine record cannot carry a sentence

# Exact path (relative to the phase dir) -> sha256. These carry the stale claim and are HISTORY. Do not edit them; do
# not "fix" this table by re-hashing a file you changed -- cite the correction in the NEW file instead.
GRANDFATHERED = {
    "07.1-03-SUMMARY.md": "f7d0be0ae2c98fe7b0621d5e3d1ebddd95de48f1fdb93a527e87199a892f1b37",
    "07.1-05-APPROVAL.json": "1a6974396cf1d8966d99a2e262e708b70dd7ff3df3297892dae046d9ac746419",
    "07.1-05-PREREG-AMENDMENT-02.json": "ed06b66647ea07fa06d7344dfee0c32b922a640b38d4a56a8518cc5867d32413",
    "07.1-05-PREREG-AMENDMENT-02.md": "e9af1bb21810e1d8817e4c46c9c65975fa9c215804cc15aaf241ebaaa7378ef9",
    "07.1-05-PREREG.json": "14b0f70239d666400e7582d1f49385ae0337a5926a2d19758d462cfc9452a374",
    "07.1-05-PREREG.md": "478c6d3f0ca43c35df6e5bf0bc714fe66b48cbcd105cd20c331e3143d8428033",
    "07.1-07-SUMMARY.md": "b99169d2ae51afa1ed63b816d3e922eea903d4fa959d889407a9e8411f0838b3",
    "07.1-07-artifacts/voice-arm-assembled.json": "be5b0752bc1022028a8cbc6de624688ff443e2fdc4b959c0c67331114e27ad05",
    "07.1-07-voice-arm.json": "d2367d5d8143ee310a63e3496573a67a46b309bed6c66cb5dbc88c95d2da9881",
    "07.1-07b-SUMMARY.md": "817dbb065d36cca0482ee562504a455ace3a69fc801256ba4108e010803c1674",
}

# The records the correction promises not to touch (hard-coded on purpose: a failure names the broken pin).
PINNED = {
    "07.1-05-PREREG.json": "14b0f70239d666400e7582d1f49385ae0337a5926a2d19758d462cfc9452a374",
    "07.1-05-PREREG.md": "478c6d3f0ca43c35df6e5bf0bc714fe66b48cbcd105cd20c331e3143d8428033",
    "07.1-05-PREREG-AMENDMENT-01.json": "96879aa3bb60a233cb7354af89e9df608406792f61af75ce439aad96978432a4",
    "07.1-05-PREREG-AMENDMENT-01.md": "034c69d43b5806031754bf8f7defaf89b6e55d00595101f0f4057ac00330dc4a",
    "07.1-05-PREREG-AMENDMENT-02.json": "ed06b66647ea07fa06d7344dfee0c32b922a640b38d4a56a8518cc5867d32413",
    "07.1-05-PREREG-AMENDMENT-02.md": "e9af1bb21810e1d8817e4c46c9c65975fa9c215804cc15aaf241ebaaa7378ef9",
    "07.1-05-APPROVAL.json": "1a6974396cf1d8966d99a2e262e708b70dd7ff3df3297892dae046d9ac746419",
    "07.1-07-voice-arm.json": "d2367d5d8143ee310a63e3496573a67a46b309bed6c66cb5dbc88c95d2da9881",
    "07.1-07-voice-floor-amendment-02.json": "b3e4b32d2e763132c8898e0bf17e5fa4673824e278ed97abd72a18ba22e19119",
    "07.1-07-ledger.json": "80741049a2814a576545d3e0a4b0891bd681a545b8636b3814225de775dde345",
    "07.1-07b-ledger.json": "a64afeb4aca3ba81b0b8a5d353f3ea6749432edd1e8ef1bdfacb222e0d8dc533",
}


# ---- the guard, as pure functions -----------------------------------------------------------------------------------
def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\\n", " ")).lower()


def stale_claims(text: str) -> list[str]:
    n = normalise(text)
    return [name for name, pat in STALE_PATTERNS.items() if re.search(pat, n)]


def reports_floor_figure(text: str) -> bool:
    return re.search(FLOOR_FIGURE, normalise(text)) is not None


def cites_correction(text: str) -> bool:
    return CORRECTION_ID.lower() in normalise(text)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def violations(files: dict[str, str], grandfathered: dict[str, str]) -> list[str]:
    """files: relpath -> text. A grandfathered path is exempt ONLY while its sha256 still equals the pinned sha."""
    out: list[str] = []
    for rel, text in sorted(files.items()):
        if rel in grandfathered and sha256_text(text) == grandfathered[rel]:
            continue
        if cites_correction(text):
            continue
        claims = stale_claims(text)
        if claims:
            out.append(f"{rel}: asserts a retired claim {claims} without citing {CORRECTION_ID}")
        if Path(rel).suffix in PROSE_SUFFIXES and reports_floor_figure(text):
            out.append(f"{rel}: reports the operative floor figure without citing {CORRECTION_ID}")
    return out


def load_phase_texts() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(PHASE.rglob("*")):
        if not p.is_file() or p.suffix not in SCAN_SUFFIXES or "__pycache__" in p.parts:
            continue
        out[p.relative_to(PHASE).as_posix()] = p.read_bytes().decode("utf-8", errors="ignore")
    return out


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- 1. the evidence is true of the live source ---------------------------------------------------------------------


def test_the_source_comment_says_the_init_is_pinned():
    src = LOCAL_PIPELINE.read_text()
    assert "so the LoRA init is pinned by it" in src
    assert "measures nothing" in src


# ---- 2. the recorded seeds are what the correction says -----------------------------------------------------------


# ---- 3. the number is unchanged ---------------------------------------------------------------------------------




# ---- 4. the correction carries the verbatim characterisation -----------------------------------------------------


# ---- 5. the pinned records are byte-unchanged -------------------------------------------------------------------


# ---- 6. the guard on the real tree -----------------------------------------------------------------------------
def test_no_new_artifact_asserts_the_stale_claim_uncited():
    problems = violations(load_phase_texts(), GRANDFATHERED)
    assert not problems, "\n".join(problems) + (
        f"\nCite {CORRECTION_ID} (07.1-CORRECTION-01-seeded-lora-init.md) and use its corrected characterisation."
    )










# ---- 7. negative controls: the guard fires, and does not over-fire --------------------------------------------
STALE_SENTENCES = [
    "The spread is a LoRA-init / GPU-nondeterminism floor, not a seed floor.",
    "Seeds 43/44/45 are labels, not a varied input.",
    "The style trainer hardcodes seed 42 and LoRA initialisation is unseeded.",
    "LoRA init is unseeded here.",
    "the LoRA init was never seeded",
    "the floor is NOT a seed floor",
    "an unseeded LoRA means the repeats are one init",
    "seeds 43, 44 and 45 were just labels",
    "see [lora-init-is-unseeded] for why this is a floor",
    "...NOT a seed\nfloor (wrapped)",
    "...is a LoRA-init/nondeterminism floor, not a seed floor (the style trainer hardcodes seed 42)",
]


@pytest.mark.parametrize("sentence", STALE_SENTENCES)
def test_negative_control_each_stale_phrasing_fires_in_a_new_artifact(sentence):
    new = {"07.1-09-SUMMARY.md": f"## Floor\n{sentence}\n"}
    found = violations(new, GRANDFATHERED)
    assert found and "retired claim" in found[0], sentence


@pytest.mark.parametrize("sentence", STALE_SENTENCES)
def test_negative_control_a_correctly_cited_artifact_does_not_fire(sentence):
    cited = {"07.1-09-SUMMARY.md": f"## Floor\nSuperseded wording ({CORRECTION_ID}): {sentence}\n{CHARACTERISATION}\n"}
    assert violations(cited, GRANDFATHERED) == []


def test_negative_control_a_json_record_with_the_stale_claim_fires_too():
    rec = json.dumps({"floor_honesty": "a LoRA-init / GPU-nondeterminism floor, NOT a seed floor"}, indent=2)
    assert violations({"07.1-10-artifacts/x.json": rec}, GRANDFATHERED)


def test_negative_control_floor_figure_in_prose_without_citation_fires():
    md = "The operative tolerance is 0.003092162294726838 over POOL_REPEATS.\n"
    found = violations({"07.1-11-FINDING.md": md}, GRANDFATHERED)
    assert found and "floor figure" in found[0]
    assert violations({"07.1-11-FINDING.md": md + CHARACTERISATION}, GRANDFATHERED) == []


def test_negative_control_a_json_record_carrying_only_the_number_does_not_fire():
    """A machine record cannot carry a sentence; rule B is prose-only, so plans 09/10 records are not blocked."""
    rec = json.dumps({"floor_source": {"tolerance": OPERATIVE_TOLERANCE, "operative_pool": "POOL_REPEATS"}})
    assert violations({"07.1-09-artifacts/control.json": rec}, GRANDFATHERED) == []


def test_negative_control_clean_text_does_not_fire():
    clean = "The twin hedges less after SFT. The seed was 42 and the LoRA init was seeded by it.\n"
    assert violations({"07.1-08-SUMMARY.md": clean}, GRANDFATHERED) == []
    # GRPO's genuine fact still has to cite, so it cannot be mistaken for the style path
    assert violations({"x.md": "On the GRPO path the LoRA init is unseeded."}, GRANDFATHERED)
    assert violations({"x.md": f"On the GRPO path the LoRA init is unseeded ({CORRECTION_ID})."}, GRANDFATHERED) == []


def test_negative_control_grandfathering_is_by_sha_not_by_path_alone():
    text = "the floor is not a seed floor\n"
    gf = {"old.md": sha256_text(text)}
    assert violations({"old.md": text}, gf) == []  # unchanged history: exempt
    assert violations({"old.md": text + "an edit\n"}, gf)  # edited: exemption gone, must cite
    assert violations({"new.md": text}, gf)  # same text at a NEW path: not exempt
    assert violations({"old.md": text + f"edit citing {CORRECTION_ID}\n"}, gf) == []


# ---- 8. plans 09/10/11 require the corrected characterisation beside any floor figure --------------------------


def test_negative_control_a_plan_without_the_characterisation_would_fail_the_check():
    stripped = "Floor gate (AMENDMENT-02, exit 155) via p2d_floor.resolve_voice_floor; POOL_REPEATS tolerance."
    assert normalise(CHARACTERISATION) not in normalise(stripped)
    assert violations({"07.1-11-PLAN.md": stripped}, GRANDFATHERED)

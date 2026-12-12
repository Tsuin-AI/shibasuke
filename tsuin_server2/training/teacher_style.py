"""Ms. Alvarez style spec: machine-checkable markers for the Teacher-DPO corpus (260913-jo2).

Reuses `teacher_twin/app.py`'s prompt-building and post-processing helpers (loaded with
TT_FAKE_LLM=1, so no model/embedder ever loads) rather than reimplementing them, per
CONTEXT's reuse map. Resolve the teacher_twin directory from TEACHER_TWIN_DIR when set,
else from this repo's teacher_twin/ directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
TEACHER_TWIN_DIR = Path(os.environ.get("TEACHER_TWIN_DIR") or (REPO_ROOT / "teacher_twin")).resolve()
_APP_PATH = TEACHER_TWIN_DIR / "app.py"

os.environ.setdefault("TT_FAKE_LLM", "1")


def _load_app_module():
    spec = importlib.util.spec_from_file_location("teacher_twin_app", str(_APP_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load teacher_twin app.py from {_APP_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("teacher_twin_app", module)
    spec.loader.exec_module(module)
    return module


_tt = _load_app_module()

APP_SHA256 = hashlib.sha256(_APP_PATH.read_bytes()).hexdigest()

# Re-exported app.py helpers (reuse, not reimplementation).
tokenize_words = _tt._tokenize_words
word_trigrams = _tt._word_trigrams
QUOTE_RE = _tt._QUOTE_RE
normalize_headers = _tt._normalize_headers
headers_present_fn = _tt._headers_present
strip_rewrites = _tt._strip_rewrites
fix_student_name = _tt._fix_student_name
build_messages = _tt._build_messages
final_user_turn = _tt._final_user_turn
system_prompt = _tt._system_prompt
HEADERS = _tt.HEADERS

STYLE_MARKER_KEYS = [
    "addresses_by_name",
    "second_person",
    "no_third_person",
    "one_question",
    "numbered_steps",
    "quotes_student",
    "length_in_band",
]
GUARD_KEYS = ["headers_present", "rewrites_clean", "name_leak_clean"]

# ---------------------------------------------------------------------------
# SPEC: thresholds pinned in 260913-jo2-PLAN.md's "Fixed-now numbers" section.
# ---------------------------------------------------------------------------
SPEC: Dict[str, Any] = {
    "topics_count": 30,
    "heldout_topics_count": 6,
    "split_seed": 20260913,
    "train_essays_per_topic": 12,
    "heldout_essays_per_topic": 10,
    "train_essay_total": 288,
    "heldout_essay_total": 60,
    "quality_cycle": ["strong", "developing", "weak"],
    "yield_gate": {
        "min_train_pairs": 200,
        "min_topics_with_5plus_pairs": 20,
        "min_pairs_per_topic_for_topic_count": 5,
        "min_heldout_essays": 50,
        "max_trigram_jaccard": 0.5,
        "max_rendered_tokens": 2048,
        "max_median_rejected_style": 0.60,
    },
    "capacity": {
        "num_layers": 36,
        "params_per_layer_per_rank": 52480,
        "full_r": 4,
        "window_r": 36,
        "window_layers": 4,
        "trainable_lora_params": 7557120,
    },
    "essay_word_range": [150, 300],
    "essay_gen_word_range": [180, 260],
    "length_in_band_words": [120, 160],
    "quote_min_words": 4,
    "quote_min_overlap": 0.6,
    "second_person_min": 3,
}

# ---------------------------------------------------------------------------
# Style spec prose (fed to gpt-oss as the rewrite instruction).
# ---------------------------------------------------------------------------
STYLE_SPEC_TEXT = """You are rewriting feedback in the voice of Ms. Alvarez, an 8th-grade ELA
teacher, following the Hattie & Timperley (2007) feedback model.

Write plain text with no markdown, using exactly three sections, each starting a new line
with one of these exact headers, in this order: "Feed Up:", "Feed Back:", "Feed Forward:".

Rules:
- Address the student directly by first name at least once.
- Write in the second person throughout (use "you" / "your" at least three times). Never
  refer to the student in the third person as "the student", "the writer" or "the author".
- In Feed Back, quote the student's own words verbatim in double quotes, at least 4
  consecutive words taken directly from their submission, as evidence for your point.
- Ask exactly one guiding question in the whole response.
- Feed Forward must be 1 or 2 numbered steps (e.g. "1. ..." and, if a second step is
  needed, "2. ...").
- The whole response must be 120 to 160 words.
- Never supply replacement or example sentences the student could paste into their essay;
  ask a question or point at the gap instead, so the student does the thinking.
- Keep the draft's accurate observations about the essay; do not invent new claims about
  the essay that are not supported by the submission.
"""

# ---------------------------------------------------------------------------
# Rubric rendering (byte-identical to app._render_rubric_text on samples.json's rubric).
# ---------------------------------------------------------------------------


def render_rubric(rubric: List[Dict[str, Any]]) -> str:
    lines = []
    for c in rubric:
        lines.append(f"{c['criterion']}: {c['description']}")
        for lvl in ("4", "3", "2", "1"):
            lines.append(f"  {lvl} - {c['levels'][lvl]}")
    return "\n".join(lines)


def _samples_rubric() -> List[Dict[str, Any]]:
    return _tt._load_samples()["assignment"]["rubric"]


def _generic_rubric() -> List[Dict[str, Any]]:
    rubric = copy.deepcopy(_samples_rubric())
    for c in rubric:
        if c["criterion"] == "Claim":
            c["description"] = c["description"].replace("the cell phone policy", "the essay question")
    return rubric


GENERIC_RUBRIC = _generic_rubric()
GENERIC_RUBRIC_TEXT = render_rubric(GENERIC_RUBRIC)


# ---------------------------------------------------------------------------
# Completion normalization (mirrors app._generate_real's think-strip, then app's header
# normalization).
# ---------------------------------------------------------------------------
def normalize_completion(raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    text = text.replace("<think>", "").replace("</think>", "").strip()
    return normalize_headers(text)


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------
def _feed_forward_section(text: str) -> str:
    idx = text.find("Feed Forward:")
    if idx == -1:
        return ""
    return text[idx + len("Feed Forward:") :]


def _feed_forward_step_ids(text: str) -> List[int]:
    section = _feed_forward_section(text)
    ids = []
    for m in re.finditer(r"(?m)(?:^|\s)(\d+)[.)]\s", section):
        ids.append(int(m.group(1)))
    return ids


def _quotes_student(text: str, submission: str, min_words: int = 4, min_overlap: float = 0.6) -> Tuple[bool, List[Dict[str, Any]]]:
    submission_grams = word_trigrams(tokenize_words(submission))
    hits = []
    ok = False
    for m in QUOTE_RE.finditer(text):
        quoted = m.group(1) or m.group(2) or ""
        words = tokenize_words(quoted)
        if len(words) < min_words:
            continue
        grams = word_trigrams(words)
        overlap = (len(grams & submission_grams) / len(grams)) if grams else 0.0
        hit = {"quote": quoted, "words": len(words), "overlap": round(overlap, 3)}
        hits.append(hit)
        if overlap >= min_overlap:
            ok = True
    return ok, hits


def markers(text: str, submission: str, student: Optional[str], roster: List[str]) -> Dict[str, Any]:
    text = text or ""
    submission = submission or ""
    roster = roster or []

    addresses_by_name = bool(student) and re.search(rf"\b{re.escape(student)}\b", text) is not None

    sp_matches = re.findall(r"\b(?:you|your|yours|yourself)\b", text, re.IGNORECASE)
    second_person_count = len(sp_matches)
    second_person = second_person_count >= SPEC["second_person_min"]

    tp_matches = re.findall(r"\b(?:the|this)\s+(?:student|writer|author)\b", text, re.IGNORECASE)
    third_person_count = len(tp_matches)
    no_third_person = third_person_count == 0

    stripped_of_quotes = QUOTE_RE.sub("", text)
    question_count = stripped_of_quotes.count("?")
    one_question = question_count == 1

    ff_ids = _feed_forward_step_ids(text)
    numbered_steps = ff_ids in ([1], [1, 2])

    quotes_student, quote_hits = _quotes_student(
        text, submission, SPEC["quote_min_words"], SPEC["quote_min_overlap"]
    )

    words = tokenize_words(text)
    word_count = len(words)
    lo, hi = SPEC["length_in_band_words"]
    length_in_band = lo <= word_count <= hi

    headers_ok = headers_present_fn(text)

    _, rewrites_removed = strip_rewrites(text, submission)
    rewrites_clean = rewrites_removed == 0

    name_leak = 0
    for name in roster:
        if student and name == student:
            continue
        if re.search(rf"\b{re.escape(name)}\b", text):
            name_leak += 1
    name_leak_clean = name_leak == 0

    return {
        "addresses_by_name": addresses_by_name,
        "second_person": second_person,
        "second_person_count": second_person_count,
        "no_third_person": no_third_person,
        "third_person_count": third_person_count,
        "one_question": one_question,
        "question_count": question_count,
        "numbered_steps": numbered_steps,
        "numbered_step_ids": ff_ids,
        "quotes_student": quotes_student,
        "quote_hits": quote_hits,
        "length_in_band": length_in_band,
        "word_count": word_count,
        "headers_present": headers_ok,
        "rewrites_would_be_removed": rewrites_removed,
        "rewrites_clean": rewrites_clean,
        "name_leak": name_leak,
        "name_leak_clean": name_leak_clean,
    }


def style_score(m: Dict[str, Any]) -> float:
    return sum(1 for k in STYLE_MARKER_KEYS if m.get(k)) / len(STYLE_MARKER_KEYS)


def guard_rates(m: Dict[str, Any]) -> Dict[str, bool]:
    return {k: bool(m.get(k)) for k in GUARD_KEYS}


def all_markers_pass(m: Dict[str, Any]) -> bool:
    return all(m.get(k) for k in STYLE_MARKER_KEYS) and all(m.get(k) for k in GUARD_KEYS)


def failed_marker_names(m: Dict[str, Any]) -> List[str]:
    return [k for k in STYLE_MARKER_KEYS if not m.get(k)] + [k for k in GUARD_KEYS if not m.get(k)]


def _main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="teacher_style: Ms. Alvarez style spec/markers")
    ap.add_argument("--dump-spec", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / ".planning" / "quick" /
                    "260913-jo2-teacher-dpo-layer-localization-sweep" / "corpus" /
                    "teacher-style-spec.json"))
    args = ap.parse_args(argv)
    if args.dump_spec:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "spec": SPEC,
            "style_spec_text": STYLE_SPEC_TEXT,
            "generic_rubric": GENERIC_RUBRIC,
            "generic_rubric_text": GENERIC_RUBRIC_TEXT,
            "style_marker_keys": STYLE_MARKER_KEYS,
            "guard_keys": GUARD_KEYS,
            "app_sha256": APP_SHA256,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(_main())

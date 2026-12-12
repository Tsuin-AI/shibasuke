"""Teacher-DPO corpus builder (260913-jo2 T1).

gpt-oss-20b essays + teacher-style rewrites (chosen), stock SmolLM3-3B drafts (rejected,
CD-8's base_prompt path with no memory), split by topic, with a pre-registered yield gate
and a hashed manifest.

Heavy imports (torch/transformers, network I/O) stay inside the functions/subcommands that
need them, so importing this module (and running its pure-logic unit tests) needs no GPU and
no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import teacher_style as ts  # noqa: E402  (torch-free: TT_FAKE_LLM=1 keeps app.py light)

# ---------------------------------------------------------------------------
# Fixed-now numbers (CD-9, transcribed verbatim from 260913-jo2-PLAN.md).
# ---------------------------------------------------------------------------
SPLIT_SEED = ts.SPEC["split_seed"]
HELDOUT_TOPIC_COUNT = ts.SPEC["heldout_topics_count"]
QUALITY_CYCLE = ts.SPEC["quality_cycle"]
TRAIN_ESSAYS_PER_TOPIC = ts.SPEC["train_essays_per_topic"]
HELDOUT_ESSAYS_PER_TOPIC = ts.SPEC["heldout_essays_per_topic"]

TOPICS: List[Tuple[str, str]] = [
    ("t01", "Should school uniforms be required?"),
    ("t02", "Should school start later in the morning?"),
    ("t03", "Should schools ban homework on weekends?"),
    ("t04", "Should schools switch to a four-day school week?"),
    ("t05", "Should junk food and soda be allowed in vending machines at school?"),
    ("t06", "Should students be required to complete community-service hours to graduate?"),
    ("t07", "Should video games count as a school sport?"),
    ("t08", "Should zoos exist?"),
    ("t09", "Should students be allowed to choose their own seats in class?"),
    ("t10", "Should physical education be required every year of school?"),
    ("t11", "Should schools replace printed textbooks with tablets?"),
    ("t12", "Should students be paid for getting good grades?"),
    ("t13", "Should schools switch to a year-round schedule?"),
    ("t14", "Should recess be required in middle school?"),
    ("t15", "Should schools still teach cursive handwriting?"),
    ("t16", "Should kids be allowed on social media before age 16?"),
    ("t17", "Should the town build a skate park instead of a new parking lot?"),
    ("t18", "Should students be allowed to grade their teachers?"),
    ("t19", "Should schools have a longer lunch period?"),
    ("t20", "Should a second language be required in middle school?"),
    ("t21", "Should schools replace real field trips with virtual ones?"),
    ("t22", "Should students be allowed to listen to music while working in class?"),
    ("t23", "Should plastic water bottles be banned at school?"),
    ("t24", "Should every player get equal playing time on middle-school sports teams?"),
    ("t25", "Should personal finance be taught in 8th grade?"),
    ("t26", "Should the voting age be lowered to 16?"),
    ("t27", "Should students be allowed to use AI chatbots for homework help?"),
    ("t28", "Should schools require a swimming test to graduate?"),
    ("t29", "Should the school start a student-run garden?"),
    ("t30", "Should libraries charge late fees?"),
]
TOPIC_TEXT: Dict[str, str] = dict(TOPICS)
TOPIC_IDS: List[str] = [t[0] for t in TOPICS]

TRAIN_NAMES: List[str] = [
    "Aiden", "Amara", "Ben", "Bianca", "Caleb", "Chloe", "Dante", "Elena", "Ethan", "Fatima",
    "Gabe", "Grace", "Hector", "Imani", "Isaac", "Jada", "Jonah", "Kai", "Kayla", "Leo", "Lila",
    "Marco", "Mia", "Nadia", "Noah", "Olivia", "Omar", "Priya", "Quinn", "Rosa", "Ryan", "Sofia",
    "Tariq", "Tessa", "Uma", "Victor", "Wren", "Xavier", "Yara", "Zane", "Ana", "Luca", "Nina",
    "Owen", "Ruby", "Theo", "Iris", "Malik",
]
HELDOUT_NAMES: List[str] = [
    "Beatriz", "Cyrus", "Delia", "Emeka", "Freya", "Gideon", "Hana", "Ivo", "Juno", "Kofi",
    "Lena", "Mateo",
]
SAMPLES_NAMES: List[str] = ["Jordan", "Maya", "Devon", "Rio", "Sam"]
FULL_ROSTER: List[str] = TRAIN_NAMES + HELDOUT_NAMES + SAMPLES_NAMES

TEACHER_NAME = "Ms. Alvarez"

GENERATE_KWARGS: Dict[str, Any] = {
    "do_sample": True,
    "temperature": 0.4,
    "top_p": 0.9,
    "max_new_tokens": 350,
}

CORPUS_FILES = ["essays.jsonl", "drafts.jsonl", "chosen.jsonl", "pairs-train.json", "heldout.json"]

QUALITY_GUIDANCE: Dict[str, str] = {
    "strong": (
        "Write a STRONG essay: a precise, arguable claim you return to, well-chosen varied "
        "evidence explained in depth, a real counterclaim rebutted with specific reasoning, "
        "and a clear, purposeful structure with smooth transitions."
    ),
    "developing": (
        "Write a DEVELOPING essay: a claim that is somewhat vague or that the essay drifts "
        "from partway through, evidence that is present but thin or only loosely tied to the "
        "claim, a counterclaim that is mentioned briefly but not really answered, and a "
        "structure that is inconsistent in places."
    ),
    "weak": (
        "Write a WEAK essay: little clear position (or the essay just summarizes both sides "
        "without taking one), evidence that is missing, generic or unrelated to any claim, no "
        "real counterclaim addressed, and little discernible structure with some errors that "
        "interfere with meaning."
    ),
}


# ---------------------------------------------------------------------------
# Split + essay plan (pure, deterministic).
# ---------------------------------------------------------------------------
def topic_split(
    topic_ids: Sequence[str] = tuple(TOPIC_IDS), seed: int = SPLIT_SEED, k: int = HELDOUT_TOPIC_COUNT
) -> Tuple[List[str], List[str]]:
    heldout = sorted(random.Random(seed).sample(sorted(topic_ids), k))
    train = sorted(set(topic_ids) - set(heldout))
    return train, heldout


def assign_names(count: int, names: Sequence[str]) -> List[str]:
    return [names[i % len(names)] for i in range(count)]


def plan_essays(train_topics: Sequence[str], heldout_topics: Sequence[str]) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    train_name_cycle = assign_names(len(train_topics) * TRAIN_ESSAYS_PER_TOPIC, TRAIN_NAMES)
    idx = 0
    for topic_id in sorted(train_topics):
        for i in range(TRAIN_ESSAYS_PER_TOPIC):
            plan.append(
                {
                    "id": f"train-{topic_id}-{i:02d}",
                    "topic_id": topic_id,
                    "split": "train",
                    "student": train_name_cycle[idx],
                    "quality": QUALITY_CYCLE[i % 3],
                    "seed": SPLIT_SEED + idx,
                }
            )
            idx += 1
    heldout_name_cycle = assign_names(len(heldout_topics) * HELDOUT_ESSAYS_PER_TOPIC, HELDOUT_NAMES)
    idx = 0
    for topic_id in sorted(heldout_topics):
        for i in range(HELDOUT_ESSAYS_PER_TOPIC):
            plan.append(
                {
                    "id": f"heldout-{topic_id}-{i:02d}",
                    "topic_id": topic_id,
                    "split": "heldout",
                    "student": heldout_name_cycle[idx],
                    "quality": QUALITY_CYCLE[i % 3],
                    "seed": SPLIT_SEED + 100000 + idx,
                }
            )
            idx += 1
    return plan


# ---------------------------------------------------------------------------
# Essay generation (prompt + validation; the HTTP call is in GptOssClient/cmd_essays).
# ---------------------------------------------------------------------------
def essay_gen_prompt(topic_text: str, quality: str) -> List[Dict[str, str]]:
    system = (
        "You write realistic 8th-grade student argumentative essays for a teacher-feedback "
        "research corpus. Write in first person, as the student, 180 to 260 words, and include "
        "one concrete personal anecdote. Do not include the student's own name anywhere in the "
        "essay body. Do not use any markdown -- no #, *, -, bullets, numbered lists or code "
        "fences, plain prose paragraphs only."
    )
    user = (
        f"Assignment: Argumentative Essay: {topic_text}\n\n"
        f"{QUALITY_GUIDANCE[quality]}\n\n"
        "Write only the essay text, nothing else -- no title, no markdown."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def validate_essay(text: str, roster: Sequence[str]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    words = ts.tokenize_words(text)
    lo, hi = ts.SPEC["essay_word_range"]
    if not (lo <= len(words) <= hi):
        reasons.append(f"word_count={len(words)} not in [{lo},{hi}]")
    if re.search(r"(?m)^\s*[#*\-]|```", text or ""):
        reasons.append("markdown detected")
    for name in roster:
        if re.search(rf"\b{re.escape(name)}\b", text or ""):
            reasons.append(f"roster name leak: {name}")
    return (len(reasons) == 0), reasons


def trigram_jaccard(text_a: str, text_b: str) -> float:
    ga = ts.word_trigrams(ts.tokenize_words(text_a))
    gb = ts.word_trigrams(ts.tokenize_words(text_b))
    union = ga | gb
    if not union:
        return 0.0
    return len(ga & gb) / len(union)


def max_trigram_jaccard(essays: Sequence[Dict[str, Any]]) -> Tuple[float, Optional[Tuple[str, str]]]:
    grams = [ts.word_trigrams(ts.tokenize_words(e["text"])) for e in essays]
    best = 0.0
    pair: Optional[Tuple[str, str]] = None
    n = len(essays)
    for i in range(n):
        for j in range(i + 1, n):
            union = grams[i] | grams[j]
            if not union:
                continue
            score = len(grams[i] & grams[j]) / len(union)
            if score > best:
                best = score
                pair = (essays[i]["id"], essays[j]["id"])
    return best, pair


class DuplicateRegistry:
    """Thread-safe near-duplicate check used by cmd_essays' concurrent workers."""

    def __init__(self, threshold: float = ts.SPEC["yield_gate"]["max_trigram_jaccard"]):
        self._threshold = threshold
        self._lock = threading.Lock()
        self._items: List[Tuple[str, set]] = []

    def check_and_register(self, item_id: str, text: str) -> Tuple[bool, Optional[str]]:
        grams = ts.word_trigrams(ts.tokenize_words(text))
        with self._lock:
            for other_id, other_grams in self._items:
                union = grams | other_grams
                if union and len(grams & other_grams) / len(union) >= self._threshold:
                    return False, other_id
            self._items.append((item_id, grams))
            return True, None


# ---------------------------------------------------------------------------
# Draft generation (CD-8: stock SmolLM3-3B, base_prompt path, no memory).
# ---------------------------------------------------------------------------
def draft_messages(
    teacher_name: str, rubric_text: str, topic_text: str, essay_text: str, student: str
) -> List[Dict[str, str]]:
    title = f"Argumentative Essay: {topic_text}"
    return ts.build_messages(teacher_name, rubric_text, title, essay_text, [], 0, [], student)


def render_prompt(tokenizer, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_drafts_hf(
    model, tokenizer, prompts: Sequence[str], batch_size: int = 8, **generate_kwargs
) -> List[str]:
    """Batched, left-padded HF generation. Reused unchanged by the T2 eval harness so the
    rejected drafts and the eval arms share one generation function."""
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {**GENERATE_KWARGS, **generate_kwargs}
    outputs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = list(prompts[i : i + batch_size])
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, pad_token_id=tokenizer.pad_token_id, **kwargs)
        prompt_len = enc["input_ids"].shape[1]
        for row in out:
            text = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            outputs.append(text)
    return outputs


def process_draft(raw_text: str, submission: str, student: str, known_names: Sequence[str]) -> Dict[str, Any]:
    """App order: think-strip, _normalize_headers, _fix_student_name, _strip_rewrites."""
    no_think = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S)
    no_think = no_think.replace("<think>", "").replace("</think>", "").strip()
    normalized = ts.normalize_headers(no_think)
    name_fixed = ts.fix_student_name(normalized, student, list(known_names))
    stripped, removed = ts.strip_rewrites(name_fixed, submission)
    return {
        "raw": raw_text,
        "processed": stripped,
        "headers_changed": normalized != no_think,
        "name_fixed_changed": name_fixed != normalized,
        "rewrites_removed": removed,
    }


# ---------------------------------------------------------------------------
# Rewrite generation (gpt-oss teacher-style rewrite; validated against 7 markers + 3 guards).
# ---------------------------------------------------------------------------
def _marker_guidance(name: str, student: str, last_markers: Optional[Dict[str, Any]]) -> str:
    """Actionable, per-marker retry guidance. Naming the failed marker alone (the original
    design) was not enough signal for gpt-oss to self-correct: a live T1 run measured
    length_in_band and one_question as the two dominant, repeated failures (77 and 51 of 100
    still-failing essays after 6 attempts) even though the retry prompt already named them
    every time -- the model needed the actual number, not just the check's name."""
    lm = last_markers or {}
    if name == "length_in_band":
        wc = lm.get("word_count")
        if isinstance(wc, int) and wc < 120:
            return f"length_in_band: your last attempt was {wc} words, too SHORT -- add detail until the whole response is 120-160 words."
        if isinstance(wc, int) and wc > 160:
            return f"length_in_band: your last attempt was {wc} words, too LONG -- cut it down to 120-160 words total."
        return "length_in_band: keep the whole response between 120 and 160 words."
    if name == "one_question":
        qc = lm.get("question_count")
        if qc == 0:
            return "one_question: you asked zero questions -- add exactly one guiding question somewhere in the response."
        if isinstance(qc, int) and qc > 1:
            return f"one_question: you asked {qc} questions -- keep exactly ONE '?' in the whole response, outside any quoted text."
        return "one_question: ask exactly one question in the whole response."
    if name == "addresses_by_name":
        return f"addresses_by_name: use the student's first name, {student}, at least once, spelled exactly as given."
    if name == "second_person":
        return "second_person: use 'you'/'your'/'yours'/'yourself' at least 3 times; talk directly to the student."
    if name == "no_third_person":
        return "no_third_person: never write 'the student', 'the writer' or 'the author' -- always say 'you'."
    if name == "numbered_steps":
        return "numbered_steps: Feed Forward must be exactly 1 or 2 numbered steps, written as '1. ...' and, if a second is needed, '2. ...' -- no 3rd step."
    if name == "quotes_student":
        return "quotes_student: quote at least 4 consecutive words taken VERBATIM from the student's own essay text, in double quotes, inside Feed Back."
    if name == "headers_present":
        return "headers_present: use the exact headers 'Feed Up:', 'Feed Back:' and 'Feed Forward:', each starting its own line, in that order."
    if name == "rewrites_clean":
        return "rewrites_clean: remove any quoted passage of 4+ words that is NOT verbatim from the student's own essay -- only quote their own words."
    if name == "name_leak_clean":
        return f"name_leak_clean: do not mention any student's name other than {student}."
    return name


def rewrite_prompt(
    rubric_text: str,
    student: str,
    essay_text: str,
    draft_text: str,
    failed_markers: Optional[Sequence[str]] = None,
    last_markers: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    system = ts.STYLE_SPEC_TEXT
    retry_note = ""
    if failed_markers:
        guidance = [_marker_guidance(name, student, last_markers) for name in failed_markers]
        retry_note = (
            "\n\nYour previous attempt failed these checks -- fix ALL of them, keep everything "
            "else that already passed:\n- " + "\n- ".join(guidance)
        )
    user = (
        f"Student: {student}\n"
        f"Rubric:\n{rubric_text}\n\n"
        f"Student's essay:\n{essay_text}\n\n"
        "A draft a teacher might see (rewrite this into Ms. Alvarez's voice; do not just copy "
        f"it verbatim):\n{draft_text}{retry_note}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def validate_rewrite(
    text: str, submission: str, student: str, roster: Sequence[str]
) -> Tuple[bool, Dict[str, Any], List[str]]:
    m = ts.markers(text, submission, student, roster)
    ok = ts.all_markers_pass(m)
    return ok, m, ts.failed_marker_names(m)


# ---------------------------------------------------------------------------
# stdlib-only OpenAI-compatible client for gpt-oss on tsuin-s2.
# ---------------------------------------------------------------------------
class GptOssClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001/v1",
        model: str = "openai/gpt-oss-20b",
        max_workers: int = 16,
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_workers = max_workers
        self.timeout = timeout

    def complete(
        self,
        messages: List[Dict[str, str]],
        seed: int,
        reasoning_effort: str = "low",
        max_tokens: int = 700,
        temperature: float = 0.7,
    ) -> str:
        import urllib.request

        payload = {
            "model": self.model,
            "messages": messages,
            "seed": seed,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return self._extract_content(body)

    @staticmethod
    def _extract_content(body: Dict[str, Any]) -> str:
        """A harmony-style response (gpt-oss) can finish still inside the analysis/reasoning
        channel -- e.g. hitting max_tokens before any final-channel text is emitted -- leaving
        `message.content` null even on a 200 OK. Treat that as an empty completion (which the
        caller's marker validation will simply fail and retry) instead of raising, and fall
        back to `reasoning_content` if that's all the response carries."""
        choices = body.get("choices") or [{}]
        message = (choices[0] or {}).get("message") or {}
        content = message.get("content")
        if content:
            return content
        reasoning = message.get("reasoning_content")
        return reasoning if isinstance(reasoning, str) else ""

    def map(
        self,
        jobs: List[Tuple[str, Any]],
        fn: Callable[[Any], Dict[str, Any]],
        on_result: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Run `fn` over `jobs` concurrently. A single job's exception is isolated (recorded
        as an `ok: False` error result) rather than propagating and losing every other job's
        already-completed work -- a live run lost ~45 GPU-minutes of rewrite attempts to
        exactly this before the isolation was added (260913-jo2 T1). `on_result`, if given, is
        called synchronously as each job finishes, so callers can persist incrementally instead
        of waiting for the whole batch."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        out: Dict[str, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {ex.submit(fn, job): key for key, job in jobs}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    result = fut.result()
                except Exception as exc:  # noqa: BLE001 -- isolate one job's failure from the batch
                    result = {"id": key, "ok": False, "error": repr(exc)}
                out[key] = result
                if on_result is not None:
                    on_result(key, result)
        return out


# ---------------------------------------------------------------------------
# Resumable jsonl helpers.
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2


def make_token_len_fn(tokenizer) -> Callable[[List[Dict[str, str]], str], int]:
    def fn(prefix_messages: List[Dict[str, str]], tail_text: str) -> int:
        full = list(prefix_messages) + [{"role": "assistant", "content": tail_text}]
        try:
            rendered = tokenizer.apply_chat_template(
                full, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])

    return fn


# ---------------------------------------------------------------------------
# Pure split + yield-gate logic (GPU-free; the CLI wraps this with a real tokenizer).
# ---------------------------------------------------------------------------
def _base_system_and_user(
    essay: Dict[str, Any], rubric_text: str, teacher_name: str = TEACHER_NAME
) -> Tuple[str, str]:
    topic_text = TOPIC_TEXT[essay["topic_id"]]
    title = f"Argumentative Essay: {topic_text}"
    system = ts.system_prompt(teacher_name, 0, [])
    system += (
        f"\n\nThis essay is by {essay['student']}. Address {essay['student']} by name; "
        "never use any other student's name."
    )
    user = ts.final_user_turn(rubric_text, title, essay["text"], essay["student"])
    return system, user


def build_train_pairs(
    essays_by_id: Dict[str, Dict[str, Any]],
    drafts: Dict[str, Dict[str, Any]],
    rewrites: Dict[str, Dict[str, Any]],
    train_topics: Sequence[str],
    token_len_fn: Callable[[List[Dict[str, str]], str], int],
    rubric_text: str,
    teacher_name: str = TEACHER_NAME,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Train-pair construction, unchanged since 260913-jo2 T1's original corpus commit.

    260913-jo2's held-out amendment (2026-09-13/14) touches ONLY held-out record selection
    (see build_heldout_records); this function's logic and output are byte-identical to the
    pre-amendment build_pairs_and_heldout's train loop, so pairs-train.json stays unchanged
    when this is called with the same inputs."""
    pairs: List[Dict[str, Any]] = []
    prompt_hashes: set = set()
    duplicate_prompts = 0
    over_length = 0
    rejected_scores: List[float] = []
    per_topic_counter: Counter = Counter()

    for eid, essay in essays_by_id.items():
        if essay["split"] != "train":
            continue
        draft = drafts.get(eid)
        rewrite = rewrites.get(eid)
        if not draft or not rewrite or not rewrite.get("ok"):
            continue

        system, user = _base_system_and_user(essay, rubric_text, teacher_name)
        prompt_sha = hashlib.sha256(user.encode("utf-8")).hexdigest()
        if prompt_sha in prompt_hashes:
            duplicate_prompts += 1
        prompt_hashes.add(prompt_sha)

        rejected_text = draft.get("processed", "")
        chosen_text = rewrite.get("text", "")
        if not rejected_text.strip() or not chosen_text.strip() or rejected_text.strip() == chosen_text.strip():
            continue

        prefix_messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        chosen_tokens = token_len_fn(prefix_messages, chosen_text)
        rejected_tokens = token_len_fn(prefix_messages, rejected_text)
        if chosen_tokens > ts.SPEC["yield_gate"]["max_rendered_tokens"] or rejected_tokens > ts.SPEC["yield_gate"]["max_rendered_tokens"]:
            over_length += 1

        m_rejected = ts.markers(rejected_text, essay["text"], essay["student"], FULL_ROSTER)
        rej_score = ts.style_score(m_rejected)
        rejected_scores.append(rej_score)

        per_topic_counter[essay["topic_id"]] += 1
        pairs.append(
            {
                "id": eid,
                "topic_id": essay["topic_id"],
                "student": essay["student"],
                "prompt_sha256": prompt_sha,
                "chosen_rendered_tokens": chosen_tokens,
                "rejected_rendered_tokens": rejected_tokens,
                "rejected_style_score": rej_score,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": rejected_text},
                    {"role": "assistant", "content": chosen_text},
                ],
            }
        )

    topics_with_5plus = sum(
        1
        for t in train_topics
        if per_topic_counter.get(t, 0) >= ts.SPEC["yield_gate"]["min_pairs_per_topic_for_topic_count"]
    )
    stats = {
        "duplicate_prompts": duplicate_prompts,
        "over_length_pairs": over_length,
        "median_s_rejected": _median(rejected_scores),
        "topics_with_5plus_pairs": topics_with_5plus,
    }
    return pairs, stats


def build_heldout_records(
    essays_by_id: Dict[str, Dict[str, Any]],
    drafts: Dict[str, Dict[str, Any]],
    rewrites: Dict[str, Dict[str, Any]],
    heldout_topics: Sequence[str],
    rubric_text: str,
    teacher_name: str = TEACHER_NAME,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Every held-out essay whose generation succeeded becomes a policy-eval record --
    selecting the held-out population on "gpt-oss's rewrite happened to pass the 7 style
    checks" would bias which essays get evaluated (260913-jo2 amendment, 2026-09-13/14: T1's
    original cut this population to only essays with a valid `chosen`, 60->54). `has_valid_chosen`
    flags whether `chosen` is populated; the ORACLE arm (T2) must filter on it, every other
    arm scores the full set."""
    heldout_records: List[Dict[str, Any]] = []
    for eid, essay in essays_by_id.items():
        if essay["split"] != "heldout":
            continue
        rewrite = rewrites.get(eid)
        draft = drafts.get(eid)
        has_valid_chosen = bool(rewrite and rewrite.get("ok"))
        system, user = _base_system_and_user(essay, rubric_text, teacher_name)
        heldout_records.append(
            {
                "id": eid,
                "topic_id": essay["topic_id"],
                "student": essay["student"],
                "submission": essay["text"],
                "eval_messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "has_valid_chosen": has_valid_chosen,
                "chosen": rewrite.get("text", "") if has_valid_chosen else None,
                "rejected": draft.get("processed", "") if draft else "",
            }
        )

    stats = {
        "heldout_valid": len(heldout_records),
        "heldout_with_valid_chosen": sum(1 for r in heldout_records if r["has_valid_chosen"]),
        "heldout_topics_required": sorted(heldout_topics),
        "heldout_topics_covered": sorted({r["topic_id"] for r in heldout_records}),
    }
    return heldout_records, stats


def compute_name_crossover(pairs: Sequence[Dict[str, Any]], heldout_records: Sequence[Dict[str, Any]]) -> int:
    """No held-out student's name may appear in any train prompt (would leak eval identity
    into training). Pure function of the two already-built lists, so it can be recomputed
    without rebuilding train pairs (used by the held-out amendment's regeneration path)."""
    heldout_names_used = {r["student"] for r in heldout_records}
    name_crossover = 0
    for p in pairs:
        user_text = p["messages"][1]["content"]
        for name in heldout_names_used:
            if re.search(rf"\b{re.escape(name)}\b", user_text):
                name_crossover += 1
    return name_crossover


def build_pairs_and_heldout(
    essays: Sequence[Dict[str, Any]],
    drafts: Dict[str, Dict[str, Any]],
    rewrites: Dict[str, Dict[str, Any]],
    train_topics: Sequence[str],
    heldout_topics: Sequence[str],
    token_len_fn: Callable[[List[Dict[str, str]], str], int],
    rubric_text: str,
    teacher_name: str = TEACHER_NAME,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    essays_by_id = {e["id"]: e for e in essays if e.get("ok")}

    pairs, train_stats = build_train_pairs(essays_by_id, drafts, rewrites, train_topics, token_len_fn, rubric_text, teacher_name)
    heldout_records, heldout_stats = build_heldout_records(essays_by_id, drafts, rewrites, heldout_topics, rubric_text, teacher_name)
    name_crossover = compute_name_crossover(pairs, heldout_records)
    max_jac, dup_pair = max_trigram_jaccard(list(essays_by_id.values()))

    stats = {
        "train_pairs": len(pairs),
        "topics_with_5plus_pairs": train_stats["topics_with_5plus_pairs"],
        "heldout_valid": heldout_stats["heldout_valid"],
        "heldout_with_valid_chosen": heldout_stats["heldout_with_valid_chosen"],
        "heldout_topics_required": heldout_stats["heldout_topics_required"],
        "heldout_topics_covered": heldout_stats["heldout_topics_covered"],
        "duplicate_prompts": train_stats["duplicate_prompts"],
        "max_trigram_jaccard": max_jac,
        "max_trigram_jaccard_pair": dup_pair,
        "name_crossover": name_crossover,
        "over_length_pairs": train_stats["over_length_pairs"],
        "median_s_rejected": train_stats["median_s_rejected"],
    }
    return pairs, heldout_records, stats


def yield_gate(stats: Dict[str, Any]) -> Dict[str, Any]:
    thresholds = ts.SPEC["yield_gate"]
    reasons: List[str] = []

    if stats["train_pairs"] < thresholds["min_train_pairs"]:
        reasons.append(f"train_pairs={stats['train_pairs']} < {thresholds['min_train_pairs']}")
    if stats["topics_with_5plus_pairs"] < thresholds["min_topics_with_5plus_pairs"]:
        reasons.append(
            f"topics_with_5plus_pairs={stats['topics_with_5plus_pairs']} < "
            f"{thresholds['min_topics_with_5plus_pairs']}"
        )
    if stats["heldout_valid"] < thresholds["min_heldout_essays"]:
        reasons.append(f"heldout_valid={stats['heldout_valid']} < {thresholds['min_heldout_essays']}")
    missing = sorted(set(stats.get("heldout_topics_required", [])) - set(stats.get("heldout_topics_covered", [])))
    if missing:
        reasons.append(f"heldout topics missing: {missing}")
    if stats.get("duplicate_prompts", 0) > 0:
        reasons.append(f"duplicate_prompts={stats['duplicate_prompts']}")
    if stats.get("max_trigram_jaccard", 0.0) >= thresholds["max_trigram_jaccard"]:
        reasons.append(
            f"near-duplicate essays: jaccard={stats['max_trigram_jaccard']} pair={stats.get('max_trigram_jaccard_pair')}"
        )
    if stats.get("name_crossover", 0) > 0:
        reasons.append(f"held-out name crossover count={stats['name_crossover']}")
    if stats.get("over_length_pairs", 0) > 0:
        reasons.append(f"over_length_pairs={stats['over_length_pairs']}")
    median_s = stats.get("median_s_rejected")
    if median_s is None or median_s > thresholds["max_median_rejected_style"]:
        reasons.append(f"median_s_rejected={median_s} > {thresholds['max_median_rejected_style']}")

    passed = len(reasons) == 0
    return {"verdict": "PASS" if passed else "FAIL", "pass": passed, "reasons": reasons, "stats": stats}


# ---------------------------------------------------------------------------
# CLI subcommands.
# ---------------------------------------------------------------------------
def cmd_essays(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir)
    train_topics, heldout_topics = topic_split()
    plan = plan_essays(train_topics, heldout_topics)
    essays_path = corpus_dir / "essays.jsonl"

    existing = read_jsonl(essays_path)
    done_ids = {r["id"] for r in existing}
    registry = DuplicateRegistry()
    for r in existing:
        if r.get("ok"):
            registry.check_and_register(r["id"], r["text"])

    client = GptOssClient(base_url=args.gptoss_url, max_workers=args.workers)

    def gen_one(item: Dict[str, Any]) -> Dict[str, Any]:
        last_text, last_reasons = "", []
        for attempt in range(1, 3):
            messages = essay_gen_prompt(TOPIC_TEXT[item["topic_id"]], item["quality"])
            text = client.complete(messages, seed=item["seed"] + attempt, max_tokens=420).strip()
            ok, reasons = validate_essay(text, FULL_ROSTER)
            last_text, last_reasons = text, reasons
            if not ok:
                continue
            registered, dup_of = registry.check_and_register(item["id"], text)
            if not registered:
                last_reasons = [f"near-duplicate with {dup_of}"]
                continue
            return {**item, "text": text, "attempt": attempt, "ok": True, "reasons": []}
        return {**item, "text": last_text, "attempt": 2, "ok": False, "reasons": last_reasons}

    todo = [item for item in plan if item["id"] not in done_ids]
    if not todo:
        print("essays: nothing to do")
        return 0
    results = client.map(
        [(item["id"], item) for item in todo], gen_one, on_result=lambda _k, r: append_jsonl(essays_path, r)
    )
    ok_count = sum(1 for r in results.values() if r.get("ok"))
    print(f"essays: {ok_count}/{len(todo)} new accepted (plan total {len(plan)})")
    return 0


def cmd_drafts(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    corpus_dir = Path(args.corpus_dir)
    essays = [e for e in read_jsonl(corpus_dir / "essays.jsonl") if e.get("ok")]
    drafts_path = corpus_dir / "drafts.jsonl"
    done_ids = {r["id"] for r in read_jsonl(drafts_path)}
    todo = [e for e in essays if e["id"] not in done_ids]
    if not todo:
        print("drafts: nothing to do")
        return 0

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    rubric_text = ts.GENERIC_RUBRIC_TEXT
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i : i + args.batch_size]
        prompts = [
            render_prompt(
                tokenizer, draft_messages(TEACHER_NAME, rubric_text, TOPIC_TEXT[e["topic_id"]], e["text"], e["student"])
            )
            for e in batch
        ]
        raw_texts = generate_drafts_hf(model, tokenizer, prompts, batch_size=len(prompts))
        for e, raw in zip(batch, raw_texts):
            info = process_draft(raw, e["text"], e["student"], FULL_ROSTER)
            append_jsonl(drafts_path, {"id": e["id"], "topic_id": e["topic_id"], "student": e["student"], **info})
        print(f"drafts: {min(i + len(batch), len(todo))}/{len(todo)}")
    return 0


def cmd_rewrites(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir)
    essays = {e["id"]: e for e in read_jsonl(corpus_dir / "essays.jsonl") if e.get("ok")}
    drafts = {r["id"]: r for r in read_jsonl(corpus_dir / "drafts.jsonl")}
    chosen_path = corpus_dir / "chosen.jsonl"
    # Only successful rewrites count as "done" -- a previously FAILED essay is eligible for
    # retry on the next invocation (e.g. after a rewrite_prompt/guidance improvement), rather
    # than being permanently skipped. cmd_split's rewrites dict keys on id and jsonl is
    # append-only, so a later successful record for the same id naturally supersedes an
    # earlier failed one when the file is re-read (last record per id wins).
    done_ids = {r["id"] for r in read_jsonl(chosen_path) if r.get("ok")}
    todo_ids = [eid for eid in essays if eid in drafts and eid not in done_ids]
    if not todo_ids:
        print("rewrites: nothing to do")
        return 0

    client = GptOssClient(base_url=args.gptoss_url, max_workers=args.workers)
    rubric_text = ts.GENERIC_RUBRIC_TEXT
    max_attempts = args.max_attempts

    def _attempt_loop(eid: str, seed_offset: int) -> Dict[str, Any]:
        essay = essays[eid]
        draft_text = drafts[eid].get("processed", "")
        failed = None
        last_text, last_markers = "", {}
        for attempt in range(1, max_attempts + 1):
            messages = rewrite_prompt(rubric_text, essay["student"], essay["text"], draft_text, failed, last_markers)
            text = client.complete(messages, seed=essay["seed"] + seed_offset + attempt, max_tokens=500).strip()
            ok, m, failed_names = validate_rewrite(text, essay["text"], essay["student"], FULL_ROSTER)
            last_text, last_markers = text, m
            if ok:
                return {
                    "id": eid,
                    "topic_id": essay["topic_id"],
                    "student": essay["student"],
                    "text": text,
                    "attempt": attempt,
                    "ok": True,
                    "markers": m,
                }
            failed = failed_names
        return {
            "id": eid,
            "topic_id": essay["topic_id"],
            "student": essay["student"],
            "text": last_text,
            "attempt": max_attempts,
            "ok": False,
            "markers": last_markers,
            "failed_markers": failed,
        }

    def _on_result_first(_key: str, r: Dict[str, Any]) -> None:
        if r.get("ok") or not args.second_pass:
            append_jsonl(chosen_path, r)

    results = client.map([(eid, eid) for eid in todo_ids], lambda eid: _attempt_loop(eid, 100), on_result=_on_result_first)
    still_failed = [eid for eid, r in results.items() if not (r.get("ok") or not args.second_pass)]

    if still_failed and args.second_pass:
        client.map(
            [(eid, eid) for eid in still_failed],
            lambda eid: _attempt_loop(eid, 200),
            on_result=lambda _k, r: append_jsonl(chosen_path, r),
        )

    ok_count = sum(1 for r in read_jsonl(chosen_path) if r.get("ok"))
    print(f"rewrites: {ok_count}/{len(essays)} ok")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir)
    essays = read_jsonl(corpus_dir / "essays.jsonl")
    drafts = {r["id"]: r for r in read_jsonl(corpus_dir / "drafts.jsonl")}
    rewrites = {r["id"]: r for r in read_jsonl(corpus_dir / "chosen.jsonl")}
    train_topics, heldout_topics = topic_split()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    token_len_fn = make_token_len_fn(tokenizer)

    pairs, heldout_records, stats = build_pairs_and_heldout(
        essays, drafts, rewrites, train_topics, heldout_topics, token_len_fn, ts.GENERIC_RUBRIC_TEXT
    )
    gate = yield_gate(stats)

    (corpus_dir / "pairs-train.json").write_text(
        json.dumps(
            {"manifest": {"count": len(pairs), "train_topics": train_topics, "split_seed": SPLIT_SEED}, "pairs": pairs},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (corpus_dir / "heldout.json").write_text(
        json.dumps(heldout_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (corpus_dir / "yield-gate.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"verdict": gate["verdict"], "reasons": gate["reasons"]}, indent=2))
    return 0 if gate["pass"] else 6


def cmd_amend_heldout(args: argparse.Namespace) -> int:
    """260913-jo2 amendment (2026-09-13/14, pre-approval): regenerate heldout.json and
    yield-gate.json from the already-committed essays/drafts/chosen files so the held-out
    population is no longer filtered by rewrite success (see build_heldout_records). GPU-free
    and tokenizer-free (eval_messages carry no rendered-token counts), and deliberately does
    NOT touch pairs-train.json -- the train-side stats it needs (which DO depend on a real
    tokenizer: duplicate_prompts, over_length_pairs, median_s_rejected, topics_with_5plus_pairs,
    train_pairs, max_trigram_jaccard) are carried forward unchanged from the prior yield-gate.json,
    and name_crossover is recomputed against the EXISTING pairs (read back, never rebuilt)."""
    corpus_dir = Path(args.corpus_dir)
    pairs_path = corpus_dir / "pairs-train.json"
    old_pairs_sha = sha256_file(pairs_path)

    essays = read_jsonl(corpus_dir / "essays.jsonl")
    drafts = {r["id"]: r for r in read_jsonl(corpus_dir / "drafts.jsonl")}
    rewrites = {r["id"]: r for r in read_jsonl(corpus_dir / "chosen.jsonl")}
    essays_by_id = {e["id"]: e for e in essays if e.get("ok")}
    _, heldout_topics = topic_split()

    old_gate = json.loads((corpus_dir / "yield-gate.json").read_text(encoding="utf-8"))
    old_stats = old_gate["stats"]
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))["pairs"]

    heldout_records, heldout_stats = build_heldout_records(
        essays_by_id, drafts, rewrites, heldout_topics, ts.GENERIC_RUBRIC_TEXT
    )
    name_crossover = compute_name_crossover(pairs, heldout_records)

    stats = {
        "train_pairs": old_stats["train_pairs"],
        "topics_with_5plus_pairs": old_stats["topics_with_5plus_pairs"],
        "heldout_valid": heldout_stats["heldout_valid"],
        "heldout_with_valid_chosen": heldout_stats["heldout_with_valid_chosen"],
        "heldout_topics_required": heldout_stats["heldout_topics_required"],
        "heldout_topics_covered": heldout_stats["heldout_topics_covered"],
        "duplicate_prompts": old_stats["duplicate_prompts"],
        "max_trigram_jaccard": old_stats["max_trigram_jaccard"],
        "max_trigram_jaccard_pair": old_stats.get("max_trigram_jaccard_pair"),
        "name_crossover": name_crossover,
        "over_length_pairs": old_stats["over_length_pairs"],
        "median_s_rejected": old_stats["median_s_rejected"],
    }
    gate = yield_gate(stats)

    (corpus_dir / "heldout.json").write_text(
        json.dumps(heldout_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (corpus_dir / "yield-gate.json").write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    new_pairs_sha = sha256_file(pairs_path)
    assert old_pairs_sha == new_pairs_sha, (
        f"pairs-train.json changed during a heldout-only amendment: {old_pairs_sha} != {new_pairs_sha}"
    )

    print(
        json.dumps(
            {
                "verdict": gate["verdict"],
                "reasons": gate["reasons"],
                "pairs_train_sha256_unchanged": old_pairs_sha,
                "heldout_valid": stats["heldout_valid"],
                "heldout_with_valid_chosen": stats["heldout_with_valid_chosen"],
            },
            indent=2,
        )
    )
    return 0 if gate["pass"] else 6


def cmd_manifest(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir)
    file_hashes = {}
    for fname in CORPUS_FILES:
        p = corpus_dir / fname
        if p.exists():
            file_hashes[fname] = sha256_file(p)

    code_hashes = {
        "teacher_style.py": sha256_file(HERE / "teacher_style.py"),
        "teacher_corpus.py": sha256_file(Path(__file__).resolve()),
        "app.py": ts.APP_SHA256,
        "samples.json": sha256_file(ts.TEACHER_TWIN_DIR / "data" / "samples.json"),
    }

    yield_gate_path = corpus_dir / "yield-gate.json"
    yield_result = json.loads(yield_gate_path.read_text(encoding="utf-8")) if yield_gate_path.exists() else None

    drop_counts = {}
    if args.drop_counts and Path(args.drop_counts).exists():
        drop_counts = json.loads(Path(args.drop_counts).read_text(encoding="utf-8"))

    manifest = {
        "created_utc": _utc_now(),
        "file_sha256": file_hashes,
        "code_sha256": code_hashes,
        "models": {
            "base_model": os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B"),
            "base_model_revision": args.base_model_revision or "",
            "teacher_model": "openai/gpt-oss-20b",
            "teacher_model_revision": args.teacher_model_revision or "",
        },
        "versions": {
            "vllm": args.vllm_version or "",
            "torch": args.torch_version or "",
            "triton": args.triton_version or "",
            "triton_kernels_source": args.triton_kernels_source
            or "github.com/triton-lang/triton (python/triton_kernels subdirectory) -- NOT PyPI",
        },
        "chat_template_sha256": args.chat_template_sha256 or "",
        "generation": {
            "essay_reasoning_effort": "low",
            "rewrite_reasoning_effort": "low",
            "draft_kwargs": GENERATE_KWARGS,
        },
        "drop_counts": drop_counts,
        "yield_gate": yield_result,
        "committed_before_any_training": True,
    }
    out_path = corpus_dir / "teacher-corpus-manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    corpus_dir = Path(args.corpus_dir)
    manifest_path = corpus_dir / "teacher-corpus-manifest.json"
    if not manifest_path.exists():
        print("manifest missing", file=sys.stderr)
        return 3
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, expected in manifest.get("file_sha256", {}).items():
        p = corpus_dir / fname
        if not p.exists() or sha256_file(p) != expected:
            print(f"sha256 mismatch: {fname}", file=sys.stderr)
            return 3
    for fname, expected in manifest.get("code_sha256", {}).items():
        if fname == "app.py":
            actual = ts.APP_SHA256
        elif fname == "samples.json":
            actual = sha256_file(ts.TEACHER_TWIN_DIR / "data" / "samples.json")
        elif fname == "teacher_style.py":
            actual = sha256_file(HERE / "teacher_style.py")
        elif fname == "teacher_corpus.py":
            actual = sha256_file(Path(__file__).resolve())
        else:
            continue
        if actual != expected:
            print(f"sha256 mismatch: {fname}", file=sys.stderr)
            return 3
    yield_result = manifest.get("yield_gate")
    if not yield_result or not yield_result.get("pass"):
        print("yield gate FAIL", file=sys.stderr)
        return 6
    print("verify ok")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="teacher_corpus: 260913-jo2 corpus builder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--corpus-dir", required=True)

    p_essays = sub.add_parser("essays")
    add_common(p_essays)
    p_essays.add_argument("--gptoss-url", default="http://127.0.0.1:8001/v1")
    p_essays.add_argument("--workers", type=int, default=16)
    p_essays.set_defaults(func=cmd_essays)

    p_drafts = sub.add_parser("drafts")
    add_common(p_drafts)
    p_drafts.add_argument("--model", default=os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B"))
    p_drafts.add_argument("--batch-size", type=int, default=8)
    p_drafts.set_defaults(func=cmd_drafts)

    p_rewrites = sub.add_parser("rewrites")
    add_common(p_rewrites)
    p_rewrites.add_argument("--gptoss-url", default="http://127.0.0.1:8001/v1")
    p_rewrites.add_argument("--workers", type=int, default=16)
    p_rewrites.add_argument("--max-attempts", type=int, default=3)
    p_rewrites.add_argument("--second-pass", action="store_true")
    p_rewrites.set_defaults(func=cmd_rewrites)

    p_split = sub.add_parser("split")
    add_common(p_split)
    p_split.add_argument("--model", default=os.environ.get("TWIN_BASE_MODEL", "HuggingFaceTB/SmolLM3-3B"))
    p_split.set_defaults(func=cmd_split)

    p_amend = sub.add_parser("amend-heldout")
    add_common(p_amend)
    p_amend.set_defaults(func=cmd_amend_heldout)

    p_manifest = sub.add_parser("manifest")
    add_common(p_manifest)
    p_manifest.add_argument("--base-model-revision", default="")
    p_manifest.add_argument("--teacher-model-revision", default="")
    p_manifest.add_argument("--vllm-version", default="")
    p_manifest.add_argument("--torch-version", default="")
    p_manifest.add_argument("--triton-version", default="")
    p_manifest.add_argument("--triton-kernels-source", default="")
    p_manifest.add_argument("--chat-template-sha256", default="")
    p_manifest.add_argument("--drop-counts", default="")
    p_manifest.set_defaults(func=cmd_manifest)

    p_verify = sub.add_parser("verify")
    add_common(p_verify)
    p_verify.set_defaults(func=cmd_verify)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

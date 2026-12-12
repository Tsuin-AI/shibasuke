"""Authored answers to questions the developer asks ABOUT THE TWIN ITSELF
(quick task 260813-k43): how the training works, what happens to what he
says, and what the twin can actually do.

Why these are authored constants rather than fine-tuned into the adapter, or
generated:

  * They are statements about DATA HANDLING and TRAINING. The deployed 3B has
    already produced a false one this week -- a free-generation run of the
    intro emitted "I'm not saved without your explicit OK", which is not true
    of this system. A LoRA gives a tendency; an authored constant gives a
    guarantee, and on this topic the guarantee is the requirement.
  * Fine-tuning facts into weights is the wrong instrument regardless. The
    project's own measurement (MEMORY.md "RLPF tiny-corpus regression") is
    that a 443-row corpus REGRESSED the twin. A handful of FAQ rows would not
    reliably install a fact, and would dilute a per-developer adapter whose
    entire value is that it was trained on HIS work.

Accuracy is the whole point of this module, so every claim below is
traceable: the recording claim matches `_INTRO_MESSAGE_TEMPLATE` and
`get_style_capture_enabled`; the consent claim matches the single
`store.write_skill` call site in `capture/inquiry.py`, which sits behind
`is_explicit_confirmation`; the pipeline order matches the training worker's
SFT -> DPO -> GRPO stages. Do not edit an answer without re-reading what it
describes.

Stdlib only, no model, no store, no network -- so a wrong answer cannot be
introduced by a retrieval miss or a generation temperature.
"""

from __future__ import annotations

import re

# --- Is this message a question at all? / aimed at the twin? ----------------

# Two predicates, because they have different consumers with different needs
# (quick task 261019-7ij, decision S2):
#
#   reads_as_question          "is this a question AT ALL?"  Shape only (plus
#                              one deliberate exception, O4). Used by
#                              `capture.inquiry.handle_owner_reply` (the consume
#                              guard) and by `twin.discord_bots` (answering an
#                              owner question without an @-mention). BOTH
#                              routing sites must use it together: if only the
#                              consume guard widened, every question newly
#                              rescued from misattribution would then be dropped
#                              unanswered by the mention gate -- the 260813-k43
#                              "invitation that goes nowhere" failure.
#   is_twin_directed_question  "is this a question ABOUT THE TWIN?"  The
#                              narrow gate, reads_as_question AND
#                              _TWIN_SUBJECT_RE. Used ONLY by
#                              `match_self_knowledge`, because an authored
#                              data-handling answer fired on the wrong topic is
#                              a false claim about data handling.
#
# The chosen error direction: when in doubt, DO NOT ATTRIBUTE. A genuine answer
# misread as a question costs one question<->answer binding for one turn (the
# record stays `asked`, he can reply again, his words are still captured by the
# chat-statement and conversation paths). The reverse -- the behavior before
# 261019-7ij -- manufactured a fabricated attributed quote into the permanent
# per-developer corpus and the training rows. Over-widening is bounded by:
# shape only, every no-"?" signal anchored at the START of the message, and a
# word cap on the no-"?" branch.
#
# reads_as_question is evaluated in this ORDER, and the order is the spec:
#   A. ends with "?"                 -> True  (the old rule, kept; so this is a
#                                       strict superset of what was caught).
#   B. contains "?" but not at the end -> decided by the tail after the LAST "?"
#                                       alone, and never falls through to C.
#   C. contains no "?" at all        -> short messages only, and only if an
#                                       opener (O1-O4) matches at the START.
# B must precede C because the protected counter-example "why did I do it that
# way? because the lock was contended" ALSO satisfies C's wh+auxiliary opener
# test; only B's look at the tail ("because ...": a self-answer) keeps it an
# ANSWER. Honest limitation: B's connective list is derived from that one
# string -- "why did I do it that way? the lock was contended" has no connective
# and reads as a question. That is the chosen error direction.
#
# Knowingly NOT fixed here (the test file pins both, by defect id): a greeting
# ("hi", 7IJ-OOS-01) is not a question, and a reply bound to whatever question
# happens to be open ("yes you have. jordan' birthday ...", 7IJ-OOS-02) is an
# attribution defect, not an interrogativity one.
_UNMARKED_QUESTION_MAX_WORDS = 12

_WH = r"(?:what|who|whom|whose|which|when|where|why|how)"
_AUX_ANY = r"(?:is|are|was|were|am|do|does|did|can|could|will|would|shall|should|may|might|have|has|had)"
# Do-support and modals only. NOT the copulas is/are/was/were.
_AUX_DO = r"(?:do|does|did|can|could|will|would|shall|should|may|might)"

# Clause B: a tail that begins with one of these is the speaker ANSWERING his
# own rhetorical question, so the message stays an answer.
_SELF_ANSWER_TAIL_RE = re.compile(
    r"^(?:(?:because|cos|cuz|since|so|as|the reason|that['\u2019]?s|it['\u2019]?s|its|it was"
    r"|mainly|mostly|basically)\b|answer:|a:)",
    re.IGNORECASE,
)

# Clause C openers. Separate named patterns, not one alternation: O2's
# do-support-only restriction is the thing that keeps declaratives declarative,
# and each must stay legible and independently editable.
#
# O1: wh-word immediately followed by an auxiliary. "what is 1+1".
_O1_WH_AUX_RE = re.compile(rf"^{_WH}\s+{_AUX_ANY}\b", re.IGNORECASE)
# O2: wh-word, 1-2 intervening tokens, then a DO-SUPPORT / MODAL auxiliary only.
# "what question did I ask just now". Excluding the copulas at distance >= 1
# is load-bearing: "what worked was the email campaign" and "what
# underperformed was the paid ads channel" are free relatives + copula, i.e.
# declarative; wh + noun + do-support is genuine subject-auxiliary inversion.
# Do not collapse O1 and O2. (Known residual: "what we did was ship it" is a
# free relative with a do-support verb and reads as a question -- accepted.)
_O2_WH_GAP_DO_RE = re.compile(rf"^{_WH}\s+(?:\S+\s+){{1,2}}{_AUX_DO}\b", re.IGNORECASE)
# O3: yes/no inversion -- a leading auxiliary followed by a QUESTION-SHAPED
# pronoun. "do you store what i say". `the`, `that`, `this` and `it` are
# DELIBERATELY ABSENT (plan review W2): they front short declaratives -- "do it
# right, always", "was the lock contention, took a day", "is the reason we
# froze it" -- and admitting them would eat genuine answers on a loop whose
# measured yield is already 3 usable rows in 14. Do not re-add them for
# symmetry; the asymmetry is the point. Cost, stated in the open: "is it a
# monorepo we ship nightly" (a real question) reads as an answer
# (7IJ-OOS-06). Residual: `my`, `your`, `our`, `any`, `some` stay in the set,
# so "was my lock contention, took a day" still reads as a question; that is
# accepted and pinned rather than narrowed without re-measuring.
_O3_AUX_PRONOUN_RE = re.compile(
    rf"^{_AUX_ANY}\s+(?:you|i|we|they|he|she|there|my|your|our|any|some)\b", re.IGNORECASE
)
# O4 (leading wh-word) additionally requires _TWIN_SUBJECT_RE; see below.
_O4_WH_RE = re.compile(rf"^{_WH}\b", re.IGNORECASE)

# The twin's own subject matter. Reused by O4 and by is_twin_directed_question;
# unchanged since 260813-k43, where it was reviewed for the authored-answer
# path.
_TWIN_SUBJECT_RE = re.compile(
    r"\byou\b|\byour\b|\byourself\b|\btwin\b|\brlpf\b|\bfine[- ]?tun\w*\b"
    r"|\btrain(ing|ed|s)?\b|\badapter\b|\bmodel\b|\bcommands?\b"
    # Data-handling questions often name neither the twin nor training --
    # "what happens to my data?" is the canonical one, and it is the single
    # question a departing employee is most entitled to a straight answer to.
    r"|\bmy data\b|\bprivacy\b|\bdelete[ds]?\b"
    r"|\b(saved|stored|kept|recorded|recording)\b",
    re.IGNORECASE,
)


def reads_as_question(text: str) -> bool:
    """True when `text` reads as a question rather than as an answer to the
    twin's own open question. Pure shape, with the single exception of O4.

    The ordered A/B/C rule and the error direction are documented in the
    comment block above; the order is the specification. Used by
    `capture.inquiry.handle_owner_reply` (consume guard) and
    `twin.discord_bots` (answer-without-a-mention routing) -- both, together.
    """
    s = (text or "").strip()
    if not s:
        return False
    # A. Ends with "?": today's rule, preserved.
    if s.endswith("?"):
        return True
    # B. A "?" that is not last: judge the tail after the LAST "?" alone, and
    #    never fall through to C (see the precedence note above).
    if "?" in s:
        tail = s.rsplit("?", 1)[1].strip()
        return not _SELF_ANSWER_TAIL_RE.match(tail)
    # C. No "?" anywhere: short messages only, openers anchored at the START.
    if len(s.split()) > _UNMARKED_QUESTION_MAX_WORDS:
        return False
    if _O1_WH_AUX_RE.match(s) or _O2_WH_GAP_DO_RE.match(s) or _O3_AUX_PRONOUN_RE.match(s):
        return True
    # O4 is the one deliberately NON-shape clause: "what happens to my data"
    # has no "?" and no auxiliary, but the looser shape test is safe when the
    # message names the twin or its data handling.
    return bool(_O4_WH_RE.match(s) and _TWIN_SUBJECT_RE.search(s))


def is_twin_directed_question(text: str) -> bool:
    """True when `text` reads as a question ABOUT THE TWIN or its data
    handling: `reads_as_question` AND the narrow `_TWIN_SUBJECT_RE` gate.

    Used ONLY by `match_self_knowledge`, to decide whether an authored answer
    about data handling / training / capabilities may fire. It stays narrow on
    purpose: an authored data-handling answer fired at an unrelated question
    ("what is 1+1") would be a false claim about data handling. It is NOT the
    routing guard any more -- `handle_owner_reply` and `discord_bots` use
    `reads_as_question`.
    """
    stripped = (text or "").strip()
    return reads_as_question(stripped) and bool(_TWIN_SUBJECT_RE.search(stripped))


# --- Authored answers -------------------------------------------------------

_TRAINING_ANSWER = (
    "Here's how it actually works. When you correct me, the correction is "
    "stored as a Personal Feedback row against the question it belongs to. "
    "Those rows are what training runs on: first supervised fine-tuning on "
    "your corrected answers, then DPO, which learns from the contrast between "
    "what I said and what you said instead, then GRPO, a reinforcement step "
    "that scores my attempts on how close they land to your version. What "
    "comes out is a LoRA adapter that is yours specifically -- the base model "
    "is untouched and shared.\n\n"
    "Two things worth being straight about. It runs on a GPU as a separate "
    "job, scheduled or started by hand -- not continuously while we talk, so "
    "correcting me now won't change my next answer today. And it takes a fair "
    "number of corrections to help: on a small set we've measured it coming "
    "out slightly WORSE than not training at all. The corpus is the thing "
    "that matters, not any single correction."
)

_DATA_ANSWER = (
    "Straight answer: I record more than I file.\n\n"
    "Everything you post in this channel is recorded -- kept as raw events, "
    "and used as examples of how you write. Your answers to my questions are "
    "also kept as training rows. None of that asks you each time, and I'd "
    "rather you know that than be surprised by it later.\n\n"
    "What does NOT happen without you: writing a lasting note about your work. "
    "When I think an answer is worth keeping, I draft it, show you the draft, "
    "and it is only filed if you reply \"yes\" to that message. That is one "
    "specific gate on one specific action, and it is the only promise I make "
    "about your data."
)

_CAPABILITIES_ANSWER = (
    "What I can do, honestly scoped:\n\n"
    "I answer questions about your work from what has been captured -- and I "
    "say so when I don't have the material rather than guessing. I ask you "
    "questions to capture the reasoning behind what you built. When you answer "
    "one, I draft it as a note and file it only if you say yes. And you can "
    "correct anything I get wrong, which is what trains me.\n\n"
    "I'm not a shell -- I don't run commands on your machine or touch your "
    "repos. If you want to know whether I can do something specific, ask me "
    "and I'll tell you straight instead of pretending."
)

# Ordered most-specific first: a message can plausibly hit more than one
# pattern ("what happens to what I say when you train?"), and the ordering is
# the tie-break. Data handling wins over training because a question that
# mentions both is a question about HIS data.
_TOPICS: tuple[tuple[re.Pattern, str], ...] = (
    (
        re.compile(
            r"\b(what happens to|where does .* go|who (can )?see|is .*\b(saved|stored|kept|recorded)"
            r"|do you (save|store|keep|record)|are you (saving|storing|keeping|recording)"
            r"|my data|privacy|delete)\b",
            re.IGNORECASE,
        ),
        _DATA_ANSWER,
    ),
    (
        re.compile(
            r"\b(rlpf|fine[- ]?tun\w*|train(ing|ed|s)?|adapter|lora"
            r"|how do (i|we) (teach|correct|improve))\b",
            re.IGNORECASE,
        ),
        _TRAINING_ANSWER,
    ),
    (
        re.compile(
            r"\b(what (can|do) you do|what are you (able|capable)|commands?|capabilit\w+"
            r"|can you (run|execute|access)|what else)\b",
            re.IGNORECASE,
        ),
        _CAPABILITIES_ANSWER,
    ),
)


def match_self_knowledge(text: str) -> str | None:
    """The authored answer for a twin-directed question about the twin
    itself, or None when no topic matches (the caller then falls through to
    its normal path).

    Only fires for messages `is_twin_directed_question` already accepts (the
    narrow subject gate, deliberately NOT the broad `reads_as_question`), so a
    passing remark that happens to contain the word "training" cannot trigger
    a lecture -- it has to be shaped like a question aimed at the twin.
    """
    if not is_twin_directed_question(text):
        return None
    stripped = (text or "").strip()
    for pattern, answer in _TOPICS:
        if pattern.search(stripped):
            return answer
    return None


__all__ = [
    "reads_as_question",
    "is_twin_directed_question",
    "match_self_knowledge",
]

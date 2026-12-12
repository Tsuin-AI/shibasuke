"""Twin harness — build_agent (TWN-01 skill injection) and handle_question
(the grounded/attributed/badged answer or hedge orchestrator, TWN-04/05/06).

Anti-circular-import wiring: this module never imports main.py. main.py
constructs the shared TwinAdapterServer once at startup and calls
twin.set_server(...); handle_question reaches it via twin.get_server()
rather than reconstructing it.

Untrusted-content boundary (RESEARCH Pitfall 6 / chatml.py discipline): the
system prompt is built ONLY from the developer's trusted profile/memory.
Retrieved grounding content and the teammate's raw question are confined to
a tool-role and a user-role turn respectively, injected by handle_question
at call time — never concatenated into the system prompt. This is the same
prompt-injection boundary capture/chatml.py already established for the
diff/commit content in Phase 1.

handle_question is the single callable 02-03's Discord bots invoke as
on_question.
"""

from __future__ import annotations

import os
import re

from strands import Agent
from strands.vended_plugins.skills import AgentSkills

from capture import config, self_knowledge, small_talk  # get_fastweights_enabled()/get_fastweights_top_k() -- checked FIRST (Pitfall 8)
from capture import guided_interview
# small_talk is imported module-level (not lazy) deliberately (quick task
# 260813-smt): tests monkeypatch harness.small_talk, and the module is pure
# stdlib + capture siblings (capture.config, capture.inquiry,
# capture.style_capture, twin.grounding_gate), so it costs nothing at import
# time.
from storage.provider import get_store
from twin import confidence, grounding_gate, retrieval, schedule_intent
from twin import busy_badge, busy_reason, busy_wait_message, get_server, is_training, training_wait_message
from twin.model_provider import SmolLM3StrandsModel

# Discord already caps messages at 2000 chars; cap again here so a question
# reaching handle_question through any other future surface is bounded too
# (V5 input validation, RESEARCH Security Domain).
_QUESTION_MAX_CHARS = 2000
# Cap each injected grounding snippet so a large profile/skill/commit body
# can't blow out the prompt budget.
_SNIPPET_MAX_CHARS = 800
# The greeting is an INVITATION, not the exhaustive project list (that's the
# project-list short-circuit's job, uncapped) -- cap so a many-bullet overview
# doesn't turn "hi" into a paragraph.

# Runtime TEST/MAINTENANCE MODE — a pure in-process toggle (no env knob),
# mirroring the existing is_training()-style flag in twin/__init__.py. When
# "on", handle_question short-circuits before retrieval/build_agent/the model
# and returns the stock "msg" instead, so tests can hit the live twin without
# any ping reaching the model. Flippable at runtime via POST /twin/test-mode;
# never persisted, always defaults OFF.
_TEST_MODE = {
    "on": False,
    "msg": "🛠️ Currently running some tests, back shortly — please try again in a few minutes.",
}


def set_test_mode(on: bool, msg: str | None = None) -> dict:
    """Flip test/maintenance mode on or off. If msg is a non-empty string,
    replace the stored stock message; msg=None or "" leaves the prior/default
    message unchanged. Returns a COPY of the resulting state."""
    _TEST_MODE["on"] = bool(on)
    if msg:
        _TEST_MODE["msg"] = msg
    return dict(_TEST_MODE)


def get_test_mode() -> dict:
    """Current test/maintenance mode state, as a COPY (callers cannot mutate
    internal state through the returned dict)."""
    return dict(_TEST_MODE)


# --- Current-topic tracker -------------------------------------------------
# Per-conversation "current topic": the subject the user is talking about right
# now. It lets the twin resolve vague follow-ups ("what does the model do?",
# "how do you load it?", "tell me more") to whatever is under discussion instead
# of retrieving a DIFFERENT project — and it UPDATES the moment the user names a
# new subject, which also stops the previous answer from bleeding onto a new one
# (the Sutton->Hinton mixup). It's a single concise string, so unlike a raw
# history window it can't pile up and contaminate. Reset on /flush.
_CONVERSATION_TOPIC: dict[str, str] = {}

# Words that look capitalized (sentence starts, pronouns, verbs) but are NOT a
# topic — so a bare "How do you..." doesn't reset the topic to "How".
_TOPIC_STOPWORDS = {
    "i", "the", "a", "an", "and", "or", "but", "how", "what", "when", "where",
    "why", "who", "which", "whose", "can", "could", "would", "should", "will",
    "let", "lets", "let's", "he", "she", "it", "they", "them", "you", "your",
    "our", "we", "us", "me", "my", "do", "does", "did", "is", "are", "was",
    "were", "have", "has", "had", "tell", "yes", "no", "ok", "okay", "sure",
    "hi", "hello", "hey", "so", "about", "more", "also", "again",
}


def reset_topic(dev_id: str) -> None:
    """Forget the current conversation topic (called on /flush)."""
    _CONVERSATION_TOPIC.pop(dev_id, None)


# "List the projects" is the single most important query for a memorial twin,
# and the 7B keeps deflecting it ("I've worked on these projects, feel free to
# ask!") even with the overview in the prompt. So intercept it deterministically
# and enumerate straight from the curated overview — same short-circuit
# discipline as greetings/scheduling. Matches "list/name ... projects", "what/
# which ... projects", "what has he built/worked on/done", "(any) other
# projects".
_LIST_PROJECTS_RE = re.compile(
    r"\b(?:list|name)\b.{0,30}\bprojects?\b"
    r"|\b(?:what|which)\b.{0,30}\bprojects?\b"
    r"|\bother\b.{0,15}\bprojects?\b"
    r"|\bwhat\b.{0,30}\b(?:worked?\s+on|working\s+on|built|build|done|created|made)\b",
    re.I,
)


# The short-reasoner sometimes overthinks a heavy question, blows its token
# budget inside <think>, and collapses to just the identity line from the prompt
# ("I'm Shibasuke's twin."). Detect that stub so a non-identity question can retry.
_IDENTITY_STUB_RE = re.compile(r"^[\"'\s]*i\s*(?:['’]?\s*m|\s+am)\b.{0,60}\btwin\b[.!?\"'\s]*$", re.I)
# ... but don't retry when the user ACTUALLY asked who/what the twin is.
_IDENTITY_QUESTION_RE = re.compile(
    r"\bwho\s+(?:are|r)\s+(?:you|u|this)\b|\bwhat\s+are\s+you\b|\bwho\s+is\s+this\b"
    r"|introduce\s+yourself|\byour\s+name\b",
    re.I,
)


# The model habitually opens answers with "I'm Shibasuke's twin." (learned from the
# identity line) and then gives the real content. That preamble is noise on every
# non-identity answer — strip it when substantive content follows, but keep it
# when it IS the whole answer (a genuine "who are you?" reply).
_IDENTITY_PREAMBLE_RE = re.compile(
    r"^[\"'\s]*i(?:['’]m|\s*am)\s+[A-Za-z0-9'’]+(?:['’]s)?\s+(?:ai\s+)?twin\b[.,!]?\s+"
    r"(?:and\s+|so\s+|but\s+|here[,\s].{0,30}?[.,!]\s+)?",
    re.I,
)


def _strip_identity_preamble(answer: str) -> str:
    m = _IDENTITY_PREAMBLE_RE.match(answer or "")
    if m and len((answer or "")) - m.end() >= 20:
        return answer[m.end():].lstrip()
    return answer


def _overview_project_names(overview: str) -> list[str]:
    """Pull the project names from the curated overview's bullet lines.

    The overview lists one project per "- Name: description" line; the name is
    the text before the first colon. Returns [] if the overview isn't in that
    shape (so the caller falls through to the model instead of short-circuiting
    with an empty list).
    """
    names: list[str] = []
    for line in (overview or "").splitlines():
        line = line.strip()
        if not line.startswith(("-", "*", "•")):
            continue
        body = line[1:].strip()
        name = body.split(":", 1)[0].strip() if ":" in body else ""
        # Guard against a whole sentence sneaking in when there's no colon.
        if name and len(name) <= 70:
            names.append(name)
    return names


# Bare-greeting tokens (lowercased, matched against the normalized question: letters
# and single spaces only, accents KEPT). Accented and unaccented forms are both listed
# on purpose (olá/ola, buenos días/buenos dias) because users type either.
_GREETINGS = frozenset({
    # en
    "hi", "hello", "hey", "yo", "sup", "hiya", "howdy", "greetings",
    "hello world", "hi there", "hey there", "hello there", "good morning",
    "good afternoon", "good evening",
    # zh
    "你好", "您好", "哈喽", "哈啰", "哈囉", "嗨",
    # ja
    "こんにちは", "こんにちわ", "おはよう", "おはようございます", "こんばんは",
    "やあ", "どうも", "はじめまして",
    # ko
    "안녕", "안녕하세요", "안녕하십니까", "여보세요",
    # ms
    "hai", "helo", "apa khabar", "salam", "selamat pagi", "selamat petang",
    # es
    "hola", "buenas", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
    # fr
    "bonjour", "salut", "coucou", "bonsoir", "ça va",
    # de
    "hallo", "guten tag", "guten morgen", "guten abend", "servus", "moin",
    # pt
    "ola", "olá", "oi", "bom dia", "boa tarde", "boa noite",
    # it
    "ciao", "salve", "buongiorno", "buonasera",
    # ru
    "привет", "здравствуйте", "здравствуй", "добрый день", "доброе утро", "добрый вечер",
})

# Localized greeting replies, keyed by the CASE-SENSITIVE canonical UI language code.
# `en` reproduces the original English literals byte-for-byte.
_GREET_TEMPLATES = {
    "en": {
        "intro": "Hi! I'm {name}'s twin. Ask me about {name}'s work — {list}.",
        "preschool": ("Hi! I'm {name}'s twin. I'm still in the pre-school phase "
                      "-- I need more training before I'm useful. Ask {name} to "
                      "answer my questions and I'll get there."),
        "conj": "or",
    },
    "zh-Hans": {
        "intro": "你好！我是 {name} 的分身。可以问我关于 {name} 的工作——{list}。",
        "preschool": "你好！我是 {name} 的分身。我还处于学前阶段——在能帮上忙之前还需要更多训练。请让 {name} 回答我的问题，我会慢慢学会。",
        "conj": "或",
    },
    "zh-Hant": {
        "intro": "你好！我是 {name} 的分身。可以問我關於 {name} 的工作——{list}。",
        "preschool": "你好！我是 {name} 的分身。我還處於學前階段——在能幫上忙之前還需要更多訓練。請讓 {name} 回答我的問題，我會慢慢學會。",
        "conj": "或",
    },
    "ms": {
        "intro": "Hai! Saya kembar {name}. Tanya saya tentang kerja {name} — {list}.",
        "preschool": "Hai! Saya kembar {name}. Saya masih di peringkat prasekolah — saya perlukan lebih banyak latihan sebelum berguna. Minta {name} menjawab soalan saya dan saya akan sampai ke sana.",
        "conj": "atau",
    },
    "ja": {
        "intro": "こんにちは！{name} のツインです。{name} の仕事について聞いてください——{list}。",
        "preschool": "こんにちは！{name} のツインです。まだ就学前の段階で、役に立つにはもっと学習が必要です。{name} に私の質問へ答えてもらえれば、少しずつ成長できます。",
        "conj": "または",
    },
    "ko": {
        "intro": "안녕하세요! {name}의 트윈입니다. {name}의 작업에 대해 물어보세요 — {list}.",
        "preschool": "안녕하세요! {name}의 트윈입니다. 아직 취학 전 단계라 쓸모 있으려면 더 많은 학습이 필요합니다. {name}에게 제 질문에 답해 달라고 하시면 점점 나아질 거예요.",
        "conj": "또는",
    },
    "es": {
        "intro": "¡Hola! Soy el gemelo de {name}. Pregúntame sobre el trabajo de {name}: {list}.",
        "preschool": "¡Hola! Soy el gemelo de {name}. Todavía estoy en la fase preescolar: necesito más entrenamiento antes de ser útil. Pídele a {name} que responda a mis preguntas y llegaré.",
        "conj": "o",
    },
    "fr": {
        "intro": "Bonjour ! Je suis le jumeau de {name}. Posez-moi des questions sur le travail de {name} — {list}.",
        "preschool": "Bonjour ! Je suis le jumeau de {name}. Je suis encore en phase préscolaire — il me faut plus d'entraînement avant d'être utile. Demandez à {name} de répondre à mes questions et j'y arriverai.",
        "conj": "ou",
    },
    "de": {
        "intro": "Hallo! Ich bin der Twin von {name}. Frag mich zu {name}s Arbeit – {list}.",
        "preschool": "Hallo! Ich bin der Twin von {name}. Ich bin noch in der Vorschulphase – ich brauche mehr Training, bevor ich nützlich bin. Bitte {name}, meine Fragen zu beantworten, dann komme ich dahin.",
        "conj": "oder",
    },
    "pt": {
        "intro": "Olá! Sou o gêmeo de {name}. Pergunte-me sobre o trabalho de {name} — {list}.",
        "preschool": "Olá! Sou o gêmeo de {name}. Ainda estou na fase pré-escolar — preciso de mais treino antes de ser útil. Peça ao {name} para responder às minhas perguntas e eu chegarei lá.",
        "conj": "ou",
    },
    "it": {
        "intro": "Ciao! Sono il gemello di {name}. Chiedimi del lavoro di {name} — {list}.",
        "preschool": "Ciao! Sono il gemello di {name}. Sono ancora in fase prescolare — mi serve più addestramento prima di essere utile. Chiedi a {name} di rispondere alle mie domande e ci arriverò.",
        "conj": "o",
    },
    "ru": {
        "intro": "Привет! Я двойник {name}. Спрашивайте о работе {name} — {list}.",
        "preschool": "Привет! Я двойник {name}. Я ещё на дошкольном этапе — мне нужно больше обучения, прежде чем я стану полезным. Попросите {name} ответить на мои вопросы, и я научусь.",
        "conj": "или",
    },
}


def get_topic(dev_id: str) -> str:
    """Current tracked topic for this developer's conversation ("" if none)."""
    return _CONVERSATION_TOPIC.get(dev_id, "")


def _detect_topic(question: str, overview: str, prev: str) -> str:
    """Return the topic THIS question is about, else keep the previous topic.

    Priority: (1) a known subject named in the curated overview, (2) any other
    capitalized proper-noun phrase in the question, (3) — for a pure follow-up
    with no named subject — the previous topic. This means naming a new subject
    switches the topic, while "what does it do?" inherits the last one.
    """
    q = (question or "").strip()
    if not q:
        return prev
    ql = q.lower()

    # (1) A subject the curator listed in the overview (case-insensitive). Build
    # candidate phrases from the capitalized names in the overview: every
    # contiguous 2+-word n-gram (so the user's shorter "space invaders" still
    # matches the fuller "Space Invaders DeepRL"), plus distinctive single words
    # (len>=6, which drops the developer's own first name so "has Shibasuke met X?"
    # doesn't get hijacked to "Shibasuke"). Longest match wins.
    terms = re.findall(r"[A-Z][A-Za-z0-9'&.\-]+(?:\s+[A-Z0-9][A-Za-z0-9'&.\-]+)*", overview or "")
    candidates: set[str] = set()
    for t in terms:
        words = t.split()
        if len(words) == 1:
            if len(t) >= 6:
                candidates.add(t)
        else:
            for n in range(2, len(words) + 1):
                for i in range(len(words) - n + 1):
                    candidates.add(" ".join(words[i:i + n]))
    matched = [c for c in candidates if c.lower() in ql]
    if matched:
        return max(matched, key=len)

    # (2) Any capitalized proper-noun phrase in the question itself (a person /
    # project the overview doesn't list), skipping sentence-start stopwords.
    caps = re.findall(r"\b[A-Z][A-Za-z0-9'&.\-]+(?:\s+[A-Z0-9][A-Za-z0-9'&.\-]+)*", q)
    caps = [c for c in caps if len(c) > 2 and c.lower() not in _TOPIC_STOPWORDS]
    if caps:
        return caps[-1]

    # (3) Pure follow-up (no named subject) -> stay on the current topic.
    return prev


def _display_name(dev_id: str) -> str:
    """Human-facing name for the developer whose twin this is, resolved PER
    dev_id. dev_id stays the storage/routing key everywhere; only the
    identity a teammate SEES is resolved here. The full per-dev/global/
    dev_id resolution order and its rationale live in the single source of
    truth this delegates to: capture.config.get_dev_display_name."""
    return config.get_dev_display_name(dev_id)


def _twin_name(dev_id: str, store) -> str | None:
    """Optional proper name for the twin ITSELF, distinct from the developer's
    display name — this is what lets the developer name their twin (e.g. "Ada").
    Resolved per request (so it can be changed live, no restart) from the
    per-dev config.json "twin_name", falling back to the TWIN_NAME env var.
    None means the twin has no proper name and introduces itself simply as
    "{developer}'s twin"."""
    try:
        cfg = store.get_config(dev_id) or {}
    except Exception:  # noqa: BLE001 - a config read must never break answering
        cfg = {}
    name = str(cfg.get("twin_name", "")).strip()
    if not name:
        name = os.environ.get("TWIN_NAME", "").strip()
    return name or None


def _pronouns(dev_id: str, store) -> str:
    """Configurable pronouns for the twinned developer (e.g. "she/her"), used when
    the twin refers to them in the third person. Resolved per request (changeable
    live, no restart) from per-dev config.json "pronouns", then the TWIN_PRONOUNS
    env var. Defaults to "they/them" — the neutral choice when nothing is set;
    pronouns are never inferred from the developer's name."""
    try:
        cfg = store.get_config(dev_id) or {}
    except Exception:  # noqa: BLE001 - a config read must never break answering
        cfg = {}
    p = str(cfg.get("pronouns", "")).strip()
    if not p:
        p = os.environ.get("TWIN_PRONOUNS", "").strip()
    return p or "they/them"


def _twin_self_pronouns(dev_id: str, store) -> str:
    """Pronouns for the TWIN persona itself (e.g. Ada), distinct from the
    developer's — how a user refers to the twin, not the developer.

    Before setup/onboarding the twin is an unshaped assistant, so this defaults
    to the neutral "it/it" (subject/object, matching the they/them and she/her pattern). A gendered persona (e.g. she/her for Ada) is
    applied only once it is explicitly configured or the user's preference is
    known — never assumed up front. Resolved per request from per-dev
    config.json "twin_pronouns", then the TWIN_SELF_PRONOUNS env var."""
    try:
        cfg = store.get_config(dev_id) or {}
    except Exception:  # noqa: BLE001 - a config read must never break answering
        cfg = {}
    p = str(cfg.get("twin_pronouns", "")).strip()
    if not p:
        p = os.environ.get("TWIN_SELF_PRONOUNS", "").strip()
    return p or "it/it"


def _identity_system_prompt(dev_id: str, store, asker_is_owner: bool = False,
                            answer_mode: str = "conversational",
                            topic: str = "", topic_is_external: bool = False) -> str:
    """Build the trusted system prompt: twin identity + profile + memory.

    Deliberately excludes retrieved grounding and the raw question — those
    are the caller's (handle_question's) job to inject as tool/user turns.

    Two identity stances, selected per-developer via config `identityMode`:

      * "persona" (DEFAULT, memorial): the twin answers AS the developer, in
        the FIRST person ("I built X") — preserving their remembered voice.
      * "distinct": the twin is a separate agent that attributes the
        developer's work to them (by name for teammates, "you" for the owner)
        and keeps its own work separate — for attribution-sensitive tasks.
        `asker_is_owner` only matters in distinct mode.
    """
    name = _display_name(dev_id)
    twin_name = _twin_name(dev_id, store)
    pronouns = _pronouns(dev_id, store)
    twin_pronouns = _twin_self_pronouns(dev_id, store)
    who = f"{twin_name}, {name}'s AI twin" if twin_name else f"{name}'s AI twin"
    intro = f"I'm {twin_name}, {name}'s twin" if twin_name else f"I'm {name}'s twin"
    mode = ((store.get_config(dev_id) or {}).get("identityMode") or "persona").strip().lower()

    # LEAN system prompt: identity + faithfulness guardrail only. All STYLE and
    # BEHAVIOR (direct-answer, no-deflection, brevity, format, small talk, subject
    # tracking, no-fake-code) was moved OUT to be fine-tuned into the model — see
    # twin/behavior_finetune_target.md. Re-sending those static rules every turn
    # just fills context and makes the 7B drown. Critical behaviors are held by
    # code short-circuits (greeting, project-list, schedule/mode) + the one
    # faithfulness line below, not by prompt text.
    if mode != "distinct":
        # PERSONA (default, memorial): answer AS the developer, first person.
        parts = [
            f'You are {name}\'s AI twin. Answer as {name}, in the first person ("I built…", '
            f'"I decided…"), preserving {name}\'s knowledge and voice. Only claim work {name} '
            f'actually did; credit other contributors by name. If asked who or what you are, '
            f'say "{intro}."',
        ]
    else:
        # DISTINCT (attribution-sensitive): a separate agent from the developer.
        if asker_is_owner:
            address = (f'You are {who}, a distinct agent representing {name} (you are NOT {name}). '
                       f'The asker is {name}, so refer to {name}\'s work as "you"/"your"; speak of '
                       f'yourself in the first person. Credit other contributors by name.')
        else:
            address = (f'You are {who}, a distinct agent representing {name} (you are NOT {name}). '
                       f'Refer to {name} in the third person by name with {pronouns} pronouns; speak '
                       f'of yourself in the first person. Credit other contributors by name.')
        parts = [
            address,
            f'Your own pronouns are {twin_pronouns}. If asked who or what you are, say "{intro}."',
        ]

    # The ONE behavioral line kept in-prompt: faithfulness. This is a safety
    # guardrail for a memorial twin (no fabrication), not a style rule, so it
    # stays until it's reliably in the weights.
    parts.append(
        f"Answer from the AUTHORITATIVE OVERVIEW and the reference notes below. Do NOT invent "
        f"projects, facts, or code; if something isn't there, say you don't have it."
    )

    # Current-topic anchor: the tracked subject of the conversation. It lets a
    # vague follow-up resolve to the RIGHT thing ("what does the model do?" while
    # on Space Invaders answers about THAT model, not another project) without
    # dragging the whole prior turn in. Only added when a topic is set, and it
    # explicitly yields the moment the user names something else.
    if topic and topic_is_external:
        # The subject is an EXTERNAL person/topic, not the developer's own work.
        # Without this, the persona reflex ("I built X") makes the model claim a
        # relationship it has no memory of ("I have worked with Rich Sutton") or
        # hijack the question and answer about its OWN work ("What is Sutton's
        # biggest contribution?" -> "My biggest contribution is Project X").
        parts.append(
            f'The current subject, "{topic}", is an EXTERNAL person or topic — NOT {name}\'s own '
            f'work. Answer about "{topic}" itself, honestly, from general knowledge (or say you '
            f'don\'t know). Do NOT describe {name}\'s own projects as if they were the answer, and '
            f'do NOT claim {name} has met, worked with, or collaborated with anyone unless you '
            f'actually remember it.'
        )
    elif topic:
        parts.append(
            f'Current topic: "{topic}". Resolve vague references ("it", "that", "the model", '
            f'"tell me more") to it, unless the user names a different subject.'
        )

    # Mode: one short line. Conversational is the default (chat as the developer);
    # coding means the user is asking about the code/project. The heavier
    # behavioral rules that used to live here are now a fine-tune target.
    if str(answer_mode).strip().lower() == "coding":
        parts.append(f"The user is asking about {name}'s code/project — answer from the notes below.")
    else:
        parts.append(f"Chat naturally as {name}; only go into code/commits when the user asks.")

    # Curated overview (editable in Settings -> config "twinOverview"): the
    # authoritative, per-developer facts. Kept in-prompt because it's dynamic
    # content, not style. The directive around it moved to the faithfulness line
    # above; here just the labeled content.
    overview = ((store.get_config(dev_id) or {}).get("twinOverview") or "").strip()
    if overview:
        parts.append(f"AUTHORITATIVE OVERVIEW of {name}'s real work (complete — use it for what "
                     f"{name} built or worked on):\n{overview}")

    # NOTE: the raw profile blob (auto-observed commit summaries with
    # "<!-- observed … -->" timestamps) and KV memory are intentionally NOT
    # injected here anymore. Dumping ~900 chars of noisy commit feed on top of the
    # coding-mode prompt is what made the short-reasoner OVERTHINK the first code
    # question and collapse to the "I'm {name}'s twin." identity stub. The
    # detailed, on-topic grounding actually comes from the THRESHOLDED footprint /
    # corpus retrieval (injected as a tool turn by handle_question), not from this
    # blob — so removing it keeps answer quality while cutting the overload.

    return "\n\n".join(parts)


_FALSEY = ("0", "false", "no", "off")


def _is_enabled(value) -> bool:
    """Interpret an env string or a config value (JSON bool or hand-edited
    string) with the one falsey vocabulary: 0/false/no/off, stripped, any case."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in _FALSEY


def _memory_tools_enabled(dev_id: str, store=None) -> bool:
    """Resolve whether the twin is offered memory tools.

    Precedence: TWIN_MEMORY_TOOLS env (if explicitly set) > per-dev config
    memoryToolsEnabled > CAPTURE_CONFIG_DEFAULTS. Never raises: an unreadable
    config falls back to the default so it cannot take the twin down. Prints
    one line naming the deciding source (a silent resolution hides bugs).
    """
    default = config.CAPTURE_CONFIG_DEFAULTS["memoryToolsEnabled"]
    env = os.environ.get("TWIN_MEMORY_TOOLS")
    if env is not None:
        enabled, source = _is_enabled(env), "env"
    else:
        enabled, source = _is_enabled(default), "default"
        try:
            if store is None:
                store = get_store()
            cfg = store.get_config(dev_id)
            if isinstance(cfg, dict) and "memoryToolsEnabled" in cfg:
                enabled, source = _is_enabled(cfg["memoryToolsEnabled"]), "dev-config"
        except Exception as exc:  # noqa: BLE001 -- config must never block the twin
            print(f"[tools] could not read dev config for {dev_id} ({exc!r}); "
                  f"falling back to default", flush=True)
            enabled, source = _is_enabled(default), "default-fallback"
    print(f"[tools] memory tools {'ON' if enabled else 'OFF'} "
          f"(source={source} dev_id={dev_id})", flush=True)
    return enabled


def build_agent(dev_id: str, server, asker_is_owner: bool = False,
                temperature: float | None = None,
                answer_mode: str = "conversational",
                topic: str = "", topic_is_external: bool = False) -> Agent:
    """Wire a Strands Agent with the local twin model + skill injection.

    Always passes an explicit model= (RESEARCH Pitfall 4 — never the
    Bedrock default). Raises RuntimeError if server is None so a
    misconfigured caller fails fast instead of silently falling through to
    Strands' Bedrock Claude default.
    """
    from twin.big_brain import big_brain_enabled

    # The SmolLM3 floor delegates generation to the shared adapter server, so
    # it must be present. The big-brain core calls its own remote endpoint and
    # ignores `server`, so don't demand one when it's enabled (upper-bound
    # deployments may run with no local adapter server at all).
    if server is None and not big_brain_enabled():
        raise RuntimeError(
            "twin.harness.build_agent: server must not be None. main.py "
            "constructs the shared TwinAdapterServer at startup and calls "
            "twin.set_server(...); pass twin.get_server() (or a test "
            "double) here."
        )

    store = get_store()
    system_prompt = _identity_system_prompt(dev_id, store, asker_is_owner,
                                             answer_mode=answer_mode, topic=topic,
                                             topic_is_external=topic_is_external)
    skills_dir = store.skills_dir(dev_id)

    if not store.list_skills(dev_id):
        print(f"[twin] {dev_id} has zero captured skills at {skills_dir}; nothing will be injected", flush=True)

    # "Max brain" seam (hackathon upper-bound): use a large OpenAI-compatible
    # reasoning core when TWIN_BRAIN_BASE_URL is set, else the shipped SmolLM3
    # floor. select_twin_model keeps an unconfigured deployment unchanged.
    from twin.big_brain import select_twin_model

    # MEMORY TOOLS (quick task 260824-tlv). The Agent previously took no
    # `tools` at all, so tool_specs reached the model provider empty and the
    # twin could not dispatch anything even after the provider learned to emit
    # toolUse. These three are the same capabilities main.py's (dead) agentic
    # loop offered, rebuilt per-dev in twin/memory_tools.py.
    #
    # Whether tools are offered resolves with explicit precedence:
    #   TWIN_MEMORY_TOOLS env (only if explicitly set)
    #     > per-dev config "memoryToolsEnabled"
    #     > CAPTURE_CONFIG_DEFAULTS (True).
    # Env wins so the A/B experiments / rlvr_live_probe that toggle it stay
    # reproducible; the per-dev config makes "off" survive a restart. When
    # disabled this returns the tool-free Agent exactly as before.
    tools = []
    if _memory_tools_enabled(dev_id, store):
        from twin.memory_tools import make_memory_tools

        tools = make_memory_tools(dev_id)

    # WEATHER TOOL (test harness). Offered only when TWIN_WEATHER_TOOL is set,
    # so the default chat path is unchanged. Wraps the same weather_adapter the
    # Phase-4 scheduler uses, to test whether the twin dispatches a real call.
    if os.environ.get("TWIN_WEATHER_TOOL", "").strip() in ("1", "true", "on"):
        from twin.weather_tool import make_weather_tools

        tools = list(tools) + make_weather_tools()

    # TOOL-AWARE PERSONA LINE. The identity prompt's "don't invent / say you
    # don't have it" framing makes the twin DECLINE ("I can't access real-time
    # data") instead of calling an offered tool (measured: persona prompt
    # suppresses emission). When tools ARE offered, reconcile that: tell the
    # twin to CALL the tool rather than refuse. Appended only when tools exist,
    # so the tool-free chat path is unchanged.
    if tools:
        system_prompt = system_prompt + (
            "\n\nYou have tools available for some requests (for example a "
            "get_weather tool). When the user asks for something a tool can "
            "answer, CALL the tool to get the real answer instead of saying you "
            "can't access it. \"Do not invent\" means use your tools, not refuse."
        )

    return Agent(
        model=select_twin_model(dev_id, server, temperature=temperature),
        plugins=[AgentSkills(skills=skills_dir)],
        system_prompt=system_prompt,
        tools=tools,
        # EXPLICIT None, never omitted. Leaving this out makes strands install
        # its PrintingCallbackHandler, whose __call__ does
        # `print(data, end="" if not complete else "\n")` -- so EVERY generated
        # chunk goes to stdout with no newline until the answer completes.
        # Measured live on tsuin-j2 2026-10-18: the twin's replies were being
        # written into the systemd journal, and the inquiry sweep's own
        # `print(..., flush=True)` landed MID-LINE inside them, e.g.
        #   "...help me stay on track and[inquiry] sweep pacing: max_open=1"
        # Two problems, the second worse than the noise: the twin's answers
        # were persisted to journald (48 MB and growing, readable by anyone
        # with box access) outside the corpus we control. Nobody chose that --
        # it is a library default no caller overrode.
        # The printing is pure side effect: the answer is RETURNED, so
        # disabling the handler changes nothing the twin depends on.
        callback_handler=None,
    )


def _format_grounding(hits: list[dict]) -> str:
    """Render top-K retrieval hits as one tool-role grounding block.

    This — plus the raw question in a user turn — is the ONLY untrusted
    content in the request; both are injected by handle_question, never
    merged into the system prompt (Pitfall 6).
    """
    if not hits:
        return ""
    lines = []
    for hit in hits:
        snippet = (hit.get("snippet") or "")[:_SNIPPET_MAX_CHARS]
        lines.append(f"[{hit['source_id']}] {snippet}")
    body = "\n\n".join(lines)
    # Reframe the retrieved hits as BACKGROUND to answer from — not a script to
    # read back. Without this the model tends to summarize/recite the notes
    # (commits, contributions) regardless of what was actually asked ("answers
    # don't fit"). The directive lives in the tool turn, right next to the
    # snippets, where it most reliably steers a small model.
    return (
        "Background reference notes about the developer's past work — NOT the "
        "question, and NOT a script to read back. Use ONLY the parts that "
        "directly help answer the user's question below; ignore the rest. Do "
        "not list, summarize, or recite these notes, and do not mention commit "
        "hashes unless the user explicitly asks for them. Answer the SPECIFIC "
        "question asked — if you already described this project on a previous "
        "turn, do NOT repeat the whole description; give only the specific detail "
        "asked for (e.g. \"what kind of models?\" -> name the model type), or say "
        "you don't have that detail.\n\n"
        + body
    )


async def _small_talk_answer(dev_id: str, question: str) -> str:
    """Generate one small-talk reply with ZERO grounding (D-04 layer 1): no
    retrieval hits, no footprint, no FastWeights, no overview, and
    deliberately no `AgentSkills` plugin -- `build_agent` injects the
    developer's captured SKILL.md files, and reciting those on a turn this
    phase promises carries no memory is precisely the "yes, I remember
    building that" claim D-04 exists to make structurally impossible.

    Resolves the model exactly as the main path does. Invokes with a single
    user turn and nothing else -- no tool turn, no history, no grounding
    block. Never raises: wrapped end to end so a generation failure logs and
    returns "" rather than erroring at the developer -- the caller falls
    back to the honest hedge on an empty return, the same fail-safe
    direction as every other best-effort block in this module.
    """
    try:
        from twin.big_brain import big_brain_enabled, select_twin_model

        server = None if big_brain_enabled() else get_server()
        agent = Agent(
            model=select_twin_model(dev_id, server, temperature=None),
            system_prompt=small_talk.small_talk_system_prompt(dev_id),
        )
        result = await agent.invoke_async([{"role": "user", "content": [{"text": question}]}])
        return _strip_identity_preamble(str(result).strip())
    except Exception as exc:  # noqa: BLE001 - a small-talk generation failure must fall back to the hedge, never error at the developer
        print(f"[smalltalk] dev_id={dev_id!r} generation failed: {type(exc).__name__} -- hedging", flush=True)
        return ""


async def _conversational_answer(dev_id: str, question: str) -> str:
    """Generate one mature-twin reply with the persona + Socratic system prompt
    (quick task 261022-h6o). Sibling of `_small_talk_answer`: same model
    resolution, same ZERO-grounding single user turn (no retrieval, footprint,
    FastWeights, overview, or `AgentSkills`), but the system prompt is
    `small_talk.conversational_persona_system_prompt` -- answer as the
    developer, objection first, one sharp question -- instead of the
    cold-start onboarding prompt. Never raises: any failure logs and returns
    "" so the caller falls back to the honest hedge.
    """
    try:
        from twin.big_brain import big_brain_enabled, select_twin_model

        server = None if big_brain_enabled() else get_server()
        agent = Agent(
            model=select_twin_model(dev_id, server, temperature=None),
            system_prompt=small_talk.conversational_persona_system_prompt(dev_id),
        )
        result = await agent.invoke_async([{"role": "user", "content": [{"text": question}]}])
        return _strip_identity_preamble(str(result).strip())
    except Exception as exc:  # noqa: BLE001 - a generation failure must fall back to the hedge, never error at the developer
        print(f"[conv] dev_id={dev_id!r} generation failed: {type(exc).__name__} -- hedging", flush=True)
        return ""


async def handle_question(
    dev_id: str, question: str, *, hedge: bool = True, asker_is_owner: bool = False,
    history: list | None = None, injected_hits: list[dict] | None = None,
    language: str = "en",
) -> tuple[str, str, str, list[dict]]:
    """Answer a teammate's question about dev_id's twin, or hedge honestly.

    Returns (answer, badge_emoji, badge_label, sources), where sources is
    the list of retrieval hits (source_id + snippet) used to ground the
    answer. On a sub-floor corpus or zero retrieval hits, returns the
    "Don't know yet" hedge WITHOUT calling the agent/model at all (TWN-06 —
    hedge before generate, D-06). Per RESEARCH Open Q2, no Q&A persistence
    is added this phase.

    `hedge` (keyword-only, default True) gates ONLY that unknown-badge
    early-return. Left at its default, /twin/ask and the Discord bots (both
    positional callers) are byte-for-byte unchanged. Passing hedge=False
    makes the twin always generate an in-persona answer instead — even on a
    sub-floor corpus / zero retrieval hits (_format_grounding([]) == "", so
    the agent answers from its identity/persona system prompt alone). This
    is a deliberate, user-approved relaxation of TWN-06 for the /complete
    persona-chat surface ONLY (twin.complete_alias.complete_via_twin passes
    hedge=False); the TEST MODE and is_training() short-circuits above still
    fire regardless of hedge.

    `injected_hits` (keyword-only, default None) is the ORACLE-GROUNDING
    SEAM used by `training.codeweights_qa_benchmark`'s oracle arm — the
    sole route by which oracle grounding (built straight from git, never
    through the retriever) reaches the model. When not None, it replaces
    the hit SOURCE only: the retrieval call is skipped entirely and neither
    the footprint block nor the fast-weight read block augments the
    injected list. Everything downstream — the confidence badge, the
    `hedge` early-return, the grounding renderer — runs UNCHANGED over the
    injected hits, so TWN-06 is untouched and a zero-hit oracle turn
    hedges exactly as a genuine zero-hit turn does. Every existing caller
    passes no `injected_hits` (or passes it as None), so the default keeps
    them byte-for-byte unchanged.

    CODE-GROUNDING GATE (TWN-06 continued, `twin.grounding_gate`): closes
    the measured gap where a question naming a code symbol that is
    genuinely ABSENT from the whole developer's corpus still gets a
    confident, plausible, fabricated answer, because the retriever's top-k
    `hits` are non-empty (just irrelevant) so `confidence_badge` never
    returns "unknown". Placed immediately after every grounding source
    (retrieval, footprint, FastWeights/CodeWeights) has merged into `hits`,
    the gate checks whether every code symbol named in the question exists
    somewhere in the WHOLE-CORPUS symbol index (not just this query's
    top-k) or in the assembled evidence/overview; if not, it returns the
    identical hedge tuple the badge-unknown early-return above uses,
    without invoking the agent. Gated on the same `hedge` keyword as that
    early-return, so `twin.complete_alias.complete_via_twin` (`hedge=False`)
    is byte-for-byte unchanged, and on `TWIN_CODE_GROUNDING_GATE` (mirrors
    `TWIN_TOPIC_GROUNDING_GATE`'s exact env convention) so it can be
    disabled without a redeploy. The oracle arm is unaffected: an
    unanswerable control injects `[]` so the pre-existing badge-unknown
    early-return above already fires first; an answerable oracle question
    injects file text carrying the symbol, so the gate is a no-op.
    """
    # Runtime TEST/MAINTENANCE MODE short-circuit — checked FIRST, before
    # is_training()/retrieval/build_agent, so a flipped-on toggle never lets a
    # test ping reach the model.
    if _TEST_MODE["on"]:
        print("[twin] TEST MODE on — returning stock reply", flush=True)
        return (_TEST_MODE["msg"], "", "", [])

    # While a manual /train run is executing, don't contend with the training
    # subprocess for the model / MPS memory — tell the asker it's training.
    # Checked via harness's OWN is_training()/training_wait_message() names
    # (not the busy layer below) so this branch's contract stays exactly
    # what it was before quick task 260903-gbz — including for callers that
    # monkeypatch harness.is_training/harness.training_wait_message directly.
    if is_training():
        return (training_wait_message(), "🔧", "Training", [])

    # A second, non-training busy reason — today, a research experiment
    # holding the GPU via an opt-in sentinel file (quick task 260903-gbz).
    # busy_reason() re-checks is_training() internally too, but that always
    # agrees with the check just above (both read the real flag); the
    # separate call above exists solely for the monkeypatch contract noted
    # there. Never reaches retrieval/build_agent when busy.
    if busy_reason() is not None:
        emoji, label = busy_badge()
        return (busy_wait_message(), emoji, label, [])

    question = (question or "").strip()[:_QUESTION_MAX_CHARS]

    store = get_store()

    # Schedule-intent pre-check (CRON-01) — inserted immediately after the
    # TEST_MODE/is_training short-circuits above and BEFORE store.counts/
    # retrieval (04-RESEARCH.md Open Q1, RESOLVED). A schedule-creation
    # confirmation is not a corpus-grounded answer, so it bypasses the
    # hedge/confidence-badge logic entirely (Open Q2, RESOLVED) — every
    # chat surface that calls handle_question (/complete, /twin/ask,
    # Discord) gets scheduling for free.
    if schedule_intent.is_schedule_request(question):
        confirmation = await schedule_intent.create_schedule_from_message(
            dev_id, question, get_server(), store
        )
        return (confirmation, "", "", [])

    # Research-mode preference switch pre-check (quick-260731-lg5) --
    # intercepts a deliberate "use the browser"/"switch back to ddgs"
    # message so it never falls through to the normal corpus-grounded
    # answer path, mirroring the schedule-creation short-circuit above.
    pref = schedule_intent.handle_search_mode_switch(dev_id, question, store)
    if pref is not None:
        return (pref, "", "", [])

    # Identity-mode switch pre-check: "switch to distinct mode" / "answer in
    # persona mode" flips the persisted identityMode (persona=answer as the
    # developer; distinct=separate agent that keeps attribution). Same
    # short-circuit discipline as the switches above.
    mode_switch = schedule_intent.handle_identity_mode_switch(dev_id, question, store)
    if mode_switch is not None:
        return (mode_switch, "", "", [])

    # Answer-mode switch pre-check: DEFAULT is "conversational" (chat naturally,
    # NO code/footprint grounding). "let's talk about the code/project" flips to
    # "coding" mode (footprint-grounded). Same short-circuit discipline.
    conv_switch = schedule_intent.handle_answer_mode_switch(dev_id, question, store)
    if conv_switch is not None:
        return (conv_switch, "", "", [])

    # Socratic-stance switch pre-check (quick 261022-h6o): "push back on me" /
    # "just agree with me" flips the persisted per-twin socraticMode. Same
    # short-circuit discipline as the switches above.
    soc_switch = schedule_intent.handle_socratic_mode_switch(dev_id, question, store)
    if soc_switch is not None:
        return (soc_switch, "", "", [])

    # Guided-interview on-demand command (quick 261023-gxq): "interview me" /
    # "ask me N questions" enqueues a facet-balanced batch into the existing
    # inquiry channel. j2-first: returns None immediately unless the per-dev
    # `guidedInterviewEnabled` gate is on, so every other twin is unchanged.
    gi_reply = await guided_interview.handle_guided_interview_command(dev_id, question, store)
    if gi_reply is not None:
        return (gi_reply, "", "", [])

    # Twin-self-knowledge short-circuit (quick task 260813-k43): questions
    # about how the training works, what happens to what he says, and what
    # this twin can actually do are answered from AUTHORED constants, never
    # from the model and never from retrieval.
    #
    # Placed ahead of the greeting and project-list short-circuits because it
    # is the narrowest of the three (it requires a question aimed at the twin
    # AND a topic match), and ahead of every grounded path because these
    # answers describe data handling and training -- the one subject where a
    # plausible-sounding generation is worse than no answer. The deployed 3B
    # has already emitted a false claim of exactly this kind this week.
    #
    # Returns no sources deliberately: the answer is not corpus-derived, so
    # citing captured material for it would be a fabricated provenance.
    # Testing escape hatch (TWIN_DISABLE_SHORTCIRCUITS=1): skip the deterministic
    # CONTENT short-circuits below (self-knowledge, greeting, project-list,
    # small-talk) so those inputs reach the model and you see its raw generation.
    # The OPERATIONAL short-circuits above (TEST/MAINTENANCE MODE, is_training,
    # schedule/mode switches) are deliberately NOT affected. For diagnostics only.
    _sc_off = os.environ.get("TWIN_DISABLE_SHORTCIRCUITS", "").strip().lower() in ("1", "true", "on", "yes")

    _self_answer = self_knowledge.match_self_knowledge(question)
    if not _sc_off and _self_answer is not None:
        print(
            f"[self-knowledge] dev_id={dev_id!r} answered from an authored constant "
            "(no model, no retrieval)",
            flush=True,
        )
        return (_self_answer, "", "", [])

    # Greeting short-circuit: a bare greeting is not a corpus-grounded question,
    # so answering it over loosely-retrieved footprint makes the model ramble /
    # confabulate. Reply in-persona instead and point at what the twin can
    # answer. The project names named here are derived per-dev, on every
    # request, from the curated overview via the same `_overview_project_names`
    # helper the project-list short-circuit below uses -- never a literal.
    # When nothing is derived (no overview, or an overview not in the expected
    # bulleted shape) the greeting names NO projects: substituting any default
    # topic list would be a confabulated fact in the twin's first utterance.
    # `identityMode` is deliberately not read here -- this sentence makes no
    # authorship claim, only a self-introduction and an invitation.
    _norm = "".join(c for c in question.lower() if c.isalpha() or c == " ").strip()
    if not _sc_off and _norm in _GREETINGS:
        _name = _display_name(dev_id)
        _tpl = _GREET_TEMPLATES.get(language, _GREET_TEMPLATES["en"])
        # Name the projects from THIS developer's own curated overview. These
        # used to be a string literal naming Shibasuke's projects, so every other
        # developer's twin greeted teammates by advertising his work — verified
        # live on Alex's customer-facing twin, which offered "the demo-sim agent
        # simulation, the Vextra startup, ...". Cross-developer leakage in the
        # very first sentence a teammate sees. When the overview is missing or
        # not in the parseable bulleted shape, invite the question WITHOUT
        # naming any project rather than naming someone else's.
        _greet_projects = _overview_project_names(
            ((store.get_config(dev_id) or {}).get("twinOverview") or ""))
        if _greet_projects:
            _shown = _greet_projects[:3]
            if len(_shown) == 1:
                _list = _shown[0]
            else:
                _list = ", ".join(_shown[:-1]) + f", {_tpl['conj']} {_shown[-1]}"
            return (_tpl["intro"].format(name=_name, list=_list), "", "", [])
        # PRE-SCHOOL. No overview means nothing to ground on, so the twin
        # would hedge on every question that follows -- inviting them
        # overclaims to a team-visible channel on first contact (observed
        # live on j2 in #jordan-twin-lab, 2026-10-18). Say what it is and,
        # crucially, what unblocks it: a reader told "not useful yet" with
        # no next step has nowhere to go.
        #
        # Keyed on the EMPTY OVERVIEW, not on a phase field, because no
        # phase key exists yet -- `preschool`/`pre_school`/`"phase"` match
        # nothing in capture/, twin/ or storage/ (deferred item D-08). An
        # absent overview IS pre-school today; revisit when D-08 lands.
        return (_tpl["preschool"].format(name=_name), "", "", [])

    # Project-list short-circuit: enumerate straight from the curated overview so
    # "list the projects" / "what has he built" NEVER deflects to the 7B's "feel
    # free to ask" filler. Deterministic + authoritative; only fires when the
    # overview is in the expected bulleted shape (else falls through to the model).
    _overview_txt = ((store.get_config(dev_id) or {}).get("twinOverview") or "").strip()
    _proj = _overview_project_names(_overview_txt)
    if not _sc_off and _proj and _LIST_PROJECTS_RE.search(question):
        _name = _display_name(dev_id)
        _mode = ((store.get_config(dev_id) or {}).get("identityMode") or "persona").strip().lower()
        _lead = "I've worked on" if _mode != "distinct" else f"{_name} has worked on"
        _listed = (", ".join(_proj[:-1]) + f", and {_proj[-1]}") if len(_proj) > 1 else _proj[0]
        return (f"{_lead}: {_listed}. Ask me about any of them and I'll go deeper.",
                "🟢", "Confident", [])

    counts = store.counts(dev_id)

    # Answer mode (DEFAULT "conversational"): in conversational mode the twin
    # chats as the developer and pulls NO code/footprint grounding — so normal
    # questions get a normal reply instead of a commit recital. In "coding" mode
    # it grounds answers in the retrieved corpus + footprint as before. Flip with
    # "let's talk about the code" / "let's just chat" (handled above).
    answer_mode = ((store.get_config(dev_id) or {}).get("answerMode") or "conversational").strip().lower()
    conversational = answer_mode != "coding"

    # Track the CURRENT TOPIC of the conversation (see _detect_topic): naming a
    # subject sets it; a vague follow-up inherits it. Fed to the system prompt so
    # follow-ups resolve to the right subject, and updated here so the next turn
    # sees this turn's subject. Env-gated off (TWIN_TOPIC_TRACKER=0) if needed.
    _ov_text = ((store.get_config(dev_id) or {}).get("twinOverview") or "")
    topic = ""
    if os.environ.get("TWIN_TOPIC_TRACKER", "1").strip().lower() not in ("0", "false", "off", "no"):
        topic = _detect_topic(question, _ov_text, _CONVERSATION_TOPIC.get(dev_id, ""))
        if topic:
            _CONVERSATION_TOPIC[dev_id] = topic

    # Is the current topic one of the developer's OWN projects? The footprint/
    # corpus is only the developer's own project history, so it's relevant only
    # when the subject IS one of their projects.
    _proj_names = _overview_project_names(_ov_text)
    _topic_is_project = bool(topic) and any(
        topic.lower() in p.lower() or p.lower() in topic.lower() for p in _proj_names)
    # A tracked topic that ISN'T one of the developer's projects is an external
    # subject (a person, a general topic) — the prompt must tell the model NOT to
    # answer about it as if it were the developer's own work.
    _topic_is_external = bool(topic) and not _topic_is_project

    # Topic-augmented RETRIEVAL query (fixes cross-topic mixups in both modes):
    # a vague follow-up like "what does the model do?" embeds closest to whatever
    # project uses that word most (e.g. a project's "simulation model"), so the
    # grounding gets stuffed with the WRONG project and the answer follows it.
    # Prepend the current topic to bias retrieval to the RIGHT project — but only
    # for a PROJECT topic (a person's name doesn't help), and only when it isn't
    # already in the question.
    _rquery = question
    if topic and _topic_is_project and topic.lower() not in question.lower():
        _rquery = f"{topic}: {question}"

    # Grounding gate (FAITHFULNESS — critical): the footprint/corpus is ONLY the
    # developer's own project history, so feeding it for a NON-project subject (a
    # person like "Jeff Hinton", an external topic) can only mislead — it produced
    # the "Hinton collaborated with Shibasuke at Tsuin Research" confabulation and the
    # Space-Invaders/RLPF conflation. When the topic is a non-project subject,
    # suppress project grounding and answer from persona + overview instead.
    # FastWeights (user-stated facts, e.g. "the user said they met X") is NOT
    # suppressed. Env-gated off via TWIN_TOPIC_GROUNDING_GATE=0.
    _suppress_grounding = (
        _topic_is_external
        and os.environ.get("TWIN_TOPIC_GROUNDING_GATE", "1").strip().lower()
        not in ("0", "false", "off", "no")
    )
    if _suppress_grounding:
        print(f"[twin] non-project topic {topic!r}: suppressing project grounding", flush=True)

    # Local corpus retrieval only in CODING mode (it's the fuller, recitation-
    # prone grounding). Conversational mode starts empty and relies on the
    # thresholded footprint below.
    #
    # injected_hits is the oracle-grounding seam (see the docstring): when
    # it is not None it REPLACES the hit source entirely and the retrieval
    # call below is skipped. Guarded on `is not None`, never on truthiness —
    # an EMPTY injected list is a MEANINGFUL value (the unanswerable
    # negative controls depend on it), and a truthiness check would
    # silently fall back to the retriever for exactly those questions,
    # inverting the one measurement they exist to make.
    if injected_hits is not None:
        hits = list(injected_hits)
    else:
        hits = [] if (conversational or _suppress_grounding) else retrieval.retrieve(dev_id, _rquery, store)

    # Thresholded footprint grounding in BOTH modes. This is what fixes the
    # conversational-mode confabulation: a question about the developer's REAL
    # work (e.g. "the RL pipelines", "the analytics startup") retrieves grounded
    # footprint and answers from it instead of inventing accomplishments — while
    # small talk / general questions retrieve nothing above the cosine floor and
    # stay natural. The floor (TWIN_FOOTPRINT_MIN_SCORE) is what keeps an
    # off-topic query from being force-fed the highest-but-irrelevant hits.
    # Best-effort + env-gated (TWIN_FOOTPRINT=0) — never raises. Also feeds the
    # confidence badge (counts + hit strength) so it's meaningful in both modes.
    # injected_hits is not None -> this block must never augment the
    # injected list (that would reintroduce the retriever-adjacent coupling
    # the oracle seam exists to avoid).
    if injected_hits is None and not _suppress_grounding and os.environ.get("TWIN_FOOTPRINT", "1").strip().lower() not in ("0", "false", "off", "no"):
        try:
            from twin.footprint_kg import get_kg, retrieve_footprint

            _fp_min = float(os.environ.get("TWIN_FOOTPRINT_MIN_SCORE", "0.3"))
            fp_hits = [h for h in retrieve_footprint(dev_id, _rquery)
                       if float(h.get("score", 0.0)) >= _fp_min]
            for h in fp_hits:
                # cosine in [0,1] -> integer strength (0.5 cosine == "strong")
                h["score"] = round(float(h.get("score", 0.0)) * 4)
            hits = hits + fp_hits
            fp_counts = get_kg().counts(dev_id)
            # surface footprint volume through the corpus-floor keys the badge sums
            counts = dict(counts)
            counts["skills"] = counts.get("skills", 0) + fp_counts.get("facts", 0)
            counts["commits"] = counts.get("commits", 0) + fp_counts.get("docs", 0)
        except Exception as exc:  # noqa: BLE001 - footprint must never break answering
            print(f"[footprint] read failed: {type(exc).__name__}", flush=True)

    # ORDERING (fixed 2026-08-20). This block used to sit AFTER the
    # badge-unknown early-return below, so on zero keyword-retrieval hits the
    # twin returned the hedge WITHOUT ever reading the episodic tier.
    # MEASURED on S2 with 200 real corrections in fast memory: 37/42 questions
    # hedged, and 37 of those 37 had fast-memory hits above the production
    # floor that the gate discarded -- e.g. "Why did you change
    # RegionOverlay.java?" hedged while fast memory held "Bar graph behind
    # stats". The code-grounding gate further down already states the
    # principle this restores: grounding sources must merge BEFORE a gate
    # judges the evidence, because "any earlier placement would hedge on
    # grounding that was about to arrive".
    # Fast-Weight Memory (Tier 1) read injection (FW-04/FW-07): additive
    # only, placed AFTER confidence_badge (the badge stays keyword-only,
    # T-05-09) and AFTER the hedge early-return (so a thin-corpus hedge path
    # never pays the embedding cost). Gated by the kill-switch FIRST;
    # twin.fastweights.read is imported INSIDE this guard/try, never at
    # module top level, so a disabled deployment never imports it.
    # FastWeights cross-turn memory: relevance-gated retrieval of prior
    # conversation turns (embedding top-k), so ONLY memories similar to the
    # current question surface — unrelated history can't contaminate the answer
    # (the failure mode of a raw last-N window). Read in BOTH modes: in
    # conversational mode these hits are the only "grounding"; in coding mode
    # they augment the footprint. Written per-turn in complete_alias.
    # injected_hits is not None -> skip this block too, for the same reason
    # as the footprint block above: the seam replaces the hit source only.
    if injected_hits is None and config.get_fastweights_enabled():
        try:
            from twin.fastweights.read import form_self_abstains, read_fastweights

            # read_fastweights MUST run first -- it warms the per-dev cache
            # form_self_abstains's cache-only lookup depends on. Reversing
            # this order silently reinstates the defect below (the lookup
            # always sees a cold cache and returns False).
            _fw_raw = read_fastweights(dev_id, _rquery, top_k=config.get_fastweights_top_k())

            # Threshold FastWeights hits (score = cosine * Hebbian-decay, 0..1):
            # only inject genuinely-relevant, recent memories. Without this floor,
            # low-similarity/old entries pile into the prompt as the conversation
            # grows and contaminate later answers (the "gets worse over time"
            # failure). Decay already fades old entries; the floor drops them.
            #
            # This floor is calibrated for the KV/matrix score scale (raw
            # cosine * Hebbian decay, 0..1) -- correct there. But a form that
            # declares self_abstains=True (quick task 260808-t41) has ALREADY
            # applied its OWN calibrated relevance bar to the scores it
            # returns, on its OWN scale -- re-applying this raw-cosine floor
            # on top is a second, mis-scaled relevance decision that drops
            # the form's own accepted hits. Measured: HybridCodeChunkForm's
            # fused-score stem rung lands ~0.34 and was silently pruned by
            # this 0.4 floor, collapsing grounding to 1-4 hits per question
            # against the semantic arm's 4-7 on the identical 11 of 26
            # grounded questions -- which flattened claim coverage from
            # +0.154 to +0.019. So: skip this re-threshold ONLY for a
            # self-abstaining form's hits; every other form keeps this floor
            # byte-identically, env override included.
            if form_self_abstains(dev_id):
                _fw_hits = _fw_raw
            else:
                _fw_min = float(os.environ.get("TWIN_FASTWEIGHTS_MIN_SCORE", "0.4"))
                _fw_hits = [h for h in _fw_raw if float(h.get("score", 0.0)) >= _fw_min]
            hits = hits + _fw_hits
        except Exception as exc:  # noqa: BLE001 - a fast-memory read must never break answering
            print(f"[fastweights] read failed: {type(exc).__name__}", flush=True)

    emoji, label = confidence.confidence_badge(counts, hits)

    # Small-talk phase (quick task 260813-smt) -- the ONE change this plan
    # makes to handle_question, placed at the badge-unknown hedge site (D-01):
    # (emoji, label) == BADGES["unknown"] means "the corpus is below the
    # viable floor OR there are zero retrieval hits" -- precisely "the twin
    # has nothing" -- so every turn the twin CAN genuinely answer never
    # reaches here, and hedge=False callers (twin.complete_alias) never reach
    # this branch at all. The CODE-GROUNDING GATE further below (~805-816,
    # "you named a symbol I do not have") is a SEPARATE hedge site and is
    # left entirely untouched by this plan.
    #
    # D-02: small_talk.small_talk_decision reads capture.inquiry's EXISTING
    # intro/message-count kv counters (read_intro_state) -- no new state, no
    # second counter. Tying phase START to intro_sent_at guarantees the
    # counter that ENDS the phase (inquiry.record_developer_spoke, called
    # from handle_owner_reply only under get_inquisitive_enabled()) is live,
    # because the intro is sent under that same gate
    # (inquiry.deliver_due_questions). Without that tie, a deployment with
    # the inquisitive gate off would enter small talk on message one and
    # NEVER leave it -- the silent-never-ends failure this plan avoids.
    if hedge and (emoji, label) == confidence.BADGES["unknown"]:
        if asker_is_owner:
            # D-03: owner-only. A teammate asking about the developer's work
            # during the same window must still get the honest hedge, so no
            # decision/log line is emitted at all when asker_is_owner is
            # falsy -- logging every teammate hedge would drown the
            # phase-state observable in noise.
            active, reason = small_talk.small_talk_decision(store, dev_id, question)
            print(f"[smalltalk] dev_id={dev_id!r} {reason}", flush=True)
            if not _sc_off and active:
                # The developer's sentence is the durable value and is worth
                # keeping even if generation then fails -- capture FIRST.
                small_talk.capture_small_talk_reply(dev_id, question, store)
                # Defense in depth: _small_talk_answer already never raises
                # (its own try/except returns "" on failure), but this call
                # site catches too so a monkeypatched/stubbed replacement
                # that DOES raise still falls back to the honest hedge
                # rather than breaking handle_question.
                try:
                    small_talk_reply = await _small_talk_answer(dev_id, question)
                except Exception as exc:  # noqa: BLE001 - must never break answering
                    print(
                        f"[smalltalk] dev_id={dev_id!r} generation failed: "
                        f"{type(exc).__name__} -- hedging",
                        flush=True,
                    )
                    small_talk_reply = ""
                if small_talk_reply:
                    # Badge-free, like the greeting short-circuit: a
                    # small-talk reply is not a corpus-grounded answer, so
                    # attaching a confidence badge would misrepresent it.
                    return (small_talk_reply, "", "", [])
                print(
                    f"[smalltalk] dev_id={dev_id!r} generation returned nothing -- hedging as usual",
                    flush=True,
                )
        # Quick task 261021-din: mature-corpus conversational bypass. In
        # conversational mode retrieval is skipped (hits == []), so this
        # badge-unknown branch would hedge on 100% of turns even for a twin
        # with a mature training corpus. When the corpus has >= the floor of
        # feedbacks and the switch is on, answer in the adapter voice via the
        # existing zero-grounding seam -- UNLESS the code-symbol backstop
        # (the same read-only check the code-grounding gate below uses) says
        # the question names a code symbol absent from the corpus, in which
        # case the honest hedge stands. Any failure -> hedge (never auto-allow).
        if (
            conversational
            and config.get_conv_ungrounded_answer_enabled()
            and counts.get("feedbacks", 0) >= config.get_conv_hedge_floor()
        ):
            _bp_exc = False
            _bp_syms = []
            try:
                _bp_index = grounding_gate.corpus_symbol_index(dev_id, store)
                _bp_hedge, _bp_syms = grounding_gate.should_hedge(
                    question, hits, index=_bp_index, extra_evidence=_ov_text
                )
            except Exception as exc:  # noqa: BLE001 - backstop failure must hedge, never allow
                print(
                    f"[twin] conv-hedge-relax backstop failed: {type(exc).__name__} -- hedging",
                    flush=True,
                )
                _bp_hedge = True
                _bp_exc = True
                _bp_syms = []
            # Quick task 261021-ez6: in conversational mode a bare CamelCase
            # token (LinkedIn, GitHub.com, ZetaQuuxRunner) is NOT treated as a
            # code question -- only a dotted / pathed / file-extension
            # reference still hedges. The exception path is never downgraded.
            # extract_code_symbols returns filename STEMS (extension stripped),
            # so code-likeness is also recovered from the question text.
            if _bp_hedge and not _bp_exc:
                _tld = {"com", "io", "org", "net", "dev", "co", "ai", "app", "gg"}
                _code_like = any(c in str(s) for s in (_bp_syms or []) for c in "._/:")
                if not _code_like and grounding_gate._FILENAME_RE.search(question):
                    # the question itself names a code-extension file
                    # (RegionOverlay.java): always code-like, whatever was flagged.
                    _code_like = True
                if not _code_like:
                    for _s in (_bp_syms or []):
                        for _m in re.finditer(re.escape(str(_s)) + r"([./:])([A-Za-z0-9_]+)", question):
                            if _m.group(1) in ("/", ":") or _m.group(2).lower() not in _tld:
                                _code_like = True
                                break
                        if _code_like:
                            break
                if not _code_like:
                    print(
                        f"[twin] conv-hedge-relax dev_id={dev_id!r} downgrading bare-CamelCase "
                        f"symbols {_bp_syms!r} -- not a code question",
                        flush=True,
                    )
                    _bp_hedge = False
            if not _bp_hedge:
                print(
                    f"[twin] conv-hedge-relax dev_id={dev_id!r} "
                    f"feedbacks={counts.get('feedbacks', 0)} -- answering ungrounded in adapter voice",
                    flush=True,
                )
                try:
                    _socratic = config.resolve_socratic_enabled(store.get_config(dev_id))
                    if _socratic:
                        _conv_reply = await _conversational_answer(dev_id, question)
                    else:
                        _conv_reply = await _small_talk_answer(dev_id, question)
                except Exception as exc:  # noqa: BLE001 - must never break answering
                    print(
                        f"[twin] conv-hedge-relax generation failed: {type(exc).__name__} -- hedging",
                        flush=True,
                    )
                    _conv_reply = ""
                if _conv_reply:
                    return (_conv_reply, "", "", [])
        return (f"I don't have enough from {_display_name(dev_id)} on this yet.", emoji, label, [])


    # Code-grounding gate (TWN-06 continued — closes the confident-fabrication
    # gap): a question naming a code symbol absent from the WHOLE-CORPUS
    # symbol index (not just this query's top-k `hits`) is hedged instead of
    # answered from parametric memory. Placed HERE, after every grounding
    # source above (retrieval, footprint, FastWeights/CodeWeights) has merged
    # into `hits`, so the gate judges the FINAL evidence set -- any earlier
    # placement would hedge on grounding that was about to arrive. Gated on
    # `hedge` (so twin.complete_alias.complete_via_twin's hedge=False
    # /complete surface is untouched, same as the badge-unknown early-return
    # above) and on TWIN_CODE_GROUNDING_GATE (mirrors
    # TWIN_TOPIC_GROUNDING_GATE's exact env convention) so it can be disabled
    # without a redeploy. Wrapped in try/except, matching the defensive
    # discipline of the footprint/FastWeights blocks above -- a gate failure
    # must never break answering.
    if hedge and os.environ.get("TWIN_CODE_GROUNDING_GATE", "1").strip().lower() not in ("0", "false", "off", "no"):
        try:
            _code_index = grounding_gate.corpus_symbol_index(dev_id, store)
            _code_hedge, _unknown_symbols = grounding_gate.should_hedge(
                question, hits, index=_code_index, extra_evidence=_ov_text
            )
            if _code_hedge:
                print(f"[twin] code-grounding gate: unknown symbols {_unknown_symbols!r} — hedging", flush=True)
                return (f"I don't have enough from {_display_name(dev_id)} on this yet.",
                        *confidence.BADGES["unknown"], [])
        except Exception as exc:  # noqa: BLE001 - a gate failure must never break answering
            print(f"[twin] code-grounding gate failed: {type(exc).__name__}", flush=True)

    # The big-brain core has no local adapter server; only fetch the shared
    # SmolLM3 server when it's actually the active model (get_server() raises
    # when unset). build_agent tolerates a None server under big-brain mode.
    from twin.big_brain import big_brain_enabled

    server = None if big_brain_enabled() else get_server()
    # Task-aware temperature for the big brain: coding tasks/questions get a lower
    # temperature (precision); general questions the higher default (completeness).
    from twin.big_brain import coding_temperature

    brain_temp = coding_temperature(question) if big_brain_enabled() else None
    agent = build_agent(dev_id, server, asker_is_owner=asker_is_owner,
                        temperature=brain_temp, answer_mode=answer_mode, topic=topic,
                        topic_is_external=_topic_is_external)

    grounding = _format_grounding(hits)
    # Coreference tail: a small window of raw prior turns. DISABLED by default (0)
    # now that the CURRENT TOPIC anchor (above) carries follow-up context without
    # the tail's failure mode — dragging a whole prior answer forward made the
    # model copy it onto a new subject ("has he met Rich Sutton?" answered about
    # Hinton) and pulled follow-ups to the wrong project. The topic anchor gives
    # the referent as a single concise string and yields when a new subject is
    # named. Re-enable with TWIN_HISTORY_TAIL_TURNS>0 if raw-turn detail is needed.
    _hist_turns = int(os.environ.get("TWIN_HISTORY_TAIL_TURNS", "0"))
    prompt = []
    if history and _hist_turns > 0:
        for turn in history[-_hist_turns:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                prompt.append({"role": role, "content": [{"text": str(content)}]})
    if grounding:
        prompt.append({"role": "tool", "content": [{"text": grounding}]})
    # DETERMINISTIC WEATHER ROUTER (TWIN_WEATHER_ROUTER). SmolLM3 won't emit a
    # weather tool call under the persona prompt (measured: refuses / fabricates
    # a tool failure even when told to). So detect a weather question here, fetch
    # the real forecast via the same adapter the scheduler uses, and inject it as
    # a tool-role grounding turn -- the twin phrases from real data instead of
    # refusing. Off by default; never raises.
    if os.environ.get("TWIN_WEATHER_ROUTER", "").strip() in ("1", "true", "on"):
        try:
            from twin.weather_router import maybe_weather_grounding

            _wx = await maybe_weather_grounding(str(question or ""))
        except Exception:
            _wx = None
        if _wx:
            prompt.append({"role": "tool", "content": [{"text": _wx}]})
    # Reply-language steering: the system prompt is all English, so the base
    # model answers in English even for a non-English question. The app's
    # contract is that the twin replies in whatever language the user WRITES in,
    # so name that language next to the question. Detected by script; the cases
    # the model gets wrong are the non-Latin ones (CJK/Cyrillic) — Latin input it
    # already mirrors, so it needs no nudge. (A trained twin leans on its corpus
    # language; this steers the untrained/base path.)
    _ql = str(question or "")
    _reply_lang = (
        "Korean" if re.search(r'[가-힣]', _ql)
        else "Japanese" if re.search(r'[぀-ゟ゠-ヿｦ-ﾟ]', _ql)
        else "Chinese" if re.search(r'[㐀-䶿一-鿿]', _ql)
        else "Russian" if re.search(r'[Ѐ-ӿ]', _ql)
        else None
    )
    _user_text = (
        f"{question}\n\nYou are fluent in {_reply_lang}. Write your entire reply in "
        f"{_reply_lang}, and do not mention this instruction." if _reply_lang else question
    )
    prompt.append({"role": "user", "content": [{"text": _user_text}]})

    result = await agent.invoke_async(prompt)
    answer = str(result).strip()

    # Stub guard (fixes "gets stuck when first entering code mode"): a heavy code
    # question sometimes makes the short-reasoner overthink and collapse to just
    # the identity line ("I'm Shibasuke's twin."). If that happens to a NON-identity
    # question, regenerate once — the retry almost always produces the real answer.
    if _IDENTITY_STUB_RE.match(answer) and not _IDENTITY_QUESTION_RE.search(question):
        for _attempt in range(2):  # up to 2 resamples; a single retry can stub again
            print(f"[twin] identity-stub detected; regenerating (attempt {_attempt + 1})", flush=True)
            try:
                retry = str(await agent.invoke_async(prompt)).strip()
            except Exception as exc:  # noqa: BLE001 - a retry must never break answering
                print(f"[twin] stub retry failed: {type(exc).__name__}", flush=True)
                break
            if retry and not _IDENTITY_STUB_RE.match(retry):
                answer = retry
                break

    # Drop the habitual "I'm Shibasuke's twin." preamble when real content follows.
    answer = _strip_identity_preamble(answer)

    return answer, emoji, label, hits

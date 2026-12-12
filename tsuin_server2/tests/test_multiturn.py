"""Pure (no GPU) tests for training.multiturn (quick 261118-x87):
thread reconstruction, message shape, assistant-only label mask, tail-windowing.
"""

from __future__ import annotations

import pytest

from training import multiturn as MT
from training.dataset_builder import _THINK_SYMMETRY_PREFIX

SYS = "You are the twin."


def _ev(kind, ts, **payload):
    return {"event_kind": kind, "ts": ts, "payload": payload}


def _triple(ref, ts, q, c, answer="deflect"):
    return [
        _ev("question_asked", ts, question=q, source_ref=ref),
        _ev("twin_answered", ts, question_ref=ref, twin_answer=answer, twin_think=""),
        _ev("correction_given", ts, question_ref=ref, correction=c, row_id="r-" + ref),
    ]


def _events():
    evs = []
    # session A: 3 linked triples + a dangling question, 1 min apart
    evs += _triple("a1", "2026-11-01T10:00:00Z", "qa1", "ca1")
    evs += _triple("a2", "2026-11-01T10:01:00Z", "qa2", "ca2")
    evs += [_ev("question_asked", "2026-11-01T10:01:30Z", question="dangling", source_ref="dX")]
    evs += _triple("a3", "2026-11-01T10:02:00Z", "qa3", "ca3")
    # session B: 3 triples an hour later (inserted out of order)
    evs += _triple("b2", "2026-11-01T11:01:00Z", "qb2", "cb2")
    evs += _triple("b1", "2026-11-01T11:00:00+00:00", "qb1", "cb1")
    evs += _triple("b3", "2026-11-01T11:02:00Z", "qb3", "cb3")
    return evs


# ---------------------------------------------------------------- reconstruct


def test_reconstruct_empty():
    assert MT.reconstruct_threads([]) == []


def test_reconstruct_two_sessions_order_and_drops_dangling():
    sessions = MT.reconstruct_threads(_events(), gap_minutes=10)
    assert len(sessions) == 2
    assert [e["ref"] for e in sessions[0]] == ["a1", "a2", "a3"]
    assert [e["ref"] for e in sessions[1]] == ["b1", "b2", "b3"]
    assert [e["correction"] for e in sessions[0]] == ["ca1", "ca2", "ca3"]
    assert [e["question"] for e in sessions[1]] == ["qb1", "qb2", "qb3"]
    all_refs = {e["ref"] for s in sessions for e in s}
    assert "dX" not in all_refs  # dangling question (no correction) dropped
    assert sessions[0][0]["twin_answer"] == "deflect"  # carried, but not the target


def test_reconstruct_gap_env_override(monkeypatch):
    monkeypatch.setenv("TWIN_MT_GAP_MIN", "600")
    assert len(MT.reconstruct_threads(_events(), gap_minutes=10)) == 1


def test_reconstruct_is_robust_to_junk():
    evs = _triple("z1", "not-a-timestamp", "q", "c")  # unparseable ts -> dropped
    evs += [{"event_kind": "question_asked"}, "junk", {"payload": 3},
            _ev("correction_given", "2026-11-01T10:00:00Z", question_ref="nope", correction="c")]
    evs += _triple("ok", "2026-11-01T10:00:00Z", "q", "c")
    evs += _triple("ok", "2026-11-01T10:00:00Z", "q-dup", "c-dup")  # duplicate ref
    sessions = MT.reconstruct_threads(evs)
    assert [e["ref"] for s in sessions for e in s] == ["ok"]
    assert sessions[0][0]["question"] == "q"  # first question wins
    assert sessions[0][0]["correction"] == "c-dup"  # latest correction wins (ties go to later event)


def test_reconstruct_requires_nonempty_question_and_correction():
    evs = _triple("e1", "2026-11-01T10:00:00Z", "   ", "c")
    evs += _triple("e2", "2026-11-01T10:00:00Z", "q", "")
    assert MT.reconstruct_threads(evs) == []


# ------------------------------------------------------------------- messages


def test_build_messages_roles_and_think_symmetry():
    thread = MT.reconstruct_threads(_events())[0]
    msgs = MT.build_multiturn_messages(thread, SYS, think_symmetry=True)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"] * 1 + ["user", "assistant"] * 2
    assert msgs[0]["content"] == SYS
    assert "twin" not in {m["role"] for m in msgs}
    for m in msgs:
        if m["role"] == "assistant":
            assert m["content"].startswith(_THINK_SYMMETRY_PREFIX)
    assert msgs[2]["content"] == _THINK_SYMMETRY_PREFIX + "ca1"
    plain = MT.build_multiturn_messages(thread, SYS, think_symmetry=False)
    assert plain[2]["content"] == "ca1"


# --------------------------------------------------------------- tokenization

_VOCAB: dict[str, int] = {}


class FakeTokenizer:
    """Deterministic role-tagged tokenizer: each turn renders to
    [<role>, word-ids..., <end>]; a generation prompt appends [<assistant>]."""

    ROLE = {"system": 1, "user": 2, "assistant": 3}
    END = 9

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
        ids: list[int] = []
        for m in messages:
            ids.append(self.ROLE[m["role"]])
            for w in m["content"].split():
                ids.append(_VOCAB.setdefault(w, 100 + len(_VOCAB)))
            ids.append(self.END)
        if add_generation_prompt:
            ids.append(self.ROLE["assistant"])
        return ids


def _msgs(n_exchanges, think=True):
    thread = [{"question": f"question number {i}", "correction": f"gold answer {i} here"}
              for i in range(n_exchanges)]
    return MT.build_multiturn_messages(thread, SYS, think_symmetry=think)


def test_label_mask_assistant_only():
    tok = FakeTokenizer()
    msgs = _msgs(3)
    out = MT.tokenize_multiturn_example(msgs, tok, max_length=10_000)
    ids, labels = out["input_ids"], out["labels"]
    assert len(ids) == len(labels)
    assert any(lab != -100 for lab in labels)
    # Walk the rendered turns: only assistant turns' content+end are supervised.
    pos = 0
    for m in msgs:
        n = len(tok.apply_chat_template([m]))
        span_labels = labels[pos:pos + n]
        if m["role"] == "assistant":
            # role marker is the prompt (generation prefix) -> masked; rest == ids
            assert span_labels[0] == -100
            assert span_labels[1:] == ids[pos + 1:pos + n]
        else:
            assert all(lab == -100 for lab in span_labels), m["role"]
        pos += n
    assert pos == len(ids)


def test_tail_window_drops_whole_leading_exchanges():
    tok = FakeTokenizer()
    msgs = _msgs(4)
    full = tok.apply_chat_template(msgs)
    one_exchange = len(tok.apply_chat_template(msgs[1:3]))
    sys_len = len(tok.apply_chat_template(msgs[:1]))
    # budget fits system + 2 exchanges, not 3
    budget = sys_len + 2 * one_exchange
    assert len(full) > budget
    out = MT.tokenize_multiturn_example(msgs, tok, max_length=budget)
    assert out is not None and len(out["input_ids"]) <= budget
    expected = tok.apply_chat_template(msgs[:1] + msgs[-4:])  # system + LAST two exchanges
    assert out["input_ids"] == expected  # system kept, whole turns only
    # supervised tokens: exactly the last two assistant turns
    n_sup = sum(1 for lab in out["labels"] if lab != -100)
    last_two_asst = sum(len(tok.apply_chat_template([m])) - 1 for m in (msgs[-4 + 1], msgs[-1]))
    assert n_sup == last_two_asst


def test_tail_window_returns_none_when_last_exchange_cannot_fit():
    tok = FakeTokenizer()
    msgs = _msgs(3)
    sys_len = len(tok.apply_chat_template(msgs[:1]))
    one_exchange = len(tok.apply_chat_template(msgs[1:3]))
    assert MT.tokenize_multiturn_example(msgs, tok, max_length=sys_len + one_exchange - 1) is None
    assert MT.tokenize_multiturn_example(msgs, tok, max_length=sys_len + one_exchange) is not None


def test_min_turns_after_windowing():
    tok = FakeTokenizer()
    msgs = _msgs(4)
    sys_len = len(tok.apply_chat_template(msgs[:1]))
    one_exchange = len(tok.apply_chat_template(msgs[1:3]))
    budget = sys_len + one_exchange  # windows down to a single exchange
    assert MT.tokenize_multiturn_example(msgs, tok, max_length=budget, min_turns=1) is not None
    assert MT.tokenize_multiturn_example(msgs, tok, max_length=budget, min_turns=2) is None


def test_inconsistent_template_is_skipped_not_mislabelled():
    class Inconsistent(FakeTokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
            ids = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            # earlier-turn rendering changes once more turns follow (non-prefix-stable)
            return ids + [777] * (len(messages) if not add_generation_prompt else 0) \
                if len(messages) > 3 else ids
    assert MT.tokenize_multiturn_example(_msgs(3), Inconsistent(), max_length=10_000) is None


def test_real_smollm3_template_mask_if_cached():
    """Opportunistic: validate the incremental-render mask against the real
    SmolLM3 chat template when the tokenizer is already in the local HF cache."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM3-3B", local_files_only=True)
    except Exception:
        pytest.skip("SmolLM3 tokenizer not in the local HF cache")
    msgs = _msgs(3)
    out = MT.tokenize_multiturn_example(msgs, tok, max_length=4096)
    assert out is not None, "real template not prefix-consistent under incremental rendering"
    sup = [t for t, lab in zip(out["input_ids"], out["labels"]) if lab != -100]
    text = tok.decode(sup)
    assert "gold answer 0 here" in text and "gold answer 2 here" in text
    assert "question number" not in text  # user turns are masked
    assert SYS not in text


# ------------------------------------------- explicit session_id (quick 261119-0jm)


def _sess_triple(ref, ts, q, c, sid, tidx):
    return [
        _ev("question_asked", ts, question=q, source_ref=ref, session_id=sid, turn_index=tidx),
        _ev("twin_answered", ts, question_ref=ref, twin_answer="x", twin_think="",
            session_id=sid, turn_index=tidx),
        _ev("correction_given", ts, question_ref=ref, correction=c, row_id="r-" + ref,
            session_id=sid, turn_index=tidx),
    ]


def _session_events():
    evs = []
    # Two sessions interleaved in time and inserted out of turn order.
    evs += _sess_triple("Sa2", "2026-11-01T10:03:00Z", "qa2", "ca2", "A", 1)
    evs += _sess_triple("Sb1", "2026-11-01T10:01:00Z", "qb1", "cb1", "B", 0)
    evs += _sess_triple("Sa1", "2026-11-01T10:02:00Z", "qa1", "ca1", "A", 0)
    evs += _sess_triple("Sb2", "2026-11-01T10:04:00Z", "qb2", "cb2", "B", 1)
    evs += _sess_triple("Sa3", "2026-11-01T10:05:00Z", "qa3", "ca3", "A", 2)
    return evs


def test_reconstruct_groups_by_session_id_ordered_by_turn_index():
    threads = MT.reconstruct_threads(_session_events(), gap_minutes=10)
    assert len(threads) == 2
    by_id = {t[0]["session_id"]: t for t in threads}
    assert set(by_id) == {"A", "B"}
    assert [e["ref"] for e in by_id["A"]] == ["Sa1", "Sa2", "Sa3"]
    assert [e["ref"] for e in by_id["B"]] == ["Sb1", "Sb2"]
    for sid, t in by_id.items():
        assert {e["session_id"] for e in t} == {sid}
    # deterministic: session groups ordered by first ts -> B (10:01) before A (10:02)
    assert [t[0]["session_id"] for t in threads] == ["B", "A"]


def test_reconstruct_session_ignores_time_gap():
    evs = _sess_triple("s1", "2026-11-01T10:00:00Z", "q1", "c1", "S", 0)
    evs += _sess_triple("s2", "2026-11-01T15:00:00Z", "q2", "c2", "S", 1)  # hours later
    threads = MT.reconstruct_threads(evs, gap_minutes=10)
    assert len(threads) == 1 and [e["ref"] for e in threads[0]] == ["s1", "s2"]


def test_reconstruct_untagged_time_cluster_coexists_with_sessions():
    evs = _session_events() + _events()
    threads = MT.reconstruct_threads(evs, gap_minutes=10)
    assert len(threads) == 4  # 2 session groups + the 2 time-clustered sessions
    assert [t[0].get("session_id") for t in threads] == ["B", "A", None, None]
    assert [e["ref"] for e in threads[2]] == ["a1", "a2", "a3"]
    assert [e["ref"] for e in threads[3]] == ["b1", "b2", "b3"]
    # untagged exchanges keep their exact prior shape (no session keys)
    assert "session_id" not in threads[2][0] and "turn_index" not in threads[2][0]


def _capture_store(monkeypatch, tmp_path):
    import capture.conversation_feedback as cf
    from storage.fs_corpus_store import FsCorpusStore

    monkeypatch.delenv("TWIN_RAW_EVENTS", raising=False)
    store = FsCorpusStore(str(tmp_path / "data"))
    monkeypatch.setattr(cf, "get_store", lambda: store)
    return cf, store


def test_capture_threads_session_id_into_all_three_raw_events(monkeypatch, tmp_path):
    from capture.raw_event import assert_raw_event_shape

    cf, store = _capture_store(monkeypatch, tmp_path)
    cf.capture_conversation_feedback(
        "dev-x", "why?", "twin says", "because race", source="desktop_chat",
        session_id="S1", turn_index=2)
    events = store.list_raw_events("dev-x")
    kinds = {e["event_kind"] for e in events}
    assert kinds == {"question_asked", "twin_answered", "correction_given"}
    for e in events:
        assert e["payload"]["session_id"] == "S1"
        assert e["payload"]["turn_index"] == 2
        assert_raw_event_shape(e)
    # and the reconstruction round-trips through the real store events
    threads = MT.reconstruct_threads(events)
    assert len(threads) == 1 and threads[0][0]["session_id"] == "S1"
    assert threads[0][0]["turn_index"] == 2


def test_capture_without_session_id_adds_no_session_keys(monkeypatch, tmp_path):
    cf, store = _capture_store(monkeypatch, tmp_path)
    cf.capture_conversation_feedback("dev-y", "why?", "twin says", "because race",
                                     source="desktop_chat", session_id="")
    events = store.list_raw_events("dev-y")
    assert len(events) == 3
    for e in events:
        assert "session_id" not in e["payload"] and "turn_index" not in e["payload"]


# ------------------------- auto pre-stage helpers (quick 261119-0wt)


class _FakeStore:
    def __init__(self, events, kv=None, rows=None):
        self._events = events
        self.kv = dict(kv or {})
        self._rows = rows

    def list_raw_events(self, dev_id):
        return list(self._events)

    def list_training_rows(self, dev_id):
        return list(self._rows or [])

    def get_kv(self, dev_id):
        return dict(self.kv)

    def set_kv(self, dev_id, patch):
        self.kv.update(patch)


def _lp(monkeypatch, store):
    import storage.provider as provider
    from training import local_pipeline as LP

    monkeypatch.setattr(provider, "get_store", lambda: store)
    return LP


def _pre_stage_events():
    # session A: 3 linked exchanges; session B: 1 exchange; plus untagged time-clustered
    evs = []
    evs += _sess_triple("Ea1", "2026-11-01T10:00:00Z", "qa1", "ca1", "A", 0)
    evs += _sess_triple("Ea2", "2026-11-01T10:01:00Z", "qa2", "ca2", "A", 1)
    evs += _sess_triple("Ea3", "2026-11-01T10:02:00Z", "qa3", "ca3", "A", 2)
    evs += _sess_triple("Eb1", "2026-11-01T11:00:00Z", "qb1", "cb1", "B", 0)
    evs += _events()  # untagged clusters (>= 2 exchanges) must never be returned
    return evs


def test_untrained_multiturn_sessions_excludes_short_and_untagged(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore(_pre_stage_events()))
    assert LP._untrained_multiturn_sessions("dev") == ["A"]


def test_untrained_multiturn_sessions_skips_trained(monkeypatch):
    store = _FakeStore(_pre_stage_events(), {"multiturn_trained_sessions": ["A"]})
    LP = _lp(monkeypatch, store)
    assert LP._untrained_multiturn_sessions("dev") == []


def test_untrained_multiturn_sessions_store_failure_returns_empty(monkeypatch):
    class Boom(_FakeStore):
        def list_raw_events(self, dev_id):
            raise RuntimeError("down")

    LP = _lp(monkeypatch, Boom([]))
    assert LP._untrained_multiturn_sessions("dev") == []


def test_mark_multiturn_trained_merges_and_dedupes(monkeypatch):
    store = _FakeStore([], {"other": 1, "multiturn_trained_sessions": ["A"]})
    LP = _lp(monkeypatch, store)
    LP._mark_multiturn_trained("dev", ["A", "B", "B", ""])
    assert store.kv["multiturn_trained_sessions"] == ["A", "B"]
    assert store.kv["other"] == 1
    LP._mark_multiturn_trained("dev", ["C"])
    assert store.kv["multiturn_trained_sessions"] == ["A", "B", "C"]


def test_session_filter_selects_requested_threads(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore([]))
    threads = MT.reconstruct_threads(_session_events(), gap_minutes=10)
    assert {LP._thread_session_id(t) for t in threads} == {"A", "B"}
    only_a = LP._filter_threads_by_session(threads, ["A"])
    assert [LP._thread_session_id(t) for t in only_a] == ["A"]
    assert LP._filter_threads_by_session(threads, ["Z"]) == []
    assert LP._thread_session_id([{"question": "q"}]) == ""


class _AdapterStore:
    def __init__(self, adapter):
        self.adapter = adapter

    def get_active_adapter(self, dev_id):
        return self.adapter


def test_multiturn_warm_start_source_config_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_WARM_START", raising=False)
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()

    class Boom:
        def get_active_adapter(self, dev_id):
            raise AssertionError("store must not be consulted when config has a path")

    LP = _lp(monkeypatch, Boom())
    assert LP._multiturn_warm_start_source("dev", {"warm_start_path": str(cfg_dir)}) == str(cfg_dir)


def test_multiturn_warm_start_source_uses_active_adapter_not_gated(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_WARM_START", raising=False)  # NOT gated on the env flag
    active = tmp_path / "active"
    active.mkdir()
    LP = _lp(monkeypatch, _AdapterStore(str(active)))
    assert LP._multiturn_warm_start_source("dev", {}) == str(active)


def test_multiturn_warm_start_source_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("TWIN_WARM_START", raising=False)
    LP = _lp(monkeypatch, _AdapterStore(str(tmp_path / "nope")))
    assert LP._multiturn_warm_start_source("dev", {}) is None
    assert LP._multiturn_warm_start_source("dev", {"warm_start_path": str(tmp_path / "gone")}) is None
    LP2 = _lp(monkeypatch, _AdapterStore(None))
    assert LP2._multiturn_warm_start_source("dev", {}) is None

    class Boom:
        def get_active_adapter(self, dev_id):
            raise RuntimeError("down")

    LP3 = _lp(monkeypatch, Boom())
    assert LP3._multiturn_warm_start_source("dev", {}) is None


def test_adapter_geometry_reads_r_and_layers(monkeypatch, tmp_path):
    import json
    LP = _lp(monkeypatch, _FakeStore([]))
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 8, "layers_to_transform": list(range(8, 20))}), encoding="utf-8")
    assert LP._adapter_geometry(str(tmp_path)) == (8, list(range(8, 20)))
    assert LP._adapter_geometry(str(tmp_path / "missing")) == (None, None)


# ------------------------- prune gap: pruned turns never train (quick 261119-a1y)


def _kinds_refs(events):
    return [(e["event_kind"], e["payload"].get("question_ref") or e["payload"].get("source_ref"))
            for e in events]


def test_drop_pruned_removes_only_matching_correction(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore([]))
    evs = _events()
    out = LP._drop_pruned_correction_events(evs, {"r-a1"})
    assert len(out) == len(evs) - 1
    assert ("correction_given", "a1") not in _kinds_refs(out)
    assert ("question_asked", "a1") in _kinds_refs(out)
    assert ("twin_answered", "a1") in _kinds_refs(out)
    refs = [e["ref"] for th in MT.reconstruct_threads(out, gap_minutes=10) for e in th]
    assert "a1" not in refs
    assert "a2" in refs and "a3" in refs


def test_drop_pruned_noop_paths_leave_reconstruct_identical(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore([]))
    evs = _events()
    base = MT.reconstruct_threads(evs, gap_minutes=10)
    for skipped in (set(), None, {"r-nope"}):
        out = LP._drop_pruned_correction_events(evs, skipped)
        assert out == evs
        assert MT.reconstruct_threads(out, gap_minutes=10) == base


def test_drop_pruned_passes_junk_through_and_never_raises(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore([]))
    junk = [
        None, "x", 42,
        {"event_kind": "correction_given"},                       # no payload
        {"event_kind": "correction_given", "payload": "str"},     # payload not a dict
        {"event_kind": "correction_given", "payload": {}},        # no row_id
        {"event_kind": "correction_given", "payload": {"row_id": ["unhashable"]}},
        {"event_kind": "question_asked", "payload": {"row_id": "r-a1"}},  # other kind
    ]
    out = LP._drop_pruned_correction_events(junk, {"r-a1"})
    assert out == junk
    # a non-iterable events value must not raise either
    assert LP._drop_pruned_correction_events(5, {"r-a1"}) == 5


def test_drop_pruned_whole_session_falls_below_min_turns(monkeypatch):
    LP = _lp(monkeypatch, _FakeStore([]))
    evs = _pre_stage_events()
    out = LP._drop_pruned_correction_events(evs, {"r-Ea1", "r-Ea2", "r-Ea3"})
    sids = {th[0].get("session_id") for th in MT.reconstruct_threads(out)}
    assert "A" not in sids


def test_skipped_row_ids_collects_skipped_true_only(monkeypatch):
    rows = [
        {"row_id": "r1", "skipped": True},
        {"row_id": "r2", "skipped": False},
        {"row_id": "r3"},
        {"skipped": True},
        "junk",
        {"row_id": "r4", "skipped": "yes"},
    ]
    store = _FakeStore([], rows=rows)
    LP = _lp(monkeypatch, store)
    assert LP._skipped_row_ids(store, "dev") == {"r1"}


def test_skipped_row_ids_empty_on_any_failure(monkeypatch):
    class NoRows:
        pass

    class Boom(_FakeStore):
        def list_training_rows(self, dev_id):
            raise RuntimeError("down")

    LP = _lp(monkeypatch, _FakeStore([]))
    assert LP._skipped_row_ids(NoRows(), "dev") == set()
    assert LP._skipped_row_ids(Boom([]), "dev") == set()


def test_untrained_sessions_fully_pruned_session_not_returned(monkeypatch):
    rows = [{"row_id": f"r-Ea{i}", "skipped": True} for i in (1, 2, 3)]
    LP = _lp(monkeypatch, _FakeStore(_pre_stage_events(), rows=rows))
    assert LP._untrained_multiturn_sessions("dev") == []


def test_untrained_sessions_partially_pruned_session_still_returned(monkeypatch):
    monkeypatch.delenv("TWIN_MT_MIN_TURNS", raising=False)
    rows = [{"row_id": "r-Ea2", "skipped": True}]
    LP = _lp(monkeypatch, _FakeStore(_pre_stage_events(), rows=rows))
    assert LP._untrained_multiturn_sessions("dev") == ["A"]

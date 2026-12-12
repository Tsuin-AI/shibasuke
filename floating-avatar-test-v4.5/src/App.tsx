// src/App.tsx
//
// floating-avatar-test-v4.5 = v4 (lip-sync, capture loop, training, scheduled
// tasks/pings, twin identity/overview) behind v5's first-run setup flow and
// glass shell. One BrowserWindow, three modes (see AppMode).
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ToastContainer } from 'react-toastify';
import { createAudioRecorder } from 'web-audio-recorder-wav';
import avatar from './assets/shibasuke.png';
import avatarOpen from './assets/shibasuke-open.png';
import './index.css';
import './design-tokens.css';
import NotificationBadge from './components/NotificationBadge';
import HypothesisResponseSurface, {
  PendingHypothesis,
} from './components/HypothesisResponseSurface';
import ConsentModal from './components/ConsentModal';
import PendingQueuePanel from './components/PendingQueuePanel';
import ScheduledPingSurface, { SchedulePing } from './components/ScheduledPingSurface';
import ExpandedPanel, { TranscriptTurn } from './components/ExpandedPanel';
import ThinkingChip from './components/ThinkingChip';
import WindowControls from './components/WindowControls';
import SetupFlow from './setup/SetupFlow';
import { LanguageProvider, useT } from './i18n';
import { resolveSttLang } from './sttLang';
import { DEV_ID } from './devId';
import { MicIcon, StopIcon, SendIcon, SettingsIcon, SkillIcon, CloseIcon } from './components/Icons';

// Single configured dev id for this demo/prototype — matches the backend's
// seeded pending-hypothesis fixture (dev_id="demo-dev"). A real multi-user
// deployment would derive this from `git config user.email` surfaced by the
// backend; a single hardcoded id is acceptable for the walking-skeleton
// scope of this phase (see 01-04-PLAN.md Task 3 action text).
// Defined once in ./devId (imported above).

// Effective mouth-open frame. Lip-sync ON => a custom upload wins, else the
// bundled default open frame (so the stock avatar lip-syncs out of the box).
// OFF => null (the avatar never swaps; the CSS speaking rings still show).
// Unset/legacy settings count as ON.
function resolveOpenSrc(customOpenDataUrl: string | null, lipSync: boolean): string | null {
  return lipSync ? customOpenDataUrl || avatarOpen : null;
}

// --- Speaking signal: rings + retro lip-sync from ONE <audio> lifecycle -----
// A single wrapper owns the twin's TTS playback. Its <audio> element's
// `play` / `ended` / `pause` events are the ONE source of truth for "the twin
// is speaking", and it drives two views of that same signal:
//   * coarse  -> `_setSpeaking`: the v5 CSS speaking rings (on at `play`, off
//                at `ended`/`pause`/`error`)
//   * fine    -> `_setMouth`: the v4 mouth-flap, flipped per animation frame
//                from the audio's loudness (Web Audio analyser RMS) — only
//                visible when the user supplied a second, mouth-open image.
// One element, one analyser, one media-element source per playback: that
// source can only be created once per element and re-routes the element's
// output through the graph, so every playback path goes through this wrapper.
// The component registers its setters below (module-scoped so any call site
// can share them).
let _setMouth: ((v: boolean) => void) | null = null;
let _setSpeaking: ((v: boolean) => void) | null = null;

function playTtsWithLipSync(b64: string) {
  const audio = new Audio('data:audio/wav;base64,' + b64);
  let last = false;
  const setMouth = (v: boolean) => { if (v !== last) { last = v; _setMouth && _setMouth(v); } };
  let startMouth = () => {};
  let stopMouth = () => {};
  try {
    const AC = (window as any).AudioContext || (window as any).webkitAudioContext;
    const ctx = new AC();
    const srcNode = ctx.createMediaElementSource(audio);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    srcNode.connect(analyser);
    analyser.connect(ctx.destination);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    let raf = 0;
    const tick = () => {
      analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) { const d = (buf[i] - 128) / 128; sum += d * d; }
      setMouth(Math.sqrt(sum / buf.length) > 0.05); // RMS threshold
      raf = requestAnimationFrame(tick);
    };
    // ctx.resume() must run inside the `play` handler (autoplay policy: a cold
    // AudioContext starts suspended).
    startMouth = () => { try { ctx.resume(); } catch (e) { /* ok */ } tick(); };
    // Idempotent: natural end fires both `pause` and `ended`, so this runs
    // twice. A second ctx.close() on a closed context rejects asynchronously
    // (InvalidStateError) and a try/catch cannot catch that.
    stopMouth = () => {
      cancelAnimationFrame(raf);
      setMouth(false);
      try {
        if (ctx.state !== 'closed') ctx.close().catch(() => {});
      } catch (e) { /* closed */ }
    };
  } catch (e) {
    // Web Audio unavailable — fall back to a fixed-rate flap while playing.
    let on = false; let id: any = 0;
    startMouth = () => { id = setInterval(() => { on = !on; setMouth(on); }, 130); };
    stopMouth = () => { clearInterval(id); setMouth(false); };
  }
  audio.addEventListener('play', () => { _setSpeaking && _setSpeaking(true); startMouth(); });
  const end = () => { _setSpeaking && _setSpeaking(false); stopMouth(); };
  audio.addEventListener('ended', end);
  audio.addEventListener('pause', end);
  audio.addEventListener('error', end);
  audio.play().catch((err) => { console.error('[voice] playback failed:', err); end(); });
  return audio;
}

// --- Muted lip-sync: reveal clock (ported from the Cartlife UI's useSpeech) ---
// With Spoken replies OFF there is no audio, so the same two-frame mouth flap +
// speaking rings are driven by the reply REVEAL instead: the text types out a
// chunk at a time and the mouth flaps on speech-bearing chunks, stilling on the
// gaps between words. Same _setMouth/_setSpeaking setters as the audio path.
const TICK_MS = 110;
const CHARS_PER_TICK = 7;
const HAS_SPEECH = /[A-Za-z0-9]/;

function playRevealLipSync(text: string, onReveal: (n: number) => void) {
  _setSpeaking && _setSpeaking(true);
  let at = 0;
  let open = false;
  let id: ReturnType<typeof setInterval> | null = null;
  const stop = () => {
    if (id !== null) { clearInterval(id); id = null; }
    _setMouth && _setMouth(false);
    _setSpeaking && _setSpeaking(false);
  };
  const finish = () => { onReveal(text.length); stop(); };
  if (text.length === 0) {
    onReveal(0);
    stop();
    return { stop, finish };
  }
  id = setInterval(() => {
    const next = Math.min(at + CHARS_PER_TICK, text.length);
    const chunk = text.slice(at, next);
    at = next;
    onReveal(next);
    // Alternate rather than hold open: a mouth held open is a still image.
    open = HAS_SPEECH.test(chunk) ? !open : false;
    _setMouth && _setMouth(open);
    if (at >= text.length) stop();
  }, TICK_MS);
  return { stop, finish };
}

const POLL_INTERVAL_MS = 4000;

const CAPTURE_CONFIG_DEFAULT = { deliveryMode: 'badge', diffDepth: 'truncated' };

const RESTING_SIZE = { w: 360, h: 430 };
const RESPONSE_SIZE = { w: 360, h: 560 };
// Deliberately identical to RESPONSE_SIZE: the conversation view reuses a size
// the window contract already knows, so the "three sizes" agreement with
// main.js's resize-window handler gains no fourth number.
const CHAT_SIZE = { w: 360, h: 560 };
// D-01(c) batched queue panel (UI-SPEC "Surfaces & Window/Motion Contract"):
// widened to fit row + timestamp.
const QUEUE_SIZE = { w: 420, h: 600 };

// Last N turns kept in the shell. Small on purpose — this is a companion, not
// a chat client, and the window is 360px wide.
const MAX_TURNS = 8;

const BANNER_DISMISS_MS = 6000;

interface PendingConsent {
  repo: string;
  sha?: string | null;
}

// idle -> listening (mic held) -> thinking (request in flight) -> speaking.
// Drives the avatar's rings; also announced via aria-live for screen readers.
type TwinState = 'idle' | 'listening' | 'thinking' | 'speaking';
type ConnState = 'connecting' | 'online' | 'offline';
type Banner = { kind: 'error' | 'info'; text: string } | null;

// One BrowserWindow, three modes — not three windows.
//   setup     first-run flow, docked panel
//   expanded  the full twin panel (screen 6), same docked geometry
//   minimized the transparent glass floating twin (the v4 twin UI)
// 'loading' avoids a flash of the wrong mode before settings are read.
type AppMode = 'loading' | 'setup' | 'expanded' | 'minimized';

// Twin answer-mode badge ("conversational" | "coding"). The main process tracks
// the mode (get-url); this fetches it into React state. Module-scoped like
// _setMouth so any call site can trigger a refresh.
let _setTwinMode: ((m: string) => void) | null = null;
function refreshTwinMode() {
  (window as any).floatingAPI?.getTwinMode?.().then((m: string) => {
    if ((m === 'coding' || m === 'conversational') && _setTwinMode) _setTwinMode(m);
  }).catch(() => {});
}

// Confidence badge of the last answer ({emoji, label} | null), mirrors Discord's.
let _setTwinConfidence: ((c: { emoji: string; label: string } | null) => void) | null = null;
function refreshTwinConfidence() {
  (window as any).floatingAPI?.getTwinConfidence?.().then((c: any) => {
    if (_setTwinConfidence) _setTwinConfidence(c && c.label ? c : null);
  }).catch(() => {});
}

// Current tracked conversation topic (string | null) — what "it"/"the model"
// resolves to. Shown as a small chip so the user can see the twin's focus.
let _setTwinTopic: ((t: string | null) => void) | null = null;
function refreshTwinTopic() {
  (window as any).floatingAPI?.getTwinTopic?.().then((t: any) => {
    if (_setTwinTopic) _setTwinTopic(typeof t === 'string' && t.trim() ? t.trim() : null);
  }).catch(() => {});
}

// Parse the `get-url` payload: the main process returns a JSON *string* holding
// { audio_str, text } (text = what the twin said, added by main.js), or throws
// on a malformed body. Throws on an error payload so the caller's catch path
// handles it.
function parseReply(raw: any): { text: string; audio: string | null } {
  const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (!data || data.error) {
    throw new Error((data && data.message) || 'The twin could not reply.');
  }
  const audio = typeof data.audio_str === 'string' && data.audio_str ? data.audio_str : null;
  const text = typeof data.text === 'string' ? data.text : '';
  if (!audio && !text) throw new Error('The twin could not reply.');
  return { text, audio };
}

// ExpandedPanel's TranscriptTurn extended locally: `revealed` = how many chars of
// a muted reply are visible so far (undefined = show everything).
type LocalTranscriptTurn = TranscriptTurn & { revealed?: number };

const AppInner: React.FC = () => {
  const { t, language } = useT();
  const draggingRef = useRef(false);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);

  // --- AI Twin capture loop state (CAP-03/04/07, D-01) ----------------------
  const [captureConfig, setCaptureConfig] = useState(CAPTURE_CONFIG_DEFAULT);
  // Human-facing developer name (TWIN_DEV_DISPLAY_NAME from twin.config.json);
  // the internal DEV_ID stays 'demo-dev'. Used in labels (not the title).
  const [displayName, setDisplayName] = useState(DEV_ID);
  useEffect(() => {
    (window as any).floatingAPI?.getDisplayName?.().then((n: string) => {
      if (n) setDisplayName(n);
    }).catch(() => {});
    // Window title shows the TWIN's own name (e.g. "S2"), configured during
    // onboarding — not the human's name.
    (window as any).floatingAPI?.getTwinName?.().then((tn: string) => {
      if (tn) document.title = `${tn} — AI Twin`;
    }).catch(() => {});
  }, []);
  // Speaking signal (see playTtsWithLipSync): `speaking` drives the CSS rings,
  // `mouthOpen` swaps the avatar to the optional open-mouth frame.
  const [mouthOpen, setMouthOpen] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  useEffect(() => {
    _setMouth = setMouthOpen;
    _setSpeaking = setSpeaking;
    return () => {
      if (_setMouth === setMouthOpen) _setMouth = null;
      if (_setSpeaking === setSpeaking) _setSpeaking = null;
    };
  }, []);
  // Answer-mode indicator ("conversational" | "coding").
  const [twinMode, setTwinMode] = useState('conversational');
  useEffect(() => {
    _setTwinMode = setTwinMode;
    refreshTwinMode();
    return () => { if (_setTwinMode === setTwinMode) _setTwinMode = null; };
  }, []);
  // Confidence badge of the last answer.
  const [twinConfidence, setTwinConfidence] = useState<{ emoji: string; label: string } | null>(null);
  useEffect(() => {
    _setTwinConfidence = setTwinConfidence;
    return () => { if (_setTwinConfidence === setTwinConfidence) _setTwinConfidence = null; };
  }, []);
  // Current conversation topic chip.
  const [twinTopic, setTwinTopic] = useState<string | null>(null);
  useEffect(() => {
    _setTwinTopic = setTwinTopic;
    return () => { if (_setTwinTopic === setTwinTopic) _setTwinTopic = null; };
  }, []);
  const [pendingHypotheses, setPendingHypotheses] = useState<PendingHypothesis[]>([]);
  const [activeHypothesis, setActiveHypothesis] = useState<PendingHypothesis | null>(null);
  // D-01(a) instant-mode de-dup (Warning #1): last-seen pending hypothesis_id
  // set, so a still-pending item already auto-opened/handled once does NOT
  // re-trigger the auto-open on a later poll.
  const [seenHypothesisIds, setSeenHypothesisIds] = useState<Set<string>>(() => new Set<string>());
  // --- Scheduled-task pings (Phase 4, CRON-05) ------------------------------
  // Two visually distinct badges/surfaces (🔔) vs the existing hypothesis
  // badge — a ping is informational, not a question requiring feedback, so it
  // is tracked in its own state, not merged into pendingHypotheses' count
  // (04-UI-SPEC.md Assumption 1).
  const [pendingSchedulePings, setPendingSchedulePings] = useState<SchedulePing[]>([]);
  const [activeSchedulePing, setActiveSchedulePing] = useState<SchedulePing | null>(null);
  const [pendingConsent, setPendingConsent] = useState<PendingConsent | null>(null);
  // Repos the developer explicitly dismissed via "Not Now" this session —
  // suppresses immediate re-prompting on the next poll tick without
  // affecting the backend's own consent-required record.
  const dismissedConsentReposRef = useRef<Set<string>>(new Set<string>());
  // Repo observation (experimental, Settings toggle). Default OFF: no consent
  // modal and no capture until the developer enables it. Seeded from local
  // settings on mount; the ref mirrors it for in-flight poll responses.
  const [repoObservation, setRepoObservation] = useState(false);
  const repoObservationRef = useRef(false);
  repoObservationRef.current = repoObservation;
  const shellSizeRef = useRef(RESTING_SIZE);

  // --- Conversation surface state ------------------------------------------
  const [draft, setDraft] = useState('');
  const [transcript, setTranscript] = useState<LocalTranscriptTurn[]>([]);
  const [twinState, setTwinState] = useState<TwinState>('idle');
  const [connState, setConnState] = useState<ConnState>('connecting');
  const [banner, setBanner] = useState<Banner>(null);
  // Teach mode: show 👍 / Correct on each twin reply (expanded panel only).
  const [teachMode, setTeachMode] = useState(false);
  // Teach (multi-turn) session: while set, every captured correction/endorsement
  // carries this id + an incrementing turn_index so the backend reconstructs the
  // whole session as ONE thread. null = single-turn Teach (payload unchanged).
  const [teachSessionId, setTeachSessionId] = useState<string | null>(null);
  const teachTurnRef = useRef(0);
  const [isRecording, setIsRecording] = useState(false);
  const [appMode, setAppMode] = useState<AppMode>('loading');
  // UI-managed backend runner state (disabled|external|starting|ready|failed).
  // 'disabled' is the normal OSS experience until a venv is configured, so it
  // (like ready/external) renders nothing.
  const [backendStatus, setBackendStatus] = useState<{ state: string; message: string }>({
    state: 'disabled',
    message: '',
  });
  // Uploaded avatar (data URL from userData) with the committed shibasuke
  // default as fallback, so an install that never uploaded one still has an
  // avatar and ships no real-likeness asset.
  const [avatarSrc, setAvatarSrc] = useState<string>(avatar);
  // Optional second frame (mouth open). null = none uploaded: the avatar never
  // swaps and the rings alone signal speech.
  const [avatarOpenSrc, setAvatarOpenSrc] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const bannerTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const turnSeqRef = useRef(0);
  // Spoken-replies master switch, live-read (mount + 'avatar-updated'). Only an
  // explicit false mutes; unset = ON.
  const ttsEnabledRef = useRef(true);
  // Active muted-reveal handle (types the reply out + flaps the mouth, no audio).
  const revealHandleRef = useRef<{ stop: () => void; finish: () => void } | null>(null);

  useEffect(() => {
    const api = (window as any).floatingAPI;
    const read = () =>
      Promise.resolve(api?.getLocalSettings?.())
        .then((ls: any) => { ttsEnabledRef.current = ls?.ttsEnabled !== false; })
        .catch(() => {});
    read();
    const off = api?.onAvatarUpdated?.(read);
    return () => {
      if (typeof off === 'function') off();
      revealHandleRef.current?.stop();
    };
  }, []);

  const showBanner = useCallback((next: Banner) => {
    if (bannerTimerRef.current) clearTimeout(bannerTimerRef.current);
    setBanner(next);
    if (next) {
      bannerTimerRef.current = setTimeout(() => setBanner(null), BANNER_DISMISS_MS);
    }
  }, []);

  useEffect(
    () => () => {
      if (bannerTimerRef.current) clearTimeout(bannerTimerRef.current);
    },
    []
  );

  const appendTurn = useCallback(
    (role: 'you' | 'twin', text: string, isError = false, question?: string, revealed?: number): string => {
      turnSeqRef.current += 1;
      const id = `t${turnSeqRef.current}`;
      const turn: LocalTranscriptTurn = { id, role, text, error: isError, question, revealed };
      setTranscript((prev) => [...prev, turn].slice(-MAX_TURNS));
      return id;
    },
    []
  );

  const markFeedback = useCallback((id: string, feedback: 'corrected' | 'endorsed') => {
    setTranscript((prev) => prev.map((t) => (t.id === id ? { ...t, feedback } : t)));
  }, []);

  // Teach mode: 👍 logs an isolated positive signal (no training row); a
  // correction becomes a conversation-feedback training row. Both via
  // POST /feedback/conversation. twinFetch resolves {error:true} on failure.
  const handleEndorse = useCallback(
    (turn: TranscriptTurn) => {
      if (!turn?.question) return;
      const api = (window as any).floatingAPI;
      api
        ?.submitConversationFeedback?.({
          dev_id: DEV_ID,
          question: turn.question,
          twin_answer: turn.text,
          endorse: true,
          ...(teachSessionId ? { session_id: teachSessionId, turn_index: teachTurnRef.current++ } : {}),
        })
        .then((r: any) => {
          if (r && !r.error) {
            markFeedback(turn.id, 'endorsed');
            showBanner({ kind: 'info', text: t('teachEndorseSaved') });
          } else {
            showBanner({ kind: 'error', text: t('teachSaveFailed') });
          }
        })
        .catch(() => showBanner({ kind: 'error', text: t('teachSaveFailed') }));
    },
    [markFeedback, showBanner, teachSessionId, t]
  );

  const handleCorrect = useCallback(
    (turn: TranscriptTurn, correction: string) => {
      const c = (correction || '').trim();
      if (!turn?.question || !c) return;
      const api = (window as any).floatingAPI;
      api
        ?.submitConversationFeedback?.({
          dev_id: DEV_ID,
          question: turn.question,
          twin_answer: turn.text,
          correction: c,
          ...(teachSessionId ? { session_id: teachSessionId, turn_index: teachTurnRef.current++ } : {}),
        })
        .then((r: any) => {
          if (r && !r.error) {
            markFeedback(turn.id, 'corrected');
            showBanner({ kind: 'info', text: t('teachCorrectionSavedBanner') });
          } else {
            showBanner({ kind: 'error', text: t('teachCorrectionSaveFailed') });
          }
        })
        .catch(() => showBanner({ kind: 'error', text: t('teachCorrectionSaveFailed') }));
    },
    [markFeedback, showBanner, teachSessionId, t]
  );

  // Start a multi-turn Teach session: fresh session_id, turn counter reset,
  // Teach affordances on, transcript cleared, and the backend conversation
  // buffer flushed so the thread starts clean (live multi-turn context already
  // works server-side via conversation_buff; /flush just resets it).
  const startTeachSession = useCallback(async () => {
    const sid = (globalThis.crypto as Crypto | undefined)?.randomUUID?.() || String(Date.now());
    teachTurnRef.current = 0;
    setTeachSessionId(sid);
    setTeachMode(true);
    setTranscript([]);
    try {
      await (window as any).floatingAPI?.getUrl?.('/flush');
    } catch {
      /* best-effort: a failed flush only means older context may linger */
    }
    showBanner({
      kind: 'info',
      text: t('teachSessionStartedBanner'),
    });
  }, [showBanner, t]);

  const endTeachSession = useCallback(() => {
    setTeachSessionId(null);
    setTeachMode(false);
    showBanner({ kind: 'info', text: t('teachSessionEndedBanner') });
  }, [showBanner, t]);

  // Reset the conversation: clear the visible transcript AND flush the backend
  // conversation_buff (+ topic) so the next turn starts with no carried context.
  // The flush matters now that TWIN_HISTORY_TAIL_TURNS feeds prior turns back to
  // the model — without it, "Clear" would blank the UI while the twin kept
  // answering from the old thread. Best-effort: a failed flush only means older
  // server-side context may linger until the next flush.
  const resetConversation = useCallback(async () => {
    // Confirm before wiping — the reset clears both the transcript and the
    // twin's short-term context and can't be undone.
    if (!window.confirm(t('clearConversationConfirm'))) return;
    setTranscript([]);
    try {
      await (window as any).floatingAPI?.getUrl?.('/flush');
    } catch {
      /* best-effort: a failed flush only means older server-side context may linger */
    }
  }, [t]);

  // One conversational turn, shared by the typed and spoken paths.
  const runTwinTurn = useCallback(
    async (userText: string) => {
      appendTurn('you', userText);
      setTwinState('thinking');
      try {
        const raw = await (window as any).floatingAPI.getUrl(userText);
        const { text, audio } = parseReply(raw);
        const displayText = text || '(spoken reply)';
        refreshTwinMode();       // update the mode badge (may have switched)
        refreshTwinConfidence(); // update the confidence badge
        refreshTwinTopic();      // update the current-topic chip
        setTwinState('idle');
        // A prior reveal still typing out finishes instantly so two turns can't overlap.
        revealHandleRef.current?.finish();
        revealHandleRef.current = null;
        // Stop any reply still playing so two turns can't overlap.
        if (audioRef.current) {
          audioRef.current.pause();
          audioRef.current.currentTime = 0;
        }
        if (ttsEnabledRef.current !== false && audio) {
          appendTurn('twin', displayText, false, userText);
          audioRef.current = playTtsWithLipSync(audio); // speak + animate mouth
        } else {
          // Muted (or no audio): type the reply out while the mouth flaps — no audio.
          const turnId = appendTurn('twin', displayText, false, userText, 0);
          const onReveal = (n: number) =>
            setTranscript((prev) => prev.map((tt) => (tt.id === turnId ? { ...tt, revealed: n } : tt)));
          revealHandleRef.current = playRevealLipSync(displayText, onReveal);
        }
      } catch (err) {
        console.error(err);
        setTwinState('idle');
        appendTurn('twin', t('chatError'), true);
        showBanner({ kind: 'error', text: t('chatError') });
      }
    },
    [appendTurn, showBanner, t]
  );

  // Voice path: WAV blob -> /transcribe -> the shared turn runner above.
  const sendTranscribe = useCallback(
    (blob: Blob, mime: string) => {
      const reader = new FileReader();
      reader.onload = () => {
        const api = (window as any).floatingAPI;
        // Resolve the Whisper language live per transcription: the stored
        // sttLanguage override (default 'follow') + the current UI language.
        // Reading it fresh here is what makes a Settings change take effect on
        // the next voice input with no backend relaunch. If the settings read
        // fails, follow the UI language so voice never breaks.
        Promise.resolve(api?.getLocalSettings?.())
          .catch(() => undefined)
          .then((ls: any) =>
            api.transcribeVoice(reader.result, mime, resolveSttLang(ls?.sttLanguage, language))
          )
          .then((text: any) => {
            // main.js returns the literal string `HTTP error! status: N` on a
            // failed transcription, and empty text for an empty capture. Both
            // must be stopped here — forwarding either to /complete makes the
            // twin answer a non-question.
            if (typeof text !== 'string' || !text.trim()) {
              setTwinState('idle');
              return;
            }
            if (/^HTTP error!/.test(text)) {
              setTwinState('idle');
              showBanner({ kind: 'error', text: t('transcribeFailed') });
              return;
            }
            void runTwinTurn(text.trim());
          })
          .catch((err: any) => {
            console.error(err);
            setTwinState('idle');
            showBanner({ kind: 'error', text: t('transcribeFailed') });
          });
      };
      reader.onerror = () => {
        setTwinState('idle');
        showBanner({ kind: 'error', text: t('recordingReadFailed') });
      };
      reader.readAsArrayBuffer(blob);
    },
    [runTwinTurn, showBanner, t, language]
  );

  const handleTrainCommand = useCallback(() => {
    showBanner({ kind: 'info', text: t('trainingStarting') });
    (window as any).floatingAPI
      .dispatchTraining(DEV_ID)
      .then((res: any) => {
        if (res && res.status === 'started') {
          showBanner({
            kind: 'info',
            text: t('trainingStarted'),
          });
        } else {
          showBanner({
            kind: 'error',
            text: t('trainingStartFailed').replace('{error}', res && res.error ? res.error : t('trainingUnknownError')),
          });
        }
      })
      .catch((err: any) => {
        console.error(err);
        showBanner({ kind: 'error', text: t('trainingRequestFailed') });
      });
  }, [showBanner, t]);

  // Inline slash commands. Row-review / serving / help output is DISPLAY-ONLY:
  // no audio, no training row. Returns true when `val` was handled as a command.
  const handleSlashCommand = useCallback(
    (val: string): boolean => {
      if (!val.startsWith('/')) return false;
      const m = val.match(/^(\S+)\s*([\s\S]*)$/);
      const cmd = (m?.[1] || '').toLowerCase();
      const args = (m?.[2] || '').trim();
      const api = (window as any).floatingAPI;

      if (cmd === '/train') {
        handleTrainCommand();
        return true;
      }

      const rowActions: Record<string, string> = {
        '/list-rs': 'list',
        '/show-rs': 'show',
        '/prune-rs': 'prune',
        '/unprune-rs': 'unprune',
      };
      if (rowActions[cmd]) {
        appendTurn('you', val);
        setTwinState('thinking');
        Promise.resolve(api?.rowReviewCommand?.({ dev_id: DEV_ID, action: rowActions[cmd], args }))
          .then((res: any) => {
            if (res && !res.error && typeof res.text === 'string') {
              appendTurn('twin', res.text || t('cmdNoOutput'));
            } else if (res && !res.error) {
              appendTurn('twin', t('cmdNoOutput'));
            } else {
              appendTurn('twin', t('cmdRunFailed'), true);
            }
          })
          .catch((err: any) => {
            console.error(err);
            appendTurn('twin', t('cmdRunFailed'), true);
          })
          .finally(() => setTwinState('idle'));
        return true;
      }

      if (cmd === '/serving') {
        appendTurn('you', val);
        setTwinState('thinking');
        Promise.resolve(api?.getServingVersion?.(DEV_ID))
          .then((res: any) => {
            if (res === undefined || res === null || (typeof res === 'object' && res.error)) {
              appendTurn('twin', t('cmdServingReadFailed'), true);
              return;
            }
            let line: string;
            if (typeof res === 'string') {
              line = res;
            } else if (res.serving && typeof res.serving === 'object') {
              const s = res.serving;
              const bits = [`v${s.version ?? '?'}`];
              if (s.triad_verdict) bits.push(`triad ${s.triad_verdict}`);
              if (s.n_train != null) bits.push(`n_train ${s.n_train}`);
              line = bits.join(' · ');
            } else {
              line = res.why_null || t('cmdServingBaseModel');
            }
            appendTurn('twin', t('cmdServingPrefix').replace('{status}', line));
          })
          .catch((err: any) => {
            console.error(err);
            appendTurn('twin', t('cmdServingReadFailed'), true);
          })
          .finally(() => setTwinState('idle'));
        return true;
      }

      if (cmd === '/help') {
        appendTurn('you', val);
        appendTurn('twin', t('cmdHelp'));
        return true;
      }

      appendTurn('you', val);
      appendTurn('twin', t('cmdUnknown'), true);
      return true;
    },
    [appendTurn, handleTrainCommand, t]
  );

  const handleChatSubmit = useCallback(
    (e: React.FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      const val = draft.trim();
      if (!val) return;
      setDraft('');

      // Slash commands (/train, /list-rs, /show-rs, /prune-rs, /unprune-rs,
      // /serving, /help) never reach the completion + speech path.
      if (handleSlashCommand(val)) return;
      void runTwinTurn(val);
    },
    [draft, handleSlashCommand, runTwinTurn]
  );

  const isInteractive = (el: HTMLElement) => {
    const tag = el.tagName.toLowerCase();
    if (tag === 'input' || tag === 'button' || tag === 'textarea') return true;
    if (el.closest('.no-drag')) return true;
    return false;
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (isInteractive(e.target as HTMLElement)) return;
    draggingRef.current = true;
    lastPosRef.current = { x: e.screenX, y: e.screenY };
  };

  const handleMouseMove = (e: MouseEvent) => {
    if (!draggingRef.current || !lastPosRef.current) return;
    const dx = e.screenX - lastPosRef.current.x;
    const dy = e.screenY - lastPosRef.current.y;
    lastPosRef.current = { x: e.screenX, y: e.screenY };

    if ((window as any).floatingAPI?.dragWindow) {
      (window as any).floatingAPI.dragWindow(dx, dy);
    }
  };

  const stopDrag = () => {
    draggingRef.current = false;
    lastPosRef.current = null;
  };

  // --- AI Twin capture loop wiring (CAP-03/04/07) ---------------------------
  // Connection health note: twinFetch in main.js NEVER rejects — it converts
  // both HTTP and network failures into a resolved {error:true} object. So the
  // health signal lives in .then, not .catch; wiring only .catch would report
  // "online" against a dead backend.
  const fetchPendingHypotheses = useCallback(() => {
    const api = (window as any).floatingAPI;
    if (!api?.getPendingHypotheses) return;
    api
      .getPendingHypotheses(DEV_ID)
      .then((res: any) => {
        if (res && res.error) {
          setConnState('offline');
          return;
        }
        setConnState('online');
        if (Array.isArray(res)) setPendingHypotheses(res);
      })
      .catch(() => setConnState('offline'));
  }, []);

  const fetchBackendStatus = useCallback(() => {
    const api = (window as any).floatingAPI;
    api
      ?.getBackendStatus?.()
      ?.then((res: any) => {
        if (res && typeof res.state === 'string') {
          setBackendStatus({ state: res.state, message: String(res.message || '') });
        }
      })
      ?.catch(() => {});
  }, []);

  const fetchPendingSchedulePings = useCallback(() => {
    const api = (window as any).floatingAPI;
    if (!api?.getPendingSchedulePings) return;
    api
      .getPendingSchedulePings(DEV_ID)
      .then((res: any) => {
        if (Array.isArray(res)) setPendingSchedulePings(res);
      })
      .catch(() => {
        // Silently degrade — same best-effort poll contract as
        // fetchPendingHypotheses.
      });
  }, []);

  const fetchPendingConsents = useCallback(() => {
    const api = (window as any).floatingAPI;
    // Repo observation is OFF by default (experimental Settings toggle): never
    // poll for consent requests, and close any modal left open from before.
    if (!repoObservation) {
      setPendingConsent(null);
      return;
    }
    if (!api?.getPendingConsents) return;
    api
      .getPendingConsents(DEV_ID)
      .then((res: any) => {
        // Deliberately does NOT drive connState — one poll owns that signal so
        // the two can't fight over it.
        if (!Array.isArray(res)) return;
        // A toggle-OFF while this request was in flight must not resurrect the modal.
        if (!repoObservationRef.current) return;
        const next = res.find(
          (item: any) => item && item.repo && !dismissedConsentReposRef.current.has(item.repo)
        );
        setPendingConsent(next ? { repo: next.repo, sha: next.sha || undefined } : null);
      })
      .catch(() => {});
  }, [repoObservation]);

  // Decide which mode to open in, from local settings. First run goes to the
  // setup flow; afterwards the app opens as the floating twin (main.js places
  // the window to match, so the two can't disagree).
  useEffect(() => {
    const api = (window as any).floatingAPI;
    if (!api?.getLocalSettings) {
      setAppMode('minimized');
      return;
    }
    // Resolve settings and both avatar frames TOGETHER before leaving
    // 'loading', so the bundled default never flashes before the uploaded one.
    Promise.allSettled([
      api.getLocalSettings(),
      api.getAvatarImage?.(),
      api.getAvatarOpenImage?.(),
    ]).then(([settingsRes, imgRes, openRes]) => {
      if (imgRes.status === 'fulfilled' && imgRes.value && imgRes.value.dataUrl) {
        setAvatarSrc(imgRes.value.dataUrl);
      }
      const lipSyncOn =
        settingsRes.status === 'fulfilled' ? settingsRes.value?.lipSync !== false : true;
      setAvatarOpenSrc(
        resolveOpenSrc(
          openRes.status === 'fulfilled' && openRes.value && openRes.value.dataUrl
            ? openRes.value.dataUrl
            : null,
          lipSyncOn
        )
      );
      if (settingsRes.status === 'rejected') {
        setAppMode('minimized');
        return;
      }
      const s = settingsRes.value;
      setRepoObservation(s?.repoObservation === true);
      setAppMode(s && s.setupComplete ? 'minimized' : 'setup');
    });
  }, []);

  // IN-01: decode the mouth-open frame ahead of time so the first lip-sync
  // swap doesn't flash blank (ExpandedPanel receives the same decoded src).
  useEffect(() => {
    if (!avatarOpenSrc) return;
    const img = new Image();
    img.src = avatarOpenSrc;
  }, [avatarOpenSrc]);

  const enterMode = useCallback((mode: 'expanded' | 'minimized') => {
    setAppMode(mode);
    // main.js owns the geometry for both; it reads dock side + display back
    // out of settings so the panel lands on the chosen edge.
    (window as any).floatingAPI?.setWindowMode?.(mode);
    if (mode === 'minimized') {
      // Force the minimized resize effect to re-apply next render.
      shellSizeRef.current = { w: 0, h: 0 };
    }
  }, []);

  // Re-read the custom open frame + lipSync setting FRESH (no stale closure) and
  // resolve the effective open frame. Used by setup-complete and avatar-updated.
  const refreshOpenFrame = useCallback(() => {
    const api = (window as any).floatingAPI;
    if (!api) return;
    Promise.allSettled([api.getLocalSettings?.(), api.getAvatarOpenImage?.()]).then(
      ([settingsRes, openRes]) => {
        const lipSyncOn =
          settingsRes.status === 'fulfilled' ? settingsRes.value?.lipSync !== false : true;
        const custom =
          openRes.status === 'fulfilled' && openRes.value && openRes.value.dataUrl
            ? openRes.value.dataUrl
            : null;
        setAvatarOpenSrc(resolveOpenSrc(custom, lipSyncOn));
      }
    );
  }, []);

  const handleSetupComplete = useCallback(() => {
    (window as any).floatingAPI?.getAvatarImage?.().then((res: any) => {
      if (res && res.dataUrl) setAvatarSrc(res.dataUrl);
    });
    refreshOpenFrame();
    // setupComplete is now persisted: open as the v4 floating twin (minimized).
    enterMode('minimized');
  }, [enterMode, refreshOpenFrame]);

  // Live avatar refresh: Settings (a separate window) saves a new photo, main
  // broadcasts 'avatar-updated', and we re-fetch both frames — no relaunch.
  useEffect(() => {
    const api = (window as any).floatingAPI;
    if (!api?.onAvatarUpdated) return;
    const off = api.onAvatarUpdated(() => {
      api.getAvatarImage?.().then((r: any) => {
        if (r?.dataUrl) setAvatarSrc(r.dataUrl);
      });
      refreshOpenFrame();
      // repoObservation toggled in Settings (separate window): apply live.
      api
        .getLocalSettings?.()
        .then((ls: any) => setRepoObservation(ls?.repoObservation === true))
        .catch(() => {});
    });
    return off;
  }, [refreshOpenFrame]);

  // Load the developer's CaptureConfig once on mount (default: badge, D-01(b)).
  useEffect(() => {
    const api = (window as any).floatingAPI;
    if (!api?.getCaptureConfig) return;
    api
      .getCaptureConfig(DEV_ID)
      .then((res: any) => {
        if (res && !res.error && res.deliveryMode) {
          setCaptureConfig({
            deliveryMode: res.deliveryMode,
            diffDepth: res.diffDepth || CAPTURE_CONFIG_DEFAULT.diffDepth,
          });
        }
      })
      .catch(() => {});
  }, []);

  // Poll pending hypotheses + pending consent signals + scheduled-task pings
  // on the SAME interval (04-UI-SPEC.md §4 — no new timer).
  useEffect(() => {
    fetchPendingHypotheses();
    fetchPendingConsents();
    fetchPendingSchedulePings();
    fetchBackendStatus();
    const interval = setInterval(() => {
      fetchPendingHypotheses();
      fetchPendingConsents();
      fetchPendingSchedulePings();
      fetchBackendStatus();
    }, POLL_INTERVAL_MS);
    return () => clearInterval(interval);
  }, [fetchPendingHypotheses, fetchPendingConsents, fetchPendingSchedulePings, fetchBackendStatus]);

  // D-01(a) instant mode: auto-open the response surface for a newly-arrived
  // (not-yet-seen) pending hypothesis. No badge, no queue click. Skipped
  // while a surface is already open so an in-progress feedback entry is
  // never clobbered by a second commit landing mid-write.
  // Only auto-opens in the minimized floating twin: an auto-arriving item must
  // not yank someone out of the expanded panel. There it stays queued (and
  // badged) until the user opens it.
  useEffect(() => {
    if (captureConfig.deliveryMode !== 'instant') return;
    if (appMode !== 'minimized') return;
    if (activeHypothesis) return;
    const unseen = pendingHypotheses.find((item) => !seenHypothesisIds.has(item.hid));
    if (!unseen) return;
    setSeenHypothesisIds((prev) => {
      const next = new Set(prev);
      next.add(unseen.hid);
      return next;
    });
    setActiveHypothesis(unseen);
  }, [captureConfig.deliveryMode, pendingHypotheses, seenHypothesisIds, activeHypothesis, appMode]);

  // Resize the Electron window on open/close (UI-SPEC 180ms resize contract;
  // top-left x,y preserved by the resize-window IPC handler).
  // Depends on the BOOLEAN hasTranscript, not the array — otherwise every
  // appended turn re-runs this effect.
  const hasTranscript = transcript.length > 0;
  useEffect(() => {
    const api = (window as any).floatingAPI;
    if (!api?.resizeWindow) return;
    // Only the floating twin uses the 360x430 / 360x560 / 420x600 contract.
    // In setup and expanded modes the window is a docked panel whose bounds
    // (including x/y) belong to set-window-mode — resizeWindow deliberately
    // preserves top-left and would fight it.
    if (appMode !== 'minimized') return;
    // The ping surface reuses RESPONSE_SIZE (360x560) — same single popup
    // shell dimension as the hypothesis surface, no third window-size
    // constant (04-UI-SPEC.md Assumption 5).
    const target = activeHypothesis || activeSchedulePing
      ? RESPONSE_SIZE
      : captureConfig.deliveryMode === 'batched'
      ? QUEUE_SIZE
      : hasTranscript
      ? CHAT_SIZE
      : RESTING_SIZE;
    if (shellSizeRef.current.w === target.w && shellSizeRef.current.h === target.h) return;
    shellSizeRef.current = target;
    api.resizeWindow(target.w, target.h).catch(() => {});
  }, [activeHypothesis, activeSchedulePing, captureConfig.deliveryMode, hasTranscript, appMode]);

  // Keep the newest turn in view. 'auto' rather than 'smooth' so this needs no
  // prefers-reduced-motion special case.
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ block: 'end', behavior: 'auto' });
  }, [transcript]);

  // D-01(c) batched mode: opening a queue row swaps the shell to the shared
  // response surface in place (same top-level activeHypothesis? branch below
  // already does this push-down/back-navigation swap — no second popup).
  const handleOpenFromQueue = (item: PendingHypothesis) => {
    setSeenHypothesisIds((prev) => new Set(prev).add(item.hid));
    // Last-interaction-wins: opening a hypothesis takes over the single
    // popup shell from an active ping, if any (04-UI-SPEC.md §1 precedence).
    setActiveSchedulePing(null);
    setActiveHypothesis(item);
  };

  const handleOpenFromBadge = () => {
    const [next] = pendingHypotheses;
    if (!next) return;
    setSeenHypothesisIds((prev) => new Set(prev).add(next.hid));
    setActiveSchedulePing(null);
    setActiveHypothesis(next);
  };

  const handleCloseHypothesis = () => setActiveHypothesis(null);

  const handleHypothesisResolved = () => {
    setActiveHypothesis(null);
    fetchPendingHypotheses();
  };

  // --- Scheduled-task ping surface (Phase 4, CRON-05) -----------------------
  const handleOpenFromScheduleBadge = () => {
    const [next] = pendingSchedulePings;
    if (!next) return;
    // Last-interaction-wins: the ping surface takes over the single popup
    // shell from an active hypothesis, if any (04-UI-SPEC.md §1 precedence).
    setActiveHypothesis(null);
    setActiveSchedulePing(next);
  };

  const handleCloseSchedulePing = () => setActiveSchedulePing(null);

  const handleSchedulePingDismissed = () => {
    setActiveSchedulePing(null);
    fetchPendingSchedulePings();
  };

  const handleConsentAllow = () => {
    setPendingConsent(null);
    // Refresh immediately: the backend reprocessed the single triggering
    // commit synchronously inside POST /consent, so the resulting
    // hypothesis is available right away (Blocker #1) — auto-opens in
    // instant mode, or shows via the badge in badge mode, with no second
    // commit required.
    fetchPendingHypotheses();
    fetchPendingConsents();
  };

  const handleConsentNotNow = () => {
    if (pendingConsent) dismissedConsentReposRef.current.add(pendingConsent.repo);
    setPendingConsent(null);
  };

  // NOTE (Workstream D): start/stop BEHAVIOUR here is deliberately unchanged —
  // both onMouseUp and onMouseLeave still call the stop handler, so a cursor
  // crossing the button still fires a phantom capture. Only the icon rendering
  // moved to React state.
  const handleMicMouseDown = () => {
    setIsRecording(true);
    setTwinState('listening');
    recorder.startRecording({
      sampleRate: 44000,
      enableAnalyzeVolume: true,
    });
  };

  const handleMicMouseUp = () => {
    setIsRecording(false);
    recorder.stopRecording((blob: Blob) => {
      sendTranscribe(blob, 'audio/wav');
    });
  };

  useEffect(() => {
    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', stopDrag);
    window.addEventListener('mouseleave', stopDrag);
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', stopDrag);
      window.removeEventListener('mouseleave', stopDrag);
    };
  }, []);

  // Create the recorder ONCE and keep it stable across renders. This used to run
  // on every render — and the app re-renders on each pending-hypothesis poll —
  // so a new recorder was created mid-press, orphaning the in-flight capture and
  // forcing a second click. A ref holds a single instance; mic permission is
  // requested once on first render.
  const recorderRef = useRef<any>(null);
  if (recorderRef.current === null) {
    recorderRef.current = createAudioRecorder();
    recorderRef.current.requestMicPermission();
  }
  const recorder = recorderRef.current;

  // The rings follow the one audio signal: while the twin's audio plays the
  // avatar is 'speaking', whatever the request-lifecycle state says.
  const shownState: TwinState = speaking ? 'speaking' : twinState;
  const twinStateLabel: Record<TwinState, string> = {
    idle: t('twinStateIdle'),
    listening: t('twinStateListening'),
    thinking: t('twinStateThinking'),
    speaking: t('twinStateSpeaking'),
  };
  const connLabel: Record<ConnState, string> = {
    connecting: t('connConnecting'),
    online: t('connOnline'),
    offline: t('connOffline'),
  };

  // Status pill + launchers. Rendered in both the resting and batched shells so
  // the two layouts share one chrome. The pill itself is non-interactive and
  // deliberately carries NO .no-drag — it doubles as window grab surface.
  const renderHeader = () => (
    <div className="shell-header">
      {/* Frameless window: no native traffic lights, so these are the only
          quit/minimize affordance. Green expands to the docked panel. */}
      <WindowControls onToggleSize={() => enterMode('expanded')} expanded={false} />
      <div
        className="status-pill"
        title={connLabel[connState]}
      >
        <span className={`status-dot status-dot--${connState}`} />
        <span className="status-pill__text">{connLabel[connState]}</span>
      </div>

      <div className="shell-header__right no-drag">
        {/* D-01(b) badge mode (default): non-blocking notification badge,
            opened by clicking it. No auto-open. */}
        {captureConfig.deliveryMode === 'badge' && (
          <NotificationBadge count={pendingHypotheses.length} onClick={handleOpenFromBadge} />
        )}
        {/* Scheduled-task ping badge (CRON-05): distinct from the hypothesis
            badge via a 🔔 glyph prefix, not color (04-UI-SPEC.md §3 Color).
            Renders nothing at count 0, independent of deliveryMode. */}
        {pendingSchedulePings.length > 0 && (
          <button
            type="button"
            className="notification-badge notification-badge--schedule no-drag"
            aria-label={t('scheduledTaskPings').replace('{n}', String(pendingSchedulePings.length))}
            title={t('scheduledTaskPings').replace('{n}', String(pendingSchedulePings.length))}
            onClick={handleOpenFromScheduleBadge}
          >
            🔔 {pendingSchedulePings.length}
          </button>
        )}
        {hasTranscript && (
          <button
            type="button"
            className="icon-btn"
            aria-label={t('clearConversation')}
            title={t('clearConversation')}
            onClick={resetConversation}
          >
            <CloseIcon />
          </button>
        )}
        <button
          type="button"
          className="icon-btn"
          aria-label={t('openSettingsLabel')}
          title={t('openSettingsLabel')}
          onClick={() => (window as any).floatingAPI?.openSettings?.()}
        >
          <SettingsIcon />
        </button>
        <button
          type="button"
          className="icon-btn"
          aria-label={t('openSkillDrafterLabel')}
          title={t('openSkillDrafterLabel')}
          onClick={() => (window as any).floatingAPI?.openSkill?.()}
        >
          <SkillIcon />
        </button>
        <button
          type="button"
          className="icon-btn"
          aria-label={t('openScheduledTasksLabel')}
          title={t('openScheduledTasksLabel')}
          onClick={() => (window as any).floatingAPI?.openScheduledTasks?.()}
        >
          ⏰
        </button>
      </div>
    </div>
  );

  // Honest, non-alarming runner surface. 'starting' blocks input (below the
  // window controls) until the model has loaded; 'failed' shows a hint toward
  // the manual runner; ready / external / disabled render nothing.
  const backendOverlay =
    backendStatus.state === 'starting' ? (
      <div
        className="no-drag"
        role="status"
        aria-live="polite"
        style={{
          position: 'fixed', left: 0, right: 0, bottom: 0, top: 56, zIndex: 40,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          padding: 24, textAlign: 'center', fontSize: 14, color: '#fff',
          background: 'rgba(16, 18, 28, 0.78)',
        }}
      >
        {t('backendStarting')}
      </div>
    ) : backendStatus.state === 'failed' ? (
      <div
        role="status"
        style={{
          position: 'fixed', left: 8, right: 8, top: 56, zIndex: 40, pointerEvents: 'none',
          padding: '8px 12px', borderRadius: 8, fontSize: 12, color: '#fff',
          background: 'rgba(120, 60, 20, 0.92)',
        }}
      >
        {t('backendFailed')}
      </div>
    ) : null;

  // Nothing until settings are read — a flash of the floating twin before the
  // setup panel appears would be worse than a blank frame.
  if (appMode === 'loading') return null;

  if (appMode === 'setup') {
    return <SetupFlow fallbackAvatar={avatar} onComplete={handleSetupComplete} />;
  }

  if (appMode === 'expanded') {
    // WR-08: an opened hypothesis / ping renders INSIDE the docked panel shell
    // (not the 360px floating-shell layout at panel size). The window geometry
    // is untouched; the green control still collapses to the floating twin.
    const dockedSurface = activeSchedulePing ? (
      <ScheduledPingSurface
        devId={DEV_ID}
        ping={activeSchedulePing}
        onClose={handleCloseSchedulePing}
        onDismissed={handleSchedulePingDismissed}
      />
    ) : activeHypothesis ? (
      <HypothesisResponseSurface
        devId={DEV_ID}
        hypothesis={activeHypothesis}
        onClose={handleCloseHypothesis}
        onSaved={handleHypothesisResolved}
        onSkipped={handleHypothesisResolved}
      />
    ) : null;
    return (
      <>
        {dockedSurface ? (
          <div className="panel-shell">
            <div className="panel-titlebar">
              <WindowControls onToggleSize={() => enterMode('minimized')} expanded />
              <span className="titlebar-row__spacer" />
              <span className="panel-titlebar__name">{t('yourAiTwin')}</span>
            </div>
            <div
              className="floating-shell hypothesis-shell no-drag"
              style={{ maxWidth: 'none', height: 'auto', flex: 1, minHeight: 0 }}
            >
              {dockedSurface}
            </div>
          </div>
        ) : (
          <ExpandedPanel
            avatarSrc={avatarSrc}
            twinState={shownState}
            stateLabel={twinStateLabel[shownState]}
            avatarOpenSrc={avatarOpenSrc}
            mouthOpen={mouthOpen}
            transcript={transcript}
            transcriptEndRef={transcriptEndRef}
            draft={draft}
            onDraftChange={setDraft}
            onSubmit={handleChatSubmit}
            isRecording={isRecording}
            onMicDown={handleMicMouseDown}
            onMicUp={handleMicMouseUp}
            banner={banner}
            pendingCount={pendingHypotheses.length}
            onOpenPending={handleOpenFromBadge}
            onMinimize={() => enterMode('minimized')}
            pingCount={pendingSchedulePings.length}
            onOpenPing={handleOpenFromScheduleBadge}
            twinMode={twinMode}
            twinConfidence={twinConfidence}
            twinTopic={twinTopic}
            displayName={displayName}
            onClearConversation={() => setTranscript([])}
            teachMode={teachMode}
            onToggleTeach={() => setTeachMode((v) => !v)}
            onEndorse={handleEndorse}
            onCorrect={handleCorrect}
            teachSessionActive={!!teachSessionId}
            onStartTeachSession={startTeachSession}
            onEndTeachSession={endTeachSession}
          />
        )}
        {backendOverlay}
        <ToastContainer position="bottom-center" theme="dark" />
        {pendingConsent && (
          <ConsentModal
            devId={DEV_ID}
            repo={pendingConsent.repo}
            sha={pendingConsent.sha}
            onAllow={handleConsentAllow}
            onNotNow={handleConsentNotNow}
          />
        )}
      </>
    );
  }

  return (
    <>
      {activeSchedulePing ? (
        <div className="floating-shell hypothesis-shell" onMouseDown={handleMouseDown}>
          <ScheduledPingSurface
            devId={DEV_ID}
            ping={activeSchedulePing}
            onClose={handleCloseSchedulePing}
            onDismissed={handleSchedulePingDismissed}
          />
        </div>
      ) : activeHypothesis ? (
        <div className="floating-shell hypothesis-shell" onMouseDown={handleMouseDown}>
          <HypothesisResponseSurface
            devId={DEV_ID}
            hypothesis={activeHypothesis}
            onClose={handleCloseHypothesis}
            onSaved={handleHypothesisResolved}
            onSkipped={handleHypothesisResolved}
          />
        </div>
      ) : captureConfig.deliveryMode === 'batched' ? (
        // D-01(c) batched mode: the queue panel replaces the resting avatar
        // shell entirely (widened window, QUEUE_SIZE) — selecting a row sets
        // activeHypothesis, which swaps to the shared response surface above
        // in place (push-down/back navigation via the `handleCloseHypothesis`
        // -> back-to-queue transition, not a second popup).
        <div className="floating-shell queue-shell no-drag" onMouseDown={handleMouseDown}>
          {renderHeader()}
          <PendingQueuePanel
            hypotheses={pendingHypotheses}
            onSelect={handleOpenFromQueue}
            offline={connState === 'offline'}
          />
        </div>
      ) : (
        <div className="floating-shell" onMouseDown={handleMouseDown}>
          {renderHeader()}

          <div className={`avatar-stage avatar-stage--${shownState}`}>
            <span className="avatar-ring avatar-ring--outer" aria-hidden="true" />
            <span className="avatar-ring avatar-ring--inner" aria-hidden="true" />
            <div
              className={`mode-badge mode-badge--${twinMode}`}
              title={twinMode === 'coding' ? t('modeCodeTitle') : t('modeChatTitle')}
            >
              {twinMode === 'coding' ? t('modeCodeLabel') : t('modeChatLabel')}
            </div>
            {twinConfidence && (
              <div
                className="confidence-badge"
                title={t('confidenceTitle').replace('{label}', twinConfidence.label).replace('{name}', displayName)}
              >
                {twinConfidence.emoji} {twinConfidence.label}
              </div>
            )}
            {twinTopic && (
              <div
                className="topic-chip"
                title={t('topicTitle')}
              >
                🧵 {twinTopic}
              </div>
            )}
            <img
              src={mouthOpen && avatarOpenSrc ? avatarOpenSrc : avatarSrc}
              className="avatar-img"
              alt={t('avatarAlt').replace('{name}', displayName)}
              title={t('avatarAlt').replace('{name}', displayName)}
            />
            {shownState === 'thinking' && <ThinkingChip />}
          </div>
          <span className="sr-only" role="status" aria-live="polite">
            {twinStateLabel[shownState]}
          </span>

          {hasTranscript && (
            <div className="transcript no-drag">
              {transcript.map((turn) => (
                <div
                  key={turn.id}
                  className={`transcript-turn transcript-turn--${turn.role}${
                    turn.error ? ' transcript-turn--error' : ''
                  }`}
                >
                  <span className="transcript-turn__role">{turn.role === 'you' ? t('roleYou') : t('roleTwin')}</span>
                  <p className="transcript-turn__text">{turn.text.slice(0, turn.revealed ?? turn.text.length)}</p>
                </div>
              ))}
              <div ref={transcriptEndRef} />
            </div>
          )}

          {banner && (
            <div className={`shell-banner shell-banner--${banner.kind}`} role="alert">
              {banner.text}
            </div>
          )}

          {/* The actions live INSIDE the form so the send button is associated
              with it. Every non-submit button here needs an explicit
              type="button" — the HTML default is "submit". */}
          <form className="chat-bar no-drag" onSubmit={handleChatSubmit}>
            <input
              name="postContent"
              className="chat-input"
              placeholder={t('askYourTwin')}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              aria-label={t('messageYourTwin')}
            />
            <div className="chat-actions">
              <button
                type="button"
                className={`icon-btn icon-btn--mic${isRecording ? ' icon-btn--recording' : ''}`}
                aria-label={t('holdToTalk')}
                aria-pressed={isRecording}
                title={t('holdToTalk')}
                onMouseDown={handleMicMouseDown}
                onMouseUp={handleMicMouseUp}
                onMouseLeave={handleMicMouseUp}
              >
                {isRecording ? <StopIcon /> : <MicIcon />}
              </button>
              <button
                type="submit"
                className="icon-btn icon-btn--send"
                aria-label={t('sendMessage')}
                title={t('sendMessage')}
                disabled={!draft.trim()}
              >
                <SendIcon />
              </button>
            </div>
          </form>
        </div>
      )}

      {backendOverlay}

      {/* Hoisted out of the resting branch so toasts are visible in every
          shell (batched queue included). */}
      <ToastContainer position="bottom-center" theme="dark" />

      {pendingConsent && (
        <ConsentModal
          devId={DEV_ID}
          repo={pendingConsent.repo}
          sha={pendingConsent.sha}
          onAllow={handleConsentAllow}
          onNotNow={handleConsentNotNow}
        />
      )}
    </>
  );
};

// App-wide i18n context (reads `language`, live-updates on avatar-updated).
const App: React.FC = () => (
  <LanguageProvider>
    <AppInner />
  </LanguageProvider>
);

export default App;

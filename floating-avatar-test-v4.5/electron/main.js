// electron/main.js
const { app, BrowserWindow, ipcMain, screen, dialog, shell } = require('electron');
const path = require('path');

const fs = require('fs'); // For saving to a file, if needed

// Branded app icon: the Tsuin 双 ("twin") mark. Used for the macOS dock (set at
// runtime below) and the Windows/Linux window icon. This copy lives under
// electron/ so it is bundled by the files glob; the packaged .dmg icon is
// electron-builder's build/icon.icns (see package.json "build.mac.icon").
const APP_ICON = path.join(__dirname, 'icon.png');

const localSettings = require('./localSettings');
const backendRunner = require('./backendRunner');
const { normalizeTranscript } = require('./normalize');
const { decodeSpoken } = require('./spoken');

// Env-driven window chrome, shared by every BrowserWindow so both the floating
// avatar and its child panels always agree. Default (macOS, TWIN_TRANSPARENT
// unset) is the frameless, transparent floating-avatar look. Force an opaque,
// framed window when running on Linux (transparency is unreliable there) or when
// TWIN_TRANSPARENT=0 is set (debug / opaque window on any platform).
function windowChrome() {
  const opaque = process.platform === 'linux' || process.env.TWIN_TRANSPARENT === '0';
  return opaque ? { frame: true, transparent: false } : { frame: false, transparent: true };
}

// Load TWIN_BACKEND_URL + TWIN_SHARED_SECRET into process.env (main process only
// — the renderer never sees them) so the app points at the AWS twin (single
// source of truth). Real environment variables always win. Sources, in order:
//   1. PACKAGED app: twin.config.json bundled via electron-builder extraResources,
//      read from process.resourcesPath (this is how a distributed .dmg on another
//      Mac knows the backend — the .env is a dev-only file and is NOT in the bundle).
//   2. DEV: floating-avatar-test-v4/twin.config.json (JSON), if present.
//   3. DEV: floating-avatar-test-v4/.env (KEY=VALUE), the original dev file.
// twin.config.json / .env are gitignored (they hold the secret).
(function loadTwinConfig() {
  const setEnv = (obj) => {
    for (const [k, v] of Object.entries(obj)) {
      if (process.env[k] === undefined && v != null) process.env[k] = String(v);
    }
  };
  const tryJson = (p) => {
    try {
      if (p && fs.existsSync(p)) { setEnv(JSON.parse(fs.readFileSync(p, 'utf8'))); return true; }
    } catch (e) { console.error('twin.config.json load failed:', e.message); }
    return false;
  };
  try {
    // 0. user overrides set at runtime (onboarding/settings), e.g. TWIN_NAME.
    //    Highest precedence after real env vars — loaded first so a name chosen
    //    during onboarding wins over the bundled/dev defaults, and survives
    //    relaunch. Written by the 'twin-set-name' handler below.
    try {
      const up = path.join(app.getPath('userData'), 'twin-user.json');
      if (fs.existsSync(up)) setEnv(JSON.parse(fs.readFileSync(up, 'utf8')));
    } catch (e) { /* userData may be unavailable pre-ready on old Electron */ }
    // 1. packaged bundle (Contents/Resources/twin.config.json)
    if (app.isPackaged && tryJson(path.join(process.resourcesPath, 'twin.config.json'))) return;
    // 2. dev twin.config.json
    if (tryJson(path.join(__dirname, '..', 'twin.config.json'))) return;
    // 3. dev .env (KEY=VALUE)
    const envPath = path.join(__dirname, '..', '.env');
    if (!fs.existsSync(envPath)) return;
    for (const line of fs.readFileSync(envPath, 'utf8').split('\n')) {
      const m = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/);
      if (!m) continue;
      let val = m[2].trim();
      if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.slice(1, -1);
      }
      if (process.env[m[1]] === undefined) process.env[m[1]] = val;
    }
  } catch (e) {
    console.error('twin config load failed:', e.message);
  }
})();

let floatingWindow;
// Single-instance-per-hash tracking for the standalone windows opened below
// (onboarding/settings/skill) — reused so clicking a launcher twice focuses
// the existing window instead of stacking duplicates.
const childWindows = {};

// Current twin answer mode, tracked for the frontend indicator. Mirrors the
// backend's schedule_intent.handle_answer_mode_switch matchers — the backend is
// the source of truth (it performs the real switch); this just keeps the badge
// in sync by watching the same phrases fly past in get-url.
let twinMode = 'conversational';
const _TO_CONV_RE = /\b(let'?s|lets|can we|i (?:want|wanna))\b.{0,30}?\b(just\s+(?:chat|talk)|chat|talk\s+normally|have a (?:normal )?(?:chat|conversation))\b|\b(conversational|chat|normal|casual)\s+mode\b|\b(stop|exit|leave|quit|out of|done with)\b.{0,20}?\b(coding|code|project)\b.{0,12}?\bmode\b|\btalk about something else\b|\bchange (the )?(subject|topic)\b/i;
const _TO_CODE_RE = /\b(let'?s|lets|i (?:want|wanna|would like|'?d like)|can we|shall we|let me|time to|switch to|go into)\b.{0,40}?\b(talk|chat|ask|discuss|dive|get into|go over|look at|review)\b.{0,30}?\b(code|coding|codebase|the project|the repo|repository|implementation|technical)\b|\b(coding|code|project|technical)\s+mode\b|\bswitch to (coding|code|project|technical)\b/i;
function updateTwinMode(text) {
  const t = String(text || '');
  if (_TO_CONV_RE.test(t)) twinMode = 'conversational';
  else if (_TO_CODE_RE.test(t)) twinMode = 'coding';
  return twinMode;
}
ipcMain.handle('twin-mode', () => twinMode);

// Confidence of the twin's last grounded answer, for the UI badge (mirrors the
// Discord bot's 🟢/🟡/🔴/— badge). Set from the [[CONF|emoji|label]] marker the
// backend prepends; null for greeting/ack short-circuits (no grounded answer).
let twinConfidence = null;
ipcMain.handle('twin-confidence', () => twinConfidence);

// Current conversation topic (the subject the twin is tracking), for a small UI
// chip so the user can SEE what "it"/"the model" will resolve to. Set from the
// [[TOPIC|subject]] marker the backend prepends; null when no topic is tracked
// yet (fresh conversation / after a flush).
let twinTopic = null;
ipcMain.handle('twin-topic', () => twinTopic);

// Curated project/work overview ("what the twin talks about"), stored server-side
// for the configured twin. Editable from the Settings panel.
ipcMain.handle('twin-get-overview', async () => {
  try {
    const r = await fetch(`${getTwinBackendUrl()}/twin/overview`, { method: 'GET', headers: twinHeaders({}) });
    const j = await r.json();
    return (j && j.overview) || '';
  } catch (e) { console.error('twin-get-overview failed:', e.message); return ''; }
});
ipcMain.handle('twin-set-overview', async (event, overview) => {
  try {
    const r = await fetch(`${getTwinBackendUrl()}/twin/overview`, {
      method: 'POST',
      headers: twinHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ overview: String(overview || '') }),
    });
    return await r.json();
  } catch (e) { console.error('twin-set-overview failed:', e.message); return { error: true }; }
});

function createFloatingWindow() {
  floatingWindow = new BrowserWindow({
    width: 360,
    height: 430,
    ...windowChrome(),
    alwaysOnTop: true,
    backgroundColor: '#0f172a',
    resizable: true,
    icon: APP_ICON, // Windows/Linux window + taskbar icon (macOS uses app.dock)
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
    },
  });

  if (process.env.VITE_DEV_SERVER_URL) {
    floatingWindow.loadURL(process.env.VITE_DEV_SERVER_URL);
    // DevTools is opt-in (TWIN_DEVTOOLS=1), default off — a normal `npm run dev`
    // launch stays clean instead of popping DevTools open for every user.
    if (process.env.TWIN_DEVTOOLS === '1') {
      floatingWindow.webContents.openDevTools();
    }
  } else {
    floatingWindow.loadFile(path.join(__dirname, '../dist/index.html'));
  }
  // Title bar shows the TWIN's name (configurable via onboarding), not the
  // human's — the twin has its own identity. setTitle after load wins over
  // the page's <title>.
  floatingWindow.webContents.on('did-finish-load', () => {
    floatingWindow.setTitle(`${twinName()} — AI Twin`);
  });
}

// Human-facing developer name for the UI (TWIN_DEV_DISPLAY_NAME from
// twin.config.json / .env); the internal dev_id stays 'demo-dev'.
function twinDisplayName() {
  return process.env.TWIN_DEV_DISPLAY_NAME || 'demo-dev';
}
ipcMain.handle('twin-display-name', () => twinDisplayName());

// The twin's own name shown in the title bar (e.g. "Tsuin"). Configurable during
// onboarding (persisted to userData/twin-user.json); defaults to 'Tsuin'.
function twinName() {
  return process.env.TWIN_NAME || 'Tsuin';
}
ipcMain.handle('twin-name', () => twinName());

// Merge one key into userData/twin-user.json (loaded back into process.env at
// startup, so it survives relaunch). Empty value removes the key. Best-effort.
function persistTwinUserVar(key, value) {
  try {
    const up = path.join(app.getPath('userData'), 'twin-user.json');
    let obj = {};
    try { if (fs.existsSync(up)) obj = JSON.parse(fs.readFileSync(up, 'utf8')); } catch (e) { /* start fresh */ }
    if (typeof value === 'string' && value) obj[key] = value; else delete obj[key];
    fs.writeFileSync(up, JSON.stringify(obj, null, 2));
  } catch (err) {
    console.error(`persist ${key} failed:`, err.message);
  }
}

// Bridge for a MANUALLY-run backend: it cannot inherit our env, so write the
// developer display name to <data_dir>/twin.names.json, which
// tsuin_server2/capture/config.py reads (env wins) on its next restart. The data
// dir is TWIN_DATA_DIR, else <backendDir's parent>/data (the backend's default
// <repo_root>/data). Best-effort; no-op when no data dir is resolvable.
function writeManualBackendConfig(displayName) {
  try {
    let dataDir = process.env.TWIN_DATA_DIR || '';
    if (!dataDir) {
      const target = backendRunner.resolveTarget(localSettings.read(), process.env);
      if (target && target.backendDir) dataDir = path.join(path.dirname(target.backendDir), 'data');
    }
    if (!dataDir) return;
    const file = path.join(dataDir, 'twin.names.json');
    let obj = {};
    try { if (fs.existsSync(file)) obj = JSON.parse(fs.readFileSync(file, 'utf8')) || {}; } catch (e) { obj = {}; }
    if (typeof obj !== 'object' || Array.isArray(obj)) obj = {};
    if (displayName) obj.TWIN_DEV_DISPLAY_NAME = displayName; else delete obj.TWIN_DEV_DISPLAY_NAME;
    fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(file, JSON.stringify(obj, null, 2));
  } catch (err) {
    console.error('twin.names.json write failed:', err.message);
  }
}

// Mirror the developer display name everywhere it is read from. The managed
// backend inherits TWIN_DEV_DISPLAY_NAME via backendRunner.buildChildEnv's
// `{ ...baseEnv }` on its next (re)start. Does NOT write the localSettings
// userName key (callers own that).
function mirrorDisplayName(name) {
  const n = String(name || '').trim();
  if (n) process.env.TWIN_DEV_DISPLAY_NAME = n; else delete process.env.TWIN_DEV_DISPLAY_NAME;
  persistTwinUserVar('TWIN_DEV_DISPLAY_NAME', n);
  writeManualBackendConfig(n);
}

ipcMain.handle('twin-set-name', (_e, name) => {
  const n = String(name || '').trim() || 'Tsuin';
  process.env.TWIN_NAME = n;
  persistTwinUserVar('TWIN_NAME', n);
  if (floatingWindow && !floatingWindow.isDestroyed()) {
    floatingWindow.setTitle(`${n} — AI Twin`);
  }
  return { ok: true, name: n };
});

// Developer (human) display name: sibling of twin-set-name. Persists the
// userName localSettings key, then mirrors to env + twin-user.json + manual bridge.
ipcMain.handle('twin-set-display-name', (_e, name) => {
  const n = String(name || '').trim();
  if (n && !localSettings.isValidUserName(n)) return { ok: false, error: 'invalid name' };
  const w = localSettings.write({ userName: n });
  if (!w.ok) return { ok: false, error: w.error };
  mirrorDisplayName(n);
  return { ok: true, name: n || twinDisplayName() };
});

ipcMain.handle('get-url', async (event, data) =>
{
  console.log(data)
  updateTwinMode(data);   // keep the frontend mode badge in sync
  twinConfidence = null;  // reset; set below from the backend confidence marker
  twinTopic = null;       // reset; set below from the backend topic marker
  // Client-side greeting short-circuit (mirrors twin.harness): a bare greeting
  // should get a friendly in-persona hello, not a footprint/commit dump.
  //
  // IMPORTANT: this also catches an EMPTY/unintelligible transcript. Voice input
  // of a short utterance like "hello" often comes back empty from Whisper (too
  // little audio), and an empty message sent to /complete makes the twin recite
  // a generic capability summary — exactly the "says features on hello" bug.
  // Treating empty-or-greeting as a greeting fixes both the typed and spoken
  // cases. Still synthesized below, so it's spoken in the cloned voice.
  // Normalize: drop punctuation/digits (so "Hello S2." -> "hello d"), collapse
  // whitespace. Match greetings by PREFIX/PATTERN, not exact equality, so
  // addressing the twin by name ("hello S2", "hey shibasuke") and conversational
  // openers ("how are you", "how do you do", "what's up") all count — and
  // Whisper's variations don't break it.
  const _raw = String(data || '').trim();
  const _g = _raw
    .toLowerCase().replace(/[^a-z\s]/g, ' ').replace(/\s+/g, ' ').trim();
  // Only a GENUINELY empty/unintelligible transcript is the empty case — NOT a
  // non-empty message that merely has no Latin letters. The old test `_g === ''`
  // ran AFTER stripping every non-[a-z] char, so any purely non-Latin message
  // (Korean/Japanese/Chinese) normalized to '' and was treated as a greeting:
  // a CJK user's every message got a canned English greeting and never reached
  // the twin. Keying the empty case off `_raw` (the pre-strip text) lets non-
  // Latin text fall through to the backend, which greets/answers it correctly
  // (its own greeting check keeps non-Latin letters via Python str.isalpha()).
  const _isGreeting =
    _raw === '' ||
    /^(hi|hello|hey|yo|sup|hiya|howdy|greetings|good (morning|afternoon|evening))\b/.test(_g) ||
    /(how (are|r) (you|ya|u)|how do you do|how s it going|hows it going|how is it going|what s up|whats up|nice to meet|good to see)/.test(_g);
  // Testing escape hatch (TWIN_DISABLE_SHORTCIRCUITS=1): skip the client-side
  // greeting/ack short-circuits so every message reaches the backend/model.
  // Mirrors the backend's harness flag. For diagnostics only.
  const _scOff = /^(1|true|on|yes)$/i.test(String(process.env.TWIN_DISABLE_SHORTCIRCUITS || '').trim());

  let spokenText;
  if (!_scOff && _isGreeting) {
    const nm = twinDisplayName();
    // Vary the greeting so repeated hellos don't get an identical canned reply.
    const _replies = [
      `Hey! I'm ${nm}'s twin. Ask me anything about ${nm}'s work and projects.`,
      `Hi there — ${nm}'s twin here. What would you like to know about ${nm}'s work?`,
      `Hello! Good to see you. I can walk you through ${nm}'s projects and experiments — wherever you'd like to start.`,
      `Hey, how's it going? I'm ${nm}'s twin. Ask me anything about what ${nm} has been building.`,
      `Hi! Ask me about what ${nm}'s been building — projects, experiments, decisions, whatever you like.`,
      `Doing well, thanks for asking! I'm ${nm}'s twin — what would you like to hear about?`,
      `Hello! I'm ${nm}'s AI twin. What would you like to know about ${nm}'s work?`,
    ];
    spokenText = _replies[Math.floor(Math.random() * _replies.length)];
    console.log('[get-url] greeting short-circuit');
  } else if (!_scOff && /^(great|cool|nice|ok|okay|thanks|thank you|thank you very much|thx|ty|got it|gotcha|awesome|perfect|sounds good|makes sense|good job|well done|amazing|wow|interesting|alright|right on|fair enough|understood)\b/.test(_g)) {
    // Acknowledgement / small-talk short-circuit: a "great"/"thanks"/"cool" is
    // not a question about the developer's work — reply naturally instead of
    // letting an empty-intent turn pull a footprint recitation from the model.
    const nm = twinDisplayName();
    const _acks = [
      `Glad that helps! Ask me anything else about ${nm}'s work.`,
      `Anytime — what else would you like to know?`,
      `Sure thing. Happy to dig into more of ${nm}'s projects if you like.`,
      `Cheers! Anything else about ${nm}'s work?`,
      `You got it. What else can I tell you about ${nm}'s work?`,
    ];
    spokenText = _acks[Math.floor(Math.random() * _acks.length)];
    console.log('[get-url] acknowledgement short-circuit');
  } else {
    const body = {
    msg: data,
    };

    // Cap the LLM generation so a hung /complete (or a backend restart
    // mid-request) can't freeze the renderer's "thinking" state forever.
    const COMPLETE_TIMEOUT_MS = 90000;
    // Forward the UI language so the backend can localize the greeting /
    // pre-school short-circuit. Fail open to 'en' on any read problem.
    let _uiLang = 'en';
    try {
      const _ls = localSettings.read();
      if (_ls && typeof _ls.language === 'string' && _ls.language) _uiLang = _ls.language;
    } catch (_e) { /* fail open to en */ }
    const response = await fetch(`${getTwinBackendUrl()}/complete`,
        {
            method: 'POST',
            headers: twinHeaders({ 'Content-Type': 'application/json', 'X-Twin-Lang': _uiLang }),
            body: JSON.stringify(body),
            signal: AbortSignal.timeout(COMPLETE_TIMEOUT_MS),
        });

    const res_text1 = await response.text()
    console.log(res_text1)

    let _decoded = decodeSpoken(res_text1);
    // Extract + strip the leading machine markers ([[TOPIC|…]] and/or
    // [[CONF|…]], either order) so they are never spoken/displayed.
    const _reTopic = /^\[\[TOPIC\|([^\]]*)\]\]/;
    const _reConf = /^\[\[CONF\|([^|]*)\|([^\]]*)\]\]/;
    for (let _i = 0; _i < 3; _i++) {
      let _m;
      if ((_m = _decoded.match(_reTopic))) {
        twinTopic = _m[1] ? _m[1].trim() : null;
        _decoded = _decoded.slice(_m[0].length).trim();
      } else if ((_m = _decoded.match(_reConf))) {
        twinConfidence = { emoji: _m[1], label: _m[2] };
        _decoded = _decoded.slice(_m[0].length).trim();
      } else break;
    }
    spokenText = _decoded;
  }

  // Voice off-switch: only an EXPLICIT ttsEnabled === false mutes (unset = on).
  // Return the same text-only shape the /synthesize timeout path returns, and
  // skip the synthesis call entirely (no TTS latency). A read failure falls
  // through to synthesis (fail-open).
  try {
    const _ls = localSettings.read();
    if (_ls && _ls.ttsEnabled === false) {
      console.log('[get-url] tts disabled — text only');
      return JSON.stringify({ text: spokenText });
    }
  } catch (_e) { /* fail open: synthesize */ }

  const body2 = {
  msg: spokenText,
  };

  // Hold the reply text until the voice is ready — but BOUND the wait with an
  // adaptive timeout so a slow/hung/failed /synthesize (cold model load, a
  // backend restart mid-request, or KittenTTS choking on Japanese) degrades to
  // text-only instead of freezing the turn. The estimate scales with the reply
  // length actually sent to TTS; the base buffer covers a cold model load
  // (KittenTTS first-use ~10s).
  const _synthLen = String(spokenText || '').length;
  const SYNTH_TIMEOUT_MS = Math.min(45000, Math.max(12000, 12000 + _synthLen * 15));
  let res_text2;
  try {
    const response2 = await fetch(`${getTwinBackendUrl()}/synthesize/`,
      {
          method: 'POST',
          headers: twinHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(body2),
          signal: AbortSignal.timeout(SYNTH_TIMEOUT_MS),
      });
    res_text2 = await response2.text()
  } catch (err) {
    // Voice failed/timed out — return the text only (no audio); the renderer
    // shows the reply and clears "thinking" (parseReply tolerates no audio_str).
    console.log('[get-url] synth skipped:', err && err.name, SYNTH_TIMEOUT_MS);
    return JSON.stringify({ text: spokenText });
  }
  //console.log(res_text2)
  console.log("res_text2")

  // Attach the spoken text so the renderer can show a transcript. Additive and
  // best-effort: the original { audio_str } body is otherwise passed through
  // untouched, and a non-JSON body is returned verbatim exactly as before.
  try {
    const _payload = JSON.parse(res_text2);
    if (_payload && typeof _payload === 'object' && !Array.isArray(_payload)) {
      _payload.text = spokenText;
      res_text2 = JSON.stringify(_payload);
    }
  } catch (e) { /* not JSON — leave as-is */ }

  // const data2 = await response2.json();
  // let audio = new Audio("data:audio/ogg;base64, " + data2.audio_str);
	// audio.play();

return res_text2;

});
// {
//   const response = await fetch("http://localhost:8000",
//     {
//         headers: {
//             Authorization: "token {Personal_Access_Token}",
//         },
//     }
// );
//
// const res_text = await response.text()
//
//   return res_text;
//
// });

// Whisper language tokens: the 11 supported ISO codes + 'auto' (autodetect).
// Single source for the per-request X-STT-Language header and the stored
// sttLanguage guard/normalizer ('follow' is stored-only, never sent).
const STT_LANG_CODES = ['auto', 'en', 'zh', 'ms', 'ja', 'ko', 'es', 'fr', 'de', 'pt', 'it', 'ru'];

ipcMain.handle('transcribe-voice', async (event, arrayBuffer, mime_type, lang) =>
{
  // console.log(data)
  // console.log("*****")
  // console.log(arrayBuffer)
  // console.log("*****")

  const buffer = Buffer.from(arrayBuffer);

  fs.writeFile('received_blob2.wav', buffer, (err) => {
      if (err) console.error('Failed to save blob:', err);
      else console.log('Blob saved successfully!');
  });

  //const blob = new Blob(buffer, { type: mime_type });
  const blob = buffer.toString('base64')

    // console.log("*****")
    // console.log(blob)
    // console.log("*****")

      // Per-request STT language: forward ONLY an allowlisted short code (never
      // the user name or any PII). Nothing sent => backend falls back to env/default.
      const sttHeaders = twinHeaders({ 'Content-Type': mime_type });
      if (typeof lang === 'string' && STT_LANG_CODES.includes(lang)) sttHeaders['X-STT-Language'] = lang;

      const response2 = await fetch(`${getTwinBackendUrl()}/transcribe`,
      {
          method: 'POST',
          headers: sttHeaders,
          body: blob,
      });

      if (!response2.ok) {
         // printTextArea("msg-input", `HTTP error! status: ${response.status}`);
         //       throw new Error(`HTTP error! status: ${response.status}`);
         console.log(`HTTP error! status: ${response2.status}`)
         return `HTTP error! status: ${response2.status}`
      }
      else {
        const data = await response2.json();
             text_str = data.text;
        console.log(`text_str: ${text_str}`)

        return normalizeTranscript(text_str);
      }



});

ipcMain.on('floating:drag', (event, { deltaX, deltaY }) => {
  if (!floatingWindow || floatingWindow.isDestroyed()) return;
  const [x, y] = floatingWindow.getPosition();
  floatingWindow.setPosition(Math.round(x + deltaX), Math.round(y + deltaY));
});

// --- AI Twin capture loop relays (Phase 1, D-17) ---------------------------
// Backend URL / shared secret are ALWAYS read from process.env — never a
// hardcoded literal (D-17). Default matches tsuin_server2's own default so a
// bare `npm run dev` "just works" against a local backend.
function getTwinBackendUrl() {
  return process.env.TWIN_BACKEND_URL || 'http://127.0.0.1:8000';
}

// Merge the shared-secret header onto a request's headers when TWIN_SHARED_SECRET
// is set (required by the AWS backend's /complete, /synthesize, /transcribe gates;
// harmless against an unsecured local backend). Used by the legacy relays below.
function twinHeaders(extra = {}) {
  const headers = Object.assign({}, extra);
  if (process.env.TWIN_SHARED_SECRET) {
    headers['X-Twin-Secret'] = process.env.TWIN_SHARED_SECRET;
  }
  return headers;
}

async function twinFetch(routePath, options = {}) {
  const url = `${getTwinBackendUrl()}${routePath}`;
  const headers = Object.assign({ 'Content-Type': 'application/json' }, options.headers || {});
  if (process.env.TWIN_SHARED_SECRET) {
    headers['X-Twin-Secret'] = process.env.TWIN_SHARED_SECRET;
  }
  try {
    const response = await fetch(url, { ...options, headers });
    let data = {};
    try {
      data = await response.json();
    } catch (parseErr) {
      data = {};
    }
    if (!response.ok) {
      return { error: true, status: response.status, detail: data.detail || data };
    }
    return data;
  } catch (err) {
    return { error: true, message: err.message };
  }
}

// --- Standalone-window routing (01-05, CAP-02/CAP-05, D-00/D-01/D-06) -----
// Onboarding (480x640), Settings (400x520), and the SOP->skill drafter
// (480x560) are each delivered as their own Electron window rather than
// squeezed into the 360px floating shell (UI-SPEC "Surfaces & Window/Motion
// Contract"). All three share the same preload.js contextBridge — no
// nodeIntegration, no raw ipcRenderer exposure (threat T-05-02).
function createChildWindow(hash, width, height) {
  const existing = childWindows[hash];
  if (existing && !existing.isDestroyed()) {
    existing.focus();
    return existing;
  }

  // Clamp the requested size to the display's work area so a panel never opens
  // taller/wider than the screen (a caller can pass a very large height to mean
  // "fill the screen" — see open-settings). Leave a small margin.
  const wa = screen.getPrimaryDisplay().workArea;
  const w = Math.min(width, wa.width - 40);
  const h = Math.min(height, wa.height - 40);
  const win = new BrowserWindow({
    width: w,
    height: h,
    // Center horizontally; sit near the top of the work area so a tall panel
    // stays fully on-screen.
    x: Math.round(wa.x + (wa.width - w) / 2),
    y: Math.round(wa.y + 20),
    ...windowChrome(),
    resizable: true,
    maximizable: true,
    // The floating avatar window is alwaysOnTop ('floating' level), so a normal
    // child window opens BEHIND it. Float child panels above the avatar so they
    // appear in front when launched (they're invoked from it).
    alwaysOnTop: true,
    backgroundColor: '#0f172a',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
    },
  });
  // 'modal-panel' sits above the avatar's 'floating' level (macOS window levels).
  win.setAlwaysOnTop(true, 'modal-panel');
  win.focus();

  if (process.env.VITE_DEV_SERVER_URL) {
    win.loadURL(`${process.env.VITE_DEV_SERVER_URL}#${hash}`);
  } else {
    win.loadFile(path.join(__dirname, '../dist/index.html'), { hash });
  }

  win.on('closed', () => {
    if (childWindows[hash] === win) delete childWindows[hash];
  });

  childWindows[hash] = win;
  return win;
}

ipcMain.handle('open-onboarding', async () => {
  // "Redo onboarding" re-enters the questionnaire from the start, keeping prior
  // answers (they pre-fill). The first-run auto-open calls createChildWindow
  // directly and does NOT hit this handler, so a fresh run is not reset.
  try { await twinFetch('/questionnaire/reset', { method: 'POST', body: JSON.stringify({ dev_id: 'demo-dev' }) }); } catch (_) { /* best-effort */ }
  createChildWindow('/onboarding', 480, 640);
  return { status: 'ok' };
});

// Start/continue the questionnaire WITHOUT resetting (vs open-onboarding, which
// resets). Used by setup step 8 ("Start now") and the Settings launch button.
ipcMain.handle('launch-questionnaire', async () => {
  createChildWindow('/onboarding', 480, 640);
  return { status: 'ok' };
});

ipcMain.handle('open-settings', async () => {
  // Fill the available screen height (clamped in createChildWindow) so the
  // control panel has room for more settings; a bit wider than before too.
  createChildWindow('/settings', 460, 100000);
  return { status: 'ok' };
});

ipcMain.handle('open-skill', async () => {
  createChildWindow('/skill', 480, 560);
  return { status: 'ok' };
});

ipcMain.handle('open-scheduled-tasks', async () => {
  createChildWindow('/scheduled-tasks', 440, 560);
  return { status: 'ok' };
});

// Discord bot status panel (standalone child window).
ipcMain.handle('open-discord-status', async () => {
  createChildWindow('/discord-status', 440, 520);
  return { status: 'ok' };
});

// Merges local config with the backend's live runtime status. The token is
// NEVER returned — only a boolean `tokenSaved`.
ipcMain.handle('get-discord-status', async () => {
  const s = localSettings.read();
  const config = {
    tokenSaved: !isPlaceholder(s.discordBotToken),
    enabled: s.discordBotEnabled === true,
    ownerSet: !!(s.discordOwnerId && String(s.discordOwnerId).trim()),
  };
  let bots = {};
  try {
    const r = await twinFetch('/config/discord-status', { method: 'GET' });
    if (r && typeof r === 'object' && r.bots && typeof r.bots === 'object') bots = r.bots;
  } catch (_) { /* backend down / route missing -> empty */ }
  return { config, bots, running: backendRunner.isRunning() };
});

// --- Onboarding questionnaire (CAP-02) + SOP->skill draft/save (CAP-05) ---
ipcMain.handle('get-next-question', async (event, devId) =>
  twinFetch(`/questionnaire/next?dev_id=${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('submit-questionnaire-answer', async (event, payload) =>
  twinFetch('/questionnaire/answer', { method: 'POST', body: JSON.stringify(payload) })
);

ipcMain.handle('goto-questionnaire-dimension', async (event, payload) =>
  twinFetch('/questionnaire/goto', { method: 'POST', body: JSON.stringify(payload) })
);

ipcMain.handle('draft-skill', async (event, payload) =>
  twinFetch('/skills/draft', { method: 'POST', body: JSON.stringify(payload) })
);

ipcMain.handle('save-skill', async (event, payload) =>
  twinFetch('/skills/save', { method: 'POST', body: JSON.stringify(payload) })
);

// Per-repo consent list + Revoke & Delete (D-13) — required by SettingsPanel's
// ConsentSettingsList (Task 2's own must_haves) but not among the plan's
// seven explicitly-named channels; added here alongside them (Rule 2 - the
// consent list is a hard requirement of this plan's must_haves, not scope
// creep) rather than as a later patch.
ipcMain.handle('list-consents', async (event, devId) =>
  twinFetch(`/consent/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('revoke-consent', async (event, payload) =>
  twinFetch('/consent', { method: 'DELETE', body: JSON.stringify(payload) })
);

ipcMain.handle('get-pending-hypotheses', async (event, devId) =>
  twinFetch(`/events/pending/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('submit-feedback', async (event, payload) =>
  twinFetch('/feedback', { method: 'POST', body: JSON.stringify(payload) })
);

// Desktop-chat Teach mode: a corrected twin reply becomes a conversation-feedback
// training row; a thumbs-up is an isolated KV signal (no training row).
ipcMain.handle('submit-conversation-feedback', async (event, payload) =>
  twinFetch('/feedback/conversation', { method: 'POST', body: JSON.stringify(payload) })
);

// "/train" command (Phase 3): fire-and-forget manual training trigger. The
// backend kicks off the on-device SFT->DPO run (dispatch -> poll -> sync-back
// + live-activate) as a background task and returns {status:"started"} — same
// endpoint/auth (X-Twin-Secret via twinFetch) the Discord "/train" uses.
ipcMain.handle('dispatch-training', async (event, devId) =>
  twinFetch('/training/train', { method: 'POST', body: JSON.stringify({ dev_id: devId }) })
);

// Inline chat row-review commands (/list-rs /show-rs /prune-rs /unprune-rs):
// POST /training/row-review -> capture.row_review. Returns {text}; display-only.
ipcMain.handle('row-review-command', async (event, payload) =>
  twinFetch('/training/row-review', { method: 'POST', body: JSON.stringify(payload) })
);

// D-21/CL-04: the serving ledger (Settings "Serving version" section, 07-07)
// -- same route the Discord `/serving` owner command reads, so the bot and
// the UI can never disagree about what is serving.
ipcMain.handle('get-serving-version', async (event, devId) =>
  twinFetch(`/training/serving/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('skip-hypothesis', async (event, payload) =>
  twinFetch('/feedback/skip', { method: 'POST', body: JSON.stringify(payload) })
);

ipcMain.handle('submit-consent', async (event, payload) =>
  twinFetch('/consent', { method: 'POST', body: JSON.stringify(payload) })
);

ipcMain.handle('get-pending-consents', async (event, devId) =>
  twinFetch(`/consent/pending/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('get-capture-config', async (event, devId) =>
  twinFetch(`/config/${encodeURIComponent(devId)}`, { method: 'GET' })
);

// --- Scheduled tasks / cron pings (Phase 4, CRON-05/06/07) -----------------
// Three-layer relay identical to every other channel above: preload.js
// invoke wrapper -> ipcMain.handle here -> twinFetch(route) (shared-secret
// header). Route strings confirmed against 04-05's live
// routers/schedules.py and routers/notifications.py (not the UI-SPEC's
// draft dismiss shape, which used a single {id} — the real router is
// `POST /notifications/{dev_id}/{nid}/dismiss`).
ipcMain.handle('get-pending-schedule-pings', async (event, devId) =>
  twinFetch(`/notifications/pending/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('dismiss-schedule-ping', async (event, payload) =>
  twinFetch(
    `/notifications/${encodeURIComponent(payload.dev_id)}/${encodeURIComponent(payload.id)}/dismiss`,
    { method: 'POST' }
  )
);

ipcMain.handle('list-scheduled-tasks', async (event, devId) =>
  twinFetch(`/schedules/${encodeURIComponent(devId)}`, { method: 'GET' })
);

ipcMain.handle('set-scheduled-task-enabled', async (event, payload) =>
  twinFetch(
    `/schedules/${encodeURIComponent(payload.dev_id)}/${encodeURIComponent(payload.job_id)}`,
    { method: 'PATCH', body: JSON.stringify({ enabled: payload.enabled }) }
  )
);

ipcMain.handle('delete-scheduled-task', async (event, payload) =>
  twinFetch(
    `/schedules/${encodeURIComponent(payload.dev_id)}/${encodeURIComponent(payload.job_id)}`,
    { method: 'DELETE' }
  )
);

ipcMain.handle('set-capture-config', async (event, config) =>
  twinFetch('/config', { method: 'POST', body: JSON.stringify(config) })
);

ipcMain.handle('resize-window', async (event, width, height) => {
  if (!floatingWindow || floatingWindow.isDestroyed()) {
    return { error: true, message: 'floating window not available' };
  }
  // Preserve top-left x,y — only width/height change (UI-SPEC 180ms resize
  // contract; the widget must never jump across the screen on resize).
  const [x, y] = floatingWindow.getPosition();
  floatingWindow.setBounds({ x, y, width, height });
  return { status: 'ok', width, height };
});

// --- Setup flow: local settings, window modes, displays, avatar ----

// A half-filled field must not count as a key: obvious placeholder shapes are
// "not configured" (same guard v5 applies to its keys).
function isPlaceholder(value) {
  const v = typeof value === 'string' ? value.trim() : '';
  if (!v) return true;
  if (v.startsWith('<') || v.startsWith('${')) return true;
  return /^(your[-_ ]?|xxx|todo|changeme|placeholder)/i.test(v);
}

// The Mistral key reaches the backend ONLY through the per-child env that
// backendRunner builds when this app spawns serve_local.py. It is never put in
// global process.env, never sent to the renderer, and never logged (WR-02/IN-03).
// For a backend this app does not start, set MISTRAL_API_KEY in that backend's .env.

// Settings as the renderer sees them: the Mistral key is write-only. The
// renderer can learn THAT a key is saved, never WHAT it is.
function publicSettings(s) {
  // The Discord bot token is write-only too: only a boolean leaves the main process.
  const { mistralApiKey, discordBotToken, ...rest } = s;
  return { ...rest, mistralApiKeySet: !isPlaceholder(mistralApiKey), discordBotTokenSet: !isPlaceholder(discordBotToken) };
}

ipcMain.handle('get-local-settings', async () => publicSettings(localSettings.read()));

// CR-01: the renderer may only write these keys. avatarPath / avatarOpenPath
// are deliberately NOT here — only the main-process save-avatar handlers write
// them (with a derived `avatar.<ext>` name), so a renderer can never point the
// avatar reader at twin-settings.json or any other file.
const ALLOWED_SETTING_KEYS = new Set([
  'setupComplete', 'language', 'displayId', 'dockSide',
  'mistralApiKey', 'mistralVoiceId',
  // ttsVoice: a plain macOS `say` voice name. Not a path / not code-exec; it only
  // reaches the backend as the `say -v <voice>` list arg (shell:false). Still
  // charset-guarded below.
  'ttsVoice',
  // ttsSayVoiceJa: plain macOS `say` JAPANESE voice name (e.g. Otoya). Not a path /
  // not code-exec; it only reaches the backend as the TWIN_SAY_VOICE_JA env var and
  // the `say -v <voice>` list arg (shell:false). Charset-guarded below.
  'ttsSayVoiceJa',
  // ttsEngine: short enum (auto|say|kitten) — not a path / not code-exec; it only
  // reaches the backend as the TWIN_TTS_ENGINE env var. Enum-guarded below.
  'ttsEngine',
  // ttsKittenVoice: strict `expr-voice-N-m|f` id — reaches the backend only as the
  // TWIN_KITTEN_VOICE env var. Regex-guarded below.
  'ttsKittenVoice',
  // sttLanguage: short enum (follow|auto|<iso>) — not a path / not code-exec; the
  // resolved code reaches the backend per request as X-STT-Language (and, for an
  // explicit code, as the TWIN_STT_LANGUAGE launch fallback). Enum-guarded below.
  'sttLanguage',
  // grpoTraining: boolean — selects the GRPO training recipe for /train. It only
  // reaches the backend as the TWIN_RL_ALGO env var (+ fixed knobs). Bool-guarded below.
  'grpoTraining',
  // lipSync: boolean — renderer-only avatar mouth-flap toggle (default ON). Bool-guarded below.
  'lipSync',
  // repoObservation: boolean — renderer-writable, default OFF; gates the repo consent/observe flow. Bool-guarded below.
  'repoObservation',
  // ttsEnabled: boolean — renderer-writable, default ON; gates the /synthesize call in get-url. Bool-guarded below.
  'ttsEnabled',
  // trainingRecipe: enum (standard|grpo|null) — selects the RL-tail recipe for /train;
  // reaches the backend only as TWIN_RL_ALGO (+ fixed knobs). Enum-guarded below.
  'trainingRecipe',
  // Discord bot: token is a SECRET (write-only, stripped in publicSettings); owner is
  // a numeric Discord user id; enabled is a boolean. They reach the backend only as
  // TWIN_DISCORD_TOKEN_/OWNER_DEMO_DEV on the per-child env (backendRunner).
  'discordBotToken', 'discordOwnerId', 'discordBotEnabled',
  'backendPort', 'managedBackend',
  // userName: developer display name (<= 64 chars, charset-guarded by isValidUserName);
  // mirrored to TWIN_DEV_DISPLAY_NAME after a successful write.
  'userName',
  // voxtralEnabled: boolean opt-in; reaches the backend only indirectly as the forced
  // TWIN_TTS_ENGINE in backendRunner. gender: short enum ('' | 'male' | 'female') used
  // only for the frontend default-voice seed; never reaches the backend as code/path.
  'voxtralEnabled', 'gender',
  // questionnaireDeclined: renderer-writable boolean, default falsy (not declined);
  // records the developer's "No thanks" opt-out at setup step 8 and suppresses the
  // recurring questionnaire auto-open. Never reaches the backend.
  'questionnaireDeclined',
]);
// WR-01: backendPython / backendDir are deliberately NOT here. They decide which
// program this app executes, so only the native pickers below (which a renderer
// cannot forge) may set them.

// WR-01: main-process-only setters for the interpreter / backend folder. The
// value comes ONLY from the native dialog result, never from the renderer.
async function pickBackendPath(key, properties) {
  try {
    const res = await dialog.showOpenDialog({ properties });
    if (res.canceled || !res.filePaths || !res.filePaths[0]) return { ok: false };
    const chosen = res.filePaths[0];
    const w = localSettings.write({ [key]: chosen });
    return w.ok ? { ok: true, path: chosen } : { ok: false };
  } catch (err) {
    console.error('[settings] backend picker failed:', err.message);
    return { ok: false };
  }
}
ipcMain.handle('pick-backend-python', () => pickBackendPath('backendPython', ['openFile']));
ipcMain.handle('pick-backend-dir', () => pickBackendPath('backendDir', ['openDirectory']));
// Repo-observation watch folder: main-written only (WR-01), forwarded to a managed
// backend as TWIN_WATCH_DIR. Deliberately NOT in ALLOWED_SETTING_KEYS.
ipcMain.handle('pick-watch-dir', () => pickBackendPath('watchDir', ['openDirectory']));

// Per-key type guard: a value of the wrong type is dropped, never persisted.
const SETTING_TYPE_GUARDS = {
  backendPort: (v) => (typeof v === 'number' && Number.isInteger(v)) || (typeof v === 'string' && /^\d+$/.test(v)),
  managedBackend: (v) => typeof v === 'boolean',
  setupComplete: (v) => typeof v === 'boolean',
  language: (v) => typeof v === 'string',
  displayId: (v) => typeof v === 'string' || typeof v === 'number' || v === null,
  dockSide: (v) => typeof v === 'string',
  mistralVoiceId: (v) => typeof v === 'string' || v === null,
  mistralApiKey: (v) => typeof v === 'string' || v === null,
  discordBotToken: (v) => typeof v === 'string' || v === null,
  discordOwnerId: (v) => v === null || (typeof v === 'string' && /^[0-9]{0,20}$/.test(v.trim())),
  discordBotEnabled: (v) => typeof v === 'boolean',
  ttsVoice: (v) => v === null || (typeof v === 'string' && v.length <= 64 && /^[A-Za-z0-9 ()._-]*$/.test(v)),
  ttsSayVoiceJa: (v) => v === null || (typeof v === 'string' && v.length <= 64 && /^[A-Za-z0-9 ()._-]*$/.test(v)),
  ttsEngine: (v) => v === null || (typeof v === 'string' && ['auto', 'say', 'kitten'].includes(v)),
  ttsKittenVoice: (v) => v === null || (typeof v === 'string' && /^expr-voice-[2-5]-[mf]$/.test(v)),
  sttLanguage: (v) => v === null || (typeof v === 'string' && (v === 'follow' || STT_LANG_CODES.includes(v))),
  grpoTraining: (v) => typeof v === 'boolean',
  lipSync: (v) => typeof v === 'boolean',
  repoObservation: (v) => typeof v === 'boolean',
  ttsEnabled: (v) => typeof v === 'boolean',
  trainingRecipe: (v) => v === null || v === 'standard' || v === 'grpo',
  userName: (v) => v === null || localSettings.isValidUserName(v),
  voxtralEnabled: (v) => typeof v === 'boolean',
  gender: (v) => v === '' || v === 'male' || v === 'female',
  questionnaireDeclined: (v) => typeof v === 'boolean',
};

ipcMain.handle('set-local-settings', async (event, patch) => {
  const next = {};
  for (const k of Object.keys(patch && typeof patch === 'object' ? patch : {})) {
    if (ALLOWED_SETTING_KEYS.has(k) && SETTING_TYPE_GUARDS[k] && SETTING_TYPE_GUARDS[k](patch[k])) next[k] = patch[k];
  }
  if ('mistralApiKey' in next) {
    // Trim + placeholder-guard; empty / placeholder clears the key.
    next.mistralApiKey = isPlaceholder(next.mistralApiKey) ? null : String(next.mistralApiKey).trim();
  }
  if ('discordBotToken' in next) {
    // Trim + placeholder-guard; empty / placeholder clears the token.
    next.discordBotToken = isPlaceholder(next.discordBotToken) ? null : String(next.discordBotToken).trim();
  }
  if ('discordOwnerId' in next) {
    next.discordOwnerId = (typeof next.discordOwnerId === 'string' && next.discordOwnerId.trim()) ? next.discordOwnerId.trim() : null;
  }
  if ('ttsVoice' in next) {
    // Empty / whitespace clears the choice (null = backend default voice).
    next.ttsVoice = (typeof next.ttsVoice === 'string' && next.ttsVoice.trim()) ? next.ttsVoice.trim() : null;
  }
  if ('ttsSayVoiceJa' in next) {
    // Empty / whitespace clears the choice (null = backend default Japanese voice, Kyoko).
    next.ttsSayVoiceJa = (typeof next.ttsSayVoiceJa === 'string' && next.ttsSayVoiceJa.trim()) ? next.ttsSayVoiceJa.trim() : null;
  }
  if ('ttsEngine' in next) {
    // 'auto' / empty / null all mean "no override" (backend decides).
    next.ttsEngine = (next.ttsEngine === 'say' || next.ttsEngine === 'kitten') ? next.ttsEngine : null;
  }
  if ('ttsKittenVoice' in next) {
    // Empty / invalid clears the choice (null = backend default expr-voice-5-f).
    next.ttsKittenVoice = /^expr-voice-[2-5]-[mf]$/.test(next.ttsKittenVoice || '') ? next.ttsKittenVoice : null;
  }
  if ('sttLanguage' in next) {
    // Empty / invalid = null = follow the UI language (backward-compatible sentinel).
    next.sttLanguage = (typeof next.sttLanguage === 'string' && (next.sttLanguage === 'follow' || STT_LANG_CODES.includes(next.sttLanguage))) ? next.sttLanguage : null;
  }
  const result = localSettings.write(next);
  if (!result.ok) {
    // Surface the failure: report what is actually on disk, flagged unsaved.
    return { ...publicSettings(result.settings), saved: false, error: result.error };
  }
  if ('userName' in next) mirrorDisplayName(next.userName);
  if ('lipSync' in next || 'repoObservation' in next || 'language' in next || 'voxtralEnabled' in next || 'gender' in next || 'ttsEnabled' in next) {
    // Same one-way broadcast the avatar uploads use: the floating avatar (a
    // separate BrowserWindow) re-resolves its mouth-open frame without a relaunch,
    // and re-reads repoObservation live (consent polling on/off).
    BrowserWindow.getAllWindows().forEach((win) => {
      if (!win.isDestroyed()) win.webContents.send('avatar-updated');
    });
  }
  return { ...publicSettings(result.settings), saved: true };
});

// Opens the Discord Developer Portal in the user's browser. The URL is FIXED here
// — never renderer-supplied — so this channel cannot be used to open arbitrary links.
ipcMain.handle('open-discord-developer-portal', async () => {
  try {
    await shell.openExternal('https://discord.com/developers/applications');
    return { status: 'ok' };
  } catch (err) {
    return { error: true, message: err.message };
  }
});

// Panel geometry. "25% of the desktop screen" is read as 25% of the work
// area's WIDTH at near-full height — a tall docked panel, matching the
// portrait proportions of the reference flow (~295x810). Computed at runtime
// so it adapts to whatever display it lands on.
const PANEL_WIDTH_RATIO = 0.25;
const PANEL_HEIGHT_RATIO = 0.88;
const PANEL_MIN_WIDTH = 320;
const PANEL_MAX_WIDTH = 520;
// Without a height cap a 4K display yields a 520x1879 panel — a sliver almost
// two metres of pixels tall, with an avatar stranded at the top. The cap keeps
// the portrait proportion sane on very large screens.
const PANEL_MAX_HEIGHT = 960;
const EDGE_MARGIN = 16;

// A saved displayId that no longer exists (monitor unplugged between sessions)
// must NOT place the window offscreen — always validate against the live list.
function resolveDisplay(displayId) {
  const displays = screen.getAllDisplays();
  const match = displays.find((d) => String(d.id) === String(displayId));
  return match || screen.getPrimaryDisplay();
}

function computePanelBounds(display, dockSide) {
  const wa = display.workArea;
  const width = Math.max(
    PANEL_MIN_WIDTH,
    Math.min(PANEL_MAX_WIDTH, Math.round(wa.width * PANEL_WIDTH_RATIO))
  );
  const height = Math.min(wa.height, PANEL_MAX_HEIGHT, Math.round(wa.height * PANEL_HEIGHT_RATIO));
  const x = dockSide === 'left' ? wa.x + EDGE_MARGIN : wa.x + wa.width - width - EDGE_MARGIN;
  const y = wa.y + Math.max(0, Math.round((wa.height - height) / 2));
  return { x, y, width, height };
}

// Collapsing to the floating shell keeps the same dock edge so the widget
// doesn't teleport across the screen on minimize.
function computeMinimizedBounds(display, dockSide, width, height) {
  const wa = display.workArea;
  const w = width || 360;
  const h = height || 430;
  const x = dockSide === 'left' ? wa.x + EDGE_MARGIN : wa.x + wa.width - w - EDGE_MARGIN;
  const y = wa.y + Math.max(0, Math.round((wa.height - h) / 2));
  return { x, y, width: w, height: h };
}

ipcMain.handle('set-window-mode', async (event, mode) => {
  if (!floatingWindow || floatingWindow.isDestroyed()) {
    return { error: true, message: 'floating window not available' };
  }
  const settings = localSettings.read();
  const display = resolveDisplay(settings.displayId);
  const bounds =
    mode === 'minimized'
      ? computeMinimizedBounds(display, settings.dockSide)
      : computePanelBounds(display, settings.dockSide);
  floatingWindow.setBounds(bounds);
  return { status: 'ok', mode, ...bounds };
});

// Frameless windows have no native traffic lights, so the renderer draws its
// own and drives them through these. Without them the app cannot be quit or
// minimized from its own UI.
ipcMain.handle('window-close', async () => {
  // Quit outright rather than close: this is the app's only main window, and
  // on macOS `window-all-closed` deliberately does NOT quit — closing alone
  // would leave a running app with no way back to it.
  app.quit();
  return { status: 'ok' };
});

ipcMain.handle('window-minimize', async () => {
  if (!floatingWindow || floatingWindow.isDestroyed()) {
    return { error: true, message: 'floating window not available' };
  }
  floatingWindow.minimize();
  return { status: 'ok' };
});

// Close ONLY the standalone child panel that sent the request (Scheduled
// Tasks / Settings / Skill / Onboarding). These are frameless, so the
// renderer draws its own ✕. Distinct from 'window-close' above, which quits
// the whole app for the main avatar window. Cross-platform: closes the exact
// sender window, not the app. The window's own 'closed' handler clears it
// from childWindows[hash].
ipcMain.handle('close-this-window', async (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (win && !win.isDestroyed()) win.close();
  return { status: 'ok' };
});

// Minimize ONLY the standalone child window that sent the request (e.g. the
// onboarding questionnaire). Acts solely on BrowserWindow.fromWebContents(
// event.sender) — never a renderer-supplied target — so it is distinct from
// 'window-minimize' above, which always targets the main floatingWindow.
ipcMain.handle('minimize-this-window', async (event) => {
  const win = BrowserWindow.fromWebContents(event.sender);
  if (win && !win.isDestroyed()) win.minimize();
  return { status: 'ok' };
});

ipcMain.handle('list-displays', async () => {
  const primaryId = screen.getPrimaryDisplay().id;
  return screen.getAllDisplays().map((d, i) => ({
    id: String(d.id),
    index: i + 1,
    width: d.size.width,
    height: d.size.height,
    scaleFactor: d.scaleFactor,
    isPrimary: d.id === primaryId,
  }));
});

// The renderer downscales to 512px before sending, so this receives a small
// buffer rather than a multi-megabyte phone photo.
ipcMain.handle('save-avatar-image', async (event, arrayBuffer, ext) => {
  try {
    const safeExt = /^(png|jpe?g|webp)$/i.test(String(ext || '')) ? String(ext).toLowerCase() : 'png';
    const buffer = Buffer.from(arrayBuffer);
    if (!buffer.length) return { error: true, message: 'Empty image.' };
    const filename = `avatar.${safeExt}`;
    fs.writeFileSync(path.join(app.getPath('userData'), filename), buffer);
    const w = localSettings.write({ avatarPath: filename });
    if (!w.ok) return { error: true, message: `Could not save settings: ${w.error}` };
    // A new resting avatar invalidates any existing mouth-open frame — that
    // frame was traced from the PREVIOUS face, so keeping it would lip-sync a
    // mismatched mouth onto the new photo. Clear it so one upload = rings-only
    // (no lip-sync); the user re-enables lip-sync by uploading a matching
    // mouth-open frame. Best-effort: a stale open frame is non-fatal.
    try {
      const openFile = localSettings.avatarOpenFile();
      if (openFile && fs.existsSync(openFile)) fs.unlinkSync(openFile);
      localSettings.write({ avatarOpenPath: null });
    } catch (_) { /* non-fatal */ }
    const mime = safeExt === 'jpg' ? 'jpeg' : safeExt;
    // One-way broadcast (no payload) so every window — notably the floating
    // avatar, a separate BrowserWindow — re-fetches BOTH frames via
    // get-avatar-image / get-avatar-open-image (open now null → rings only).
    BrowserWindow.getAllWindows().forEach((win) => {
      if (!win.isDestroyed()) win.webContents.send('avatar-updated');
    });
    return { status: 'ok', dataUrl: `data:image/${mime};base64,${buffer.toString('base64')}` };
  } catch (err) {
    return { error: true, message: err.message };
  }
});

// Returned as a data URL rather than a file path: the renderer runs from a
// dev-server origin, and file:// images are blocked from it.
ipcMain.handle('get-avatar-image', async () => {
  try {
    const file = localSettings.avatarFile();
    if (!file || !fs.existsSync(file)) return { dataUrl: null };
    const ext = path.extname(file).slice(1).toLowerCase();
    const mime = ext === 'jpg' ? 'jpeg' : ext || 'png';
    const buffer = fs.readFileSync(file);
    return { dataUrl: `data:image/${mime};base64,${buffer.toString('base64')}` };
  } catch (err) {
    return { dataUrl: null, error: true, message: err.message };
  }
});

// Optional second frame (mouth open) for lip-sync — a symmetric copy of the
// two handlers above under a different filename and settings key. The renderer
// downscales it to the same 512px square as the resting frame, so the swap
// never makes the face jump.
ipcMain.handle('save-avatar-open-image', async (event, arrayBuffer, ext) => {
  try {
    const safeExt = /^(png|jpe?g|webp)$/i.test(String(ext || '')) ? String(ext).toLowerCase() : 'png';
    const buffer = Buffer.from(arrayBuffer);
    if (!buffer.length) return { error: true, message: 'Empty image.' };
    const filename = `avatar-open.${safeExt}`;
    fs.writeFileSync(path.join(app.getPath('userData'), filename), buffer);
    const w = localSettings.write({ avatarOpenPath: filename });
    if (!w.ok) return { error: true, message: `Could not save settings: ${w.error}` };
    const mime = safeExt === 'jpg' ? 'jpeg' : safeExt;
    // Live-refresh the floating avatar: lip-sync turns ON now the 2nd frame exists.
    BrowserWindow.getAllWindows().forEach((win) => {
      if (!win.isDestroyed()) win.webContents.send('avatar-updated');
    });
    return { status: 'ok', dataUrl: `data:image/${mime};base64,${buffer.toString('base64')}` };
  } catch (err) {
    return { error: true, message: err.message };
  }
});

ipcMain.handle('get-avatar-open-image', async () => {
  try {
    const file = localSettings.avatarOpenFile();
    if (!file || !fs.existsSync(file)) return { dataUrl: null };
    const ext = path.extname(file).slice(1).toLowerCase();
    const mime = ext === 'jpg' ? 'jpeg' : ext || 'png';
    const buffer = fs.readFileSync(file);
    return { dataUrl: `data:image/${mime};base64,${buffer.toString('base64')}` };
  } catch (err) {
    return { dataUrl: null, error: true, message: err.message };
  }
});

// Remove the optional talking frame (back to rings-only).
ipcMain.handle('clear-avatar-open-image', async () => {
  try {
    const file = localSettings.avatarOpenFile();
    if (file && fs.existsSync(file)) fs.unlinkSync(file);
    const w = localSettings.write({ avatarOpenPath: null });
    if (!w.ok) return { error: true, message: `Could not save settings: ${w.error}` };
    // Live-refresh the floating avatar: lip-sync turns OFF (rings only) now.
    BrowserWindow.getAllWindows().forEach((win) => {
      if (!win.isDestroyed()) win.webContents.send('avatar-updated');
    });
    return { status: 'ok' };
  } catch (err) {
    return { error: true, message: err.message };
  }
});

// Single configured dev id for this demo/prototype, matching App.tsx's own
// hardcoded DEV_ID (see App.tsx comment) — used here only for the first-run
// onboarding check below, which happens before any renderer has loaded.
const FIRST_RUN_DEV_ID = 'demo-dev';

app.whenReady().then(() => {
  // macOS shows the dock icon from the running app, not the window — set the
  // branded Tsuin 双 icon so dev (`npm run dev`) and unpackaged runs show it too.
  if (process.platform === 'darwin' && app.dock) {
    try { app.dock.setIcon(APP_ICON); } catch (_e) { /* non-fatal */ }
  }

  createFloatingWindow();

  // UI-managed backend: spawns serve_local.py from the configured venv, or stays
  // 'disabled' (manual/remote backend) when nothing is configured. Never throws.
  // If a non-default port is configured, point the relays at it unless the
  // user already chose a backend URL.
  try {
    const bs = localSettings.read();
    // WR-04: one validator (the runner's). A bad port skips the override
    // instead of producing http://127.0.0.1:NaN.
    if (bs.backendPort && !process.env.TWIN_BACKEND_URL) {
      const port = backendRunner.resolvePort(bs, process.env);
      if (Number.isInteger(port)) {
        process.env.TWIN_BACKEND_URL = `http://127.0.0.1:${port}`;
      }
    }
  } catch (_e) { /* settings unreadable: default URL applies */ }
  backendRunner.start().catch((err) => console.error('[backend] start failed:', err.message));

  const settings = localSettings.read();

  // Place the window for whichever mode it opens in. Before setup has run
  // there is no saved display/dock, so resolveDisplay falls back to primary.
  const display = resolveDisplay(settings.displayId);
  const initialBounds = settings.setupComplete
    ? computeMinimizedBounds(display, settings.dockSide)
    : computePanelBounds(display, settings.dockSide);
  floatingWindow.setBounds(initialBounds);

  // First-run onboarding auto-open: GET /questionnaire/next{done:true} is
  // the existing signal for "the developer already completed onboarding"
  // (state.dimension_index >= len(DIMENSIONS), see routers/questionnaire.py)
  // — reused here rather than adding a new backend "has profile" endpoint.
  // A failed/unreachable check degrades silently (no auto-open); the
  // developer can still launch onboarding manually from Settings.
  //
  // GATED on setupComplete: without this, a fresh install races two first-run
  // flows — the setup panel and the questionnaire window — opening
  // simultaneously. The questionnaire waits for the next launch instead, and
  // stays reachable from Settings either way.
  if (!settings.setupComplete) {
    console.log('[setup] first run — questionnaire auto-open deferred until setup completes');
  } else {
    twinFetch(`/questionnaire/next?dev_id=${encodeURIComponent(FIRST_RUN_DEV_ID)}`, { method: 'GET' })
      .then((res) => {
        // A developer who chose "No thanks" at setup step 8 opted out of the
        // recurring auto-open (questionnaireDeclined); the questionnaire stays
        // reachable from Settings.
        if (res && !res.error && res.done !== true && !settings.questionnaireDeclined) {
          createChildWindow('/onboarding', 480, 640);
        }
      })
      .catch(() => {});
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createFloatingWindow();
  });
});

app.on('window-all-closed', () => {
  // Do NOT tear the backend down here: on darwin the app stays alive with no
  // windows. On other platforms this is followed by a real quit, which the
  // before-quit / will-quit handlers below handle.
  if (process.platform !== 'darwin') app.quit();
});

// Backend teardown on every real exit path (process-group kill, no orphans).
// before-quit holds the quit until SIGTERM/SIGKILL has actually cleared the
// group; will-quit / SIGINT / SIGTERM / exit are belt-and-braces.
let _backendStopping = false;
app.on('before-quit', (event) => {
  if (backendRunner.isRunning() && !_backendStopping) {
    event.preventDefault();
    _backendStopping = true;
    backendRunner.stop().finally(() => app.quit());
  }
});
app.on('will-quit', () => { backendRunner.stop(); });
for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => { backendRunner.stop().finally(() => app.exit(0)); });
}
process.on('exit', () => backendRunner.killNow());

ipcMain.handle('get-backend-status', async () => backendRunner.getStatus());

// Localized copy for the managed-backend restart dialog. This is a NATIVE
// (main-process) dialog, so it can't use the renderer's React i18n; this small
// table mirrors the renderer's 12 languages and is keyed by the persisted
// `language` code (src/i18n.tsx). Unknown/unset falls back to English. Keep the
// English copy in sync with the dialog text if it changes.
const RESTART_DIALOG_I18N = {
  'en': { title: 'Restart backend?', message: 'Restart the backend now to apply your changes?', detail: 'Your audio changes take effect when the backend restarts. It will be unavailable for a few seconds while it reloads.', restartNow: 'Restart now', later: 'Later' },
  'zh-Hans': { title: '重启后端？', message: '立即重启后端以应用更改？', detail: '音频更改将在后端重启后生效。重新加载期间会有几秒钟不可用。', restartNow: '立即重启', later: '稍后' },
  'zh-Hant': { title: '重新啟動後端？', message: '立即重新啟動後端以套用變更？', detail: '音訊變更將在後端重新啟動後生效。重新載入期間會有幾秒鐘無法使用。', restartNow: '立即重新啟動', later: '稍後' },
  'ms': { title: 'Mulakan semula backend?', message: 'Mulakan semula backend sekarang untuk menggunakan perubahan anda?', detail: 'Perubahan audio anda berkuat kuasa apabila backend dimulakan semula. Ia tidak akan tersedia selama beberapa saat semasa dimuatkan semula.', restartNow: 'Mulakan semula sekarang', later: 'Kemudian' },
  'ja': { title: 'バックエンドを再起動しますか？', message: '変更を適用するために、今すぐバックエンドを再起動しますか？', detail: '音声の変更はバックエンドの再起動後に反映されます。再読み込みの間、数秒間利用できなくなります。', restartNow: '今すぐ再起動', later: '後で' },
  'ko': { title: '백엔드를 다시 시작할까요?', message: '변경 사항을 적용하려면 지금 백엔드를 다시 시작할까요?', detail: '오디오 변경 사항은 백엔드를 다시 시작하면 적용됩니다. 다시 로드하는 동안 몇 초간 사용할 수 없습니다.', restartNow: '지금 다시 시작', later: '나중에' },
  'es': { title: '¿Reiniciar el backend?', message: '¿Reiniciar el backend ahora para aplicar los cambios?', detail: 'Los cambios de audio se aplican cuando el backend se reinicia. No estará disponible durante unos segundos mientras se recarga.', restartNow: 'Reiniciar ahora', later: 'Más tarde' },
  'fr': { title: 'Redémarrer le backend ?', message: 'Redémarrer le backend maintenant pour appliquer vos modifications ?', detail: 'Vos modifications audio prennent effet au redémarrage du backend. Il sera indisponible pendant quelques secondes pendant le rechargement.', restartNow: 'Redémarrer maintenant', later: 'Plus tard' },
  'de': { title: 'Backend neu starten?', message: 'Das Backend jetzt neu starten, um deine Änderungen anzuwenden?', detail: 'Deine Audioänderungen werden beim Neustart des Backends wirksam. Es ist beim Neuladen einige Sekunden lang nicht verfügbar.', restartNow: 'Jetzt neu starten', later: 'Später' },
  'pt': { title: 'Reiniciar o backend?', message: 'Reiniciar o backend agora para aplicar suas alterações?', detail: 'Suas alterações de áudio têm efeito quando o backend reinicia. Ele ficará indisponível por alguns segundos enquanto recarrega.', restartNow: 'Reiniciar agora', later: 'Mais tarde' },
  'it': { title: 'Riavviare il backend?', message: 'Riavviare il backend ora per applicare le modifiche?', detail: 'Le modifiche audio hanno effetto al riavvio del backend. Non sarà disponibile per alcuni secondi durante il ricaricamento.', restartNow: 'Riavvia ora', later: 'Più tardi' },
  'ru': { title: 'Перезапустить бэкенд?', message: 'Перезапустить бэкенд сейчас, чтобы применить изменения?', detail: 'Изменения звука вступят в силу после перезапуска бэкенда. Он будет недоступен несколько секунд во время перезагрузки.', restartNow: 'Перезапустить сейчас', later: 'Позже' },
};

function restartDialogStrings() {
  let lang = 'en';
  try { lang = String(localSettings.read().language || 'en'); } catch (_e) { /* default en */ }
  return RESTART_DIALOG_I18N[lang] || RESTART_DIALOG_I18N['en'];
}

// Offer to restart the managed backend so a just-saved setting (the local TTS
// voice) takes effect — buildChildEnv is read at SPAWN, so a running backend
// keeps the old voice until it restarts. Only meaningful when THIS app owns the
// backend (isRunning); an external/user-run backend is left untouched. Shows a
// native confirm dialog and, on "Restart now", does stop()+start() (which
// re-reads localSettings → new TWIN_SAY_VOICE + a fresh per-launch secret).
ipcMain.handle('prompt-restart-backend', async (event) => {
  if (!backendRunner.isRunning()) return { managed: false, restarted: false };
  const win = BrowserWindow.fromWebContents(event.sender);
  // Native dialog text localized to the persisted language (restartNow stays
  // index 0 so the response check below is unchanged).
  const _L = restartDialogStrings();
  const opts = {
    type: 'question',
    buttons: [_L.restartNow, _L.later],
    defaultId: 0,
    cancelId: 1,
    title: _L.title,
    message: _L.message,
    detail: _L.detail,
  };
  const { response } = (win && !win.isDestroyed())
    ? await dialog.showMessageBox(win, opts)
    : await dialog.showMessageBox(opts);
  if (response !== 0) return { managed: true, restarted: false };
  try {
    await backendRunner.stop();
    await backendRunner.start();
    return { managed: true, restarted: true, status: backendRunner.getStatus() };
  } catch (err) {
    return { managed: true, restarted: false, error: err.message };
  }
});



// main.js
ipcMain.on('blob-channel', (event, arrayBuffer) => {
    // arrayBuffer is now available in the main process
    // You can convert it to a Node.js Buffer for file operations or other uses
    const buffer = Buffer.from(arrayBuffer);

    // Example: Save the buffer to a file
    fs.writeFile('received_blob.wav', buffer, (err) => {
        if (err) console.error('Failed to save blob:', err);
        else console.log('Blob saved successfully!');
    });

    return "Written!!"
});

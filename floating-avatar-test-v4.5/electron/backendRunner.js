// electron/backendRunner.js
//
// UI-managed local backend. When a Python venv + backend dir are configured,
// the app spawns `serve_local.py` itself, waits until `GET /` answers, and
// tears the whole process group down on every quit path. When nothing is
// configured (the normal first-run OSS experience) it stays 'disabled' and the
// app talks to whatever backend the user runs by hand / a remote one, exactly
// as before.
//
// States: disabled | external | starting | ready | failed
//
// WR-05 accepted residual risk (documented, not fixed by a pidfile): if Electron
// itself is SIGKILLed/crashes, no quit handler runs and the detached backend
// child can outlive the app on its port. The next launch classifies it as
// 'external' (never adopted or killed); stop the leftover backend manually.
//
// Main-process only. Node built-ins only (child_process, fs, path, global
// fetch). The Mistral key reaches the backend ONLY through the per-child env
// object built here: never global process.env, never the renderer, never a log.
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const DEFAULT_PORT = 8000;
const READY_TIMEOUT_MS = 120000;
const POLL_INTERVAL_MS = 1000;
// After READY_TIMEOUT_MS keep polling (a first-run weights download can take
// many minutes) at this slower cadence instead of latching 'failed'.
const SLOW_POLL_INTERVAL_MS = 5000;
const KILL_GRACE_MS = 3000;
const PROBE_TIMEOUT_MS = 1500;
// python, python3, python3.11 ... (anchored, so `evilbin` / `python-evil` fail).
const PYTHON_BASENAME_RE = /^python(3(\.\d+)?)?$/;

let _state = 'disabled';
let _message = 'Local backend not configured.';
let _child = null;
let _pid = null;
let _childExited = true;
let _pollTimer = null;
let _stopPromise = null;
let _startToken = 0;

function setState(state, message) {
  _state = state;
  _message = message || '';
}

function getStatus() {
  return { state: _state, message: _message };
}

// Same placeholder shapes main.js treats as "not configured".
function isPlaceholder(value) {
  const v = typeof value === 'string' ? value.trim() : '';
  if (!v) return true;
  if (v.startsWith('<') || v.startsWith('${')) return true;
  return /^(your[-_ ]?|xxx|todo|changeme|placeholder)/i.test(v);
}

// WR-04: true only for a parseable URL whose host is not loopback.
function isRemoteBackendUrl(url) {
  try {
    const host = new URL(String(url)).hostname.replace(/^\[|\]$/g, '').toLowerCase();
    return !(host === '127.0.0.1' || host === '::1' || host === 'localhost');
  } catch (_err) {
    return false;
  }
}

function resolvePort(settings, env) {
  const raw = settings.backendPort != null && settings.backendPort !== ''
    ? settings.backendPort
    : env.TWIN_BACKEND_PORT;
  if (raw == null || raw === '') return DEFAULT_PORT;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 1 && n <= 65535 ? n : NaN;
}

// Config-first, first hit wins. Never falls back to a bare PATH python3: the
// deps (torch, transformers) live in the user's venv, not system Python.
function resolveTarget(settings, env) {
  if (settings.backendPython && settings.backendDir) {
    return { interpreter: String(settings.backendPython), backendDir: String(settings.backendDir), source: 'settings' };
  }
  if (env.TWIN_BACKEND_PYTHON && env.TWIN_BACKEND_DIR) {
    return { interpreter: String(env.TWIN_BACKEND_PYTHON), backendDir: String(env.TWIN_BACKEND_DIR), source: 'env' };
  }
  // Dev-only sibling checkout. Packaged builds have no sibling, so this no-ops.
  const dir = path.join(__dirname, '..', '..', 'tsuin_server2');
  const py = path.join(dir, '.venv', 'bin', 'python');
  if (fs.existsSync(dir) && fs.existsSync(py)) {
    return { interpreter: py, backendDir: dir, source: 'dev-sibling' };
  }
  return null;
}

// Fails closed: anything that is not an absolute path to a python-named
// executable regular file + an absolute backend dir that really contains
// serve_local.py is rejected before spawn. Any stat/realpath error is a
// rejection, never a throw.
//
// Not enforced (deliberately): an owner-is-current-user check. The WR-01 native
// pickers already mean only the local interactive user chooses these paths, and
// a strict uid check would reject legitimate venvs installed under a different
// admin account on shared Macs. The enforced set is: absolute + python basename
// (before AND after symlink resolution) + isFile + exec bit + backendDir not
// group/world-writable + serve_local.py realpath contained in backendDir.
function validateTarget(t) {
  if (!path.isAbsolute(t.interpreter)) return 'backendPython must be an absolute path.';
  if (!path.isAbsolute(t.backendDir)) return 'backendDir must be an absolute path.';
  if (!PYTHON_BASENAME_RE.test(path.basename(t.interpreter))) {
    return 'backendPython must point at a python interpreter (python, python3, python3.NN).';
  }
  let realInterp;
  try {
    realInterp = fs.realpathSync(t.interpreter);
  } catch (_err) {
    return `Interpreter not found: ${t.interpreter}`;
  }
  if (!PYTHON_BASENAME_RE.test(path.basename(realInterp))) {
    return 'backendPython must resolve to a python interpreter (python, python3, python3.NN).';
  }
  try {
    const st = fs.statSync(realInterp);
    if (!st.isFile()) return `Interpreter is not a regular file: ${t.interpreter}`;
    if ((st.mode & 0o111) === 0) return `Interpreter is not executable: ${t.interpreter}`;
  } catch (_err) {
    return `Interpreter could not be inspected: ${t.interpreter}`;
  }
  let realDir;
  try {
    realDir = fs.realpathSync(t.backendDir);
    const dst = fs.statSync(realDir);
    if (!dst.isDirectory()) return `backendDir is not a directory: ${t.backendDir}`;
    // A group/world-writable dir lets another user drop a sibling module that
    // Python imports first (the script dir leads sys.path).
    if ((dst.mode & 0o022) !== 0) return `backendDir must not be group- or world-writable: ${t.backendDir}`;
  } catch (_err) {
    return `backendDir not found: ${t.backendDir}`;
  }
  const wanted = path.join(realDir, 'serve_local.py');
  let realScript;
  try {
    realScript = fs.realpathSync(wanted);
  } catch (_err) {
    return `serve_local.py not found in backendDir: ${t.backendDir}`;
  }
  if (realScript !== wanted && !realScript.startsWith(realDir + path.sep)) {
    return `serve_local.py must live inside backendDir (it resolves outside): ${t.backendDir}`;
  }
  return null;
}

// Fresh per-child env. The secret lives only in this object.
function buildChildEnv(settings, port, baseEnv, platform = process.platform) {
  const env = { ...baseEnv };
  env.TWIN_HOST = '127.0.0.1';
  env.TWIN_PORT = String(port);
  const discordTok = isPlaceholder(settings.discordBotToken) ? '' : String(settings.discordBotToken).trim();
  const discordOn = settings.discordBotEnabled === true && !!discordTok;
  if (discordOn) {
    // Launch the Discord bot: DO NOT set NO_BOTS, and forward the token/owner for
    // this dev. Suffix = DEV_ID.upper().replace('-','_'); the app's dev id is demo-dev.
    // The token lives only on this per-child env (never global process.env / a log).
    env.TWIN_DISCORD_TOKEN_DEMO_DEV = discordTok;
    const owner = settings.discordOwnerId ? String(settings.discordOwnerId).trim() : '';
    if (owner) env.TWIN_DISCORD_OWNER_DEMO_DEV = owner;
  } else {
    env.TWIN_LOCAL_NO_BOTS = '1';
  }
  const key = isPlaceholder(settings.mistralApiKey) ? '' : String(settings.mistralApiKey).trim();
  // The key stays available to the backend whenever present; it no longer implies Voxtral.
  if (key) env.MISTRAL_API_KEY = key;
  // Engine priority: Voxtral (opt-in toggle AND a key) > [macOS `say` | KittenTTS].
  // Voxtral OVERRIDES any ttsEngine choice. Off macOS `say` does not exist, so
  // say/auto/unset all collapse to kitten (never emit 'say' off darwin).
  const voxtralWins = settings.voxtralEnabled === true && !!key;
  const isMac = platform === 'darwin';
  const reqRaw = settings.ttsEngine ? String(settings.ttsEngine).trim().toLowerCase() : '';
  const engineReq = (reqRaw === 'say' || reqRaw === 'kitten') ? reqRaw : '';
  let winner;
  if (voxtralWins) winner = 'voxtral';
  else if (!isMac) winner = 'kitten';
  else if (engineReq === 'kitten') winner = 'kitten';
  else if (engineReq === 'say') winner = 'say';
  else winner = 'say-auto'; // mac + auto/unset: leave TWIN_TTS_ENGINE to the backend
  const sayVoice = settings.ttsVoice ? String(settings.ttsVoice).trim() : '';
  const jaVoice = settings.ttsSayVoiceJa ? String(settings.ttsSayVoiceJa).trim() : '';
  const kv = settings.ttsKittenVoice ? String(settings.ttsKittenVoice).trim() : '';
  // Only the winner's voice env is emitted.
  if (winner === 'voxtral') {
    env.TWIN_TTS_ENGINE = 'voxtral';
    const voice = isPlaceholder(settings.mistralVoiceId) ? '' : String(settings.mistralVoiceId).trim();
    if (voice) env.TWIN_VOXTRAL_VOICE_ID = voice;
  } else if (winner === 'kitten') {
    env.TWIN_TTS_ENGINE = 'kitten';
    if (kv) env.TWIN_KITTEN_VOICE = kv;
  } else {
    if (winner === 'say') env.TWIN_TTS_ENGINE = 'say';
    // Latin-script replies (Spanish/French/German/…) share the alphabet, so the
    // backend can't tell them apart by script the way it does for CJK/Cyrillic —
    // the English `say` voice would read them with an English accent. Pick the
    // voice from the UI LANGUAGE instead: a non-English Latin UI gets that
    // language's native macOS voice; English/unknown keeps the configured
    // (gender-seeded) voice. CJK/Cyrillic replies are routed per-script in the
    // backend and ignore TWIN_SAY_VOICE, so this is safe for every UI language.
    const _uiBase = (settings.language ? String(settings.language).trim() : '').split('-')[0].toLowerCase();
    const LATIN_SAY_VOICES = { es: 'Mónica', fr: 'Thomas', de: 'Anna', pt: 'Luciana', it: 'Alice', ms: 'Amira' };
    const _langVoice = LATIN_SAY_VOICES[_uiBase];
    if (_langVoice) env.TWIN_SAY_VOICE = _langVoice;
    else if (sayVoice) env.TWIN_SAY_VOICE = sayVoice;
    // Japanese `say` voice (user-selected); the backend uses it for Japanese text.
    if (jaVoice) env.TWIN_SAY_VOICE_JA = jaVoice;
  }
  // STT (Whisper) language: an explicit ISO code or 'auto' is forwarded as a
  // LAUNCH-TIME FALLBACK only (the app sends the live per-request X-STT-Language
  // header, which wins). 'follow' / '' / null is intentionally NOT forwarded: it
  // follows the UI language per request, and the backend default ("en") governs
  // header-less callers.
  const sttLang = settings.sttLanguage ? String(settings.sttLanguage).trim().toLowerCase() : '';
  if (['en', 'zh', 'ms', 'ja', 'ko', 'es', 'fr', 'de', 'pt', 'it', 'ru', 'auto'].includes(sttLang)) env.TWIN_STT_LANGUAGE = sttLang;
  // Localized developer-name placeholder. When onboarding is completed with the
  // name left blank, the backend's get_dev_display_name() falls back to
  // TWIN_DEV_DISPLAY_NAME_DEFAULT (then to a hardcoded "Shibasuke"). Mirror the
  // renderer's per-language placeholder (i18n `userNamePlaceholder`) here so the
  // twin's spoken/written identity matches what the Name step showed: a Japanese
  // UI gets 柴助, every other language keeps the Latin "Shibasuke" fallback. Only
  // set the localized cases; an unset var lets config.py supply "Shibasuke".
  const _nameBase = (settings.language ? String(settings.language).trim() : '').split('-')[0].toLowerCase();
  const DEV_NAME_PLACEHOLDERS = { ja: 'シバスケ' };
  const _namePlaceholder = DEV_NAME_PLACEHOLDERS[_nameBase];
  if (_namePlaceholder) env.TWIN_DEV_DISPLAY_NAME_DEFAULT = _namePlaceholder;
  // GRPO continual recipe for /train (SFT→DPO→GRPO). The dispatcher spawns
  // training.local_pipeline with env={**os.environ,...}, so these reach it.
  // Small MPS-safe knobs (batch/gen) keep it tractable on Apple Silicon; the
  // dispatcher already adds PYTORCH_ENABLE_MPS_FALLBACK.
  // Effective RL-tail recipe: the explicit dropdown choice (trainingRecipe) wins;
  // otherwise fall back to the legacy grpoTraining boolean. Multi-turn pre-stage is
  // automatic in the backend and needs no env here.
  const _recipe = (settings.trainingRecipe === 'standard' || settings.trainingRecipe === 'grpo')
    ? settings.trainingRecipe
    : (settings.grpoTraining === true ? 'grpo' : 'standard');
  if (_recipe === 'grpo') {
    env.TWIN_RL_ALGO = 'grpo';
    env.TWIN_PPO_BATCH_SIZE = env.TWIN_PPO_BATCH_SIZE || '1';
    env.TWIN_PPO_MINI_BATCH_SIZE = env.TWIN_PPO_MINI_BATCH_SIZE || '1';
    env.TWIN_PPO_GEN_MIN_LENGTH = env.TWIN_PPO_GEN_MIN_LENGTH || '16';
    env.TWIN_PPO_GEN_MAX_LENGTH = env.TWIN_PPO_GEN_MAX_LENGTH || '48';
  }
  // So the managed backend this app starts watches the chosen folder; unset leaves
  // the backend default (capture/config get_watch_dir) in place.
  const watchDir = settings.watchDir ? String(settings.watchDir).trim() : '';
  if (watchDir) env.TWIN_WATCH_DIR = watchDir;
  return env;
}

// 'twin' = the twin backend answered; 'other' = something else owns the port;
// 'none' = nothing answered.
async function probe(port) {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/`, { signal: AbortSignal.timeout(PROBE_TIMEOUT_MS) });
    if (!res.ok) return 'other';
    const text = await res.text();
    return /Hello World/i.test(text) ? 'twin' : 'other';
  } catch (_err) {
    return 'none';
  }
}

function groupAlive(pid) {
  try {
    process.kill(-pid, 0);
    return true;
  } catch (err) {
    return err.code === 'EPERM';
  }
}

function signalGroup(pid, sig) {
  // Liveness guard: never signal a group that is already gone (its pid may have
  // been recycled into an unrelated group).
  if (!pid || !groupAlive(pid)) return;
  try {
    process.kill(-pid, sig);
  } catch (_err) { /* already gone */ }
}

function clearPoll() {
  if (_pollTimer) {
    clearTimeout(_pollTimer);
    _pollTimer = null;
  }
}

// WR-03: readiness never latches 'failed'. Past the deadline the state stays
// 'starting' (with an honest message) and polling continues at a slower
// cadence, so a slow first-run model load still recovers to 'ready'. Only the
// child 'error' / 'exit' handlers set 'failed'.
function pollUntilReady(port, token, timeoutMs, intervalMs, slowIntervalMs) {
  const deadline = Date.now() + timeoutMs;
  let slow = false;
  const tick = async () => {
    _pollTimer = null;
    if (token !== _startToken || _state !== 'starting') return;
    if (await probe(port) === 'twin') {
      if (token === _startToken && _state === 'starting') setState('ready', 'Backend ready.');
      return;
    }
    if (token !== _startToken || _state !== 'starting') return;
    if (!slow && Date.now() >= deadline) {
      slow = true;
      setState('starting', 'Still starting (the first run can take a while, e.g. downloading model weights)...');
    }
    _pollTimer = setTimeout(tick, slow ? slowIntervalMs : intervalMs);
  };
  _pollTimer = setTimeout(tick, intervalMs);
}

/**
 * Start the managed backend (idempotent while one is running).
 * opts (all optional, for tests): { settings, env, readyTimeoutMs, pollIntervalMs, slowPollIntervalMs }
 * Resolves once the state has settled to starting | external | disabled | failed;
 * readiness is observed via getStatus().
 */
async function start(opts = {}) {
  if (_child && !_childExited) return getStatus();
  const token = ++_startToken;
  const env = opts.env || process.env;
  const settings = opts.settings || require('./localSettings').read();

  const port = resolvePort(settings, env);
  if (Number.isNaN(port)) {
    setState('failed', 'backendPort must be an integer between 1 and 65535.');
    return getStatus();
  }

  // WR-04: an explicit remote backend wins; never spawn a local one beside it.
  if (env.TWIN_BACKEND_URL && isRemoteBackendUrl(env.TWIN_BACKEND_URL)) {
    setState('external', 'Using remote backend; not starting a local one.');
    return getStatus();
  }

  const optedOut = env.TWIN_MANAGED_BACKEND === '0' || settings.managedBackend === false;
  const target = optedOut ? null : resolveTarget(settings, env);

  // Pre-flight: an already-running backend is reused, never double-spawned.
  const pre = await probe(port);
  if (token !== _startToken) return getStatus();
  if (pre === 'twin') {
    setState('external', 'Using a backend that is already running.');
    return getStatus();
  }
  if (pre === 'other') {
    setState('failed', `Port ${port} is in use by something that is not the twin backend.`);
    return getStatus();
  }

  if (optedOut) {
    setState('disabled', 'Managed backend is off (TWIN_MANAGED_BACKEND=0 / managedBackend=false); run the backend yourself.');
    return getStatus();
  }
  if (!target) {
    setState('disabled', 'No local backend configured; using whatever backend you run yourself.');
    return getStatus();
  }

  const bad = validateTarget(target);
  if (bad) {
    setState('failed', bad);
    return getStatus();
  }

  // WR-02: authenticate instead of running open. One fresh random secret per
  // managed launch, set on the resolved env (process.env in production, so
  // main.js twinHeaders() sends it as X-Twin-Secret) and, via the copy below,
  // on the child as TWIN_SHARED_SECRET. It never goes to the renderer, a log
  // line, or disk. An external (not-started-by-us) backend is left untouched.
  env.TWIN_SHARED_SECRET = crypto.randomBytes(32).toString('hex');
  const childEnv = buildChildEnv(settings, port, env);
  console.log(`[backend] spawning serve_local.py (${target.source}) on port ${port}; MISTRAL_API_KEY ${childEnv.MISTRAL_API_KEY ? 'present' : 'absent'}; Discord bot ${childEnv.TWIN_DISCORD_TOKEN_DEMO_DEV ? 'ON' : 'off'}; train ${childEnv.TWIN_RL_ALGO === 'grpo' ? 'GRPO' : 'PPO'}`);

  let child;
  try {
    child = spawn(target.interpreter, ['serve_local.py'], {
      cwd: target.backendDir,
      detached: true,
      shell: false,
      stdio: ['ignore', 'inherit', 'inherit'],
      env: childEnv,
    });
  } catch (err) {
    setState('failed', `Could not start the backend: ${err.message}`);
    return getStatus();
  }

  _child = child;
  _pid = child.pid;
  _childExited = false;
  setState('starting', "Starting your twin's backend...");

  child.on('error', (err) => {
    _childExited = true;
    clearPoll();
    if (token === _startToken && (_state === 'starting' || _state === 'ready')) {
      setState('failed', `Could not start the backend: ${err.message}`);
    }
  });
  child.on('exit', (code, signal) => {
    _childExited = true;
    clearPoll();
    // WR-05: once the group is dead, forget the pid so a later stop()/killNow()
    // can never signal a recycled group. If grandchildren keep it alive, keep
    // the pid so quit-time teardown can still reap them.
    if (token === _startToken && _pid && !groupAlive(_pid)) {
      _child = null;
      _pid = null;
    }
    if (token === _startToken && (_state === 'starting' || _state === 'ready')) {
      setState('failed', `The backend exited (${signal || `code ${code}`}). Check the terminal output, or run serve_local.py yourself.`);
    }
  });

  pollUntilReady(port, token, opts.readyTimeoutMs || READY_TIMEOUT_MS, opts.pollIntervalMs || POLL_INTERVAL_MS, opts.slowPollIntervalMs || SLOW_POLL_INTERVAL_MS);
  return getStatus();
}

/**
 * Tear down the whole process group: SIGTERM, then SIGKILL after a grace.
 * Safe to call repeatedly / from every quit path. SIGTERM is sent
 * synchronously; the returned promise resolves once the group is gone.
 */
function stop() {
  if (_stopPromise) return _stopPromise;
  clearPoll();
  const pid = _pid;
  if (!_child || !pid) {
    return Promise.resolve();
  }
  _startToken++; // invalidate in-flight polls / exit handlers
  signalGroup(pid, 'SIGTERM');
  _stopPromise = new Promise((resolve) => {
    const t0 = Date.now();
    let killedHard = false;
    const finish = () => {
      _child = null;
      _pid = null;
      _childExited = true;
      _stopPromise = null;
      setState('disabled', 'Backend stopped.');
      resolve();
    };
    const tick = () => {
      if (!groupAlive(pid)) return finish();
      const waited = Date.now() - t0;
      if (!killedHard && waited >= KILL_GRACE_MS) {
        signalGroup(pid, 'SIGKILL');
        killedHard = true;
      }
      if (killedHard && waited >= KILL_GRACE_MS + 2000) return finish();
      setTimeout(tick, 50);
    };
    tick();
  });
  return _stopPromise;
}

function isRunning() {
  return !!_child && !_childExited;
}

// Last-resort synchronous kill for process 'exit' (no timers can run there).
function killNow() {
  if (_pid && groupAlive(_pid)) {
    signalGroup(_pid, 'SIGTERM');
    signalGroup(_pid, 'SIGKILL');
  }
}

module.exports = { start, stop, getStatus, isRunning, killNow, buildChildEnv, validateTarget, resolveTarget, resolvePort, isRemoteBackendUrl, PYTHON_BASENAME_RE };

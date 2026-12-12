// electron/localSettings.js
//
// Everything the setup flow produces — language, chosen display, dock side,
// uploaded avatar, optional Mistral key — persists HERE, in
// app.getPath('userData'), not on the twin backend.
//
// That is a deliberate constraint, not a shortcut: the backend has no upload
// endpoint and no field for any of this, and its API contract is frozen for
// this phase. Keeping it local means the setup flow adds zero backend surface.
//
// Main-process only. The renderer reaches it through the get/set-local-settings
// IPC channels, never the filesystem.
const { app } = require('electron');
const fs = require('fs');
const path = require('path');

const FILENAME = 'twin-settings.json';

const DEFAULTS = {
  // Gates the 6-screen first-run flow. Also gates the questionnaire
  // auto-open in main.js, so a fresh install can't race two windows.
  setupComplete: false,
  language: 'en',
  // null = "use the primary display". A saved id is validated against the
  // live display list on every use — unplugging a monitor between sessions
  // must not place the window offscreen.
  displayId: null,
  dockSide: 'right',
  // Filename relative to userData, not an absolute path — so the settings
  // file stays portable if userData ever moves.
  avatarPath: null,
  // Optional second frame (mouth open) for lip-sync. Same contract as
  // avatarPath. null = no talking frame: the CSS speaking rings alone signal
  // speech and the avatar never swaps.
  avatarOpenPath: null,
  // Lip-sync (mouth-flap while the twin speaks). Unset means ON: read() merges
  // DEFAULTS, so an absent key returns true. The stock Shibasuke ships a bundled
  // open frame; a custom avatarOpenPath upload still wins over it.
  lipSync: true,
  // Repo observation (the twin reading a git repo's commit messages/diffs, behind
  // the "observe this repo?" consent modal). Default OFF (privacy-by-default):
  // read() merges DEFAULTS, so an absent key returns false. Gates whether the
  // twin ever surfaces a consent request or captures from a repo.
  repoObservation: false,
  // The folder the twin observes when repo-observation is ON. Main-written only
  // (native picker); forwarded to a managed backend as TWIN_WATCH_DIR. '' = unset
  // => the backend keeps its own default watch dir.
  watchDir: '',
  // Optional Mistral key for the hosted Voxtral voice. Lives ONLY here, in
  // userData/twin-settings.json — never in a repo-tracked file, never echoed
  // back to the renderer (see publicSettings in main.js). mistralVoiceId picks
  // the Voxtral voice (TWIN_VOXTRAL_VOICE_ID).
  mistralApiKey: null,
  mistralVoiceId: null,
  // Opt-in Voxtral TTS: used ONLY when this is true AND a Mistral key is set; then
  // it overrides the macOS `say` / KittenTTS engines. Default false = a key alone
  // no longer forces Voxtral.
  voxtralEnabled: false,
  // The developer's own gender ('male' | 'female' | '' unset). Seeds a matching
  // default twin voice (fill-when-empty) in the renderer; renderer-writable,
  // guarded in main.js. '' = no forced default.
  gender: '',
  // Optional Discord bot. The token is a SECRET (userData-only, never echoed to the
  // renderer — see publicSettings). When discordBotEnabled && a token is set, the
  // managed backend launches the bot (TWIN_DISCORD_TOKEN_{DEV_ID}); else NO_BOTS=1.
  discordBotToken: null,   // secret
  discordOwnerId: null,    // Discord user id (not secret)
  discordBotEnabled: false,
  // Optional macOS `say` voice for the DEFAULT/local TTS engine (forwarded to
  // the managed backend as TWIN_SAY_VOICE). null = the backend default
  // ("Samantha"). Only affects the local `say` voice, not Voxtral.
  ttsVoice: null,
  // Optional macOS `say` JAPANESE voice (forwarded as TWIN_SAY_VOICE_JA). null =
  // the backend default (Kyoko). The `say` engine auto-detects Japanese text and
  // uses this voice; e.g. 'Otoya' (male) once installed in macOS.
  ttsSayVoiceJa: null,
  // Optional TTS ENGINE override for the managed backend (forwarded as
  // TWIN_TTS_ENGINE). null / 'auto' = the backend decides (macOS `say` on a
  // Mac, Voxtral when a Mistral key is set, etc.). 'say' = macOS system voice;
  // 'kitten' = the backend's lightweight neural voice (KittenTTS).
  ttsEngine: null,
  // Optional KittenTTS voice (expr-voice-2..5-m/f) when ttsEngine==='kitten',
  // forwarded as TWIN_KITTEN_VOICE. null = the backend default (expr-voice-5-f).
  ttsKittenVoice: null,
  // STT (voice input) language. null / 'follow' = FOLLOW the app UI language,
  // resolved live per request and sent as the X-STT-Language header; 'auto' =
  // let Whisper detect; an ISO code (en|zh|ms|ja|ko|es|fr|de|pt|it|ru) = force
  // it. Explicit codes are also forwarded as TWIN_STT_LANGUAGE (launch fallback).
  sttLanguage: null,
  // When true, the managed backend's /train runs the GRPO continual recipe
  // (SFT→DPO→GRPO) instead of the default SFT→DPO→PPO: backendRunner forwards
  // TWIN_RL_ALGO=grpo + small MPS knobs. Experimental; heavier than SFT/DPO.
  grpoTraining: false,
  // Training recipe for /train's RL tail: 'standard' (SFT→DPO→PPO) or 'grpo'
  // (SFT→DPO→GRPO). null => fall back to the legacy grpoTraining boolean. The
  // multi-turn pre-stage runs automatically before whichever is selected.
  trainingRecipe: null,
  // The developer's (human) display name, collected in onboarding / Settings.
  // main.js mirrors it into process.env.TWIN_DEV_DISPLAY_NAME (so the UI greeting
  // and the managed backend pick it up). '' = unset => 'demo-dev' as before.
  userName: '',
};

// Guard for the developer display name: <= 64 chars of letters/numbers/space and
// . , ' (also the curly apostrophe) _ -. Unicode-aware so non-ASCII names pass.
// '' is valid (clears the name).
const USER_NAME_RE = /^[\p{L}\p{N} .,'’_-]*$/u;
function isValidUserName(v) {
  return typeof v === 'string' && v.length <= 64 && USER_NAME_RE.test(v);
}

function settingsPath() {
  return path.join(app.getPath('userData'), FILENAME);
}

function read() {
  try {
    const raw = fs.readFileSync(settingsPath(), 'utf8');
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return { ...DEFAULTS };
    return { ...DEFAULTS, ...parsed };
  } catch (err) {
    // Missing file on first run is the normal case, not an error worth logging.
    if (err.code !== 'ENOENT') {
      console.warn('[settings] could not read, using defaults:', err.message);
    }
    return { ...DEFAULTS };
  }
}

// Merge-write: callers send a patch, never the whole object, so two
// independent steps of the setup flow can't clobber each other's field.
//
// Returns { ok, settings, error? }. `settings` is the merged object ONLY when
// ok is true; on failure it is the unchanged on-disk state, so a caller can
// never mistake an unpersisted write for a saved one (WR-05).
function write(patch) {
  const current = read();
  const next = { ...current, ...(patch || {}) };
  try {
    const dir = app.getPath('userData');
    fs.mkdirSync(dir, { recursive: true });
    // Write-then-rename so a crash mid-write can't leave a truncated file
    // that would reset every setting on the next launch. 0600: this file holds
    // the plaintext Mistral key, so other local users must not read it.
    const tmp = path.join(dir, `${FILENAME}.tmp`);
    fs.writeFileSync(tmp, JSON.stringify(next, null, 2), { encoding: 'utf8', mode: 0o600 });
    fs.renameSync(tmp, settingsPath());
    fs.chmodSync(settingsPath(), 0o600);
    return { ok: true, settings: next };
  } catch (err) {
    console.error('[settings] write failed:', err.message);
    return { ok: false, settings: current, error: err.message };
  }
}

// CR-01: never trust a stored filename. The name must be exactly the shape the
// main-process save handlers produce, so separators, `..`, absolute paths and
// other userData files (twin-settings.json) are rejected by construction.
const AVATAR_RE = /^avatar\.(png|jpe?g|webp)$/;
const AVATAR_OPEN_RE = /^avatar-open\.(png|jpe?g|webp)$/;

function safeUserDataFile(name, re) {
  if (typeof name !== 'string' || !re.test(name)) return null;
  return path.join(app.getPath('userData'), name);
}

function avatarFile() {
  return safeUserDataFile(read().avatarPath, AVATAR_RE);
}

function avatarOpenFile() {
  return safeUserDataFile(read().avatarOpenPath, AVATAR_OPEN_RE);
}

module.exports = { read, write, settingsPath, avatarFile, avatarOpenFile, DEFAULTS, isValidUserName };

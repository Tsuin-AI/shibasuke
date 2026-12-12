// electron/preload.js
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('floatingAPI', {
  // Platform flag: macOS-only UI (the `say` voice pickers) renders only when true.
  isMac: process.platform === 'darwin',
  dragWindow: (deltaX, deltaY) => {
    ipcRenderer.send('floating:drag', { deltaX, deltaY });
  },

  getUrl: (data) => ipcRenderer.invoke('get-url', data),
  // lang (optional): resolved Whisper code (ISO or 'auto') sent per request as X-STT-Language.
  transcribeVoice: (blob, mime_type, lang) => ipcRenderer.invoke('transcribe-voice', blob, mime_type, lang),

  // --- AI Twin capture loop (Phase 1, CAP-03/04/07) -------------------------
  getPendingHypotheses: (devId) => ipcRenderer.invoke('get-pending-hypotheses', devId),
  submitFeedback: (payload) => ipcRenderer.invoke('submit-feedback', payload),
  submitConversationFeedback: (payload) => ipcRenderer.invoke('submit-conversation-feedback', payload),
  skipHypothesis: (payload) => ipcRenderer.invoke('skip-hypothesis', payload),
  submitConsent: (payload) => ipcRenderer.invoke('submit-consent', payload),
  getCaptureConfig: (devId) => ipcRenderer.invoke('get-capture-config', devId),
  setCaptureConfig: (config) => ipcRenderer.invoke('set-capture-config', config),
  resizeWindow: (width, height) => ipcRenderer.invoke('resize-window', width, height),
  // Not one of the plan's seven declared channels — added because the
  // post-commit hook calls POST /events/commit directly (bypassing the
  // Electron app), so a consent_required signal has no live push channel
  // into the renderer. Polling GET /consent/pending/{devId} lets App.tsx
  // discover it and thread the stored sha into ConsentModal -> submitConsent
  // (Blocker #1). See tsuin_server2/routers/consent.py's new pending route.
  getPendingConsents: (devId) => ipcRenderer.invoke('get-pending-consents', devId),

  // --- Setup flow (v5 first-run): local-only state ---------------------------
  // Language, display, dock side, avatar, optional Mistral key. None of this
  // touches the twin backend; persisted in userData/twin-settings.json.
  getLocalSettings: () => ipcRenderer.invoke('get-local-settings'),
  setLocalSettings: (patch) => ipcRenderer.invoke('set-local-settings', patch),
  // UI-managed local backend: { state: disabled|external|starting|ready|failed, message }
  getBackendStatus: () => ipcRenderer.invoke('get-backend-status'),
  // After saving a spawn-time setting (the local TTS voice), ask (native dialog)
  // whether to restart the managed backend so it takes effect now.
  promptRestartBackend: () => ipcRenderer.invoke('prompt-restart-backend'),
  // WR-01: native pickers; main writes the chosen path, the renderer never supplies one.
  pickBackendPython: () => ipcRenderer.invoke('pick-backend-python'),
  pickBackendDir: () => ipcRenderer.invoke('pick-backend-dir'),
  pickWatchDir: () => ipcRenderer.invoke('pick-watch-dir'),
  // Opens the Discord Developer Portal (fixed URL in main; no renderer-supplied URL).
  openDiscordDeveloperPortal: () => ipcRenderer.invoke('open-discord-developer-portal'),
  // Discord bot status: merged local config (no token) + backend runtime status.
  getDiscordStatus: () => ipcRenderer.invoke('get-discord-status'),
  openDiscordStatus: () => ipcRenderer.invoke('open-discord-status'),
  setWindowMode: (mode) => ipcRenderer.invoke('set-window-mode', mode),
  // Custom traffic lights — the frameless window has no native ones.
  windowClose: () => ipcRenderer.invoke('window-close'),
  windowMinimize: () => ipcRenderer.invoke('window-minimize'),
  // Dismiss the current standalone child panel (frameless, no native close).
  // Closes only the calling window — never quits the app.
  closeThisWindow: () => ipcRenderer.invoke('close-this-window'),
  // Minimize only the calling child window (never the main floating window).
  minimizeThisWindow: () => ipcRenderer.invoke('minimize-this-window'),
  // Receive-only: main broadcasts 'avatar-updated' after a successful avatar
  // save. Fixed channel (no renderer-supplied name); returns an unsubscribe.
  onAvatarUpdated: (cb) => {
    const handler = () => { try { cb(); } catch (_) {} };
    ipcRenderer.on('avatar-updated', handler);
    return () => ipcRenderer.removeListener('avatar-updated', handler);
  },
  listDisplays: () => ipcRenderer.invoke('list-displays'),
  saveAvatarImage: (arrayBuffer, ext) => ipcRenderer.invoke('save-avatar-image', arrayBuffer, ext),
  getAvatarImage: () => ipcRenderer.invoke('get-avatar-image'),
  // Optional second (mouth-open) frame for lip-sync.
  saveAvatarOpenImage: (arrayBuffer, ext) => ipcRenderer.invoke('save-avatar-open-image', arrayBuffer, ext),
  getAvatarOpenImage: () => ipcRenderer.invoke('get-avatar-open-image'),
  clearAvatarOpenImage: () => ipcRenderer.invoke('clear-avatar-open-image'),

  // --- Standalone windows (01-05) -------------------------------------------
  openOnboarding: () => ipcRenderer.invoke('open-onboarding'),
  launchQuestionnaire: () => ipcRenderer.invoke('launch-questionnaire'),
  openSettings: () => ipcRenderer.invoke('open-settings'),
  openSkill: () => ipcRenderer.invoke('open-skill'),

  // --- Scheduled tasks / cron pings (Phase 4, CRON-05/06/07) ----------------
  // Mirrors getPendingHypotheses/getCaptureConfig's invoke-wrapper style
  // exactly (04-UI-SPEC.md §4). openScheduledTasks opens the standalone
  // Scheduled Tasks panel (440x560), same createChildWindow pattern as
  // openSettings/openSkill above.
  getPendingSchedulePings: (devId) => ipcRenderer.invoke('get-pending-schedule-pings', devId),
  dismissSchedulePing: (payload) => ipcRenderer.invoke('dismiss-schedule-ping', payload),
  listScheduledTasks: (devId) => ipcRenderer.invoke('list-scheduled-tasks', devId),
  setScheduledTaskEnabled: (payload) => ipcRenderer.invoke('set-scheduled-task-enabled', payload),
  deleteScheduledTask: (payload) => ipcRenderer.invoke('delete-scheduled-task', payload),
  openScheduledTasks: () => ipcRenderer.invoke('open-scheduled-tasks'),

  // --- Onboarding questionnaire (CAP-02) ------------------------------------
  getNextQuestion: (devId) => ipcRenderer.invoke('get-next-question', devId),
  submitQuestionnaireAnswer: (payload) => ipcRenderer.invoke('submit-questionnaire-answer', payload),
  gotoQuestionnaireDimension: (payload) => ipcRenderer.invoke('goto-questionnaire-dimension', payload),

  // --- SOP -> SKILL.md draft/save (CAP-05) ----------------------------------
  draftSkill: (payload) => ipcRenderer.invoke('draft-skill', payload),
  saveSkill: (payload) => ipcRenderer.invoke('save-skill', payload),

  // --- Per-repo consent list + Revoke & Delete (D-13) -----------------------
  // Not one of the plan's seven declared channels, but required by
  // SettingsPanel's ConsentSettingsList (Task 2 must_haves) — see main.js
  // Rule 2 note next to the matching ipcMain.handle blocks.
  listConsents: (devId) => ipcRenderer.invoke('list-consents', devId),
  revokeConsent: (payload) => ipcRenderer.invoke('revoke-consent', payload),

  // --- Manual training trigger ("/train", Phase 3) --------------------------
  // Fire-and-forget: POST /training/train kicks off the on-device SFT->DPO run
  // server-side (dispatch -> poll -> sync-back + live-activate); the same flow
  // the Discord "/train" command uses. Returns {status:"started", dev_id}.
  dispatchTraining: (devId) => ipcRenderer.invoke('dispatch-training', devId),

  // --- D-21/CL-04: which adapter version is SERVING right now, and did it
  // pass? (Settings "Serving version" section, 07-07). Same three-layer
  // relay as every other channel here -> ipcMain.handle('get-serving-version')
  // -> twinFetch('/training/serving/{dev_id}').
  getServingVersion: (devId) => ipcRenderer.invoke('get-serving-version', devId),
  rowReviewCommand: (payload) => ipcRenderer.invoke('row-review-command', payload),

  // --- Display name (TWIN_DEV_DISPLAY_NAME) for UI text; dev_id stays internal.
  getDisplayName: () => ipcRenderer.invoke('twin-display-name'),

  // --- Twin's own name (e.g. "S2") shown in the title bar; set during onboarding.
  getTwinName: () => ipcRenderer.invoke('twin-name'),
  setTwinName: (name) => ipcRenderer.invoke('twin-set-name', name),
  setDisplayName: (name) => ipcRenderer.invoke('twin-set-display-name', name),

  // --- Current answer mode ("conversational" | "coding") for the UI indicator.
  getTwinMode: () => ipcRenderer.invoke('twin-mode'),

  // --- Confidence of the last answer ({emoji, label}) for the UI badge.
  getTwinConfidence: () => ipcRenderer.invoke('twin-confidence'),

  // --- Current tracked conversation topic (string | null) for the UI chip.
  getTwinTopic: () => ipcRenderer.invoke('twin-topic'),

  // --- Curated overview ("what the twin talks about"), editable in Settings.
  getTwinOverview: () => ipcRenderer.invoke('twin-get-overview'),
  setTwinOverview: (text) => ipcRenderer.invoke('twin-set-overview', text),
});

// Expose a function to the main world via contextBridge (if using a preload script)
// preload.js
// const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electron', {
    sendBlobData: (channel, data) => ipcRenderer.send(channel, data),
});

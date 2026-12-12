// src/components/SettingsPanel.tsx
//
// D-00/D-01/D-06 configurability contract + D-13 per-repo Revoke & Delete.
// Standalone window (400x520, UI-SPEC). On mount, INITIALIZES both radio
// groups from floatingAPI.getCaptureConfig (falling back to the UI-SPEC
// defaults only when no saved config exists yet); on change, PERSISTS via
// floatingAPI.setCaptureConfig. This write->read round-trip is what makes a
// chosen mode survive a close/reopen of Settings (Warning #4) — the radios
// must always reflect the saved config, never a hardcoded default.
// Revoke & Delete below uses .btn-destructive, styled via
// var(--color-destructive) === #dc2626 in design-tokens.css — reserved
// exclusively for this action per the UI-SPEC color contract.
import React, { useEffect, useRef, useState } from 'react';
import '../design-tokens.css';
import { LANGUAGES, useT } from '../i18n';
import type { StringKey } from '../i18n';
import { whisperLangFor, STT_SETTING_VALUES } from '../sttLang';
import { genderSeedPatch, type Gender } from '../genderVoice';
// Bundled default twin avatar — fallback preview only; the saved upload wins.
import avatar from '../assets/shibasuke.png';
import avatarOpenDefault from '../assets/shibasuke-open.png';
import { DEV_ID } from '../devId';

// Explicit voice-input language overrides, derived from LANGUAGES (no new i18n
// keys): first endonym per distinct Whisper code, so zh-Hans owns the single
// 'zh' slot. Yields en, zh, ms, ja, ko, es, fr, de, pt, it, ru (11 options).
const STT_EXPLICIT_OPTIONS: Array<{ code: string; label: string }> = (() => {
  const seen = new Set<string>();
  const out: Array<{ code: string; label: string }> = [];
  for (const l of LANGUAGES) {
    const code = whisperLangFor(l.code);
    if (seen.has(code)) continue;
    seen.add(code);
    out.push({ code, label: l.label });
  }
  return out;
})();

const DELIVERY_MODE_DEFAULT = 'badge';
const DIFF_DEPTH_DEFAULT = 'truncated';

const DELIVERY_MODE_OPTIONS: Array<{ value: string; labelKey: StringKey }> = [
  { value: 'instant', labelKey: 'settingsDeliveryInstant' },
  { value: 'badge', labelKey: 'settingsDeliveryBadge' },
  { value: 'batched', labelKey: 'settingsDeliveryBatched' },
];

const DIFF_DEPTH_OPTIONS: Array<{ value: string; labelKey: StringKey }> = [
  { value: 'full', labelKey: 'settingsDiffFull' },
  { value: 'truncated', labelKey: 'settingsDiffTruncated' },
  { value: 'files_only', labelKey: 'settingsDiffFilesOnly' },
];

// The error copy (settingsConfigError / settingsConsentListError /
// settingsRevokeError / settingsServingError) now lives in i18n.tsx and is
// resolved via t() at each call site.
// D-21/CL-04 (07-07): the serving-version ledger — a stale or blocked adapter
// must be visible rather than silent (the G1 defect from HANDOFF-2026-08-20),
// so a failed fetch says so explicitly rather than leaving an empty panel.

interface ConsentRecord {
  repo: string;
  consented_at: string | null;
  revoked_at: string | null;
}

// --- D-21/CL-04: serving-version ledger types (mirror routers/training.py's
// GET /training/serving/{dev_id} response body exactly — see 07-07-PLAN.md). ---
interface ServingLegStates {
  behavior: string;
  voice: string;
  thinking: string;
}

interface ServingInfo {
  version: number | null;
  path: string;
  path_exists: boolean;
  adapter_sha256: string | null;
  triad_verdict: string;
  legs: ServingLegStates | null;
  n_train: number | null;
  corpus_sha256: string | null;
  realised_heldout: number | null;
  promoted_at: string | null;
  record: string | null;
  record_status: string;
}

interface VersionLedgerEntry {
  version: number;
  promoted: boolean;
  triad_verdict: string;
  blocking_legs: string[];
  is_serving: boolean;
}

interface ServingLedger {
  dev_id: string;
  serving: ServingInfo | null;
  versions: VersionLedgerEntry[];
  why_null: string | null;
}

const LEG_LABELS: Array<{ key: keyof ServingLegStates; labelKey: StringKey }> = [
  { key: 'behavior', labelKey: 'servingLegBehavior' },
  { key: 'voice', labelKey: 'servingLegVoice' },
  { key: 'thinking', labelKey: 'servingLegThinking' },
];

// Serving-version diagnostic enum tokens (backend emits stable upper-case
// tokens; they are test-asserted so the backend is not changed). Rendered via
// tokenLabel with a raw-token fallback for anything unmapped.
const SERVING_TOKEN_KEYS: Record<string, StringKey> = {
  PASS: 'servingTokPass',
  FAIL: 'servingTokFail',
  REFUSE: 'servingTokRefuse',
  UNKNOWN: 'servingUnknown',
  OK: 'servingTokOk',
  PENDING: 'servingTokPending',
  LOADED: 'servingTokLoaded',
  ABSENT: 'servingTokAbsent',
  MALFORMED: 'servingTokMalformed',
  MISSING: 'servingTokMissing',
  PROMOTED: 'servingTokPromoted',
};

// Read-only display only — no destructive action here, so this never uses
// .btn-destructive (that class is reserved exclusively for Revoke & Delete,
// per this file's header comment). Verdict emphasis uses text/emoji, the
// same convention routers/training.py's own notifier text already uses
// (✅/🚫), rather than the reserved --color-destructive token.
const ServingVersionSection: React.FC<{ ledger: ServingLedger | null; error: string | null }> = ({
  ledger,
  error,
}) => {
  const { t } = useT();
  const tokenLabel = (tok: string | null | undefined): string => {
    const raw = String(tok ?? '');
    const key = SERVING_TOKEN_KEYS[raw.toUpperCase()];
    return key ? t(key) : raw;
  };
  if (error) {
    return (
      <div className="settings-section">
        <p className="settings-section__label">{t('servingVersionLabel')}</p>
        <div className="standalone-error" role="alert">
          {error}
        </div>
      </div>
    );
  }
  if (!ledger) {
    // Still loading — render nothing rather than a misleading empty state.
    return null;
  }

  const { serving, versions, why_null } = ledger;
  const blocked = versions.filter((v) => !v.promoted);

  return (
    <div className="settings-section">
      <p className="settings-section__label">{t('servingVersionLabel')}</p>
      {!serving ? (
        <p className="standalone-body">{why_null ? t('servingNoAdapterActivated') : t('servingNothingServing')}</p>
      ) : (
        <>
          <p className="standalone-body">
            <strong>
              v{serving.version ?? '?'} — {tokenLabel(serving.triad_verdict)}
            </strong>
            {serving.record_status !== 'LOADED' && (
              <> &nbsp;<em>{t('servingRecordStatus').replace('{status}', tokenLabel(serving.record_status))}</em></>
            )}
            {!serving.path_exists && <> &nbsp;<em>{t('servingPathMissing')}</em></>}
          </p>
          <ul className="settings-helper-text" style={{ listStyle: 'none', padding: 0, margin: 0 }}>
            {LEG_LABELS.map(({ key, labelKey }) => (
              <li key={key}>
                {t(labelKey)}: {serving.legs ? tokenLabel(serving.legs[key]) : t('servingLegUnknown')}
              </li>
            ))}
          </ul>
          <p className="settings-helper-text">
            n_train: {serving.n_train ?? t('servingUnknown')} · corpus:{' '}
            {serving.corpus_sha256 ? serving.corpus_sha256.slice(0, 12) : t('servingUnknown')} · held-out:{' '}
            {serving.realised_heldout ?? t('servingUnknown')}
          </p>
        </>
      )}

      {blocked.length > 0 && (
        <div style={{ marginTop: 8 }}>
          <p className="settings-section__label">{t('servingRegisteredNotPromoted')}</p>
          <ul className="settings-helper-text" style={{ listStyle: 'none', padding: 0, margin: 0 }}>
            {blocked.map((v) => (
              <li key={v.version}>
                v{v.version} — {tokenLabel(v.triad_verdict)}
                {v.blocking_legs.length > 0 ? ` ${t('servingBlocked').replace('{legs}', v.blocking_legs.join(', '))}` : ''}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};

const SettingsPanel: React.FC = () => {
  const { t } = useT();
  const [deliveryMode, setDeliveryMode] = useState(DELIVERY_MODE_DEFAULT);
  const [diffDepth, setDiffDepth] = useState(DIFF_DEPTH_DEFAULT);
  // CRON-06: Discord DM toggle for scheduled-task pings — per-dev config,
  // default on (matches capture/config.py's CAPTURE_CONFIG_DEFAULTS).
  // In-app notifications are always on and have no toggle.
  const [discordNotifyEnabled, setDiscordNotifyEnabled] = useState(true);
  const [configError, setConfigError] = useState<string | null>(null);
  const [restartNotice, setRestartNotice] = useState<string | null>(null);
  // The twin's own name (e.g. "S2"), shown in the window title. Editable here
  // and persisted via floatingAPI.setTwinName (userData/twin-user.json).
  const [twinName, setTwinName] = useState('S2');
  // The developer's own name (the human), persisted via floatingAPI.setDisplayName
  // on Save (userName in twin-settings.json -> TWIN_DEV_DISPLAY_NAME).
  const [userName, setUserName] = useState('');
  // Curated overview — "what the twin talks about" (its real projects/work).
  // Stored server-side; grounds broad questions so the twin answers completely
  // instead of narrowing to one project or inventing fake ones.
  const [overview, setOverview] = useState('');
  // Staged-form model: edits update local state only; the bottom Save button
  // persists everything at once, Cancel discards. `baseline` holds the
  // last-loaded/saved values so we can detect changes and revert on Cancel.
  const [baseline, setBaseline] = useState({
    deliveryMode: DELIVERY_MODE_DEFAULT,
    diffDepth: DIFF_DEPTH_DEFAULT,
    discordNotifyEnabled: true,
    twinName: 'S2',
    userName: '',
    overview: '',
    ttsVoice: '',
    ttsSayVoiceJa: '',
    ttsEngine: 'auto',
    ttsKittenVoice: '',
    sttLanguage: 'follow',
    language: 'en',
    voxtralEnabled: false,
    gender: '' as Gender,
    ttsEnabled: true,
  });
  const [saving, setSaving] = useState(false);
  // Optional Mistral key (Voxtral TTS). Write-only: the main process never
  // echoes the key back, so the field only ever shows "a key is saved".
  const [mistralInput, setMistralInput] = useState('');
  const [mistralSaved, setMistralSaved] = useState(false);
  // Optional Discord bot. Token is write-only like the Mistral key (main never
  // echoes it back; only discordBotTokenSet). Owner id + enable persist immediately;
  // all of it applies the next time the managed backend starts.
  const [discordTokenInput, setDiscordTokenInput] = useState('');
  const [discordTokenSaved, setDiscordTokenSaved] = useState(false);
  const [discordOwnerId, setDiscordOwnerId] = useState('');
  const [discordBotEnabled, setDiscordBotEnabled] = useState(false);
  // Lip-sync (mouth-flap while speaking). Default ON; persists immediately.
  const [lipSync, setLipSync] = useState(true);
  const [repoObservation, setRepoObservation] = useState(false);
  // Spoken replies (TTS) master switch (staged; persisted on Save). Default ON.
  const [ttsEnabled, setTtsEnabled] = useState(true);
  // Default/local macOS `say` voice ('' = system default / Samantha).
  const [ttsVoice, setTtsVoice] = useState<string>('');
  // macOS `say` JAPANESE voice ('' = backend default, Kyoko).
  const [ttsSayVoiceJa, setTtsSayVoiceJa] = useState<string>('');
  // TTS engine override: 'auto' (backend decides) | 'say' (macOS) | 'kitten' (KittenTTS neural).
  const [ttsEngine, setTtsEngine] = useState<string>('auto');
  // KittenTTS voice ('' = backend default expr-voice-5-f).
  const [ttsKittenVoice, setTtsKittenVoice] = useState<string>('');
  // Voice-input (STT / Whisper) language: 'follow' = follow the app UI language
  // (default) | 'auto' = Whisper autodetect | an ISO code = force that language.
  const [sttLanguage, setSttLanguage] = useState<string>('follow');
  const [language, setLanguage] = useState<string>('en');
  // Opt-in Voxtral TTS (staged). Only wins when ALSO a Mistral key is saved.
  const [voxtralEnabled, setVoxtralEnabled] = useState(false);
  // Developer gender (staged): seeds matching default voices, fill-when-empty.
  const [gender, setGender] = useState<Gender>('');
  const [trainingRecipe, setTrainingRecipe] = useState<'standard' | 'grpo'>('standard');
  // Optional local-backend config (advanced) + read-only runner state.
  const [backendPython, setBackendPython] = useState('');
  const [backendDir, setBackendDir] = useState('');
  const [watchDir, setWatchDir] = useState('');
  const [backendStatus, setBackendStatus] = useState<{ state: string; message: string }>({
    state: 'disabled',
    message: '',
  });

  const [consents, setConsents] = useState<ConsentRecord[]>([]);
  const [consentError, setConsentError] = useState<string | null>(null);
  const [confirmingRepo, setConfirmingRepo] = useState<string | null>(null);
  const [revoking, setRevoking] = useState(false);

  // D-21/CL-04 (07-07): the serving-version ledger — read-only, loaded once
  // on mount via the SAME three-layer relay every other channel here uses
  // (floatingAPI -> ipcMain.handle -> twinFetch), never a direct fetch().
  const [servingLedger, setServingLedger] = useState<ServingLedger | null>(null);
  const [servingError, setServingError] = useState<string | null>(null);

  // Twin avatar photo upload (persists immediately via save-avatar-image,
  // independent of the staged Save/Cancel form).
  const [avatarPreview, setAvatarPreview] = useState<string | null>(null);
  const [avatarSaving, setAvatarSaving] = useState(false);
  const [avatarError, setAvatarError] = useState<string | null>(null);
  const avatarInputRef = useRef<HTMLInputElement>(null);

  // Optional second frame (mouth open) — presence of this frame is what
  // enables lip-sync; absence = speaking-rings only.
  const [avatarOpenPreview, setAvatarOpenPreview] = useState<string | null>(null);
  const [avatarOpenSaving, setAvatarOpenSaving] = useState(false);
  const [avatarOpenError, setAvatarOpenError] = useState<string | null>(null);
  const avatarOpenInputRef = useRef<HTMLInputElement>(null);

  const api = (window as any).floatingAPI;

  const handleAvatarFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const input = e.target;
    const file = input.files?.[0];
    if (!file) return;
    const nameExt = (file.name.split('.').pop() || '').toLowerCase();
    const mimeExt = (file.type.split('/')[1] || '').toLowerCase();
    const pick = (s: string) => (/^(png|jpe?g|webp)$/.test(s) ? s : '');
    const ext = pick(nameExt) || pick(mimeExt) || 'png';
    setAvatarSaving(true);
    setAvatarError(null);
    try {
      const buf = await file.arrayBuffer();
      const res = await api?.saveAvatarImage?.(buf, ext);
      if (res?.status === 'ok' && res.dataUrl) {
        setAvatarPreview(res.dataUrl);
        // A new resting avatar invalidates the old mouth-open frame (main.js
        // clears it), so reflect "lip-sync off" in the UI.
        setAvatarOpenPreview(null);
        setAvatarOpenError(null);
      } else if (res?.error) {
        setAvatarError(res.message || t('settingsCouldNotSaveImage'));
      } else {
        setAvatarError(t('settingsCouldNotSaveImage'));
      }
    } catch (err: any) {
      setAvatarError(err?.message || t('settingsCouldNotSaveImage'));
    } finally {
      setAvatarSaving(false);
      input.value = '';
    }
  };

  const handleAvatarOpenFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const input = e.target;
    const file = input.files?.[0];
    if (!file) return;
    const nameExt = (file.name.split('.').pop() || '').toLowerCase();
    const mimeExt = (file.type.split('/')[1] || '').toLowerCase();
    const pick = (s: string) => (/^(png|jpe?g|webp)$/.test(s) ? s : '');
    const ext = pick(nameExt) || pick(mimeExt) || 'png';
    setAvatarOpenSaving(true);
    setAvatarOpenError(null);
    try {
      const buf = await file.arrayBuffer();
      const res = await api?.saveAvatarOpenImage?.(buf, ext);
      if (res?.status === 'ok' && res.dataUrl) {
        setAvatarOpenPreview(res.dataUrl);
      } else if (res?.error) {
        setAvatarOpenError(res.message || t('settingsCouldNotSaveImage'));
      } else {
        setAvatarOpenError(t('settingsCouldNotSaveImage'));
      }
    } catch (err: any) {
      setAvatarOpenError(err?.message || t('settingsCouldNotSaveImage'));
    } finally {
      setAvatarOpenSaving(false);
      input.value = '';
    }
  };

  const handleRemoveOpen = async () => {
    setAvatarOpenSaving(true);
    setAvatarOpenError(null);
    try {
      const res = await api?.clearAvatarOpenImage?.();
      if (res?.error) {
        setAvatarOpenError(res.message || t('settingsCouldNotRemove'));
      } else {
        setAvatarOpenPreview(null);
      }
    } catch (err: any) {
      setAvatarOpenError(err?.message || t('settingsCouldNotRemove'));
    } finally {
      setAvatarOpenSaving(false);
    }
  };

  const loadConfig = () => {
    if (!api?.getCaptureConfig) return;
    api
      .getCaptureConfig(DEV_ID)
      .then((res: any) => {
        if (!res || res.error) return;
        // Only override the default when the saved config actually carries a
        // value — the UI-SPEC defaults above stand in for "no saved config
        // exists yet" (Warning #4: never silently reset to default when a
        // saved value IS present).
        const dm = res.deliveryMode || DELIVERY_MODE_DEFAULT;
        const dd = res.diffDepth || DIFF_DEPTH_DEFAULT;
        const dn = typeof res.discordNotifyEnabled === 'boolean' ? res.discordNotifyEnabled : true;
        setDeliveryMode(dm);
        setDiffDepth(dd);
        setDiscordNotifyEnabled(dn);
        // Baseline tracks the persisted values (for dirty-check + Cancel revert).
        setBaseline((b) => ({ ...b, deliveryMode: dm, diffDepth: dd, discordNotifyEnabled: dn }));
      })
      .catch(() => {});
  };

  const loadConsents = () => {
    if (!api?.listConsents) return;
    api
      .listConsents(DEV_ID)
      .then((res: any) => {
        if (!res || res.error) {
          setConsentError(t('settingsConsentListError'));
          return;
        }
        setConsentError(null);
        const rows: ConsentRecord[] = Object.entries(res as Record<string, any>)
          .map(([repo, record]) => ({
            repo,
            consented_at: record?.consented_at ?? null,
            revoked_at: record?.revoked_at ?? null,
          }))
          .filter((row) => row.consented_at && !row.revoked_at);
        setConsents(rows);
      })
      .catch(() => setConsentError(t('settingsConsentListError')));
  };

  const loadServingVersion = () => {
    if (!api?.getServingVersion) return;
    api
      .getServingVersion(DEV_ID)
      .then((res: any) => {
        if (!res || res.error) {
          setServingError(t('settingsServingError'));
          return;
        }
        setServingError(null);
        setServingLedger(res as ServingLedger);
      })
      .catch(() => setServingError(t('settingsServingError')));
  };

  useEffect(() => {
    loadConfig();
    loadConsents();
    loadServingVersion();
    // Seed the preview with the CURRENT saved avatar so reopening Settings
    // shows the real twin, not the bundled default.
    api?.getAvatarImage?.()?.then((r: any) => {
      if (r?.dataUrl) setAvatarPreview(r.dataUrl);
    })?.catch(() => {});
    // Seed the optional mouth-open frame too (its presence = lip-sync on).
    api?.getAvatarOpenImage?.()?.then((r: any) => {
      setAvatarOpenPreview(r?.dataUrl || null);
    })?.catch(() => {});
    api?.getLocalSettings?.().then((ls: any) => {
      if (ls && ls.mistralApiKeySet) setMistralSaved(true);
      if (ls && ls.discordBotTokenSet) setDiscordTokenSaved(true);
      if (ls && typeof ls.discordOwnerId === 'string') setDiscordOwnerId(ls.discordOwnerId);
      if (ls && typeof ls.discordBotEnabled === 'boolean') setDiscordBotEnabled(ls.discordBotEnabled);
      if (ls && typeof ls.lipSync === 'boolean') setLipSync(ls.lipSync);
      if (ls && typeof ls.repoObservation === 'boolean') setRepoObservation(ls.repoObservation);
      if (ls && typeof ls.userName === 'string') {
        setUserName(ls.userName);
        setBaseline((b) => ({ ...b, userName: ls.userName }));
      }
      if (ls && typeof ls.ttsVoice === 'string') {
        setTtsVoice(ls.ttsVoice);
        setBaseline((b) => ({ ...b, ttsVoice: ls.ttsVoice }));
      }
      if (ls && typeof ls.ttsSayVoiceJa === 'string') {
        setTtsSayVoiceJa(ls.ttsSayVoiceJa);
        setBaseline((b) => ({ ...b, ttsSayVoiceJa: ls.ttsSayVoiceJa }));
      }
      const eng = (ls && (ls.ttsEngine === 'say' || ls.ttsEngine === 'kitten')) ? ls.ttsEngine : 'auto';
      setTtsEngine(eng);
      setBaseline((b) => ({ ...b, ttsEngine: eng }));
      const kv = (ls && typeof ls.ttsKittenVoice === 'string') ? ls.ttsKittenVoice : '';
      setTtsKittenVoice(kv);
      setBaseline((b) => ({ ...b, ttsKittenVoice: kv }));
      // null/''/'follow'/unknown -> 'follow'; an explicit stored value is kept as-is.
      const te = (ls && typeof ls.ttsEnabled === 'boolean') ? ls.ttsEnabled : true;
      setTtsEnabled(te);
      setBaseline((b) => ({ ...b, ttsEnabled: te }));
      const sl = (ls && typeof ls.sttLanguage === 'string' && STT_SETTING_VALUES.includes(ls.sttLanguage)) ? ls.sttLanguage : 'follow';
      setSttLanguage(sl);
      setBaseline((b) => ({ ...b, sttLanguage: sl }));
      const lng = (ls && typeof ls.language === 'string' && ls.language) ? ls.language : 'en';
      setLanguage(lng);
      setBaseline((b) => ({ ...b, language: lng }));
      const vx = !!(ls && ls.voxtralEnabled === true);
      setVoxtralEnabled(vx);
      setBaseline((b) => ({ ...b, voxtralEnabled: vx }));
      const gd: Gender = (ls && (ls.gender === 'male' || ls.gender === 'female')) ? ls.gender : '';
      setGender(gd);
      setBaseline((b) => ({ ...b, gender: gd }));
      if (ls) {
        const r = (ls.trainingRecipe === 'standard' || ls.trainingRecipe === 'grpo')
          ? ls.trainingRecipe
          : (ls.grpoTraining ? 'grpo' : 'standard');
        setTrainingRecipe(r);
      }
      if (ls && typeof ls.backendPython === 'string') setBackendPython(ls.backendPython);
      if (ls && typeof ls.backendDir === 'string') setBackendDir(ls.backendDir);
      if (ls && typeof ls.watchDir === 'string') setWatchDir(ls.watchDir);
    }).catch(() => {});
    api?.getBackendStatus?.()?.then((st: any) => {
      if (st && typeof st.state === 'string') setBackendStatus({ state: st.state, message: String(st.message || '') });
    })?.catch(() => {});
    api
      ?.getTwinName?.()
      .then((n: string) => {
        if (n) {
          setTwinName(n);
          setBaseline((b) => ({ ...b, twinName: n }));
        }
      })
      .catch(() => {});
    api
      ?.getTwinOverview?.()
      .then((ov: string) => {
        const o = ov || '';
        setOverview(o);
        setBaseline((b) => ({ ...b, overview: o }));
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Change handlers stage edits locally only — nothing persists until Save.
  const handleDeliveryModeChange = (value: string) => {
    setDeliveryMode(value);
    setConfigError(null);
  };
  const handleDiffDepthChange = (value: string) => {
    setDiffDepth(value);
    setConfigError(null);
  };
  const handleDiscordNotifyChange = (value: boolean) => {
    setDiscordNotifyEnabled(value);
    setConfigError(null);
  };

  // Platform-aware voice model. isMac comes from preload (process.platform).
  const isMac = api?.isMac === true;
  // Voxtral (opt-in toggle AND a saved Mistral key) overrides the say/kitten engines.
  const voxtralWins = voxtralEnabled && mistralSaved;
  // Effective engine: off-mac there is no `say`, so it is always KittenTTS; on mac
  // 'auto'/unset display as the macOS voice.
  const effectiveEngine = !isMac ? 'kitten' : (ttsEngine === 'kitten' ? 'kitten' : 'say');
  // Convenience seed: a gender change fills each voice field that is currently
  // EMPTY with a matching default (all three, so it fits whichever engine ends up
  // active); a non-empty (explicit) choice is never overwritten. The backend has
  // its own fallbacks. Same helper as onboarding (SetupFlow).
  const handleGenderChange = (g: Gender) => {
    setGender(g);
    const seed = genderSeedPatch(g, { ttsVoice, ttsSayVoiceJa, ttsKittenVoice });
    if (seed.ttsVoice) setTtsVoice(seed.ttsVoice);
    if (seed.ttsSayVoiceJa) setTtsSayVoiceJa(seed.ttsSayVoiceJa);
    if (seed.ttsKittenVoice) setTtsKittenVoice(seed.ttsKittenVoice);
  };

  // Has anything in the staged form changed vs. the persisted baseline?
  const normalizedTwinName = (twinName || '').trim() || 'S2';
  const normalizedUserName = (userName || '').trim();
  const isDirty =
    normalizedUserName !== baseline.userName ||
    deliveryMode !== baseline.deliveryMode ||
    diffDepth !== baseline.diffDepth ||
    discordNotifyEnabled !== baseline.discordNotifyEnabled ||
    normalizedTwinName !== baseline.twinName ||
    overview !== baseline.overview ||
    ttsVoice !== baseline.ttsVoice ||
    ttsSayVoiceJa !== baseline.ttsSayVoiceJa ||
    ttsEngine !== baseline.ttsEngine ||
    ttsKittenVoice !== baseline.ttsKittenVoice ||
    sttLanguage !== baseline.sttLanguage ||
    language !== baseline.language ||
    voxtralEnabled !== baseline.voxtralEnabled ||
    gender !== baseline.gender ||
    ttsEnabled !== baseline.ttsEnabled;

  // Save ALL changed settings at once, then close. On any failure, surface the
  // error and keep the panel open so nothing is silently lost.
  const handleSave = () => {
    if (saving) return;
    setSaving(true);
    setConfigError(null);
    setRestartNotice(null);
    const n = normalizedTwinName;
    const voiceChanged = ttsVoice !== baseline.ttsVoice;
    const jaVoiceChanged = ttsSayVoiceJa !== baseline.ttsSayVoiceJa;
    const engineChanged = ttsEngine !== baseline.ttsEngine;
    const kittenVoiceChanged = ttsKittenVoice !== baseline.ttsKittenVoice;
    const sttLangChanged = sttLanguage !== baseline.sttLanguage;
    const languageChanged = language !== baseline.language;
    const voxtralChanged = voxtralEnabled !== baseline.voxtralEnabled;
    const genderChanged = gender !== baseline.gender;
    const ttsEnabledChanged = ttsEnabled !== baseline.ttsEnabled;
    const tasks: Array<Promise<any>> = [
      Promise.resolve(
        api?.setCaptureConfig?.({ dev_id: DEV_ID, deliveryMode, diffDepth, discordNotifyEnabled })
      ),
    ];
    if (n !== baseline.twinName) tasks.push(Promise.resolve(api?.setTwinName?.(n)));
    if (normalizedUserName !== baseline.userName) tasks.push(Promise.resolve(api?.setDisplayName?.(normalizedUserName)));
    if (overview !== baseline.overview) tasks.push(Promise.resolve(api?.setTwinOverview?.(overview)));
    if (voiceChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ ttsVoice: ttsVoice || null })));
    if (jaVoiceChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ ttsSayVoiceJa: ttsSayVoiceJa || null })));
    if (engineChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ ttsEngine: ttsEngine === 'auto' ? null : ttsEngine })));
    if (kittenVoiceChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ ttsKittenVoice: ttsKittenVoice || null })));
    if (sttLangChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ sttLanguage: sttLanguage || 'follow' })));
    if (languageChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ language })));
    if (voxtralChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ voxtralEnabled })));
    if (genderChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ gender })));
    if (ttsEnabledChanged) tasks.push(Promise.resolve(api?.setLocalSettings?.({ ttsEnabled })));
    Promise.all(
      tasks.map((p) =>
        p.then((r: any) => (r && r.error ? { error: true } : { ok: true })).catch(() => ({ error: true }))
      )
    ).then(async (results) => {
      setSaving(false);
      if (results.some((r: any) => r && r.error)) {
        setConfigError(t('settingsConfigError'));
        return;
      }
      setTwinName(n);
      setUserName(normalizedUserName);
      setBaseline({ deliveryMode, diffDepth, discordNotifyEnabled, twinName: n, userName: normalizedUserName, overview, ttsVoice, ttsSayVoiceJa, ttsEngine, ttsKittenVoice, sttLanguage, language, voxtralEnabled, gender, ttsEnabled });
      // The local TTS voice/engine is read when the backend spawns, so a running
      // (managed) backend keeps the old one until it restarts. Offer that
      // via a native dialog before closing Settings. STT language is NOT here:
      // it applies live per-request via the X-STT-Language header, so a change
      // to it needs no backend restart.
      const needsBackendRestart = voiceChanged || engineChanged || kittenVoiceChanged || jaVoiceChanged || voxtralChanged;
      if (needsBackendRestart) {
        let restartRes;
        try { restartRes = await api?.promptRestartBackend?.(); } catch (_) { restartRes = null; }
        // The app does NOT manage the backend (external/user-run): the native
        // restart dialog never ran, so tell the user to restart it themselves
        // and keep the panel open. The save already succeeded — informational,
        // not an error.
        if (restartRes && restartRes.managed === false) {
          setRestartNotice(t('settingsRestartManual'));
          return;
        }
      }
      window.close();
    });
  };

  // Discard staged edits and close (destructive per-repo actions below are
  // immediate and unaffected).
  const handleCancel = () => {
    setRestartNotice(null);
    window.close();
  };

  // Persists to userData/twin-settings.json via the local-settings channel
  // (separately from the Save/Cancel form above), on blur / Enter only — never
  // per keystroke, so a half-typed key is never saved. An empty field is a
  // no-op (use Remove to clear). The field clears after a successful save.
  const handleMistralCommit = () => {
    const trimmed = mistralInput.trim();
    if (!trimmed) return;
    api?.setLocalSettings?.({ mistralApiKey: trimmed })?.then((ls: any) => {
      setMistralSaved(Boolean(ls && ls.mistralApiKeySet));
      if (!ls || ls.saved !== false) setMistralInput('');
    });
  };
  // WR-01: the interpreter / folder are chosen ONLY through native pickers in
  // the main process; the renderer never writes these keys.
  const handlePickBackendPython = async () => {
    const r = await api?.pickBackendPython?.();
    if (r && r.ok && typeof r.path === 'string') setBackendPython(r.path);
  };
  const handlePickBackendDir = async () => {
    const r = await api?.pickBackendDir?.();
    if (r && r.ok && typeof r.path === 'string') setBackendDir(r.path);
  };
  const handlePickWatchDir = async () => {
    const r = await api?.pickWatchDir?.();
    if (r && r.ok && typeof r.path === 'string') setWatchDir(r.path);
  };
  const handleMistralRemove = () => {
    setMistralInput('');
    api?.setLocalSettings?.({ mistralApiKey: '' })?.then((ls: any) => {
      if (!ls || ls.saved !== false) setMistralSaved(false);
    });
  };
  // Discord bot token: same write-only contract as the Mistral key above.
  const handleDiscordTokenCommit = () => {
    const trimmed = discordTokenInput.trim();
    if (!trimmed) return;
    api?.setLocalSettings?.({ discordBotToken: trimmed })?.then((ls: any) => {
      setDiscordTokenSaved(Boolean(ls && ls.discordBotTokenSet));
      if (!ls || ls.saved !== false) setDiscordTokenInput('');
    });
  };
  const handleDiscordTokenRemove = () => {
    setDiscordTokenInput('');
    api?.setLocalSettings?.({ discordBotToken: '' })?.then((ls: any) => {
      if (!ls || ls.saved !== false) setDiscordTokenSaved(false);
    });
  };
  const handleDiscordOwnerChange = (raw: string) => {
    const digits = raw.replace(/[^0-9]/g, '').slice(0, 20);
    setDiscordOwnerId(digits);
    api?.setLocalSettings?.({ discordOwnerId: digits || null });
  };
  const handleRepoObservationChange = (checked: boolean) => {
    setRepoObservation(checked);
    api?.setLocalSettings?.({ repoObservation: checked });
  };

  const handleLipSyncChange = (checked: boolean) => {
    setLipSync(checked);
    api?.setLocalSettings?.({ lipSync: checked });
  };
  const handleDiscordEnabledChange = (checked: boolean) => {
    setDiscordBotEnabled(checked);
    api?.setLocalSettings?.({ discordBotEnabled: checked });
  };

  const handleRevokeConfirm = (repo: string) => {
    if (revoking) return;
    setRevoking(true);
    setConsentError(null);
    api
      ?.revokeConsent({ dev_id: DEV_ID, repo })
      .then((res: any) => {
        setRevoking(false);
        setConfirmingRepo(null);
        if (res && res.error) {
          setConsentError(t('settingsRevokeError'));
          return;
        }
        loadConsents();
      })
      .catch(() => {
        setRevoking(false);
        setConsentError(t('settingsRevokeError'));
      });
  };

  const handleRedoOnboarding = () => api?.openOnboarding?.();
  // No-reset: opens the questionnaire where the user left off.
  const handleLaunchQuestionnaire = () => api?.launchQuestionnaire?.();

  return (
    <div className="standalone-shell" role="main">
      <h1 className="standalone-heading">{t('settingsHeading')}</h1>

      {configError && (
        <div className="standalone-error" role="alert">
          {configError}
        </div>
      )}
      {restartNotice && (
        <div className="shell-banner shell-banner--info" role="status">
          {restartNotice}
        </div>
      )}

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsYourNameLabel')}</p>
        <input
          className="free-text-input no-drag"
          aria-label={t('settingsYourNameLabel')}
          placeholder="Shibasuke"
          value={userName}
          maxLength={64}
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => setUserName(e.target.value)}
        />
        <p className="settings-helper-text">
          {t('settingsYourNameHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsTwinNameLabel')}</p>
        <input
          className="free-text-input no-drag"
          aria-label={t('settingsTwinNameLabel')}
          placeholder="S2"
          value={twinName}
          maxLength={24}
          onChange={(e) => setTwinName(e.target.value)}
        />
        <p className="settings-helper-text">
          {t('settingsTwinNameHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsAvatarLabel')}</p>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <img
            src={avatarPreview || avatar}
            alt={t('settingsAvatarAlt')}
            width={56}
            height={56}
            style={{ borderRadius: 8, flexShrink: 0, objectFit: 'cover' }}
          />
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="no-drag"
            ref={avatarInputRef}
            onChange={handleAvatarFile}
            style={{ display: 'none' }}
          />
          <button
            type="button"
            className="btn-secondary no-drag"
            aria-label={t('settingsChangeAvatarAria')}
            disabled={avatarSaving}
            onClick={() => avatarInputRef.current?.click()}
          >
            {avatarSaving ? t('settingsUploading') : t('settingsUploadPhoto')}
          </button>
        </div>
        {avatarError && (
          <div className="standalone-error" role="alert">
            {avatarError}
          </div>
        )}
        <p className="settings-helper-text">
          {t('settingsAvatarHelp')}
        </p>

        <label className="settings-helper-text no-drag switch-row" style={{ marginTop: 12 }}>
          <span className="switch">
            <input
              type="checkbox"
              checked={lipSync}
              onChange={(e) => handleLipSyncChange(e.target.checked)}
            />
            <span className="switch__track" aria-hidden="true" />
            <span className="switch__thumb" aria-hidden="true" />
          </span>
          <span>{t('lipSyncLabel')}</span>
        </label>

        <p className="settings-section__label" style={{ marginTop: 12 }}>
          {t('settingsMouthOpenLabel')}
        </p>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {avatarOpenPreview || lipSync ? (
            <img
              src={avatarOpenPreview || avatarOpenDefault}
              alt={t('settingsMouthOpenAlt')}
              width={56}
              height={56}
              style={{ borderRadius: 8, flexShrink: 0, objectFit: 'cover' }}
            />
          ) : (
            <div
              aria-hidden="true"
              style={{
                width: 56,
                height: 56,
                flexShrink: 0,
                borderRadius: 8,
                border: '1px dashed rgba(255,255,255,0.22)',
                background: 'rgba(255,255,255,0.05)',
              }}
            />
          )}
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="no-drag"
            ref={avatarOpenInputRef}
            onChange={handleAvatarOpenFile}
            style={{ display: 'none' }}
          />
          <button
            type="button"
            className="btn-secondary no-drag"
            aria-label={t('settingsUploadMouthOpenAria')}
            disabled={avatarOpenSaving}
            onClick={() => avatarOpenInputRef.current?.click()}
          >
            {avatarOpenSaving ? t('settingsUploading') : t('settingsUploadMouthOpen')}
          </button>
          {avatarOpenPreview && (
            <button
              type="button"
              className="btn-secondary no-drag"
              aria-label={t('settingsRemoveMouthOpenAria')}
              disabled={avatarOpenSaving}
              onClick={handleRemoveOpen}
            >
              {t('removeOpenImage')}
            </button>
          )}
        </div>
        {avatarOpenError && (
          <div className="standalone-error" role="alert">
            {avatarOpenError}
          </div>
        )}
        <p className="settings-helper-text">
          {t('settingsMouthOpenHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsOverviewLabel')}</p>
        <textarea
          className="free-text-input no-drag"
          aria-label={t('settingsOverviewAria')}
          placeholder={t('settingsOverviewPlaceholder')}
          value={overview}
          rows={6}
          onChange={(e) => setOverview(e.target.value)}
        />
        <p className="settings-helper-text">
          {t('settingsOverviewHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('mistralLabel')}</p>
        <input
          type="password"
          className="free-text-input no-drag"
          aria-label={t('settingsMistralAria')}
          placeholder={t('mistralPlaceholder')}
          value={mistralInput}
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => setMistralInput(e.target.value)}
          onBlur={handleMistralCommit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              handleMistralCommit();
            }
          }}
        />
        {mistralSaved && (
          <p className="settings-helper-text">
            {t('mistralSaved')}{' '}
            <button type="button" className="btn-secondary" onClick={handleMistralRemove}>
              {t('mistralRemove')}
            </button>
          </p>
        )}
        <p className="settings-helper-text">
          {t('settingsMistralNote')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsDiscordBotLabel')}</p>
        <input
          type="password"
          className="free-text-input no-drag"
          aria-label={t('settingsDiscordTokenAria')}
          placeholder={t('settingsDiscordTokenPlaceholder')}
          value={discordTokenInput}
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => setDiscordTokenInput(e.target.value)}
          onBlur={handleDiscordTokenCommit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              handleDiscordTokenCommit();
            }
          }}
        />
        {discordTokenSaved && (
          <p className="settings-helper-text">
            {t('settingsDiscordTokenSaved')}{' '}
            <button type="button" className="btn-secondary" onClick={handleDiscordTokenRemove}>
              {t('settingsDiscordRemoveToken')}
            </button>
          </p>
        )}
        <input
          type="text"
          inputMode="numeric"
          className="free-text-input no-drag"
          aria-label={t('settingsDiscordOwnerAria')}
          placeholder={t('settingsDiscordOwnerPlaceholder')}
          value={discordOwnerId}
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => handleDiscordOwnerChange(e.target.value)}
        />
        <label className="settings-helper-text no-drag">
          <input
            type="checkbox"
            checked={discordBotEnabled}
            onChange={(e) => handleDiscordEnabledChange(e.target.checked)}
          />{' '}
          {t('settingsDiscordEnable')}
        </label>
        <p className="settings-helper-text">
          <button
            type="button"
            className="btn-secondary no-drag"
            onClick={() => api?.openDiscordDeveloperPortal?.()}
          >
            {t('settingsDiscordDevPortal')}
          </button>{' '}
          <button
            type="button"
            className="btn-secondary no-drag"
            aria-label={t('settingsDiscordStatusAria')}
            onClick={() => api?.openDiscordStatus?.()}
          >
            {t('settingsDiscordStatus')}
          </button>
        </p>
        <p className="settings-helper-text">
          {t('settingsDiscordHelp')}
        </p>
      </div>

      {/* Voice: Voxtral (enabled + Mistral key) > [macOS say | KittenTTS]. Off macOS
          there is no `say`, so only the KittenTTS voice picker is reachable. */}
      <div className="settings-section">
        <p className="settings-section__label">{t('settingsTtsEnabledLabel')}</p>
        <label className="settings-helper-text no-drag switch-row">
          <span className="switch">
            <input
              type="checkbox"
              checked={ttsEnabled}
              onChange={(e) => setTtsEnabled(e.target.checked)}
            />
            <span className="switch__track" aria-hidden="true" />
            <span className="switch__thumb" aria-hidden="true" />
          </span>
          <span>{t('settingsTtsEnabledLabel')}</span>
        </label>
        <p className="settings-helper-text">
          {t('settingsTtsEnabledHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('genderLabel')}</p>
        <select
          className="free-text-input no-drag"
          aria-label={t('genderLabel')}
          value={gender}
          onChange={(e) => handleGenderChange(e.target.value as Gender)}
        >
          <option value="">{t('genderUnset')}</option>
          <option value="male">{t('genderMale')}</option>
          <option value="female">{t('genderFemale')}</option>
        </select>
        <p className="settings-helper-text">{t('genderHelp')}</p>
      </div>

      <div className="settings-section">
        <label className="switch-row no-drag">
          <span className="switch">
            <input
              type="checkbox"
              checked={voxtralEnabled}
              onChange={(e) => setVoxtralEnabled(e.target.checked)}
            />
            <span className="switch__track" aria-hidden="true" />
            <span className="switch__thumb" aria-hidden="true" />
          </span>
          <span>{t('voxtralToggleLabel')}</span>
        </label>
        <p className="settings-helper-text">{t('voxtralToggleHelp')}</p>
        {voxtralWins && (
          <p className="settings-helper-text" role="status">{t('settingsVoxtralWinsBanner')}</p>
        )}
      </div>

      {!voxtralWins && (
        <>
          {isMac && (
            <div className="settings-section">
              <p className="settings-section__label">{t('settingsVoiceEngineLabel')}</p>
              <select
                className="free-text-input no-drag"
                aria-label={t('settingsVoiceEngineLabel')}
                value={effectiveEngine}
                onChange={(e) => {
                  // Staged only — persisted on Save (dirty-checked above).
                  setTtsEngine(e.target.value);
                }}
              >
                <option value="say">{t('settingsVoiceEngineSay')}</option>
                <option value="kitten">{t('settingsVoiceEngineKitten')}</option>
              </select>
              <p className="settings-helper-text">
                {t('settingsVoiceEngineHelp')}
              </p>
            </div>
          )}

          {effectiveEngine === 'kitten' && (
            <div className="settings-section">
              <p className="settings-section__label">{t('settingsKittenVoiceLabel')}</p>
              <select
                className="free-text-input no-drag"
                aria-label={t('settingsKittenVoiceLabel')}
                value={ttsKittenVoice}
                onChange={(e) => {
                  // Staged only — persisted on Save (dirty-checked above).
                  setTtsKittenVoice(e.target.value);
                }}
              >
                <option value="">{t('settingsKittenVoiceDefault')}</option>
                <option value="expr-voice-5-f">{t('settingsKittenFemale5')}</option>
                <option value="expr-voice-5-m">{t('settingsKittenMale5')}</option>
                <option value="expr-voice-4-f">{t('settingsKittenFemale4')}</option>
                <option value="expr-voice-4-m">{t('settingsKittenMale4')}</option>
                <option value="expr-voice-3-f">{t('settingsKittenFemale3')}</option>
                <option value="expr-voice-3-m">{t('settingsKittenMale3')}</option>
                <option value="expr-voice-2-f">{t('settingsKittenFemale2')}</option>
                <option value="expr-voice-2-m">{t('settingsKittenMale2')}</option>
              </select>
              <p className="settings-helper-text">
                {t('settingsKittenVoiceHelp')}
              </p>
            </div>
          )}

          {isMac && effectiveEngine === 'say' && (
            <>
              <div className="settings-section">
                <p className="settings-section__label">{t('settingsTwinVoiceLabel')}</p>
                <select
                  className="free-text-input no-drag"
                  aria-label={t('settingsTwinVoiceLabel')}
                  value={ttsVoice}
                  onChange={(e) => {
                    // Staged only — persisted on Save (dirty-checked below).
                    setTtsVoice(e.target.value);
                  }}
                >
                  <option value="">{t('settingsTwinVoiceDefault')}</option>
                  <option value="Samantha">{t('settingsVoiceSamantha')}</option>
                  <option value="Alex">{t('settingsVoiceAlex')}</option>
                  <option value="Daniel">{t('settingsVoiceDaniel')}</option>
                  <option value="Karen">{t('settingsVoiceKaren')}</option>
                  <option value="Moira">{t('settingsVoiceMoira')}</option>
                  <option value="Rishi">{t('settingsVoiceRishi')}</option>
                  <option value="Kyoko">{t('settingsVoiceKyoko')}</option>
                </select>
                <p className="settings-helper-text">
                  {t('settingsTwinVoiceHelp')}
                </p>
              </div>

              {language === 'ja' && (
                <>
                  <div className="settings-section">
                    <p className="settings-section__label">{t('settingsJaVoiceLabel')}</p>
                    <select
                      className="free-text-input no-drag"
                      aria-label={t('settingsJaVoiceLabel')}
                      value={ttsSayVoiceJa}
                      onChange={(e) => {
                        // Staged only — persisted on Save (dirty-checked above).
                        setTtsSayVoiceJa(e.target.value);
                      }}
                    >
                      <option value="">{t('settingsJaVoiceDefault')}</option>
                      <option value="Otoya">{t('settingsJaVoiceOtoya')}</option>
                      <option value="Kyoko">{t('settingsJaVoiceKyoko')}</option>
                      <option value="Eddy">Eddy</option>
                      <option value="Reed">Reed</option>
                      <option value="Rocko">Rocko</option>
                      <option value="Grandpa">{t('settingsJaVoiceGrandpa')}</option>
                      <option value="Grandma">{t('settingsJaVoiceGrandma')}</option>
                      <option value="Sandy">Sandy</option>
                      <option value="Flo">Flo</option>
                      <option value="Shelley">Shelley</option>
                    </select>
                    <p className="settings-helper-text">
                      {t('settingsJaVoiceHelp')}
                    </p>
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsLanguageLabel')}</p>
        <select
          className="free-text-input no-drag"
          aria-label={t('settingsLanguageLabel')}
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
        >
          {LANGUAGES.map((l) => (
            <option key={l.code} value={l.code}>{l.label}</option>
          ))}
        </select>
        <p className="settings-helper-text">
          {t('settingsLanguageHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsSttLabel')}</p>
        <select
          className="free-text-input no-drag"
          aria-label={t('settingsSttLabel')}
          value={sttLanguage}
          onChange={(e) => {
            // Staged only — persisted on Save (dirty-checked above). Independent
            // of the TTS engine, so never disabled under KittenTTS.
            setSttLanguage(e.target.value);
          }}
        >
          <option value="follow">{t('settingsSttFollow')}</option>
          <option value="auto">{t('settingsSttAuto')}</option>
          {STT_EXPLICIT_OPTIONS.map((o) => (
            <option key={o.code} value={o.code}>{o.label}</option>
          ))}
        </select>
        <p className="settings-helper-text">
          {t('settingsSttHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsTrainingRecipeLabel')}</p>
        <select
          className="no-drag"
          value={trainingRecipe}
          onChange={(e) => {
            // Persisted immediately (like the other backend-spawn settings);
            // applies the next time the app starts the managed backend.
            const v = e.target.value === 'grpo' ? 'grpo' : 'standard';
            setTrainingRecipe(v);
            api?.setLocalSettings?.({ trainingRecipe: v });
          }}
        >
          <option value="standard">{t('settingsRecipeStandard')}</option>
          <option value="grpo">{t('settingsRecipeGrpo')}</option>
        </select>
        <p className="settings-helper-text">
          {t('settingsTrainingRecipeHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsLocalBackendLabel')}</p>
        <p className="settings-helper-text">
          {t('settingsBackendPython').replace('{path}', backendPython || t('settingsBackendPythonExample'))}{' '}
          <button type="button" className="btn-secondary no-drag" onClick={handlePickBackendPython}>
            {t('settingsChoose')}
          </button>
        </p>
        <p className="settings-helper-text">
          {t('settingsBackendFolder').replace('{path}', backendDir || t('settingsBackendFolderExample'))}{' '}
          <button type="button" className="btn-secondary no-drag" onClick={handlePickBackendDir}>
            {t('settingsChoose')}
          </button>
        </p>
        <p className="settings-helper-text">
          {t('settingsLocalBackendHelp')}
        </p>
        <p className="settings-helper-text">
          {t('settingsBackendStatus').replace('{status}', backendStatus.state)}
          {backendStatus.message ? ` — ${backendStatus.message}` : ''}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsDeliveryLabel')}</p>
        <div className="settings-radio-group" role="radiogroup" aria-label={t('settingsDeliveryAria')}>
          {DELIVERY_MODE_OPTIONS.map((opt) => (
            <label
              key={opt.value}
              className={
                deliveryMode === opt.value
                  ? 'settings-radio-option settings-radio-option--selected'
                  : 'settings-radio-option'
              }
            >
              <input
                type="radio"
                name="deliveryMode"
                value={opt.value}
                checked={deliveryMode === opt.value}
                onChange={() => handleDeliveryModeChange(opt.value)}
              />
              {t(opt.labelKey)}
            </label>
          ))}
        </div>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsDiffDepthLabel')}</p>
        <div className="settings-radio-group" role="radiogroup" aria-label={t('settingsDiffDepthAria')}>
          {DIFF_DEPTH_OPTIONS.map((opt) => (
            <label
              key={opt.value}
              className={
                diffDepth === opt.value
                  ? 'settings-radio-option settings-radio-option--selected'
                  : 'settings-radio-option'
              }
            >
              <input
                type="radio"
                name="diffDepth"
                value={opt.value}
                checked={diffDepth === opt.value}
                onChange={() => handleDiffDepthChange(opt.value)}
              />
              {t(opt.labelKey)}
            </label>
          ))}
        </div>
        <p className="settings-helper-text">
          {t('settingsDiffDepthHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsSchedNotifLabel')}</p>
        <div className="settings-radio-group" role="group" aria-label={t('settingsSchedNotifAria')}>
          <label
            className={
              discordNotifyEnabled
                ? 'settings-radio-option settings-radio-option--selected'
                : 'settings-radio-option'
            }
          >
            <input
              type="checkbox"
              checked={discordNotifyEnabled}
              onChange={(e) => handleDiscordNotifyChange(e.target.checked)}
            />
            {t('settingsSchedNotifToggle')}
          </label>
        </div>
        <p className="settings-helper-text">
          {t('settingsSchedNotifHelp')}
        </p>
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsRepoObsLabel')}</p>
        <label className="settings-helper-text no-drag switch-row">
          <span className="switch">
            <input
              type="checkbox"
              checked={repoObservation}
              onChange={(e) => handleRepoObservationChange(e.target.checked)}
            />
            <span className="switch__track" aria-hidden="true" />
            <span className="switch__thumb" aria-hidden="true" />
          </span>
          <span>{t('settingsRepoObsToggle')}</span>
        </label>
        <p className="settings-helper-text">
          {t('settingsRepoObsHelp')}
        </p>
        {repoObservation && (
          <>
            <p className="settings-helper-text">
              {t('settingsWatchFolder').replace('{path}', watchDir || t('settingsWatchFolderExample'))}{' '}
              <button type="button" className="btn-secondary no-drag" onClick={handlePickWatchDir}>
                {t('settingsChoose')}
              </button>
            </p>
            <p className="settings-helper-text">
              {t('settingsWatchFolderHelp')}
            </p>
          </>
        )}
      </div>

      <div className="settings-section">
        <p className="settings-section__label">{t('settingsConsentedLabel')}</p>
        {consentError && (
          <div className="standalone-error" role="alert">
            {consentError}
          </div>
        )}
        {consents.length === 0 && !consentError && (
          <p className="settings-helper-text">{t('settingsNoConsents')}</p>
        )}
        <div className="consent-list">
          {consents.map((row) =>
            confirmingRepo === row.repo ? (
              <div key={row.repo} className="consent-list__confirm">
                <p className="standalone-body">
                  {t('settingsRevokeConfirm').replace('{repo}', row.repo)}
                </p>
                <div className="consent-list__confirm-actions">
                  <button
                    type="button"
                    className="btn-secondary"
                    aria-label={t('settingsCancel')}
                    disabled={revoking}
                    onClick={() => setConfirmingRepo(null)}
                  >
                    {t('settingsCancel')}
                  </button>
                  <button
                    type="button"
                    className="btn-destructive"
                    aria-label={t('settingsConfirmRevokeAria').replace('{repo}', row.repo)}
                    disabled={revoking}
                    onClick={() => handleRevokeConfirm(row.repo)}
                  >
                    {t('settingsRevokeDelete')}
                  </button>
                </div>
              </div>
            ) : (
              <div key={row.repo} className="consent-list__row">
                <span className="consent-list__repo">{row.repo}</span>
                <button
                  type="button"
                  className="btn-destructive"
                  aria-label={t('settingsRevokeDeleteAria').replace('{repo}', row.repo)}
                  title={t('settingsRevokeDelete')}
                  onClick={() => setConfirmingRepo(row.repo)}
                >
                  {t('settingsRevokeDelete')}
                </button>
              </div>
            )
          )}
        </div>
      </div>

      <ServingVersionSection ledger={servingLedger} error={servingError} />

      <div className="settings-section">
        <button
          type="button"
          className="btn-secondary"
          aria-label={t('settingsLaunchQuestionnaire')}
          onClick={handleLaunchQuestionnaire}
        >
          {t('settingsLaunchQuestionnaire')}
        </button>
        <button
          type="button"
          className="btn-secondary"
          aria-label={t('settingsRedoOnboarding')}
          onClick={handleRedoOnboarding}
        >
          {t('settingsRedoOnboarding')}
        </button>
      </div>

      {/* Sticky footer: Save applies all staged changes, Cancel discards. */}
      <div className="settings-footer">
        <button
          type="button"
          className="btn-secondary"
          aria-label={t('settingsCancel')}
          disabled={saving}
          onClick={handleCancel}
        >
          {t('settingsCancel')}
        </button>
        <button
          type="button"
          className="btn-submit"
          aria-label={t('settingsSaveAria')}
          disabled={saving || !isDirty}
          onClick={handleSave}
        >
          {saving ? t('settingsSaving') : t('saveButton')}
        </button>
      </div>
    </div>
  );
};

export default SettingsPanel;

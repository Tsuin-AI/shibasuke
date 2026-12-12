// src/setup/SetupFlow.tsx
//
// First-run setup, mapped from the Figma reference flow:
//   1 your name · 2 twin name · 3 language · 4 monitor · 5 dock side · 6 avatar image
//   · 7 voice (optional Mistral key) · 8 start the profile questionnaire now/later
// then screen 6 (the expanded twin panel) takes over.
//
// Every choice persists to twin-settings.json in userData. Nothing here talks
// to the twin backend — it has no endpoint for any of it, and its contract is
// frozen for this phase.
//
// Steps 2 and 3 apply LIVE (the window physically moves as you choose), so the
// choice is something you see rather than something you imagine.
import React, { useCallback, useEffect, useState } from 'react';
import { t as makeT } from '../i18n';
import WindowControls from '../components/WindowControls';
import NameStep from './steps/NameStep';
import TwinNameStep from './steps/TwinNameStep';
import LanguageStep from './steps/LanguageStep';
import MonitorStep from './steps/MonitorStep';
import PositionStep from './steps/PositionStep';
import ImageStep from './steps/ImageStep';
import VoiceStep from './steps/VoiceStep';
import ProfileStartStep, { type ProfileStartChoice } from './steps/ProfileStartStep';
import shibasukeOpen from '../assets/shibasuke-open.png';
import { genderSeedPatch, type Gender } from '../genderVoice';

interface Props {
  fallbackAvatar: string;
  onComplete: () => void;
}

const TOTAL_STEPS = 8;

const SetupFlow: React.FC<Props> = ({ fallbackAvatar, onComplete }) => {
  const [step, setStep] = useState(1);
  const [language, setLanguage] = useState('en');
  const [displayId, setDisplayId] = useState<string | null>(null);
  const [dockSide, setDockSide] = useState<'left' | 'right'>('right');
  const [avatarDataUrl, setAvatarDataUrl] = useState<string | null>(null);
  const [avatarOpenDataUrl, setAvatarOpenDataUrl] = useState<string | null>(null);
  // Lip-sync defaults ON (unset setting => ON).
  const [lipSync, setLipSync] = useState(true);
  // Names are held in component state and persisted when leaving their step
  // (next/back/finish), never per keystroke. twinName starts empty so the live
  // placeholder suggestion shows; an empty twinName is never persisted (keeps
  // 'S2' / whatever is already stored).
  const [userName, setUserName] = useState('');
  const [twinName, setTwinName] = useState('');
  // Developer gender (optional) and the opt-in Voxtral voice toggle.
  const [gender, setGender] = useState<Gender>('');
  const [voxtralEnabled, setVoxtralEnabled] = useState(false);
  // Step 8: tristate profile-questionnaire choice. 'now' opens it on finish;
  // 'later' (DEFAULT) defers to the next-launch auto-open, i.e. behavior before
  // step 8; 'no' opts out and persists questionnaireDeclined to suppress the
  // recurring auto-open.
  const [profileStartChoice, setProfileStartChoice] = useState<ProfileStartChoice>('later');

  const t = makeT(language);
  const api = (window as any).floatingAPI;

  // Resume where the settings left off, so a relaunch mid-setup isn't a reset.
  useEffect(() => {
    api?.getLocalSettings?.().then((s: any) => {
      if (!s) return;
      if (s.language) setLanguage(s.language);
      if (s.displayId) setDisplayId(s.displayId);
      if (s.dockSide) setDockSide(s.dockSide);
      if (typeof s.lipSync === 'boolean') setLipSync(s.lipSync);
      if (typeof s.userName === 'string') setUserName(s.userName);
      if (s.gender === '' || s.gender === 'male' || s.gender === 'female') setGender(s.gender);
      if (typeof s.voxtralEnabled === 'boolean') setVoxtralEnabled(s.voxtralEnabled);
    });
    api?.getAvatarImage?.().then((res: any) => {
      if (res && res.dataUrl) setAvatarDataUrl(res.dataUrl);
    });
    api?.getAvatarOpenImage?.().then((res: any) => {
      if (res && res.dataUrl) setAvatarOpenDataUrl(res.dataUrl);
    });
  }, []);

  const persist = useCallback(
    (patch: Record<string, unknown>) => api?.setLocalSettings?.(patch),
    []
  );

  // Write the placement first, THEN ask main to re-place the window — the
  // handler reads dock side and display back out of settings.
  const applyPlacement = useCallback(
    async (patch: Record<string, unknown>) => {
      await persist(patch);
      await api?.setWindowMode?.('setup');
    },
    [persist]
  );

  const handleLipSync = (v: boolean) => {
    setLipSync(v);
    persist({ lipSync: v });
  };

  const handleLanguage = (code: string) => {
    setLanguage(code);
    persist({ language: code });
  };

  // Persist the gender AND seed matching default voices, fill-only-when-empty:
  // read the stored voice settings first so an explicit (non-empty) voice choice is
  // never overwritten. All three voice fields are seeded so the default is right
  // whichever engine/platform ends up active. Same helper as SettingsPanel.
  const handleGender = async (g: Gender) => {
    setGender(g);
    let current: any = {};
    try {
      current = (await api?.getLocalSettings?.()) || {};
    } catch (_err) {
      current = {};
    }
    await persist({ gender: g, ...genderSeedPatch(g, current) });
  };

  const handleVoxtral = (v: boolean) => {
    setVoxtralEnabled(v);
    persist({ voxtralEnabled: v });
  };

  const handleDisplay = (id: string) => {
    setDisplayId(id);
    void applyPlacement({ displayId: id });
  };

  const handleDock = (side: 'left' | 'right') => {
    setDockSide(side);
    void applyPlacement({ dockSide: side });
  };

  // Idempotent: userName always (empty clears), twinName only when typed.
  const persistNames = () => {
    api?.setDisplayName?.(userName.trim());
    if (twinName.trim()) api?.setTwinName?.(twinName.trim());
  };

  const [finishError, setFinishError] = useState<string | null>(null);

  // Only advance when setupComplete actually persisted; otherwise the next
  // launch would silently force setup again.
  const finish = async () => {
    setFinishError(null);
    persistNames();
    let res: any;
    try {
      res = await persist({ setupComplete: true });
    } catch (err: any) {
      res = { saved: false, error: err && err.message };
    }
    if (!res || res.saved === false) {
      setFinishError(
        `Couldn't save your settings${res && res.error ? ` (${res.error})` : ''}. Check disk permissions and try again.`
      );
      return;
    }
    // The local TTS voice/engine (seeded here from the gender choice) is read
    // when the backend spawns, so a managed backend keeps its launch-time voice
    // until it restarts. Offer that now — same call SettingsPanel makes on save —
    // so the onboarding voice choice takes effect without waiting for a relaunch.
    // Non-fatal, and a no-op for an external/user-run backend (prompt-restart-
    // backend returns { managed: false } without prompting).
    try { await api?.promptRestartBackend?.(); } catch (_) { /* non-fatal */ }
    // Only after a successful save; no-reset launch (not openOnboarding).
    // Persist the opt-out flag explicitly on all three branches (idempotent;
    // starts unset/falsy on first run). Await it so a "No thanks" opt-out
    // survives a crash right after finish, before launching/onComplete.
    if (profileStartChoice === 'no') {
      await persist({ questionnaireDeclined: true });
    } else {
      await persist({ questionnaireDeclined: false });
      if (profileStartChoice === 'now') api?.launchQuestionnaire?.();
    }
    onComplete();
  };

  const next = () => {
    if (step >= TOTAL_STEPS) return void finish();
    if (step >= 2 && step <= 3) persistNames();
    setStep((s) => s + 1);
  };
  const back = () => {
    if (step >= 2 && step <= 3) persistNames();
    setStep((s) => Math.max(1, s - 1));
  };

  // Every step is advanceable with sane defaults (empty names fall back to
  // 'demo-dev' / 'S2'), and a setup flow that can trap you on the last step (the
  // optional Mistral key) is a bad flow. Step 1 (language) is Next-only, like
  // the original first step; Skip appears from step 2 (your name) onward.
  const canSkip = step >= 2;

  return (
    <div className="setup-shell">
      {/* No native title bar on a frameless window — without these you can't
          quit or minimize during setup. No zoom button here: the panel size is
          the point of the flow. */}
      <div className="titlebar-row">
        <WindowControls />
        <span className="titlebar-row__spacer" />
      </div>

      <div className="setup-progress" aria-hidden="true">
        {Array.from({ length: TOTAL_STEPS }, (_, i) => (
          <span
            key={i}
            className={`setup-progress__pip${i + 1 <= step ? ' setup-progress__pip--done' : ''}`}
          />
        ))}
      </div>

      <div className="setup-body no-drag">
        {step === 1 && <LanguageStep value={language} onChange={handleLanguage} t={t} />}
        {step === 2 && (
          <NameStep
            value={userName}
            onChange={setUserName}
            gender={gender}
            onGenderChange={handleGender}
            t={t}
          />
        )}
        {step === 3 && (
          <TwinNameStep value={twinName} userName={userName} onChange={setTwinName} t={t} />
        )}
        {step === 4 && <MonitorStep value={displayId} onChange={handleDisplay} t={t} />}
        {step === 5 && <PositionStep value={dockSide} onChange={handleDock} t={t} />}
        {step === 6 && (
          <ImageStep
            dataUrl={avatarDataUrl}
            fallback={fallbackAvatar}
            onSaved={setAvatarDataUrl}
            openDataUrl={avatarOpenDataUrl}
            onOpenSaved={lipSync ? setAvatarOpenDataUrl : undefined}
            lipSync={lipSync}
            onLipSyncChange={handleLipSync}
            openFallback={shibasukeOpen}
            t={t}
          />
        )}
        {step === 7 && (
          <VoiceStep voxtralEnabled={voxtralEnabled} onVoxtralChange={handleVoxtral} t={t} />
        )}
        {step === 8 && (
          <ProfileStartStep
            value={profileStartChoice}
            onChange={setProfileStartChoice}
            t={t}
          />
        )}
      </div>

      {finishError && (
        <p className="setup-step__help no-drag" role="alert">
          {finishError}
        </p>
      )}

      <div className="setup-footer no-drag">
        <div className="setup-footer__left">
          {step > 1 && (
            <button type="button" className="btn-secondary" onClick={back}>
              {t('back')}
            </button>
          )}
          {canSkip && (
            <button type="button" className="setup-skip" onClick={next}>
              {t('skip')}
            </button>
          )}
        </div>
        <button type="button" className="btn-submit setup-next" onClick={next}>
          {step >= TOTAL_STEPS ? t('finish') : `${t('next')} (${step}/${TOTAL_STEPS})`}
        </button>
      </div>
    </div>
  );
};

export default SetupFlow;

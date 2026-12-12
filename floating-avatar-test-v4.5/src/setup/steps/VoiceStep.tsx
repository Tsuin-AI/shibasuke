// src/setup/steps/VoiceStep.tsx — screen 5
//
// Optional Mistral API key (enables the hosted Voxtral voice). There is NO
// stock-voice picker: the twin keeps the backend-mediated /synthesize path, so
// the only choice here is whether to hand the app a Mistral key. Skipping is
// the default and fully supported — the backend falls back to a local voice
// (macOS `say` / Bark), so nothing breaks.
//
// The key persists ONLY in userData/twin-settings.json (never in a repo file)
// and is injected into the environment of a backend that THIS app spawns (the
// per-child env in electron/backendRunner.js). A backend started by hand needs
// MISTRAL_API_KEY in its own .env. The main process never echoes the key back,
// so this field can only show "a key is saved", not the key itself.
//
// The key is committed on blur / Enter / Remove only — never per keystroke, so
// a half-typed key is never persisted or allowed to force Voxtral.
import React, { useEffect, useState } from 'react';
import { StringKey } from '../../i18n';

interface Props {
  // Opt-in Voxtral: only takes effect together with a saved Mistral key.
  voxtralEnabled: boolean;
  onVoxtralChange: (v: boolean) => void;
  t: (key: StringKey) => string;
}

const VoiceStep: React.FC<Props> = ({ voxtralEnabled, onVoxtralChange, t }) => {
  const [value, setValue] = useState('');
  const [saved, setSaved] = useState(false);
  const api = (window as any).floatingAPI;

  useEffect(() => {
    api?.getLocalSettings?.().then((s: any) => {
      if (s && s.mistralApiKeySet) setSaved(true);
    });
  }, []);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setValue(e.target.value);
  };

  // Persist on blur / Enter only, and only a non-empty value: an empty field
  // must not wipe an already-saved key (that is the Remove button's job). The
  // main process placeholder-guards the value. On success the field is cleared
  // (write-only); a failed write keeps the text so the user can retry.
  const commit = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    api?.setLocalSettings?.({ mistralApiKey: trimmed })?.then((s: any) => {
      setSaved(Boolean(s && s.mistralApiKeySet));
      if (!s || s.saved !== false) setValue('');
    });
  };

  const remove = () => {
    setValue('');
    api?.setLocalSettings?.({ mistralApiKey: '' })?.then((s: any) => {
      if (!s || s.saved !== false) setSaved(false);
    });
  };

  return (
    <>
      <div className="setup-step__head">
        <h1 className="setup-step__title">{t('voiceTitle')}</h1>
        <p className="setup-step__help">{t('mistralHelp')}</p>
      </div>

      <label className="settings-section__label" htmlFor="mistral-key">
        {t('mistralLabel')}
      </label>
      <input
        id="mistral-key"
        type="password"
        className="free-text-input setup-key-field no-drag"
        placeholder={t('mistralPlaceholder')}
        value={value}
        autoComplete="off"
        spellCheck={false}
        onChange={handleChange}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            commit();
          }
        }}
      />
      {saved && (
        <p className="setup-step__help">
          {t('mistralSaved')}{' '}
          <button type="button" className="setup-skip" onClick={remove}>
            {t('mistralRemove')}
          </button>
        </p>
      )}
      <p className="setup-step__help">{t('mistralNote')}</p>

      <label className="switch-row no-drag">
        <span className="switch">
          <input
            type="checkbox"
            checked={voxtralEnabled}
            onChange={(e) => onVoxtralChange(e.target.checked)}
          />
          <span className="switch__track" aria-hidden="true" />
          <span className="switch__thumb" aria-hidden="true" />
        </span>
        <span>{t('voxtralToggleLabel')}</span>
      </label>
      <p className="setup-step__help">{t('voxtralToggleHelp')}</p>
    </>
  );
};

export default VoiceStep;

// src/setup/steps/NameStep.tsx — the developer's own name (step 1)
import React from 'react';
import { StringKey } from '../../i18n';
import type { Gender } from '../../genderVoice';

interface Props {
  value: string;
  onChange: (v: string) => void;
  // Optional developer gender: seeds a matching default twin voice (fill-when-empty).
  gender: Gender;
  onGenderChange: (g: Gender) => void;
  t: (key: StringKey) => string;
}

const NameStep: React.FC<Props> = ({ value, onChange, gender, onGenderChange, t }) => (
  <>
    <div className="setup-step__head">
      <h1 className="setup-step__title">{t('userNameTitle')}</h1>
      <p className="setup-step__help">{t('userNameHelp')}</p>
    </div>

    <input
      className="free-text-input no-drag"
      aria-label={t('userNameTitle')}
      placeholder={t('userNamePlaceholder')}
      value={value}
      maxLength={64}
      autoComplete="off"
      spellCheck={false}
      onChange={(e) => onChange(e.target.value)}
    />

    <div role="group" aria-labelledby="gender-label">
      <label className="settings-section__label" id="gender-label">
        {t('genderLabel')}
      </label>
      <div className="onboarding-dimension-chips">
        {(['male', 'female'] as const).map((g) => (
          <button
            key={g}
            type="button"
            aria-pressed={gender === g}
            className={
              (gender === g
                ? 'onboarding-dimension-chip onboarding-dimension-chip--active'
                : 'onboarding-dimension-chip') + ' no-drag'
            }
            // Clicking the selected option clears it back to unset.
            onClick={() => onGenderChange(gender === g ? '' : g)}
          >
            {t(g === 'male' ? 'genderMale' : 'genderFemale')}
          </button>
        ))}
      </div>
      <p className="setup-step__help">{t('genderHelp')}</p>
    </div>
  </>
);

export default NameStep;

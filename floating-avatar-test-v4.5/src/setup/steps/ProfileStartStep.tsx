// src/setup/steps/ProfileStartStep.tsx — step 8
//
// Start the profile questionnaire right after setup, defer it to the next
// launch (the default, and what happened before this step existed), or opt out
// entirely ("No thanks"), which persists questionnaireDeclined and suppresses
// the recurring auto-open. The questionnaire is optional and experimental: its
// answers feed the twin's code/project grounding, not its persona/training.
import React from 'react';
import { StringKey } from '../../i18n';

export type ProfileStartChoice = 'now' | 'later' | 'no';

interface Props {
  value: ProfileStartChoice;
  onChange: (v: ProfileStartChoice) => void;
  t: (key: StringKey) => string;
}

const ProfileStartStep: React.FC<Props> = ({ value, onChange, t }) => (
  <>
    <div className="setup-step__head">
      <h1 className="setup-step__title">{t('profileStartTitle')}</h1>
      <p className="setup-step__help">
        <strong>{t('profileStartExperimental')}</strong> · {t('profileStartHelp')}
      </p>
    </div>

    <div className="setup-sides" role="radiogroup" aria-label={t('profileStartTitle')}>
      <button
        type="button"
        role="radio"
        aria-checked={value === 'now'}
        className={`setup-side${value === 'now' ? ' setup-side--selected' : ''}`}
        onClick={() => onChange('now')}
      >
        <span className="setup-side__label">{t('profileStartNow')}</span>
      </button>
      <button
        type="button"
        role="radio"
        aria-checked={value === 'later'}
        className={`setup-side${value === 'later' ? ' setup-side--selected' : ''}`}
        onClick={() => onChange('later')}
      >
        <span className="setup-side__label">{t('profileStartLater')}</span>
      </button>
      <button
        type="button"
        role="radio"
        aria-checked={value === 'no'}
        className={`setup-side${value === 'no' ? ' setup-side--selected' : ''}`}
        onClick={() => onChange('no')}
      >
        <span className="setup-side__label">{t('profileStartNo')}</span>
      </button>
    </div>
  </>
);

export default ProfileStartStep;

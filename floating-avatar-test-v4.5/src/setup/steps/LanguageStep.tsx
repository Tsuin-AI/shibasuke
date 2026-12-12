// src/setup/steps/LanguageStep.tsx — screen 1
import React from 'react';
import { LANGUAGES, StringKey } from '../../i18n';

interface Props {
  value: string;
  onChange: (code: string) => void;
  t: (key: StringKey) => string;
}

const LanguageStep: React.FC<Props> = ({ value, onChange, t }) => (
  <>
    <div className="setup-step__head">
      <h1 className="setup-step__title">{t('langTitle')}</h1>
      {/* Deliberately says what this actually does. The picker sets the setup
          language and is stored for later; it does not localize the whole app
          and does not change how the twin replies. */}
      <p className="setup-step__help">{t('langHelp')}</p>
    </div>

    <div className="setup-list" role="radiogroup" aria-label={t('langTitle')}>
      {LANGUAGES.map((lang) => (
        <button
          key={lang.code}
          type="button"
          role="radio"
          aria-checked={value === lang.code}
          className={`setup-option${value === lang.code ? ' setup-option--selected' : ''}`}
          onClick={() => onChange(lang.code)}
        >
          <span className="setup-option__label">{lang.label}</span>
          {value === lang.code && <span className="setup-option__check" aria-hidden="true">✓</span>}
        </button>
      ))}
    </div>
  </>
);

export default LanguageStep;

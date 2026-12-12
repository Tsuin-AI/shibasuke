// src/setup/steps/TwinNameStep.tsx — the twin's own name (step 2)
import React from 'react';
import { StringKey } from '../../i18n';

interface Props {
  value: string;
  // The developer's name from the previous step; drives the live placeholder.
  userName: string;
  onChange: (v: string) => void;
  t: (key: StringKey) => string;
}

// First initial (uppercased) + "2": "Shibasuke" -> "S2", "shibasuke" -> "S2",
// empty -> "S2".
export const suggestTwinName = (userName: string): string => {
  const first = Array.from(userName.trim())[0];
  return `${first ? first.toUpperCase() : 'S'}2`;
};

const TwinNameStep: React.FC<Props> = ({ value, userName, onChange, t }) => (
  <>
    <div className="setup-step__head">
      <h1 className="setup-step__title">{t('twinNameTitle')}</h1>
      <p className="setup-step__help">{t('twinNameHelp')}</p>
    </div>

    <input
      className="free-text-input no-drag"
      aria-label={t('twinNameTitle')}
      placeholder={suggestTwinName(userName)}
      value={value}
      maxLength={24}
      autoComplete="off"
      spellCheck={false}
      onChange={(e) => onChange(e.target.value)}
    />
  </>
);

export default TwinNameStep;

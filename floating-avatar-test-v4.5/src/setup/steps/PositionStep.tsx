// src/setup/steps/PositionStep.tsx — screen 3
//
// Left or right edge only. That's the reference flow's own metaphor (a monitor
// graphic with one half highlighted) and it's the only sensible choice for a
// panel that is 25% of the screen width and nearly full height.
import React from 'react';
import { StringKey } from '../../i18n';

interface Props {
  value: 'left' | 'right';
  onChange: (side: 'left' | 'right') => void;
  t: (key: StringKey) => string;
}

const PositionStep: React.FC<Props> = ({ value, onChange, t }) => (
  <>
    <div className="setup-step__head">
      <div className="setup-step__icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <rect x="2" y="3" width="20" height="14" rx="2" />
          <line x1="7" y1="10" x2="17" y2="10" />
          <polyline points="10,7 7,10 10,13" />
          <polyline points="14,7 17,10 14,13" />
        </svg>
      </div>
      <h1 className="setup-step__title">{t('positionTitle')}</h1>
      <p className="setup-step__help">{t('positionHelp')}</p>
    </div>

    <div className="setup-sides" role="radiogroup" aria-label={t('positionTitle')}>
      {(['left', 'right'] as const).map((side) => (
        <button
          key={side}
          type="button"
          role="radio"
          aria-checked={value === side}
          className={`setup-side${value === side ? ' setup-side--selected' : ''}`}
          onClick={() => onChange(side)}
        >
          {/* Miniature of the actual result: a screen with the panel docked. */}
          <span className="setup-side__screen">
            <span className={`setup-side__panel setup-side__panel--${side}`} />
          </span>
          <span className="setup-side__label">{t(side === 'left' ? 'left' : 'right')}</span>
        </button>
      ))}
    </div>
  </>
);

export default PositionStep;

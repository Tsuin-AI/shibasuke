// src/setup/steps/MonitorStep.tsx — screen 2
import React, { useEffect, useState } from 'react';
import { StringKey } from '../../i18n';

export interface DisplayInfo {
  id: string;
  index: number;
  width: number;
  height: number;
  isPrimary: boolean;
}

interface Props {
  value: string | null;
  onChange: (displayId: string) => void;
  t: (key: StringKey) => string;
}

const MonitorStep: React.FC<Props> = ({ value, onChange, t }) => {
  const [displays, setDisplays] = useState<DisplayInfo[]>([]);

  useEffect(() => {
    (window as any).floatingAPI
      ?.listDisplays?.()
      ?.then((res: any) => {
        if (Array.isArray(res)) setDisplays(res);
      })
      ?.catch(() => {});
  }, []);

  return (
    <>
      <div className="setup-step__head">
        <div className="setup-step__icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
            <rect x="2" y="3" width="20" height="14" rx="2" />
            <line x1="8" y1="21" x2="16" y2="21" />
            <line x1="12" y1="17" x2="12" y2="21" />
          </svg>
        </div>
        <h1 className="setup-step__title">{t('monitorTitle')}</h1>
        <p className="setup-step__help">{t('monitorHelp')}</p>
      </div>

      <div className="setup-monitors" role="radiogroup" aria-label={t('monitorTitle')}>
        {displays.map((d) => (
          <button
            key={d.id}
            type="button"
            role="radio"
            aria-checked={value === d.id}
            className={`setup-monitor${value === d.id ? ' setup-monitor--selected' : ''}`}
            onClick={() => onChange(d.id)}
          >
            <span className="setup-monitor__screen">{d.index}</span>
            <span className="setup-monitor__meta">
              {d.width}×{d.height}
              {d.isPrimary ? ` · ${t('primary')}` : ''}
            </span>
          </button>
        ))}
      </div>
    </>
  );
};

export default MonitorStep;

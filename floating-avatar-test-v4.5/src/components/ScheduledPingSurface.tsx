// src/components/ScheduledPingSurface.tsx
//
// Scheduled-task ping detail surface (CRON-05). Mirrors
// HypothesisResponseSurface's floating-shell structure/spacing exactly
// (close button, recessive context card, error banner) but is
// informational-only: a single Dismiss action, no free-text response.
// Swaps into the shared `floating-shell hypothesis-shell` (App.tsx),
// reusing the RESPONSE_SIZE (360x560) window — no new window-size constant.
import React, { useState } from 'react';
import '../design-tokens.css';
import { useT } from '../i18n';
import type { StringKey } from '../i18n';

export interface SchedulePing {
  id: string;
  job_id: string;
  title: string;
  condition_text: string;
  observed_value?: string | null;
  fired_at: string;
  source: string;
  read: boolean;
}

interface ScheduledPingSurfaceProps {
  devId: string;
  ping: SchedulePing;
  onClose: () => void;
  onDismissed: () => void; // parent refetches pending list, mirrors onSaved/onSkipped
}

type TFn = (key: StringKey) => string;

// Duplicated from PendingQueuePanel's (unexported) formatTimestamp helper —
// same relative-time logic, kept local since that file isn't in this plan's
// files_modified list.
function formatRelativeTimestamp(iso: string | undefined, t: TFn, language: string): string {
  if (!iso) return '';
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return '';
  const diffMs = Date.now() - then;
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return t('stJustNow');
  let rtf: Intl.RelativeTimeFormat;
  try {
    rtf = new Intl.RelativeTimeFormat(language, { numeric: 'always', style: 'short' });
  } catch {
    rtf = new Intl.RelativeTimeFormat('en', { numeric: 'always', style: 'short' });
  }
  if (diffMin < 60) return rtf.format(-diffMin, 'minute');
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return rtf.format(-diffHr, 'hour');
  const diffDay = Math.floor(diffHr / 24);
  return rtf.format(-diffDay, 'day');
}

function formatAbsoluteTimestamp(iso: string | undefined, language: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString(language, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

// Label-role typographic style (12px/400/1.4, rgba(255,255,255,0.65)) applied
// inline rather than via .hypothesis-context__label — that class also carries
// uppercase/letter-spacing meant for section labels ("Twin's guess"), which
// would misrender a free-form source string or timestamp.
const labelStyle: React.CSSProperties = {
  fontSize: 'var(--font-label-size)',
  fontWeight: 400,
  lineHeight: 'var(--font-label-line-height)',
  color: 'rgba(255, 255, 255, 0.65)',
  margin: 0,
};

const ScheduledPingSurface: React.FC<ScheduledPingSurfaceProps> = ({
  devId,
  ping,
  onClose,
  onDismissed,
}) => {
  const { t, language } = useT();
  const [dismissing, setDismissing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const api = (window as any).floatingAPI;

  // Show the observed value directly; fall back to the condition text only
  // when observed_value is null (04-UI-SPEC.md §1). The condition echo
  // ("... is over 70%") is intentionally dropped.
  const conditionLine = ping.observed_value
    ? `${ping.condition_text} (${t('spngObserved').replace('{value}', ping.observed_value)})`
    : ping.condition_text;

  const handleDismiss = () => {
    if (dismissing) return;
    setDismissing(true);
    setError(null);

    api
      ?.dismissSchedulePing({ dev_id: devId, id: ping.id })
      .then((res: any) => {
        setDismissing(false);
        if (res && res.error) {
          setError(t('spngDismissError'));
          return;
        }
        onDismissed();
        onClose();
      })
      .catch(() => {
        setDismissing(false);
        setError(t('spngDismissError'));
      });
  };

  return (
    <div className="hypothesis-surface no-drag" role="dialog" aria-label={t('spngDialogAria')}>
      <button
        type="button"
        className="hypothesis-surface__close no-drag"
        aria-label={t('spngClose')}
        title={t('spngClose')}
        onClick={onClose}
      >
        ✕
      </button>

      <p className="standalone-heading" style={{ margin: 0 }}>
        {ping.title || t('spngFiredFallback')}
      </p>

      <div className="hypothesis-context">
        <p className="hypothesis-context__label">{t('spngConditionFired')}</p>
        <p className="hypothesis-context__text">{conditionLine}</p>
      </div>

      {ping.source && <p style={labelStyle}>{ping.source}</p>}
      <p style={labelStyle}>
        {formatAbsoluteTimestamp(ping.fired_at, language)} · {formatRelativeTimestamp(ping.fired_at, t, language)}
      </p>

      {error && (
        <div className="hypothesis-surface__error" role="alert">
          {error}
        </div>
      )}

      <div className="hypothesis-surface__actions">
        <button
          type="button"
          className="btn-submit no-drag"
          aria-label={t('spngDismiss')}
          title={t('spngDismiss')}
          disabled={dismissing}
          onClick={handleDismiss}
        >
          {t('spngDismiss')}
        </button>
      </div>
    </div>
  );
};

export default ScheduledPingSurface;

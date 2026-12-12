// src/components/PendingQueuePanel.tsx
//
// D-01(c) batched-queue delivery mode. Lists pending hypotheses (commit
// message + timestamp + short hypothesis preview); selecting a row's
// "Review" action hands the item back to App.tsx (onSelect), which sets
// activeHypothesis and swaps the whole shell to the shared
// HypothesisResponseSurface in place (push-down/back navigation — see
// App.tsx's top-level activeHypothesis? branch, not a second popup here).
// A once-skipped item (skip_count > 0) gets a neutral skipped label (pqSkippedOnce) —
// deliberately NOT red; destructive red is reserved for Revoke & Delete /
// Discard Draft only (D-03).
import React from 'react';
import '../design-tokens.css';
import { PendingHypothesis } from './HypothesisResponseSurface';
import { useT } from '../i18n';
import type { StringKey } from '../i18n';

interface PendingQueuePanelProps {
  hypotheses: PendingHypothesis[];
  onSelect: (item: PendingHypothesis) => void;
  // C3: an empty queue is ambiguous — "nothing pending" and "the backend is
  // unreachable" look identical. This is the one screen where that ambiguity
  // is most costly, so the empty state says which one it is.
  offline?: boolean;
}

type TFn = (key: StringKey) => string;

function formatTimestamp(iso: string | undefined, t: TFn, language: string): string {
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

const PendingQueuePanel: React.FC<PendingQueuePanelProps> = ({ hypotheses, onSelect, offline }) => {
  const { t, language } = useT();
  if (hypotheses.length === 0) {
    return (
      <div className="queue-panel">
        <div className="queue-empty">
          <h2 className="standalone-heading">{offline ? t('pqOffline') : t('pqAllCaught')}</h2>
          <p className="standalone-body">
            {offline ? t('pqOfflineBody') : t('pqEmptyBody')}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="queue-panel" role="list" aria-label={t('pqListAria')}>
      <h2 className="standalone-heading">{t('pqHeading').replace('{count}', String(hypotheses.length))}</h2>
      {hypotheses.map((item) => (
        <div className="queue-row" role="listitem" key={item.hid}>
          <div className="queue-row__main">
            <span className="queue-row__message">{item.message}</span>
            <span className="queue-row__meta">
              {formatTimestamp(item.created_at, t, language)}
              {item.twin_hypothesis ? ` · ${item.twin_hypothesis}` : ''}
            </span>
            {!!item.skip_count && item.skip_count > 0 && (
              <span className="queue-row__skipped">{t('pqSkippedOnce')}</span>
            )}
          </div>
          <button
            type="button"
            className="btn-review no-drag"
            aria-label={t('pqReviewAria').replace('{message}', item.message)}
            onClick={() => onSelect(item)}
          >
            {t('pqReview')}
          </button>
        </div>
      ))}
    </div>
  );
};

export default PendingQueuePanel;

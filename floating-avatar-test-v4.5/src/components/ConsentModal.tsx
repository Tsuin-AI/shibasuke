// src/components/ConsentModal.tsx
//
// CAP-07 / D-13: per-repo one-time opt-in, gating the first commit on a
// not-yet-consented repo. Accepts an OPTIONAL `sha` — the triggering commit
// carried from a consent_required signal — and forwards it unchanged in
// submitConsent({dev_id, repo, sha}) so the backend reprocesses that SINGLE
// commit (Blocker #1): the hypothesis for that same commit then surfaces
// with no second commit required.
import React, { useState } from 'react';
import '../design-tokens.css';
import { useT } from '../i18n';

interface ConsentModalProps {
  devId: string;
  repo: string;
  sha?: string | null;
  onAllow: () => void;
  onNotNow: () => void;
}

const ERROR_COPY = "Couldn't record consent — check that the backend is running.";

const ConsentModal: React.FC<ConsentModalProps> = ({ devId, repo, sha, onAllow, onNotNow }) => {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { t } = useT();
  const title = t('consentTitle').replace('{repo}', repo);

  const api = (window as any).floatingAPI;

  const handleAllow = () => {
    if (submitting) return;
    setSubmitting(true);
    setError(null);

    const payload: Record<string, unknown> = { dev_id: devId, repo };
    if (sha) payload.sha = sha;

    api
      .submitConsent(payload)
      .then((res: any) => {
        setSubmitting(false);
        if (res && res.error) {
          setError(ERROR_COPY);
          return;
        }
        onAllow();
      })
      .catch(() => {
        setSubmitting(false);
        setError(ERROR_COPY);
      });
  };

  return (
    <div className="consent-modal__scrim no-drag" role="presentation">
      <div className="consent-modal" role="dialog" aria-label={title}>
        <div>
          <h2 className="consent-modal__heading">{title}</h2>
          <p className="consent-modal__body">{t('consentBody')}</p>
          {error && (
            <div className="consent-modal__error" role="alert">
              {error}
            </div>
          )}
        </div>
        <div className="consent-modal__actions">
          <button
            type="button"
            className="btn-secondary no-drag"
            aria-label={t('consentNotNow')}
            disabled={submitting}
            onClick={onNotNow}
          >
            {t('consentNotNow')}
          </button>
          <button
            type="button"
            className="btn-submit no-drag"
            aria-label={t('consentAllow')}
            disabled={submitting}
            onClick={handleAllow}
          >
            {t('consentAllow')}
          </button>
        </div>
      </div>
    </div>
  );
};

export default ConsentModal;

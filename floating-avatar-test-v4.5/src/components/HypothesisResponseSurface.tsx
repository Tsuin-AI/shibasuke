// src/components/HypothesisResponseSurface.tsx
//
// Shared response surface for all three delivery modes (D-01). Composed of:
// HypothesisContext (read-only twin guess, subordinate) + FreeTextInput
// (primary, D-02: NEVER pre-filled with the hypothesis) + CollapsibleDetails
// (Intent/Why/Alternatives/Gotchas, collapsed by default) + SkipButton +
// SubmitButton. Save Feedback -> POST /feedback (one ChatML row); Skip for
// now -> POST /feedback/skip (no row, D-03).
import React, { useState } from 'react';
import '../design-tokens.css';

export interface PendingHypothesis {
  hid: string;
  sha: string;
  repo: string;
  message: string;
  diff_or_summary?: string;
  twin_think?: string;
  twin_hypothesis: string;
  diff_depth?: string;
  skip_count?: number;
  created_at?: string;
}

interface HypothesisResponseSurfaceProps {
  devId: string;
  hypothesis: PendingHypothesis;
  onClose: () => void;
  onSaved?: () => void;
  onSkipped?: () => void;
}

const ERROR_COPY =
  "Couldn't save your feedback — check that the backend is running, then try again.";

const HypothesisResponseSurface: React.FC<HypothesisResponseSurfaceProps> = ({
  devId,
  hypothesis,
  onClose,
  onSaved,
  onSkipped,
}) => {
  // D-02 anti-anchoring: free-text state is initialized to an empty string,
  // NEVER from hypothesis.twin_hypothesis. Do not change this default.
  const [freeText, setFreeText] = useState('');
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [intent, setIntent] = useState('');
  const [why, setWhy] = useState('');
  const [alternatives, setAlternatives] = useState('');
  const [gotchas, setGotchas] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const api = (window as any).floatingAPI;

  const handleSubmit = () => {
    if (!freeText.trim() || submitting) return;
    setSubmitting(true);
    setError(null);

    const payload: Record<string, unknown> = {
      dev_id: devId,
      hypothesis_id: hypothesis.hid,
      free_text: freeText,
    };
    if (intent.trim()) payload.intent = intent;
    if (why.trim()) payload.why = why;
    if (alternatives.trim()) payload.alternatives = alternatives;
    if (gotchas.trim()) payload.gotchas = gotchas;

    api
      .submitFeedback(payload)
      .then((res: any) => {
        setSubmitting(false);
        if (res && res.error) {
          setError(ERROR_COPY);
          return;
        }
        if (onSaved) onSaved();
        onClose();
      })
      .catch(() => {
        setSubmitting(false);
        setError(ERROR_COPY);
      });
  };

  const handleSkip = () => {
    if (submitting) return;
    setSubmitting(true);
    setError(null);

    api
      .skipHypothesis({ dev_id: devId, hypothesis_id: hypothesis.hid })
      .then((res: any) => {
        setSubmitting(false);
        if (res && res.error) {
          setError(ERROR_COPY);
          return;
        }
        if (onSkipped) onSkipped();
        onClose();
      })
      .catch(() => {
        setSubmitting(false);
        setError(ERROR_COPY);
      });
  };

  return (
    <div className="hypothesis-surface no-drag" role="dialog" aria-label="Twin hypothesis response">
      <button
        type="button"
        className="hypothesis-surface__close no-drag"
        aria-label="Close"
        title="Close"
        onClick={onClose}
      >
        ✕
      </button>

      <div className="hypothesis-context">
        <p className="hypothesis-context__label">Twin's guess</p>
        <p className="hypothesis-context__text">{hypothesis.twin_hypothesis}</p>
      </div>

      <textarea
        className="free-text-input no-drag"
        placeholder="Tell me what you were actually doing…"
        aria-label="Your feedback"
        value={freeText}
        onChange={(e) => setFreeText(e.target.value)}
        rows={4}
        autoFocus
      />

      <div className="collapsible-details">
        <button
          type="button"
          className="collapsible-details__trigger no-drag"
          aria-label={detailsOpen ? 'Hide detail fields' : 'Show more detail fields'}
          title={detailsOpen ? 'Hide detail fields' : 'Show more detail fields'}
          onClick={() => setDetailsOpen((v) => !v)}
        >
          <span aria-hidden="true">{detailsOpen ? '▾' : '▸'}</span>
          Add more detail (optional)
        </button>
        {detailsOpen && (
          <div className="collapsible-details__fields">
            <input
              type="text"
              className="no-drag"
              placeholder="What were you trying to accomplish?"
              aria-label="Intent"
              value={intent}
              onChange={(e) => setIntent(e.target.value)}
            />
            <input
              type="text"
              className="no-drag"
              placeholder="Why this approach?"
              aria-label="Why"
              value={why}
              onChange={(e) => setWhy(e.target.value)}
            />
            <input
              type="text"
              className="no-drag"
              placeholder="What else did you consider, and why not that?"
              aria-label="Alternatives"
              value={alternatives}
              onChange={(e) => setAlternatives(e.target.value)}
            />
            <input
              type="text"
              className="no-drag"
              placeholder="Anything tricky or non-obvious future-you should know?"
              aria-label="Gotchas"
              value={gotchas}
              onChange={(e) => setGotchas(e.target.value)}
            />
          </div>
        )}
      </div>

      {error && (
        <div className="hypothesis-surface__error" role="alert">
          {error}
        </div>
      )}

      <div className="hypothesis-surface__actions">
        <button
          type="button"
          className="btn-skip no-drag"
          aria-label="Skip for now"
          title="Skip for now"
          disabled={submitting}
          onClick={handleSkip}
        >
          Skip for now
        </button>
        <button
          type="button"
          className="btn-submit no-drag"
          aria-label="Save Feedback"
          title="Save Feedback"
          disabled={submitting || !freeText.trim()}
          onClick={handleSubmit}
        >
          Save Feedback
        </button>
      </div>
    </div>
  );
};

export default HypothesisResponseSurface;

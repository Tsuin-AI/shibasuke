// src/components/OnboardingFlow.tsx
//
// CAP-02 UI: adaptive onboarding questionnaire -> profile.md. Standalone
// window (480x640, UI-SPEC). Launched directly after the 8-step SetupFlow
// (which already collects the twin name and gender/voice), so it opens on a
// brief loading state and then QuestionCard (one dimension at a time, driven
// by GET /questionnaire/next + POST /questionnaire/answer via floatingAPI) ->
// CompletionScreen. Progress is four dimension chips (DimensionProgress), NOT
// a numeric "Step N of M" counter (UI-SPEC: questionnaire length is adaptive
// per dimension's optional follow-up, so a fixed step count would
// misrepresent progress).
import React, { useState, useEffect, useRef } from 'react';
import '../design-tokens.css';
import WindowControls from './WindowControls';
import { useT, StringKey } from '../i18n';
import { DEV_ID } from '../devId';

// Localized at runtime via t('qError'); this constant is retained only as the
// English reference copy.
const ERROR_COPY = "Couldn't save your profile — check your connection and try again.";

// Presentational localization keyed on the backend dimension identifier. The
// keys (dimension ids) are never localized; only the displayed text is.
const CHIP_LABEL_KEY: Record<string, StringKey> = {
  decision_making: 'qChipDecision',
  tech_tooling: 'qChipTech',
  domains: 'qChipDomains',
  communication: 'qChipComm',
};
const BASE_QUESTION_KEY: Record<string, StringKey> = {
  decision_making: 'qBaseDecision',
  tech_tooling: 'qBaseTech',
  domains: 'qBaseDomains',
  communication: 'qBaseComm',
};

// Mirrors capture/profile.py DIMENSIONS order exactly.
const DIMENSION_CHIPS: Array<{ key: string; label: string }> = [
  { key: 'decision_making', label: 'Decision-making' },
  { key: 'tech_tooling', label: 'Tech & Tooling' },
  { key: 'domains', label: 'Domains' },
  { key: 'communication', label: 'Communication' },
];
const LAST_DIMENSION_KEY = DIMENSION_CHIPS[DIMENSION_CHIPS.length - 1].key;

interface CurrentQuestion {
  dimension: string;
  question_id: string;
  question: string;
}

type Screen = 'loading' | 'question' | 'completion';

const OnboardingFlow: React.FC = () => {
  const { t, language } = useT();
  const [screen, setScreen] = useState<Screen>('loading');
  const [currentQuestion, setCurrentQuestion] = useState<CurrentQuestion | null>(null);
  const [answerText, setAnswerText] = useState('');
  // Single in-flight guard covering goto + submit + next so only one request
  // runs at a time (serialized navigation). Replaces the prior separate
  // `loading`/`submitting` flags. The 'loading' SCREEN enum (see `screen`) is
  // unrelated to this and stays as-is.
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Dimensions that already have a saved answer (from the backend); drives which
  // progress chips are clickable so the user can revisit and edit them.
  const [reachedDims, setReachedDims] = useState<string[]>([]);
  // Monotonic request sequence: every request captures `myId = ++reqSeq.current`
  // at launch; a response whose myId !== reqSeq.current is superseded (out of
  // order) and must not mutate panel state or clear busy.
  const reqSeq = useRef(0);
  // The answer textarea, so a newly-rendered question can select any pre-filled
  // (saved) answer — typing then replaces it without manual deletion.
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const api = (window as any).floatingAPI;

  useEffect(() => {
    loadNextQuestion();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Escape dismisses this child window (mirrors PanelCloseButton), matching the
  // titlebar's red control — both close only THIS questionnaire window.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        api?.closeThisWindow?.();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // When a new question renders, focus the textarea and select any pre-filled
  // saved answer (revisit / Back), so a keystroke replaces it while a click
  // still lets the user edit in place. Keyed on the question id so it re-runs
  // per question (the textarea element stays mounted across questions, so a
  // plain autoFocus would fire only once on first mount).
  useEffect(() => {
    if (screen === 'question' && currentQuestion) {
      const el = textareaRef.current;
      if (el) {
        el.focus();
        if (el.value) el.select();
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentQuestion?.question_id, screen]);

  // INTERNAL continuation (mount + post-submit chain + Try again). NOT
  // busy-guarded at entry — it is the tail of an already-serialized action —
  // but it sets busy=true and clears it on EVERY settle path (done / question /
  // error / catch), so no path ever leaves the UI stuck-busy.
  const loadNextQuestion = () => {
    if (!api?.getNextQuestion) return;
    const myId = ++reqSeq.current;
    setBusy(true);
    setError(null);
    api
      .getNextQuestion(DEV_ID)
      .then((res: any) => {
        if (myId !== reqSeq.current) return;
        setBusy(false);
        if (!res || res.error) {
          setError(t('qError'));
          return;
        }
        if (res.done) {
          setScreen('completion');
          return;
        }
        setCurrentQuestion({
          dimension: res.dimension,
          question_id: res.question_id,
          question: res.question,
        });
        // Pre-fill the saved answer (empty for a fresh dimension / follow-up).
        setAnswerText(typeof res.answer === 'string' ? res.answer : '');
        if (Array.isArray(res.reached)) setReachedDims(res.reached);
        setScreen('question');
      })
      .catch(() => {
        if (myId !== reqSeq.current) return;
        setBusy(false);
        setError(t('qError'));
      });
  };

  const submitAnswer = (skipped: boolean) => {
    if (!currentQuestion || busy) return;
    if (!api?.submitQuestionnaireAnswer) return;
    const myId = ++reqSeq.current;
    setBusy(true);
    setError(null);

    const payload: Record<string, unknown> = {
      dev_id: DEV_ID,
      dimension: currentQuestion.dimension,
      question_id: currentQuestion.question_id,
      skipped,
    };
    payload.language = language;
    if (!skipped && answerText.trim()) payload.answer = answerText;

    api
      .submitQuestionnaireAnswer(payload)
      .then((res: any) => {
        if (myId !== reqSeq.current) return;
        if (!res || res.error) {
          setBusy(false);
          setError(t('qError'));
          return;
        }
        if (res.done) {
          setBusy(false);
          setScreen('completion');
          return;
        }
        // Keep busy=true across the submit -> load chain: loadNextQuestion
        // captures a fresh myId and clears busy on its own settle. Clearing
        // here would briefly re-enable nav mid-chain (today's desync bug).
        loadNextQuestion();
      })
      .catch(() => {
        if (myId !== reqSeq.current) return;
        setBusy(false);
        setError(t('qError'));
      });
  };

  // Jump back to an already-answered dimension (clickable progress chip) with
  // its saved answer pre-filled, so it can be reviewed/edited.
  const handleChipClick = (dimension: string) => {
    if (!currentQuestion || busy) return;
    if (dimension === currentQuestion.dimension) return; // already here
    // Only answered (or current) dimensions are reachable.
    if (!reachedDims.includes(dimension)) return;
    if (!api?.gotoQuestionnaireDimension) return;
    const myId = ++reqSeq.current;
    setBusy(true);
    setError(null);
    api
      .gotoQuestionnaireDimension({ dev_id: DEV_ID, dimension })
      .then((res: any) => {
        if (myId !== reqSeq.current) return;
        setBusy(false);
        if (!res || res.error) { setError(t('qError')); return; }
        setCurrentQuestion({ dimension: res.dimension, question_id: res.question_id, question: res.question });
        setAnswerText(typeof res.answer === 'string' ? res.answer : '');
        if (Array.isArray(res.reached)) setReachedDims(res.reached);
      })
      .catch(() => {
        if (myId !== reqSeq.current) return;
        setBusy(false);
        setError(t('qError'));
      });
  };

  const handleNext = () => submitAnswer(false);
  const handleSkip = () => submitAnswer(true);
  const handleDone = () => api?.closeThisWindow?.();

  const isFinalStep = currentQuestion?.dimension === LAST_DIMENSION_KEY;

  // The already-reached dimension immediately before the current one in
  // DIMENSION_CHIPS order, if any — drives the Back button. Omitted on the
  // first reached dimension (no prior reached dimension to go back to).
  const currentChipIndex = currentQuestion
    ? DIMENSION_CHIPS.findIndex((c) => c.key === currentQuestion.dimension)
    : -1;
  const prevDimensionKey =
    currentChipIndex > 0 ? DIMENSION_CHIPS[currentChipIndex - 1].key : null;
  const canGoBack = !!prevDimensionKey && reachedDims.includes(prevDimensionKey);

  // Presentational override only: a base question ("_base") shows the localized
  // text for its dimension; a follow-up ("_followup") shows the backend-generated
  // text (already in the app language). The submit payload keeps the backend
  // question_id/dimension untouched.
  let displayedQuestion = currentQuestion?.question ?? '';
  if (currentQuestion) {
    const baseKey = BASE_QUESTION_KEY[currentQuestion.dimension];
    if (currentQuestion.question_id.endsWith('_base') && baseKey) {
      displayedQuestion = t(baseKey);
    }
  }

  return (
    <div className="standalone-shell" role="main">
      <div className="titlebar-row">
        <WindowControls
          onClose={() => api?.closeThisWindow?.()}
          onMinimize={() => api?.minimizeThisWindow?.()}
        />
        <span className="titlebar-row__spacer" />
      </div>

      {screen === 'loading' && (
        <>
          {error ? (
            <>
              <div className="standalone-error" role="alert">
                {error}
              </div>
              <div className="standalone-actions">
                <button
                  type="button"
                  className="btn-submit"
                  aria-label={t('qTryAgain')}
                  disabled={busy}
                  onClick={() => loadNextQuestion()}
                >
                  {t('qTryAgain')}
                </button>
              </div>
            </>
          ) : (
            <p className="standalone-body">{t('qLoading')}</p>
          )}
        </>
      )}

      {screen === 'question' && currentQuestion && (
        <>
          <div className="onboarding-dimension-chips" role="progressbar" aria-label={t('qProgressAria')}>
            {DIMENSION_CHIPS.map((chip) => {
              const isCurrent = chip.key === currentQuestion.dimension;
              const clickable = isCurrent || reachedDims.includes(chip.key);
              return (
                <button
                  type="button"
                  key={chip.key}
                  className={
                    (isCurrent
                      ? 'onboarding-dimension-chip onboarding-dimension-chip--active'
                      : 'onboarding-dimension-chip') + ' no-drag'
                  }
                  style={{ fontFamily: 'inherit', cursor: clickable && !isCurrent ? 'pointer' : 'default' }}
                  disabled={!clickable || busy}
                  aria-current={isCurrent ? 'step' : undefined}
                  onClick={() => handleChipClick(chip.key)}
                >
                  {CHIP_LABEL_KEY[chip.key] ? t(CHIP_LABEL_KEY[chip.key]) : chip.label}
                </button>
              );
            })}
          </div>

          <p className="standalone-body">{displayedQuestion}</p>

          <textarea
            ref={textareaRef}
            className="free-text-input no-drag"
            aria-label={t('qAnswerAria')}
            placeholder={t('qPlaceholder')}
            value={answerText}
            onChange={(e) => setAnswerText(e.target.value)}
            rows={5}
          />

          {error && (
            <div className="standalone-error" role="alert">
              {error}
            </div>
          )}

          <div className="setup-footer no-drag">
            <div className="setup-footer__left">
              {canGoBack && (
                <button
                  type="button"
                  className="btn-secondary"
                  aria-label={t('back')}
                  disabled={busy}
                  onClick={() => prevDimensionKey && handleChipClick(prevDimensionKey)}
                >
                  {t('back')}
                </button>
              )}
              <button
                type="button"
                className="setup-skip"
                aria-label={t('qPreferNot')}
                disabled={busy}
                onClick={handleSkip}
              >
                {t('qPreferNot')}
              </button>
            </div>
            <button
              type="button"
              className="btn-submit setup-next"
              aria-label={isFinalStep ? t('qFinish') : t('next')}
              disabled={busy}
              onClick={handleNext}
            >
              {isFinalStep ? t('qFinish') : t('next')}
            </button>
          </div>
        </>
      )}

      {screen === 'completion' && (
        <>
          <h2 className="standalone-heading">{t('qCompletionTitle')}</h2>
          <p className="standalone-body">{t('qCompletionBody')}</p>
          <div className="standalone-actions">
            <button type="button" className="btn-submit" aria-label={t('qDone')} onClick={handleDone}>
              {t('qDone')}
            </button>
          </div>
        </>
      )}
    </div>
  );
};

export default OnboardingFlow;

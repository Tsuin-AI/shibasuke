// src/components/ExpandedPanel.tsx — screen 6
//
// The tall docked twin panel. Same conversational machinery as the floating
// shell (avatar stage, transcript, chat bar) with room to breathe, plus the
// launcher row that echoes the reference flow's Decor/Activity/Pet/Wardrobe.
//
// Minimizing collapses to the transparent glass floating twin — the SAME
// BrowserWindow, resized, not a second window.
import React, { useState } from 'react';
import '../design-tokens.css';
import { SettingsIcon, SkillIcon, MicIcon, StopIcon, SendIcon } from './Icons';
import ThinkingChip from './ThinkingChip';
import WindowControls from './WindowControls';
import { useT } from '../i18n';

export interface TranscriptTurn {
  id: string;
  role: 'you' | 'twin';
  text: string;
  error?: boolean;
  // Teach mode: the user question this twin reply answered, and whether the
  // reply has already been endorsed / corrected.
  question?: string;
  feedback?: 'corrected' | 'endorsed';
}

// Per-reply Teach-mode affordances (👍 / Correct). Owns the local open/text
// state of its correction box so each twin turn is independent.
const TeachRow: React.FC<{
  turn: TranscriptTurn;
  onEndorse?: (turn: TranscriptTurn) => void;
  onCorrect?: (turn: TranscriptTurn, correction: string) => void;
}> = ({ turn, onEndorse, onCorrect }) => {
  const { t } = useT();
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');

  if (turn.feedback === 'endorsed') {
    return <div className="transcript-turn__teach no-drag">{t('teachEndorsedTag')}</div>;
  }
  if (turn.feedback === 'corrected') {
    return <div className="transcript-turn__teach no-drag">{t('teachCorrectionSavedTag')}</div>;
  }
  if (turn.error || !turn.question) return null;

  return (
    <div className="transcript-turn__teach no-drag">
      <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
        <button
          type="button"
          className="panel-launcher no-drag"
          aria-label={t('goodAnswer')}
          title={t('goodAnswer')}
          onClick={() => onEndorse?.(turn)}
        >
          👍
        </button>
        <button
          type="button"
          className="panel-launcher no-drag"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
        >
          {t('correctButton')}
        </button>
      </div>
      {open && (
        <div className="no-drag" style={{ marginTop: 6 }}>
          <textarea
            className="free-text-input no-drag"
            placeholder={t('correctionPlaceholder')}
            aria-label={t('correctionLabel')}
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={3}
          />
          <div className="hypothesis-surface__actions">
            <button
              type="button"
              className="btn-submit no-drag"
              disabled={!text.trim()}
              onClick={() => {
                onCorrect?.(turn, text.trim());
                setOpen(false);
                setText('');
              }}
            >
              {t('saveButton')}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

interface Props {
  avatarSrc: string;
  twinState: string;
  transcript: TranscriptTurn[];
  transcriptEndRef: React.MutableRefObject<HTMLDivElement | null>;
  draft: string;
  onDraftChange: (v: string) => void;
  onSubmit: (e: React.FormEvent<HTMLFormElement>) => void;
  isRecording: boolean;
  onMicDown: () => void;
  onMicUp: () => void;
  banner: { kind: 'error' | 'info'; text: string } | null;
  pendingCount: number;
  onOpenPending: () => void;
  onMinimize: () => void;
  stateLabel: string;
  // v4.5: scheduled-task pings (Phase 4 CRON-05) stay reachable from the
  // docked panel, not only from the floating shell.
  // Lip-sync: optional mouth-open frame, swapped in while mouthOpen is true.
  avatarOpenSrc?: string | null;
  mouthOpen?: boolean;
  pingCount?: number;
  onOpenPing?: () => void;
  // IN-05: parity with the floating shell — mode / confidence / topic chips and
  // the clear-conversation control.
  twinMode?: string;
  twinConfidence?: { emoji: string; label: string } | null;
  twinTopic?: string | null;
  displayName?: string;
  onClearConversation?: () => void;
  // Teach mode: show 👍 / Correct on each twin reply so the developer can teach
  // the twin from the chat (the RLPF loop, in conversation form).
  teachMode?: boolean;
  onToggleTeach?: () => void;
  onEndorse?: (turn: TranscriptTurn) => void;
  onCorrect?: (turn: TranscriptTurn, correction: string) => void;
  // Teach (multi-turn): a session whose corrections are saved as ONE thread.
  teachSessionActive?: boolean;
  onStartTeachSession?: () => void;
  onEndTeachSession?: () => void;
}

const ExpandedPanel: React.FC<Props> = ({
  avatarSrc,
  twinState,
  transcript,
  transcriptEndRef,
  draft,
  onDraftChange,
  onSubmit,
  isRecording,
  onMicDown,
  onMicUp,
  banner,
  pendingCount,
  onOpenPending,
  onMinimize,
  stateLabel,
  avatarOpenSrc = null,
  mouthOpen = false,
  pingCount = 0,
  onOpenPing,
  twinMode = 'conversational',
  twinConfidence = null,
  twinTopic = null,
  displayName = 'your',
  onClearConversation,
  teachMode = false,
  onToggleTeach,
  onEndorse,
  onCorrect,
  teachSessionActive = false,
  onStartTeachSession,
  onEndTeachSession,
}) => {
  const api = (window as any).floatingAPI;
  const { t } = useT();

  return (
    <div className="panel-shell">
      <div className="panel-titlebar">
        {/* Green (zoom) collapses to the floating twin — the native slot for
            "change this window's size", which is exactly what it does. */}
        <WindowControls onToggleSize={onMinimize} expanded />
        <span className="titlebar-row__spacer" />
        <span className="panel-titlebar__name">{t('yourAiTwin')}</span>
      </div>

      <div className={`avatar-stage avatar-stage--${twinState} panel-avatar`}>
        <span className="avatar-ring avatar-ring--outer" aria-hidden="true" />
        <span className="avatar-ring avatar-ring--inner" aria-hidden="true" />
        <div
          className={`mode-badge mode-badge--${twinMode}`}
          title={twinMode === 'coding' ? t('modeCodeTitle') : t('modeChatTitle')}
        >
          {twinMode === 'coding' ? t('modeCodeLabel') : t('modeChatLabel')}
        </div>
        {twinConfidence && (
          <div
            className="confidence-badge"
            title={t('confidenceTitle').replace('{label}', twinConfidence.label).replace('{name}', displayName)}
          >
            {twinConfidence.emoji} {twinConfidence.label}
          </div>
        )}
        {twinTopic && (
          <div
            className="topic-chip"
            title={t('topicTitle')}
          >
            🧵 {twinTopic}
          </div>
        )}
        <img src={mouthOpen && avatarOpenSrc ? avatarOpenSrc : avatarSrc} className="avatar-img" alt="" aria-hidden="true" />
        {twinState === 'thinking' && <ThinkingChip />}
      </div>
      <span className="sr-only" role="status" aria-live="polite">
        {stateLabel}
      </span>

      {/* Launcher row — the reference flow's icon shelf, wired to real surfaces. */}
      <div className="panel-launchers no-drag">
        <button type="button" className="panel-launcher" onClick={onOpenPending}>
          <span className="panel-launcher__glyph">
            {pendingCount > 0 ? pendingCount : '—'}
          </span>
          <span className="panel-launcher__label">{t('launcherPending')}</span>
        </button>
        <button
          type="button"
          className="panel-launcher"
          onClick={() => api?.openSettings?.()}
        >
          <span className="panel-launcher__glyph"><SettingsIcon size={18} /></span>
          <span className="panel-launcher__label">{t('launcherSettings')}</span>
        </button>
        <button
          type="button"
          className="panel-launcher"
          onClick={() => api?.openSkill?.()}
        >
          <span className="panel-launcher__glyph"><SkillIcon size={18} /></span>
          <span className="panel-launcher__label">{t('launcherSkills')}</span>
        </button>
        <button
          type="button"
          className="panel-launcher"
          onClick={() => api?.openScheduledTasks?.()}
        >
          <span className="panel-launcher__glyph">⏰</span>
          <span className="panel-launcher__label">{t('launcherTasks')}</span>
        </button>
        {pingCount > 0 && onOpenPing && (
          <button type="button" className="panel-launcher" onClick={onOpenPing}>
            <span className="panel-launcher__glyph">🔔 {pingCount}</span>
            <span className="panel-launcher__label">{t('launcherPings')}</span>
          </button>
        )}
        {transcript.length > 0 && onClearConversation && (
          <button type="button" className="panel-launcher" onClick={onClearConversation}>
            <span className="panel-launcher__glyph">✕</span>
            <span className="panel-launcher__label">{t('launcherClear')}</span>
          </button>
        )}
        <button
          type="button"
          className="panel-launcher"
          onClick={() => api?.openOnboarding?.()}
        >
          <span className="panel-launcher__glyph">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="12" cy="8" r="4" />
              <path d="M5 21a7 7 0 0 1 14 0" />
            </svg>
          </span>
          <span className="panel-launcher__label">{t('launcherProfile')}</span>
        </button>
      </div>

      {onToggleTeach && (
        <div className="no-drag" style={{ padding: '0 12px 6px', fontSize: 12 }}>
          <button
            type="button"
            className="panel-launcher no-drag"
            aria-pressed={teachMode}
            title={t('teachToggleTitle')}
            onClick={onToggleTeach}
          >
            {teachMode ? t('teachModeOn') : t('teachModeOff')}
          </button>
          {teachMode && (
            <span style={{ marginLeft: 8, opacity: 0.8 }}>
              {t('teachModeHint')}
            </span>
          )}
        </div>
      )}

      {onStartTeachSession && (
        <div className="no-drag" style={{ padding: '0 12px 6px', fontSize: 12 }}>
          <button
            type="button"
            className="panel-launcher no-drag"
            aria-pressed={teachSessionActive}
            title={t('teachSessionTitle')}
            onClick={teachSessionActive ? onEndTeachSession : onStartTeachSession}
          >
            {teachSessionActive ? t('teachSessionRecording') : t('teachSessionStart')}
          </button>
          {teachSessionActive && (
            <span style={{ marginLeft: 8, opacity: 0.8 }}>
              {t('teachSessionHint')}
            </span>
          )}
        </div>
      )}

      <div className="transcript panel-transcript no-drag">
        {transcript.length === 0 ? (
          <p className="panel-transcript__empty">
            {t('transcriptEmpty')}
          </p>
        ) : (
          transcript.map((turn) => (
            <div
              key={turn.id}
              className={`transcript-turn transcript-turn--${turn.role}${
                turn.error ? ' transcript-turn--error' : ''
              }`}
            >
              <span className="transcript-turn__role">{turn.role === 'you' ? t('roleYou') : t('roleTwin')}</span>
              <p className="transcript-turn__text">{turn.text}</p>
              {teachMode && turn.role === 'twin' && (
                <TeachRow turn={turn} onEndorse={onEndorse} onCorrect={onCorrect} />
              )}
            </div>
          ))
        )}
        <div ref={transcriptEndRef} />
      </div>

      {banner && (
        <div className={`shell-banner shell-banner--${banner.kind}`} role="alert">
          {banner.text}
        </div>
      )}

      <form className="chat-bar no-drag" onSubmit={onSubmit}>
        <input
          name="postContent"
          className="chat-input"
          placeholder={t('askYourTwin')}
          value={draft}
          onChange={(e) => onDraftChange(e.target.value)}
          aria-label={t('messageYourTwin')}
        />
        <div className="chat-actions">
          <button
            type="button"
            className={`icon-btn icon-btn--mic${isRecording ? ' icon-btn--recording' : ''}`}
            aria-label={t('holdToTalk')}
            aria-pressed={isRecording}
            title={t('holdToTalk')}
            onMouseDown={onMicDown}
            onMouseUp={onMicUp}
            onMouseLeave={onMicUp}
          >
            {isRecording ? <StopIcon /> : <MicIcon />}
          </button>
          <button
            type="submit"
            className="icon-btn icon-btn--send"
            aria-label={t('sendMessage')}
            title={t('sendMessage')}
            disabled={!draft.trim()}
          >
            <SendIcon />
          </button>
        </div>
      </form>
    </div>
  );
};

export default ExpandedPanel;

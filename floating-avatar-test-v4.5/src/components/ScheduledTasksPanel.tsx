// src/components/ScheduledTasksPanel.tsx
//
// Scheduled Tasks management panel (CRON-07) — standalone window
// (#/scheduled-tasks, 440x560), view/manage only: job creation is entirely
// chat-driven (04-CONTEXT.md phase boundary). Modeled on SettingsPanel's
// consent-list list-with-per-row-actions + inline-confirm pattern and
// PendingQueuePanel's queue-panel/queue-row/queue-empty classes (04-UI-SPEC.md
// §2). No footer CTA.
import React, { useEffect, useState } from 'react';
import '../design-tokens.css';
import { DEV_ID } from '../devId';
import { useT, type StringKey } from '../i18n';

export interface ScheduledJob {
  id: string;
  created_at: string;
  schedule: { kind: 'daily' | 'interval'; at?: string; tz?: string; every_minutes?: number };
  action: { target: string; query?: string };
  condition: string;
  notify: { in_app: boolean; discord: boolean };
  enabled: boolean;
  // Not declared on 04-UI-SPEC.md's ScheduledJob interface, but twin/notify.py's
  // _build_record reads `job.get("title")` — an optional field a job record
  // may carry. Falls back to action.query/condition when absent (04-UI-SPEC.md
  // Assumptions, "the panel derives its display title...").
  title?: string;
  last_run: { checked_at: string; fired: boolean; observed?: string | null; error?: string | null } | null;
}

type TFn = (key: StringKey) => string;

function jobTitle(job: ScheduledJob, t: TFn): string {
  return job.title || job.action?.query || job.condition || t('stScheduledCheck');
}

// New helper (04-UI-SPEC.md §2): so the raw schedule shape
// ({kind:"daily", at, tz} / {kind:"interval", every_minutes}) never leaks
// into markup. Renders in the developer's local timezone; the job's stored
// tz is appended only when it differs from local (Assumption 8). Time and
// count formatting follow the app language via Intl.*.
function formatScheduleSummary(schedule: ScheduledJob['schedule'], t: TFn, language: string): string {
  if (!schedule) return t('stCustomSchedule');
  if (schedule.kind === 'daily') {
    const at = schedule.at || '00:00';
    const [hStr, mStr] = at.split(':');
    const h = parseInt(hStr, 10) || 0;
    const m = (mStr || '00').padStart(2, '0');
    const d = new Date(2000, 0, 1, h, parseInt(m, 10) || 0);
    let timeStr: string;
    try {
      timeStr = new Intl.DateTimeFormat(language, { hour: 'numeric', minute: '2-digit' }).format(d);
    } catch {
      const suffix = h >= 12 ? 'pm' : 'am';
      let h12 = h % 12;
      if (h12 === 0) h12 = 12;
      timeStr = `${h12}:${m}${suffix}`;
    }
    let localTz = '';
    try {
      localTz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    } catch {
      localTz = '';
    }
    const tzSuffix = schedule.tz && localTz && schedule.tz !== localTz ? ` (${schedule.tz})` : '';
    return t('stDailyAt').replace('{time}', timeStr) + tzSuffix;
  }
  if (schedule.kind === 'interval') {
    const minutes = schedule.every_minutes || 0;
    const wholeHours = minutes > 0 && minutes % 60 === 0;
    const unit = wholeHours ? 'hour' : 'minute';
    const amount = wholeHours ? minutes / 60 : minutes;
    let valueStr: string;
    try {
      valueStr = new Intl.NumberFormat(language, { style: 'unit', unit, unitDisplay: 'short' }).format(amount);
    } catch {
      valueStr = wholeHours ? `${amount} hr` : `${amount} min`;
    }
    return t('stEvery').replace('{value}', valueStr);
  }
  return t('stCustomSchedule');
}

// Duplicated from PendingQueuePanel's (unexported) formatTimestamp helper —
// PendingQueuePanel.tsx isn't in this plan's files_modified list.
function formatTimestamp(iso: string | null | undefined, t: TFn, language: string): string {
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

function formatLastRun(lastRun: ScheduledJob['last_run'], t: TFn, language: string): string {
  if (!lastRun) return t('stNeverRun');
  const rel = formatTimestamp(lastRun.checked_at, t, language);
  if (lastRun.error) return t('stCheckFailed').replace('{when}', rel);
  if (lastRun.fired) return t('stFired').replace('{when}', rel);
  return lastRun.observed
    ? t('stCheckedObserved').replace('{observed}', String(lastRun.observed)).replace('{when}', rel)
    : t('stCheckedNotMet').replace('{when}', rel);
}

const ScheduledTasksPanel: React.FC = () => {
  const { t, language } = useT();
  const [jobs, setJobs] = useState<ScheduledJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmingJobId, setConfirmingJobId] = useState<string | null>(null);
  const [pendingJobIds, setPendingJobIds] = useState<Set<string>>(() => new Set<string>());

  const api = (window as any).floatingAPI;

  const loadJobs = () => {
    if (!api?.listScheduledTasks) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .listScheduledTasks(DEV_ID)
      .then((res: any) => {
        setLoading(false);
        if (!Array.isArray(res)) {
          setError(t('stLoadError'));
          return;
        }
        // Newest-created first (Assumption 7 — no ordering requirement was
        // specified upstream; matches the lack of any sort on consent-list).
        const sorted = [...res].sort((a, b) => (b.created_at || '').localeCompare(a.created_at || ''));
        setJobs(sorted);
      })
      .catch(() => {
        setLoading(false);
        setError(t('stLoadError'));
      });
  };

  useEffect(() => {
    loadJobs();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const markPending = (jobId: string, isPending: boolean) => {
    setPendingJobIds((prev) => {
      const next = new Set(prev);
      if (isPending) next.add(jobId);
      else next.delete(jobId);
      return next;
    });
  };

  const handleToggle = (job: ScheduledJob) => {
    if (pendingJobIds.has(job.id)) return;
    const nextEnabled = !job.enabled;
    // Optimistic update, revert on error (04-UI-SPEC.md §2 states).
    setJobs((prev) => prev.map((j) => (j.id === job.id ? { ...j, enabled: nextEnabled } : j)));
    markPending(job.id, true);
    setActionError(null);

    api
      ?.setScheduledTaskEnabled({ dev_id: DEV_ID, job_id: job.id, enabled: nextEnabled })
      .then((res: any) => {
        markPending(job.id, false);
        if (res && res.error) {
          setJobs((prev) => prev.map((j) => (j.id === job.id ? { ...j, enabled: job.enabled } : j)));
          setActionError(t('stActionError'));
        }
      })
      .catch(() => {
        markPending(job.id, false);
        setJobs((prev) => prev.map((j) => (j.id === job.id ? { ...j, enabled: job.enabled } : j)));
        setActionError(t('stActionError'));
      });
  };

  const handleDeleteConfirm = (job: ScheduledJob) => {
    if (pendingJobIds.has(job.id)) return;
    markPending(job.id, true);
    setActionError(null);

    api
      ?.deleteScheduledTask({ dev_id: DEV_ID, job_id: job.id })
      .then((res: any) => {
        markPending(job.id, false);
        setConfirmingJobId(null);
        if (res && res.error) {
          setActionError(t('stActionError'));
          return;
        }
        loadJobs();
      })
      .catch(() => {
        markPending(job.id, false);
        setConfirmingJobId(null);
        setActionError(t('stActionError'));
      });
  };

  return (
    <div className="standalone-shell" role="main">
      <h1 className="standalone-heading">{t('stHeading')}</h1>

      <p className="settings-helper-text">
        {t('stChatHint')}
      </p>

      {error && (
        <div className="standalone-error" role="alert">
          {error}
        </div>
      )}
      {actionError && (
        <div className="standalone-error" role="alert">
          {actionError}
        </div>
      )}

      {loading ? (
        <p className="settings-helper-text">{t('stLoading')}</p>
      ) : jobs.length === 0 && !error ? (
        <div className="queue-empty">
          <h2 className="standalone-heading">{t('stEmptyHeading')}</h2>
          <p className="standalone-body">
            {t('stEmptyBody')}
          </p>
        </div>
      ) : (
        <div className="queue-panel" role="list" aria-label={t('stHeading')}>
          {jobs.map((job) => {
            const title = jobTitle(job, t);
            const pending = pendingJobIds.has(job.id);

            if (confirmingJobId === job.id) {
              return (
                <div key={job.id} className="consent-list__confirm">
                  <p className="standalone-body">
                    {t('stDeleteConfirm')}
                  </p>
                  <div className="consent-list__confirm-actions">
                    <button
                      type="button"
                      className="btn-secondary"
                      aria-label={t('settingsCancel')}
                      disabled={pending}
                      onClick={() => setConfirmingJobId(null)}
                    >
                      {t('settingsCancel')}
                    </button>
                    <button
                      type="button"
                      className="btn-destructive"
                      aria-label={t('stConfirmDeleteAria').replace('{title}', title)}
                      disabled={pending}
                      onClick={() => handleDeleteConfirm(job)}
                    >
                      {t('stDeleteTask')}
                    </button>
                  </div>
                </div>
              );
            }

            return (
              <div key={job.id} className="schedule-row" role="listitem">
                <div className="schedule-row__main">
                  <span className="queue-row__message">{formatScheduleSummary(job.schedule, t, language)}</span>
                  <span className="queue-row__meta">"{job.condition}"</span>
                  {job.action?.target && <span className="queue-row__meta">{job.action.target}</span>}
                  <span className="schedule-row__result">{formatLastRun(job.last_run, t, language)}</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-sm)', flexShrink: 0 }}>
                  <button
                    type="button"
                    className={job.enabled ? 'schedule-toggle schedule-toggle--on' : 'schedule-toggle'}
                    aria-label={`${t(job.enabled ? 'stDisable' : 'stEnable')} ${title}`}
                    aria-pressed={job.enabled}
                    title={t(job.enabled ? 'stDisable' : 'stEnable')}
                    disabled={pending}
                    onClick={() => handleToggle(job)}
                  />
                  <button
                    type="button"
                    className="btn-destructive"
                    aria-label={t('stDeleteAria').replace('{title}', title)}
                    title={t('stDelete')}
                    disabled={pending}
                    onClick={() => setConfirmingJobId(job.id)}
                  >
                    {t('stDelete')}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default ScheduledTasksPanel;

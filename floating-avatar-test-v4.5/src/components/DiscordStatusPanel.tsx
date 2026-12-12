// src/components/DiscordStatusPanel.tsx
//
// Discord bot status panel — standalone window (#/discord-status, 440x520).
// Merges local config (token saved / enabled / owner set — the token itself is
// never exposed to the renderer) with the backend's live runtime status
// (connected, bot user, guild count) via floatingAPI.getDiscordStatus().
import React, { useEffect, useState } from 'react';
import '../design-tokens.css';
import { DEV_ID } from '../devId';
import { useT, type StringKey } from '../i18n';

interface DiscordStatus {
  config?: { tokenSaved?: boolean; enabled?: boolean; ownerSet?: boolean };
  bots?: Record<string, { connected?: boolean; user?: string | null; guilds?: number }>;
  running?: boolean;
}

type TFn = (key: StringKey) => string;

function summaryLine(status: DiscordStatus | null, t: TFn, language: string): string {
  const config = status?.config;
  const bot = status?.bots?.[DEV_ID];
  if (!config?.enabled || !config?.tokenSaved) {
    return t('dsDisabled');
  }
  if (bot?.connected) {
    const guilds = bot.guilds ?? 0;
    let unit: string;
    try {
      const cat = new Intl.PluralRules(language).select(guilds);
      unit =
        cat === 'one'
          ? t('dsServerOne')
          : cat === 'few'
            ? t('dsServerFew')
            : cat === 'many'
              ? t('dsServerMany')
              : t('dsServerOther');
    } catch {
      unit = guilds === 1 ? t('dsServerOne') : t('dsServerOther');
    }
    return t('dsConnected')
      .replace('{user}', bot.user ?? t('dsTheBot'))
      .replace('{count}', String(guilds))
      .replace('{unit}', unit);
  }
  if (status?.running) {
    return t('dsNotConnected');
  }
  return t('dsNotRunning');
}

const mark = (v?: boolean) => (v ? '✓' : '—');

const DiscordStatusPanel: React.FC = () => {
  const { t, language } = useT();
  const [status, setStatus] = useState<DiscordStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const api = (window as any).floatingAPI;

  const load = () => {
    if (!api?.getDiscordStatus) {
      setLoading(false);
      setError(t('dsLoadError'));
      return Promise.resolve();
    }
    setLoading(true);
    setError(null);
    return Promise.resolve(api.getDiscordStatus())
      .then((res: any) => {
        setLoading(false);
        if (!res || typeof res !== 'object') {
          setError(t('dsLoadError'));
          return;
        }
        setStatus(res as DiscordStatus);
      })
      .catch(() => {
        setLoading(false);
        setError(t('dsLoadError'));
      });
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRestart = () => {
    Promise.resolve(api?.promptRestartBackend?.())
      .catch(() => undefined)
      .then(() => load());
  };

  return (
    <div className="standalone-shell" role="main">
      <h1 className="standalone-heading">{t('dsHeading')}</h1>

      {error && (
        <div className="standalone-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <p className="settings-helper-text">{t('dsLoading')}</p>
      ) : (
        status && (
          <>
            <p className="standalone-body" aria-live="polite">{summaryLine(status, t, language)}</p>
            <ul className="standalone-body" aria-label={t('dsDetailsAria')}>
              <li>{t('dsTokenSaved')} {mark(status.config?.tokenSaved)}</li>
              <li>{t('dsEnabled')} {mark(status.config?.enabled)}</li>
              <li>{t('dsOwnerSet')} {mark(status.config?.ownerSet)}</li>
              <li>{t('dsBackendRunning')} {mark(status.running)}</li>
            </ul>
          </>
        )
      )}

      <div style={{ display: 'flex', gap: 'var(--space-sm)' }}>
        <button
          type="button"
          className="btn-secondary no-drag"
          aria-label={t('dsRefreshAria')}
          disabled={loading}
          onClick={() => load()}
        >
          {t('dsRefresh')}
        </button>
        <button
          type="button"
          className="btn-secondary no-drag"
          aria-label={t('dsRestart')}
          onClick={handleRestart}
        >
          {t('dsRestart')}
        </button>
      </div>
    </div>
  );
};

export default DiscordStatusPanel;

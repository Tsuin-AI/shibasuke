// src/components/WindowControls.tsx
//
// The window is frameless (frame: false) so macOS draws no title bar and no
// traffic lights. Without these there is literally no way to quit or minimize
// the app from the UI.
//
// Deliberately macOS-shaped — red/amber/green at top-left — because that is
// where a Mac user's eye and cursor already go. Glyphs appear on hover, as
// they do natively.
//   red    close (quits — this is the app's only main window)
//   amber  minimize to the Dock
//   green  toggle expanded panel <-> floating twin (the native "zoom" slot)
//
// When onClose/onMinimize are passed, the red/amber controls act on THAT
// window instead (e.g. a frameless child window's own close/minimize), so the
// red dot does not always quit the app — it closes only the window that owns
// those overrides.
import React from 'react';
import { useT } from '../i18n';

interface Props {
  /** Green button: expand to the docked panel, or collapse back. */
  onToggleSize?: () => void;
  expanded?: boolean;
  /** Override the red control; defaults to quitting the app (main window). */
  onClose?: () => void;
  /** Override the amber control; defaults to minimizing the main window. */
  onMinimize?: () => void;
}

const WindowControls: React.FC<Props> = ({ onToggleSize, expanded, onClose, onMinimize }) => {
  const api = (window as any).floatingAPI;
  const { t } = useT();

  return (
    <div className="window-controls no-drag">
      <button
        type="button"
        className="window-control window-control--close"
        aria-label={t('ctrlQuit')}
        title={t('ctrlQuit')}
        onClick={() => (onClose ? onClose() : api?.windowClose?.())}
      >
        <svg viewBox="0 0 10 10" aria-hidden="true">
          <path d="M3 3l4 4M7 3l-4 4" />
        </svg>
      </button>
      <button
        type="button"
        className="window-control window-control--minimize"
        aria-label={t('ctrlMinimize')}
        title={t('ctrlMinimize')}
        onClick={() => (onMinimize ? onMinimize() : api?.windowMinimize?.())}
      >
        <svg viewBox="0 0 10 10" aria-hidden="true">
          <path d="M2.5 5h5" />
        </svg>
      </button>
      {onToggleSize && (
        <button
          type="button"
          className="window-control window-control--zoom"
          aria-label={expanded ? t('ctrlCollapse') : t('ctrlExpand')}
          title={expanded ? t('ctrlCollapse') : t('ctrlExpand')}
          onClick={onToggleSize}
        >
          <svg viewBox="0 0 10 10" aria-hidden="true">
            {expanded ? (
              <path d="M3.2 6.8h0M6.5 3.5L3.5 6.5M6.5 6.5V4.2M6.5 6.5H4.2" />
            ) : (
              <path d="M3.5 6.5L6.5 3.5M3.5 4.6V3.5H4.6M6.5 5.4v1.1H5.4" />
            )}
          </svg>
        </button>
      )}
    </div>
  );
};

export default WindowControls;

// src/components/PanelCloseButton.tsx
//
// The standalone child panels (Scheduled Tasks, Settings, Skill, Onboarding)
// open as FRAMELESS BrowserWindows — macOS/Linux draw no title bar and no
// close control, so without this there is literally no visible way to dismiss
// one (only the undiscoverable Cmd+W / Ctrl+W).
//
// Deliberately a top-right ✕ (not the app's top-left traffic lights): it reads
// as "dismiss this panel", not "quit the app", and that corner is clear in all
// four panels (their headings are left-aligned). Cross-platform by design — it
// closes only THIS window via `close-this-window`, never quits the app.
//
// Also closes on Escape, the conventional "dismiss" key on both macOS and Linux.
import React, { useEffect } from 'react';

const PanelCloseButton: React.FC = () => {
  const close = () => (window as any).floatingAPI?.closeThisWindow?.();

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  return (
    <button
      type="button"
      className="panel-close no-drag"
      aria-label="Close panel"
      title="Close panel (Esc)"
      onClick={close}
    >
      <svg viewBox="0 0 12 12" aria-hidden="true">
        <path d="M3 3l6 6M9 3l-6 6" />
      </svg>
    </button>
  );
};

export default PanelCloseButton;

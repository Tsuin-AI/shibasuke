// src/main.tsx
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import OnboardingFlow from './components/OnboardingFlow';
import SettingsPanel from './components/SettingsPanel';
import SkillReviewPanel from './components/SkillReviewPanel';
import ScheduledTasksPanel from './components/ScheduledTasksPanel';
import DiscordStatusPanel from './components/DiscordStatusPanel';
import PanelCloseButton from './components/PanelCloseButton';
import { LanguageProvider } from './i18n';
import './index.css';

// Standalone-window routing (01-05, extended Phase 4 CRON-07): main.js opens
// each standalone BrowserWindow at
// `${devServerUrl|indexHtml}#/onboarding|/settings|/skill|/scheduled-tasks`.
// Renders the matching surface by `window.location.hash`; anything else
// (including the resting floating-shell window, which has no hash) falls
// through to the existing `App`.
function Root() {
  const hash = window.location.hash;
  // Child panels are frameless standalone windows: wrap each with a top-right
  // ✕ (PanelCloseButton) so it can be dismissed. The resting floating shell
  // (<App/>, no hash) keeps its own top-left WindowControls and gets no ✕.
  if (hash.startsWith('#/onboarding'))
    return (<LanguageProvider><OnboardingFlow /><PanelCloseButton /></LanguageProvider>);
  if (hash.startsWith('#/settings'))
    return (<LanguageProvider><SettingsPanel /><PanelCloseButton /></LanguageProvider>);
  if (hash.startsWith('#/skill'))
    return (<LanguageProvider><SkillReviewPanel /><PanelCloseButton /></LanguageProvider>);
  if (hash.startsWith('#/scheduled-tasks'))
    return (<LanguageProvider><ScheduledTasksPanel /><PanelCloseButton /></LanguageProvider>);
  if (hash.startsWith('#/discord-status'))
    return (<LanguageProvider><DiscordStatusPanel /><PanelCloseButton /></LanguageProvider>);
  // <App /> self-wraps in LanguageProvider (AppInner pattern).
  return <App />;
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Root />
  </React.StrictMode>
);

// src/devId.ts
//
// Single source of truth for the prototype's developer id in the renderer.
// Historically each standalone window (App + the Settings / Onboarding /
// SkillReview / ScheduledTasks / DiscordStatus panels) hardcoded this id
// independently, so the renderer always sent 'demo-dev' regardless of the
// backend's TWIN_DEV_ID. This centralizes it; the value matches the backend
// default. A real multi-user build would derive it per session (e.g. from
// `git config user.email` surfaced by the backend).
// Override at build/dev time with VITE_TWIN_DEV_ID (e.g. to match the
// backend's TWIN_DEV_ID); unset => 'demo-dev'.
export const DEV_ID: string = import.meta.env.VITE_TWIN_DEV_ID || 'demo-dev';

// src/global.d.ts
//
// Ambient declarations for the two contextBridge globals exposed by
// electron/preload.js. `floatingAPI` is referenced both as a bare global
// (existing legacy code, e.g. App.tsx's handleSubmit) and via `window.*`
// (new Phase 1 components) — both forms need to resolve. Kept as `any`
// intentionally: preload.js is JS, not TS, so there is no single source of
// truth to derive a precise shape from without duplicating it here (and
// risking drift). Tightening this to a real interface is a reasonable
// fast-follow, not required for this phase's walking-skeleton scope.
export {};

declare global {
  interface Window {
    floatingAPI: any;
    electron: any;
  }

  const floatingAPI: Window['floatingAPI'];
}

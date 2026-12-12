// Speech-to-text (Whisper) language resolution.
//
// STT follows the app UI language by default. The renderer resolves a Whisper /
// ISO-639-1 code per request and sends it as the X-STT-Language header, so a
// change takes effect on the next voice input with no backend relaunch.
//
// UI language codes (i18n LANGUAGES) are mostly already ISO-639-1; the only
// many-to-one entries are zh-Hans and zh-Hant, which both collapse to Whisper's
// single 'zh'. 'follow' is resolved in resolveSttLang() and is therefore NOT
// listed in STT_SETTING_VALUES (the valid NON-follow stored values).

const WHISPER_OVERRIDES: Record<string, string> = {
  'zh-Hans': 'zh',
  'zh-Hant': 'zh',
};

// Map a UI language code to a Whisper/ISO code. Key match is exact (the zh
// codes are mixed-case); anything else passes through unchanged.
export function whisperLangFor(uiCode: string): string {
  const code = String(uiCode ?? '').trim();
  if (!code) return 'en';
  return WHISPER_OVERRIDES[code] ?? code;
}

// Resolve the stored sttLanguage setting + the live UI language into the code
// the backend understands: 'auto' = Whisper autodetect, an ISO code = force it.
// ''/null/undefined/'follow' follow the UI language.
export function resolveSttLang(setting: string | null | undefined, uiLanguage: string): string {
  const s = String(setting ?? '').trim();
  if (s === '' || s.toLowerCase() === 'follow') return whisperLangFor(uiLanguage);
  if (s.toLowerCase() === 'auto') return 'auto';
  return s.toLowerCase();
}

export const STT_SETTING_VALUES: readonly string[] = [
  'auto', 'en', 'zh', 'ms', 'ja', 'ko', 'es', 'fr', 'de', 'pt', 'it', 'ru',
];

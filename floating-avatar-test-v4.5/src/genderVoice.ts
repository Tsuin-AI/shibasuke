// src/genderVoice.ts
//
// Shared by onboarding (SetupFlow) and Settings (SettingsPanel): a developer
// gender choice seeds matching DEFAULT voices. It is a convenience seed only —
// the backend has its own fallbacks. A field is (re)seeded when it is EMPTY or
// still carries the OTHER gender's default (a leftover from an earlier gender
// pick), so CHANGING gender updates the voice too; a genuine (non-default) voice
// choice is never overwritten.
//
// All three voice fields are seeded together so the default matches whichever
// engine/platform ends up active (macOS `say`, JA `say`, or KittenTTS).

export type Gender = '' | 'male' | 'female';

export type VoiceField = 'ttsVoice' | 'ttsSayVoiceJa' | 'ttsKittenVoice';

export const VOICE_FIELDS: VoiceField[] = ['ttsVoice', 'ttsSayVoiceJa', 'ttsKittenVoice'];

const DEFAULTS: Record<'male' | 'female', Record<VoiceField, string>> = {
  female: { ttsVoice: 'Samantha', ttsSayVoiceJa: 'Kyoko', ttsKittenVoice: 'expr-voice-5-f' },
  // macOS `say` male voice. 'Fred' (en_US), not 'Alex': Alex is a legacy voice
  // that current macOS no longer ships by default, and `say -v Alex` silently
  // falls back to a high-pitched (female-sounding) default, so male picks spoke
  // female. 'Fred' is a long-bundled en_US male voice.
  male: { ttsVoice: 'Fred', ttsSayVoiceJa: 'Otoya', ttsKittenVoice: 'expr-voice-5-m' },
};

// The default voice for one field; '' when gender is unset (no forced default).
export function genderDefaultVoice(gender: Gender | string | null | undefined, field: VoiceField): string {
  if (gender !== 'male' && gender !== 'female') return '';
  return DEFAULTS[gender][field];
}

const isEmpty = (v: unknown) => v === null || v === undefined || (typeof v === 'string' && v.trim() === '');

// The chosen gender's own default for one field, and the OTHER gender's default
// (the value a field holds when a previous gender pick seeded it). '' for an
// unset gender, which has no "other".
function oppositeGenderDefault(gender: 'male' | 'female', field: VoiceField): string {
  return DEFAULTS[gender === 'male' ? 'female' : 'male'][field];
}

// Patch of the voice fields a gender choice should set: each field that is EMPTY,
// or that still carries the OTHER gender's default (a leftover seed), is set to
// the chosen gender's default. A genuine (non-default) voice choice is left
// alone, and a field already at the chosen default is omitted. Returns {} for an
// unset gender or when nothing needs to change.
export function genderSeedPatch(
  gender: Gender | string | null | undefined,
  current: Partial<Record<VoiceField, string | null | undefined>>
): Partial<Record<VoiceField, string>> {
  const patch: Partial<Record<VoiceField, string>> = {};
  if (gender !== 'male' && gender !== 'female') return patch;
  for (const f of VOICE_FIELDS) {
    const d = DEFAULTS[gender][f];
    const cur = current[f];
    const curStr = typeof cur === 'string' ? cur.trim() : '';
    // Fill when empty, or replace the OTHER gender's leftover default; never
    // overwrite a custom voice, and skip a no-op when already at the default.
    const replaceable = isEmpty(cur) || curStr === oppositeGenderDefault(gender, f);
    if (replaceable && curStr !== d) patch[f] = d;
  }
  return patch;
}

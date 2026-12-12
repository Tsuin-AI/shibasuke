// electron/normalize.js
//
// Whisper appends a trailing-period artifact that typed text lacks
// ("Hello" spoken -> "Hello."), and the temp-0 deterministic backend then
// produces a DIFFERENT answer for "Hello." vs "Hello" -- so voice input
// diverges from typed input for the same words. Strip exactly one trailing
// period (never "?" or "!", never internal periods) so voice and typed
// paths converge on the same transcript.
//
// Pure CommonJS, zero electron/node-only deps -- must import under bare node.

function normalizeTranscript(s) {
  if (typeof s !== 'string') return s;

  let out = s.trim();

  if (out.endsWith('.')) {
    out = out.slice(0, -1);
  }

  out = out.trim();

  return out;
}

module.exports = { normalizeTranscript };

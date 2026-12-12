// electron/spoken.js
//
// The backend returns a JSON-encoded string (e.g. "Hello!\n" -- surrounding
// quotes plus a backslash-n escape), because /complete's response body is a
// JSON-serialized Python str. JSON.parse unwraps the quotes AND converts
// every escape (newline, tab, quote, unicode) to real characters in one
// step -- a real trailing newline is then removed by trim, and any internal
// newlines become real whitespace, harmless to TTS, instead of a spoken
// "backslash n" escape sequence.
//
// Pure CommonJS, zero electron/node-only deps -- must import under bare node.

function decodeSpoken(s) {
  let out = s;

  try {
    const parsed = JSON.parse(s);
    if (typeof parsed === 'string') {
      out = parsed;
    }
  } catch (e) {
    // not valid JSON -- keep the raw input
  }

  if (typeof out === 'string') {
    out = out.trim();
  }

  return out;
}

module.exports = { decodeSpoken };

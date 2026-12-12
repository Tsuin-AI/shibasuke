// electron/spoken.test.cjs
// Runnable with bare `node electron/spoken.test.cjs` -- no jest/vitest (none exists).

const assert = require('assert');
const { decodeSpoken } = require('./spoken');

// JSON-encoded "Hello!" with a trailing newline escape -> quotes gone, trailing newline trimmed away.
assert.strictEqual(decodeSpoken(JSON.stringify('Hello!\n')), 'Hello!');

// JSON-encoded "line1"+newline-escape+"line2" -> contains a REAL newline, not a backslash-n literal.
const multiLine = decodeSpoken(JSON.stringify('line1\nline2'));
assert.ok(multiLine.includes('\n'));
assert.ok(!multiLine.includes('\\n'));

// JSON-encoded "Done!" (magic-command style response) -> unchanged.
assert.strictEqual(decodeSpoken(JSON.stringify('Done!')), 'Done!');

// Not valid JSON -> fallback to raw input.
assert.strictEqual(decodeSpoken('oops raw'), 'oops raw');

// Empty string -> empty string.
assert.strictEqual(decodeSpoken(''), '');

// Non-string input -> unchanged.
assert.strictEqual(decodeSpoken(123), 123);

console.log('spoken.test.cjs: all assertions passed');

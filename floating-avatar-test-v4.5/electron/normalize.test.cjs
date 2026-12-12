// electron/normalize.test.cjs
// Runnable with bare `node electron/normalize.test.cjs` -- no jest/vitest (none exists).

const assert = require('assert');
const { normalizeTranscript } = require('./normalize');

assert.strictEqual(normalizeTranscript('Hello.'), 'Hello');
assert.strictEqual(normalizeTranscript(' Hello. '), 'Hello');
assert.strictEqual(normalizeTranscript('Hello'), 'Hello');
assert.strictEqual(normalizeTranscript('What is Tsuin?'), 'What is Tsuin?');
// ONLY ONE trailing period stripped -- documented behavior, asserted explicitly.
assert.strictEqual(normalizeTranscript('Wait...'), 'Wait..');
assert.strictEqual(normalizeTranscript('v2.0 done.'), 'v2.0 done');
assert.strictEqual(normalizeTranscript(''), '');
assert.strictEqual(normalizeTranscript(123), 123);

console.log('normalize.test.cjs: all assertions passed');

// Behavioral smoke test for backendRunner.js. No Electron, no real Python: the
// "interpreter" is a stub `python3` shell script that execs node on an inline
// server. Plain-assert style, Node built-ins only. Run:
//   node electron/backendRunner.test.cjs
const assert = require('assert');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

const runner = require('./backendRunner');
const { buildChildEnv } = runner;

const PORT = 18173;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitFor(pred, timeoutMs, label) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (await pred()) return;
    await sleep(50);
  }
  throw new Error(`timed out waiting for ${label}`);
}

function get(port) {
  return new Promise((resolve) => {
    const req = http.get({ host: '127.0.0.1', port, path: '/', timeout: 500 }, (res) => {
      res.resume();
      resolve(res.statusCode);
    });
    req.on('error', () => resolve(null));
    req.on('timeout', () => { req.destroy(); resolve(null); });
  });
}

function alive(pid) {
  try { process.kill(pid, 0); return true; } catch (e) { return e.code !== 'ESRCH'; }
}

function makeStub(dir, probeFile, listenDelayMs = 0) {
  fs.writeFileSync(path.join(dir, 'serve_local.py'), '# placeholder; the stub interpreter ignores it\n');
  const server = `
    const fs = require('fs');
    const http = require('http');
    fs.writeFileSync(${JSON.stringify(probeFile)}, JSON.stringify({
      pid: process.pid,
      cwd: process.cwd(),
      port: process.env.TWIN_PORT,
      secret: process.env.TWIN_SHARED_SECRET,
      nobots: process.env.TWIN_LOCAL_NO_BOTS,
      host: process.env.TWIN_HOST,
      hasKey: !!process.env.MISTRAL_API_KEY,
      engine: process.env.TWIN_TTS_ENGINE || null,
    }));
    setTimeout(() => {
      http.createServer((q, r) => { r.end('{"message":"Hello World"}'); })
        .listen(Number(process.env.TWIN_PORT), '127.0.0.1');
    }, ${Number(listenDelayMs)});
    process.on('SIGTERM', () => process.exit(0));
    setInterval(() => {}, 1000);
  `;
  const serverFile = path.join(dir, 'stub_server.js');
  fs.writeFileSync(serverFile, server);
  const stub = path.join(dir, 'python3');
  fs.writeFileSync(stub, `#!/bin/sh\nexec ${JSON.stringify(process.execPath)} ${JSON.stringify(serverFile)}\n`);
  fs.chmodSync(stub, 0o755);
  return stub;
}

(async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'twin-runner-test-'));
  const backendDir = fs.realpathSync(tmp);
  const probeFile = path.join(backendDir, 'probe.json');
  const stub = makeStub(backendDir, probeFile);
  let childPid = null;
  try {
    // --- happy path: spawn -> starting -> ready -> process-group kill -------
    const settings = {
      backendPython: stub,
      backendDir,
      backendPort: PORT,
      mistralApiKey: 'test-not-a-real-key',
      voxtralEnabled: true, // a key alone no longer forces voxtral (261119-nmm)
    };
    const env = { PATH: process.env.PATH }; // hermetic: no inherited TWIN_* vars
    const st0 = await runner.start({ settings, env, pollIntervalMs: 100, readyTimeoutMs: 15000 });
    assert.strictEqual(st0.state, 'starting', `expected starting, got ${st0.state}: ${st0.message}`);
    await waitFor(() => runner.getStatus().state === 'ready', 15000, 'state ready');

    const probeJson = JSON.parse(fs.readFileSync(probeFile, 'utf8'));
    childPid = probeJson.pid;
    assert.strictEqual(fs.realpathSync(probeJson.cwd), backendDir, 'cwd must be backendDir');
    assert.ok(/^[0-9a-f]{64}$/.test(probeJson.secret), 'child must get a 64-hex per-launch secret');
    assert.strictEqual(probeJson.secret, env.TWIN_SHARED_SECRET, 'main-side env must carry the same secret');
    assert.strictEqual(process.env.TWIN_SHARED_SECRET, undefined, 'secret must not leak into global process.env');
    assert.strictEqual(probeJson.nobots, '1');
    assert.strictEqual(probeJson.port, String(PORT));
    assert.strictEqual(probeJson.host, '127.0.0.1');
    assert.strictEqual(probeJson.hasKey, true, 'MISTRAL_API_KEY must reach the child env');
    assert.strictEqual(probeJson.engine, 'voxtral');
    assert.strictEqual(process.env.MISTRAL_API_KEY, undefined, 'secret must not leak into global process.env');
    assert.strictEqual(await get(PORT), 200);

    // A second start() while running must not double-spawn.
    const again = await runner.start({ settings, env });
    assert.strictEqual(again.state, 'ready');

    await runner.stop();
    assert.throws(() => process.kill(childPid, 0), (e) => e.code === 'ESRCH', 'child must be gone');
    assert.strictEqual(await get(PORT), null, 'port must no longer answer');
    await runner.stop(); // double-fire is harmless

    // --- rejection: fails closed before spawn -------------------------------
    for (const bad of ['./python3', path.join(backendDir, 'evilbin')]) {
      const s = await runner.start({ settings: { ...settings, backendPython: bad, backendPort: PORT + 1 }, env });
      assert.ok(s.state !== 'ready' && s.state !== 'starting', `${bad} must be rejected, got ${s.state}`);
      assert.strictEqual(s.state, 'failed');
      assert.strictEqual(runner.isRunning(), false);
    }

    // --- opt-out: managedBackend=false never spawns -------------------------
    const off = await runner.start({ settings: { ...settings, managedBackend: false, backendPort: PORT + 2 }, env });
    assert.strictEqual(off.state, 'disabled');
    assert.strictEqual(runner.isRunning(), false);
    const off2 = await runner.start({ settings, env: { ...env, TWIN_MANAGED_BACKEND: '0' } });
    assert.strictEqual(off2.state, 'disabled');

    // --- external: an already-answering twin is reused, not re-spawned ------
    const fake = http.createServer((q, r) => r.end('{"message":"Hello World"}'));
    await new Promise((r) => fake.listen(PORT + 3, '127.0.0.1', r));
    const ext = await runner.start({ settings: { ...settings, backendPort: PORT + 3 }, env });
    assert.strictEqual(ext.state, 'external');
    assert.strictEqual(runner.isRunning(), false);
    await new Promise((r) => fake.close(r));

    // --- port owned by something that is not the twin -----------------------
    const other = http.createServer((q, r) => r.end('nginx welcome'));
    await new Promise((r) => other.listen(PORT + 4, '127.0.0.1', r));
    const inUse = await runner.start({ settings: { ...settings, backendPort: PORT + 4 }, env });
    assert.strictEqual(inUse.state, 'failed');
    await new Promise((r) => other.close(r));

    // --- WR-03: slow first start recovers to ready, never latches failed ------
    const slowDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'twin-slow-')));
    try {
      const slowProbe = path.join(slowDir, 'probe.json');
      const slowStub = makeStub(slowDir, slowProbe, 600);
      const slowSettings = { backendPython: slowStub, backendDir: slowDir, backendPort: PORT + 5 };
      const sst = await runner.start({ settings: slowSettings, env, readyTimeoutMs: 300, pollIntervalMs: 100, slowPollIntervalMs: 100 });
      assert.strictEqual(sst.state, 'starting');
      await sleep(450);
      assert.strictEqual(runner.getStatus().state, 'starting', 'past the deadline must stay starting, not failed');
      await waitFor(() => runner.getStatus().state === 'ready', 3000, 'ready after slow recovery');
      await runner.stop();
    } finally {
      try { await runner.stop(); } catch (_e) { /* best effort */ }
      fs.rmSync(slowDir, { recursive: true, force: true });
    }

    // --- WR-04: remote URL => external, no spawn; resolvePort validation ------
    const remote = await runner.start({ settings, env: { PATH: process.env.PATH, TWIN_BACKEND_URL: 'http://10.0.0.5:8000' } });
    assert.strictEqual(remote.state, 'external');
    assert.strictEqual(runner.isRunning(), false);
    assert.ok(Number.isNaN(runner.resolvePort({ backendPort: 'abc' }, {})));
    assert.strictEqual(runner.resolvePort({ backendPort: '8123' }, {}), 8123);
    assert.strictEqual(runner.isRemoteBackendUrl('http://127.0.0.1:8000'), false);
    assert.strictEqual(runner.isRemoteBackendUrl('http://localhost:8000'), false);
    assert.strictEqual(runner.isRemoteBackendUrl('http://10.0.0.5:8000'), true);

    // --- WR-05: abnormal exit clears the pid; stop()/killNow() are safe -------
    const abDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'twin-abn-')));
    try {
      const abStub = makeStub(abDir, path.join(abDir, 'probe.json'));
      const abSettings = { backendPython: abStub, backendDir: abDir, backendPort: PORT + 6 };
      await runner.start({ settings: abSettings, env, pollIntervalMs: 100, readyTimeoutMs: 15000 });
      await waitFor(() => runner.getStatus().state === 'ready', 15000, 'abn ready');
      const abPid = JSON.parse(fs.readFileSync(path.join(abDir, 'probe.json'), 'utf8')).pid;
      process.kill(abPid, 'SIGKILL');
      await waitFor(() => runner.getStatus().state === 'failed', 5000, 'failed after SIGKILL');
      assert.strictEqual(runner.isRunning(), false);
      await runner.stop();
      assert.doesNotThrow(() => runner.killNow());
    } finally {
      try { await runner.stop(); } catch (_e) { /* best effort */ }
      fs.rmSync(abDir, { recursive: true, force: true });
    }

    // --- WR-01: validateTarget hardening --------------------------------------
    const mkDir = () => {
      const d = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'twin-validate-')));
      cleanup.push(d);
      return d;
    };
    const cleanup = [];
    try {
      // (a) valid stub passes
      assert.strictEqual(runner.validateTarget({ interpreter: stub, backendDir }), null);
      // (b) a DIRECTORY named like a python is not a regular file
      const dB = mkDir();
      fs.writeFileSync(path.join(dB, 'serve_local.py'), '#\n');
      fs.mkdirSync(path.join(dB, 'python3'));
      assert.ok(runner.validateTarget({ interpreter: path.join(dB, 'python3'), backendDir: dB }), 'directory interpreter must be rejected');
      // (c) no serve_local.py
      const dC = mkDir();
      assert.ok(runner.validateTarget({ interpreter: stub, backendDir: dC }), 'missing serve_local.py must be rejected');
      // (d) serve_local.py symlinked OUTSIDE backendDir
      const dD = mkDir();
      const outside = path.join(mkDir(), 'evil.py');
      fs.writeFileSync(outside, '#\n');
      fs.symlinkSync(outside, path.join(dD, 'serve_local.py'));
      assert.ok(runner.validateTarget({ interpreter: stub, backendDir: dD }), 'symlink-escaping serve_local.py must be rejected');
      // (e) non-executable interpreter
      const dE = mkDir();
      fs.writeFileSync(path.join(dE, 'serve_local.py'), '#\n');
      const nx = path.join(dE, 'python3');
      fs.copyFileSync(stub, nx);
      fs.chmodSync(nx, 0o644);
      assert.ok(runner.validateTarget({ interpreter: nx, backendDir: dE }), 'non-executable interpreter must be rejected');
      // (f) group/world-writable backendDir
      const dF = mkDir();
      fs.writeFileSync(path.join(dF, 'serve_local.py'), '#\n');
      const px = path.join(dF, 'python3');
      fs.copyFileSync(stub, px);
      fs.chmodSync(px, 0o755);
      fs.chmodSync(dF, 0o777);
      assert.ok(runner.validateTarget({ interpreter: px, backendDir: dF }), 'world-writable backendDir must be rejected');
    } finally {
      for (const d of cleanup) fs.rmSync(d, { recursive: true, force: true });
    }

    // --- 261119-nmm: TTS engine precedence (buildChildEnv, injectable platform) ---
    // Voxtral (voxtralEnabled AND a key) > [macOS say | KittenTTS]; off-mac never 'say'.
    {
    const envFor = (settings, platform) => buildChildEnv(settings, 8000, {}, platform);

    // Voxtral overrides an explicit say choice.
    let e = envFor({ voxtralEnabled: true, mistralApiKey: 'k', ttsEngine: 'say' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'voxtral', 'voxtral overrides say');

    // Voxtral wins: only its voice env is emitted.
    e = envFor({ voxtralEnabled: true, mistralApiKey: 'k', mistralVoiceId: 'voxtral-en-1',
      ttsVoice: 'Alex', ttsSayVoiceJa: 'Kyoko', ttsKittenVoice: 'expr-voice-5-m' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'voxtral');
    assert.strictEqual(e.TWIN_VOXTRAL_VOICE_ID, 'voxtral-en-1');
    assert.strictEqual(e.TWIN_SAY_VOICE, undefined);
    assert.strictEqual(e.TWIN_SAY_VOICE_JA, undefined);
    assert.strictEqual(e.TWIN_KITTEN_VOICE, undefined);

    // Voxtral also wins off-darwin.
    e = envFor({ voxtralEnabled: true, mistralApiKey: 'k' }, 'linux');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'voxtral', 'voxtral wins off-mac');

    // Toggle on but NO key: voxtral cannot win.
    e = envFor({ voxtralEnabled: true, ttsEngine: 'kitten' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'kitten', 'voxtral needs a key');

    // Key alone (toggle off) no longer forces voxtral; the key is still exported.
    e = envFor({ voxtralEnabled: false, mistralApiKey: 'k', ttsEngine: 'say' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'say');
    assert.strictEqual(e.MISTRAL_API_KEY, 'k');
    e = envFor({ mistralApiKey: 'k' }, 'darwin');
    assert.notStrictEqual(e.TWIN_TTS_ENGINE, 'voxtral', 'key alone is not voxtral');

    // Off-mac: say collapses to kitten; never emit 'say'.
    e = envFor({ voxtralEnabled: false, ttsEngine: 'say', ttsVoice: 'Alex' }, 'linux');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'kitten', 'off-mac say -> kitten');
    assert.strictEqual(e.TWIN_SAY_VOICE, undefined, 'off-mac never forwards say voice');

    // Mac say: forwards say voices.
    e = envFor({ voxtralEnabled: false, ttsEngine: 'say', ttsVoice: 'Alex', ttsSayVoiceJa: 'Otoya' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'say');
    assert.strictEqual(e.TWIN_SAY_VOICE, 'Alex');
    assert.strictEqual(e.TWIN_SAY_VOICE_JA, 'Otoya');

    // Mac kitten: forwards only the kitten voice.
    e = envFor({ voxtralEnabled: false, ttsEngine: 'kitten', ttsKittenVoice: 'expr-voice-5-m', ttsVoice: 'Alex' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'kitten');
    assert.strictEqual(e.TWIN_KITTEN_VOICE, 'expr-voice-5-m');
    assert.strictEqual(e.TWIN_SAY_VOICE, undefined);

    // Auto/unset: mac leaves it to the backend (say voices still forwardable); off-mac kitten.
    e = envFor({ voxtralEnabled: false }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, undefined, 'mac auto leaves engine to backend');
    e = envFor({ voxtralEnabled: false, ttsEngine: 'auto', ttsVoice: 'Samantha' }, 'darwin');
    assert.strictEqual(e.TWIN_TTS_ENGINE, undefined);
    assert.strictEqual(e.TWIN_SAY_VOICE, 'Samantha');
    e = envFor({ voxtralEnabled: false }, 'linux');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'kitten', 'off-mac auto -> kitten');
    e = envFor({ voxtralEnabled: false }, 'win32');
    assert.strictEqual(e.TWIN_TTS_ENGINE, 'kitten', 'win32 auto -> kitten');

    }

    console.log('backendRunner.test.cjs: all assertions passed');
  } finally {
    try { await runner.stop(); } catch (_e) { /* best effort */ }
    if (childPid && alive(childPid)) { try { process.kill(childPid, 'SIGKILL'); } catch (_e) { /* gone */ } }
    fs.rmSync(tmp, { recursive: true, force: true });
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});

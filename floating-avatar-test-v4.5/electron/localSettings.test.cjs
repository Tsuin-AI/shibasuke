// CR-01 regression: a poisoned avatarPath / avatarOpenPath in twin-settings.json
// must never resolve to a file path (twin-settings.json holds the Mistral key).
// Plain-assert style, no framework. Run: node electron/localSettings.test.cjs
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'twin-ls-test-'));

// Inject a fake `electron` module before localSettings is loaded.
const electronPath = require.resolve('electron');
require.cache[electronPath] = {
  id: electronPath,
  filename: electronPath,
  loaded: true,
  exports: { app: { getPath: () => userData } },
};

const localSettings = require('./localSettings');
const settingsFile = path.join(userData, 'twin-settings.json');
const put = (obj) => fs.writeFileSync(settingsFile, JSON.stringify(obj), 'utf8');

try {
  put({ avatarPath: 'twin-settings.json' });
  assert.strictEqual(localSettings.avatarFile(), null, 'twin-settings.json must be rejected');

  put({ avatarPath: '../../../etc/passwd' });
  assert.strictEqual(localSettings.avatarFile(), null, 'traversal must be rejected');

  put({ avatarPath: '/etc/passwd' });
  assert.strictEqual(localSettings.avatarFile(), null, 'absolute path must be rejected');

  put({ avatarPath: 'avatar.png' });
  assert.strictEqual(localSettings.avatarFile(), path.join(userData, 'avatar.png'));
  assert.ok(localSettings.avatarFile().endsWith('/avatar.png'));

  put({ avatarPath: 'avatar.jpeg' });
  assert.strictEqual(localSettings.avatarFile(), path.join(userData, 'avatar.jpeg'));

  put({ avatarOpenPath: 'twin-settings.json' });
  assert.strictEqual(localSettings.avatarOpenFile(), null, 'open: twin-settings.json rejected');

  put({ avatarOpenPath: '../x/avatar-open.png' });
  assert.strictEqual(localSettings.avatarOpenFile(), null, 'open: traversal rejected');

  put({ avatarOpenPath: 'avatar.png' });
  assert.strictEqual(localSettings.avatarOpenFile(), null, 'open: wrong stem rejected');

  put({ avatarOpenPath: 'avatar-open.webp' });
  assert.strictEqual(localSettings.avatarOpenFile(), path.join(userData, 'avatar-open.webp'));

  put({});
  assert.strictEqual(localSettings.avatarFile(), null);

  // WR-05: write() reports success and creates the file mode 0600.
  fs.rmSync(settingsFile, { force: true });
  const w = localSettings.write({ language: 'ja' });
  assert.strictEqual(w.ok, true);
  assert.strictEqual(w.settings.language, 'ja');
  assert.strictEqual(fs.statSync(settingsFile).mode & 0o777, 0o600, 'settings file must be 0600');
  // lipSync: default ON; unset => ON; boolean round-trips.
  assert.strictEqual(localSettings.DEFAULTS.lipSync, true, 'DEFAULTS.lipSync must be true');
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().lipSync, true, 'unset lipSync => ON');
  assert.strictEqual(localSettings.write({ lipSync: false }).ok, true);
  assert.strictEqual(localSettings.read().lipSync, false, 'lipSync=false persists');
  assert.strictEqual(localSettings.write({ lipSync: true }).ok, true);
  assert.strictEqual(localSettings.read().lipSync, true, 'lipSync=true persists');

  // repoObservation: default OFF; unset => OFF; boolean round-trips.
  assert.strictEqual(localSettings.DEFAULTS.repoObservation, false, 'DEFAULTS.repoObservation must be false');
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().repoObservation, false, 'unset repoObservation => OFF');
  assert.strictEqual(localSettings.write({ repoObservation: true }).ok, true);
  assert.strictEqual(localSettings.read().repoObservation, true, 'repoObservation=true persists');
  assert.strictEqual(localSettings.write({ repoObservation: false }).ok, true);
  assert.strictEqual(localSettings.read().repoObservation, false, 'repoObservation=false persists');

  // watchDir: default ''; unset => ''; path round-trips; '' clears.
  assert.strictEqual(localSettings.DEFAULTS.watchDir, '', "DEFAULTS.watchDir must be ''");
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().watchDir, '', "unset watchDir => ''");
  assert.strictEqual(localSettings.write({ watchDir: '/some/project/dir' }).ok, true);
  assert.strictEqual(localSettings.read().watchDir, '/some/project/dir', 'watchDir persists');
  assert.strictEqual(localSettings.write({ watchDir: '' }).ok, true);
  assert.strictEqual(localSettings.read().watchDir, '', "watchDir '' clears");

  // userName: pure guard + default + round-trip.
  assert.strictEqual(typeof localSettings.isValidUserName, 'function', 'isValidUserName exported');
  assert.strictEqual(localSettings.isValidUserName('Shibasuke'), true);
  assert.strictEqual(localSettings.isValidUserName('柴シバ介'), true, 'non-ASCII name accepted');
  assert.strictEqual(localSettings.isValidUserName(''), true, 'empty clears the name');
  assert.strictEqual(localSettings.isValidUserName('a'.repeat(65)), false, '65 chars rejected');
  assert.strictEqual(localSettings.isValidUserName(42), false, 'number rejected');
  assert.strictEqual(localSettings.isValidUserName(null), false, 'null rejected');
  assert.strictEqual(localSettings.isValidUserName('a/b'), false, 'slash rejected');
  assert.strictEqual(localSettings.DEFAULTS.userName, '', 'DEFAULTS.userName is empty');
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().userName, '', 'unset userName => empty');
  assert.strictEqual(localSettings.write({ userName: 'Shibasuke' }).ok, true);
  assert.strictEqual(localSettings.read().userName, 'Shibasuke', 'userName persists');

  // voxtralEnabled: opt-in, default false; round-trips.
  assert.strictEqual(localSettings.DEFAULTS.voxtralEnabled, false, 'DEFAULTS.voxtralEnabled is false');
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().voxtralEnabled, false, 'unset voxtralEnabled => false');
  assert.strictEqual(localSettings.write({ voxtralEnabled: true }).ok, true);
  assert.strictEqual(localSettings.read().voxtralEnabled, true, 'voxtralEnabled true persists');
  assert.strictEqual(localSettings.write({ voxtralEnabled: false }).ok, true);
  assert.strictEqual(localSettings.read().voxtralEnabled, false, 'voxtralEnabled false persists');

  // gender: default ''; round-trips.
  assert.strictEqual(localSettings.DEFAULTS.gender, '', "DEFAULTS.gender is ''");
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().gender, '', "unset gender => ''");
  assert.strictEqual(localSettings.write({ gender: 'male' }).ok, true);
  assert.strictEqual(localSettings.read().gender, 'male', 'gender male persists');
  assert.strictEqual(localSettings.write({ gender: 'female' }).ok, true);
  assert.strictEqual(localSettings.read().gender, 'female', 'gender female persists');
  assert.strictEqual(localSettings.write({ gender: '' }).ok, true);
  assert.strictEqual(localSettings.read().gender, '', "gender '' clears");

  // sttLanguage: default null (= follow the UI language); new value set round-trips.
  // (write() does no validation — the enum guard lives in main.js.)
  assert.strictEqual(localSettings.DEFAULTS.sttLanguage, null, 'DEFAULTS.sttLanguage is null');
  fs.rmSync(settingsFile, { force: true });
  assert.strictEqual(localSettings.read().sttLanguage, null, 'unset sttLanguage => null');
  for (const v of ['follow', 'auto', 'ja', 'zh', '']) {
    assert.strictEqual(localSettings.write({ sttLanguage: v }).ok, true);
    assert.strictEqual(localSettings.read().sttLanguage, v, `sttLanguage '${v}' round-trips`);
  }

  console.log('localSettings.test.cjs: all assertions passed');
} finally {
  fs.rmSync(userData, { recursive: true, force: true });
}

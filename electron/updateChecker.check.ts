import assert from 'node:assert/strict';
import {
  buildReleaseFallbackUrl,
  checkForUpdates,
  createInitialUpdateState,
  isNewerVersion,
  isSafeReleaseUrl,
  isSignatureVerificationError,
  parseSemver,
} from './updateChecker.ts';

// 1. Semver parsing & comparison
assert.deepEqual(parseSemver('v0.6.1'), { major: 0, minor: 6, patch: 1, prerelease: null });
assert.deepEqual(parseSemver('0.6.0-rc.1'), { major: 0, minor: 6, patch: 0, prerelease: 'rc.1' });
assert.equal(parseSemver('not-a-version'), null);

assert.equal(isNewerVersion('v0.6.1', '0.6.0'), true);
assert.equal(isNewerVersion('0.7.0', '0.6.9'), true);
assert.equal(isNewerVersion('v1.0.0', '0.9.9'), true);
assert.equal(isNewerVersion('v0.6.0', '0.6.0'), false);
assert.equal(isNewerVersion('v0.5.9', '0.6.0'), false);
assert.equal(isNewerVersion('v0.6.1-beta.1', '0.6.0'), false);
assert.equal(isNewerVersion('v0.6.0', '0.6.0-rc.1'), true);
assert.equal(isNewerVersion('invalid', '0.6.0'), false);

// 2. Release URL strict allowlist
assert.equal(isSafeReleaseUrl('https://github.com/lucca3447/OpenAmadeus/releases/tag/v0.6.1'), true);
assert.equal(isSafeReleaseUrl('https://github.com/lucca3447/OpenAmadeus/releases/latest'), true);
assert.equal(isSafeReleaseUrl('http://github.com/lucca3447/OpenAmadeus/releases/tag/v0.6.1'), false);
assert.equal(isSafeReleaseUrl('https://evil.example.com/lucca3447/OpenAmadeus/releases/tag/v0.6.1'), false);
assert.equal(isSafeReleaseUrl('https://github.com/otheruser/OpenAmadeus/releases/tag/v0.6.1'), false);
assert.equal(isSafeReleaseUrl('javascript:alert(1)'), false);

// 3. Valid newer release response
const okRes = await checkForUpdates({
  currentVersion: '0.6.0',
  fetchImpl: (async () =>
    new Response(
      JSON.stringify({
        tag_name: 'v0.6.1',
        name: 'OpenAmadeus v0.6.1',
        html_url: 'https://github.com/lucca3447/OpenAmadeus/releases/tag/v0.6.1',
        published_at: '2026-12-20T00:00:00Z',
        draft: false,
        prerelease: false,
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    )) as typeof fetch,
});
assert.equal(okRes.available, true);
assert.equal(okRes.latestVersion, '0.6.1');
assert.equal(okRes.releaseUrl, 'https://github.com/lucca3447/OpenAmadeus/releases/tag/v0.6.1');

// 4. Draft / prerelease / untrusted URL / older version are ignored silently
const prereleaseRes = await checkForUpdates({
  currentVersion: '0.6.0',
  fetchImpl: (async () =>
    new Response(
      JSON.stringify({
        tag_name: 'v0.7.0',
        html_url: 'https://github.com/lucca3447/OpenAmadeus/releases/tag/v0.7.0',
        prerelease: true,
      }),
      { status: 200 },
    )) as typeof fetch,
});
assert.equal(prereleaseRes.available, false);

const badUrlRes = await checkForUpdates({
  currentVersion: '0.6.0',
  fetchImpl: (async () =>
    new Response(
      JSON.stringify({
        tag_name: 'v0.7.0',
        html_url: 'https://evil.example.com/download.exe',
      }),
      { status: 200 },
    )) as typeof fetch,
});
assert.equal(badUrlRes.available, false);

// 5. Offline / 404 / rate limit fallback silently
const offlineRes = await checkForUpdates({
  currentVersion: '0.6.0',
  fetchImpl: (async () => {
    throw new Error('ENOTFOUND api.github.com');
  }) as typeof fetch,
});
assert.equal(offlineRes.available, false);

const notFoundRes = await checkForUpdates({
  currentVersion: '0.6.0',
  fetchImpl: (async () => new Response('Not Found', { status: 404 })) as typeof fetch,
});
assert.equal(notFoundRes.available, false);

// 6. Fallback URL builder, initial state & pre-SignPath signature error detection
const tagUrl = buildReleaseFallbackUrl('0.9.1');
assert.equal(tagUrl, 'https://github.com/lucca3447/OpenAmadeus/releases/tag/v0.9.1');
assert.equal(isSafeReleaseUrl(tagUrl), true);
assert.equal(buildReleaseFallbackUrl('not-semver'), 'https://github.com/lucca3447/OpenAmadeus/releases/latest');

const initState = createInitialUpdateState('0.9.0', true);
assert.equal(initState.status, 'idle');
assert.equal(initState.canAutoInstall, true);

assert.equal(isSignatureVerificationError(new Error('New version is not signed by the application owner')), true);
assert.equal(isSignatureVerificationError(new Error('ERR_UPDATER_INVALID_SIGNATURE')), true);
assert.equal(isSignatureVerificationError(new Error('net::ERR_INTERNET_DISCONNECTED')), false);

console.log('updateChecker.check.ts: OK');

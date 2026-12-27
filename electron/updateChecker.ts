export const GITHUB_RELEASES_API_URL =
  'https://api.github.com/repos/lucca3447/OpenAmadeus/releases/latest';
const ALLOWED_RELEASE_HOST = 'github.com';
const ALLOWED_RELEASE_PATH_PREFIX = '/lucca3447/OpenAmadeus/releases';

export interface DesktopUpdateInfo {
  available: boolean;
  currentVersion: string;
  latestVersion: string | null;
  releaseUrl: string | null;
  releaseName: string | null;
  publishedAt: string | null;
}

export type DesktopUpdateStatus =
  | 'idle'
  | 'checking'
  | 'available'
  | 'up_to_date'
  | 'downloading'
  | 'downloaded'
  | 'fallback_manual'
  | 'error';

export interface DesktopUpdateState extends DesktopUpdateInfo {
  status: DesktopUpdateStatus;
  downloadPercent: number | null;
  canAutoInstall: boolean;
  message: string | null;
}

export function createInitialUpdateState(currentVersion: string, canAutoInstall: boolean): DesktopUpdateState {
  return {
    available: false,
    currentVersion,
    latestVersion: null,
    releaseUrl: null,
    releaseName: null,
    publishedAt: null,
    status: 'idle',
    downloadPercent: null,
    canAutoInstall,
    message: null,
  };
}

export function buildReleaseFallbackUrl(version?: string | null): string {
  const clean = (version || '').trim().replace(/^v/i, '');
  if (clean && parseSemver(clean)) {
    return `https://${ALLOWED_RELEASE_HOST}${ALLOWED_RELEASE_PATH_PREFIX}/tag/v${clean}`;
  }
  return `https://${ALLOWED_RELEASE_HOST}${ALLOWED_RELEASE_PATH_PREFIX}/latest`;
}

/**
 * Detects Windows Authenticode / electron-updater signature verification errors
 * so pre-SignPath builds degrade cleanly to the verified GitHub Release page.
 */
export function isSignatureVerificationError(err: unknown): boolean {
  const raw = err instanceof Error ? `${err.name} ${err.message}` : String(err ?? '');
  return /(?:not\s+signed|signature|publisher|winverifytrust|verifyupdatecodesignature|err_updater_invalid_signature|code\s*sign)/i.test(
    raw,
  );
}

export interface UpdateCheckOptions {
  currentVersion: string;
  timeoutMs?: number;
  apiUrl?: string;
  fetchImpl?: typeof fetch;
}

interface ParsedSemver {
  major: number;
  minor: number;
  patch: number;
  prerelease: string | null;
}

export function parseSemver(raw: string | null | undefined): ParsedSemver | null {
  if (!raw) return null;
  const cleaned = raw.trim().replace(/^v/i, '');
  const match = /^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$/.exec(cleaned);
  if (!match) return null;
  return {
    major: Number.parseInt(match[1], 10),
    minor: Number.parseInt(match[2], 10),
    patch: Number.parseInt(match[3], 10),
    prerelease: match[4] ?? null,
  };
}

/**
 * Returns true strictly when `latestTag` represents a newer stable release than `currentVersion`.
 * Prerelease tags are never promoted over an equal or newer stable version.
 */
export function isNewerVersion(latestTag: string | null | undefined, currentVersion: string): boolean {
  const latest = parseSemver(latestTag);
  const current = parseSemver(currentVersion);
  if (!latest || !current) return false;
  if (latest.prerelease) return false;

  if (latest.major !== current.major) return latest.major > current.major;
  if (latest.minor !== current.minor) return latest.minor > current.minor;
  if (latest.patch !== current.patch) return latest.patch > current.patch;
  // Equal numeric version: stable latest is newer only if current is a prerelease
  return Boolean(current.prerelease);
}

/**
 * Strict allowlist for external release URLs opened via shell.openExternal.
 */
export function isSafeReleaseUrl(rawUrl: string | null | undefined): boolean {
  if (!rawUrl) return false;
  try {
    const parsed = new URL(rawUrl.trim());
    if (parsed.protocol !== 'https:') return false;
    if (parsed.hostname.toLowerCase() !== ALLOWED_RELEASE_HOST) return false;
    return parsed.pathname.toLowerCase().startsWith(ALLOWED_RELEASE_PATH_PREFIX.toLowerCase());
  } catch {
    return false;
  }
}

function emptyUpdateInfo(currentVersion: string): DesktopUpdateInfo {
  return {
    available: false,
    currentVersion,
    latestVersion: null,
    releaseUrl: null,
    releaseName: null,
    publishedAt: null,
  };
}

/**
 * Lightweight, non-blocking GitHub Releases latest check.
 * Always falls back silently to `{ available: false }` when offline, timed out, 404, or rate-limited.
 */
export async function checkForUpdates(opts: UpdateCheckOptions): Promise<DesktopUpdateInfo> {
  const currentVersion = (opts.currentVersion || '0.0.0').trim();
  const timeoutMs = opts.timeoutMs ?? 6_000;
  const apiUrl = opts.apiUrl ?? GITHUB_RELEASES_API_URL;
  const fetchFn = opts.fetchImpl ?? fetch;

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);

  try {
    const res = await fetchFn(apiUrl, {
      method: 'GET',
      headers: {
        Accept: 'application/vnd.github+json',
        'User-Agent': `OpenAmadeus/${currentVersion}`,
      },
      signal: ctrl.signal,
    });

    if (!res.ok) {
      return emptyUpdateInfo(currentVersion);
    }

    const data = (await res.json().catch(() => null)) as {
      tag_name?: unknown;
      html_url?: unknown;
      name?: unknown;
      published_at?: unknown;
      draft?: unknown;
      prerelease?: unknown;
    } | null;

    if (!data || data.draft === true || data.prerelease === true) {
      return emptyUpdateInfo(currentVersion);
    }

    const tag = typeof data.tag_name === 'string' ? data.tag_name.trim() : '';
    const htmlUrl = typeof data.html_url === 'string' ? data.html_url.trim() : '';
    if (!tag || !isSafeReleaseUrl(htmlUrl) || !isNewerVersion(tag, currentVersion)) {
      return emptyUpdateInfo(currentVersion);
    }

    const cleanVersion = tag.replace(/^v/i, '');
    return {
      available: true,
      currentVersion,
      latestVersion: cleanVersion,
      releaseUrl: htmlUrl,
      releaseName: typeof data.name === 'string' && data.name.trim() ? data.name.trim() : `v${cleanVersion}`,
      publishedAt: typeof data.published_at === 'string' ? data.published_at : null,
    };
  } catch {
    return emptyUpdateInfo(currentVersion);
  } finally {
    clearTimeout(timer);
  }
}

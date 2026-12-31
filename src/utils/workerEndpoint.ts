export interface ParsedWorkerEndpoint {
  url: string;
  token: string | null;
  extractedToken: boolean;
}

const SESSION_TOKEN_KEY = 'amadeus_gpu_worker_token';
const URL_TOKEN_FRAGMENT_RE = /(#(?:[^#\s]*&)?token=)[^&\s]+/gi;
const URL_TOKEN_QUERY_RE = /([?&]token=)[^&#\s]+/gi;

/**
 * Splits a 1-click Colab/Worker URL (`https://tunnel.example#token=secret`) into a clean root URL
 * (free of `#fragment` so backend SSRF validation stays fail-closed) and an extracted Bearer token.
 */
export function parseWorkerEndpointInput(raw: string): ParsedWorkerEndpoint {
  const trimmed = (raw || '').trim();
  if (!trimmed) {
    return { url: '', token: null, extractedToken: false };
  }

  const hashIdx = trimmed.indexOf('#');
  if (hashIdx === -1) {
    return {
      url: trimmed.replace(/\/+$/, ''),
      token: null,
      extractedToken: false,
    };
  }

  const baseUrl = trimmed.slice(0, hashIdx).trim().replace(/\/+$/, '');
  const fragment = trimmed.slice(hashIdx + 1).trim();
  let token: string | null = null;

  if (fragment) {
    const params = new URLSearchParams(fragment);
    const parsedToken = (params.get('token') || '').trim();
    if (parsedToken) {
      token = parsedToken;
    }
  }

  return {
    url: baseUrl,
    token,
    extractedToken: Boolean(token),
  };
}

/** Masks any `#token=...` or `?token=...` before diagnostic display or logging. */
export function maskWorkerUrlSecrets(input: string): string {
  if (!input) return '';
  return input
    .replace(URL_TOKEN_FRAGMENT_RE, '$1[REDACTED]')
    .replace(URL_TOKEN_QUERY_RE, '$1[REDACTED]');
}

/** Reads ephemeral GPU worker Bearer token from sessionStorage (never persisted to localStorage by default). */
export function getStoredWorkerToken(): string {
  try {
    if (typeof sessionStorage === 'undefined') return '';
    return (sessionStorage.getItem(SESSION_TOKEN_KEY) || '').trim();
  } catch {
    return '';
  }
}

/** Saves or clears the ephemeral GPU worker Bearer token in sessionStorage. */
export function setStoredWorkerToken(token: string): void {
  try {
    if (typeof sessionStorage === 'undefined') return;
    const clean = (token || '').trim();
    if (!clean) {
      sessionStorage.removeItem(SESSION_TOKEN_KEY);
    } else {
      sessionStorage.setItem(SESSION_TOKEN_KEY, clean);
    }
  } catch {
    // ignore restricted storage contexts
  }
}

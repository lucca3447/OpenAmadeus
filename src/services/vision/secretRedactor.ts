/** Client-side secret scrubber mirroring backend privacy.py for instant attachment feedback. */

const SECRET_RULES: ReadonlyArray<readonly [string, RegExp]> = [
  ['PRIVATE_KEY', /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----/g],
  ['OPENROUTER_KEY', /\bsk-or-v1-[A-Za-z0-9_-]{16,}\b/g],
  ['ANTHROPIC_KEY', /\bsk-ant-[A-Za-z0-9_-]{16,}\b/g],
  ['API_KEY', /\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b/g],
  ['GROQ_KEY', /\bgsk_[A-Za-z0-9_-]{16,}\b/g],
  ['GOOGLE_KEY', /\bAIza[0-9A-Za-z_-]{20,}\b/g],
  ['GITHUB_TOKEN', /\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/g],
  ['SLACK_TOKEN', /\bxox[baprs]-[A-Za-z0-9-]{12,}\b/g],
  ['AWS_ACCESS_KEY', /\bAKIA[0-9A-Z]{16}\b/g],
  ['JWT', /\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g],
];

const BEARER_RE = /(Authorization\s*:\s*Bearer\s+)([A-Za-z0-9._~+/-]{16,}=*)/gi;
const ENV_SECRET_RE =
  /^(\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE_KEY|ACCESS_KEY|AUTH_KEY|CLIENT_SECRET)[A-Z0-9_]*\s*[:=]\s*["']?)([^\s"'#]{6,})(["']?)/gim;

export function redactSecretsClient(text: string): { text: string; redactedCount: number } {
  if (!text) return { text, redactedCount: 0 };

  let redactedCount = 0;
  let cleaned = text;

  for (const [label, pattern] of SECRET_RULES) {
    cleaned = cleaned.replace(pattern, () => {
      redactedCount += 1;
      return `[REDACTED:${label}]`;
    });
  }

  cleaned = cleaned.replace(BEARER_RE, (full, prefix: string, tok: string) => {
    if (tok.startsWith('[REDACTED:')) return full;
    redactedCount += 1;
    return `${prefix}[REDACTED:BEARER_TOKEN]`;
  });

  cleaned = cleaned.replace(ENV_SECRET_RE, (full, prefix: string, val: string, quote: string) => {
    const low = val.toLowerCase();
    if (val.startsWith('[REDACTED:') || ['true', 'false', 'none', 'null', 'empty'].includes(low)) {
      return full;
    }
    redactedCount += 1;
    return `${prefix}[REDACTED:ENV_SECRET]${quote}`;
  });

  return { text: cleaned, redactedCount };
}

export function estimateTextTokens(text: string): number {
  if (!text) return 0;
  return Math.max(1, Math.ceil(text.length / 4));
}

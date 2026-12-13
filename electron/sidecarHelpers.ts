import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';

export type FloatingSize = 'sm' | 'md' | 'lg';

export interface DesktopConfig {
  weights_dir?: string | null;
  close_to_tray: boolean;
  global_ptt_shortcut?: string | null;
  floating_size?: FloatingSize;
  floating_x?: number | null;
  floating_y?: number | null;
}

export const FLOATING_SIZE_PRESETS: Record<FloatingSize, { width: number; height: number }> = {
  sm: { width: 280, height: 400 },
  md: { width: 360, height: 500 },
  lg: { width: 440, height: 620 },
};

export interface WorkAreaRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const DEFAULT_DESKTOP_CONFIG: DesktopConfig = {
  weights_dir: null,
  close_to_tray: false,
  global_ptt_shortcut: null,
  floating_size: 'md',
  floating_x: null,
  floating_y: null,
};

export function normalizeFloatingSize(raw: unknown): FloatingSize {
  return raw === 'sm' || raw === 'lg' ? raw : 'md';
}

export function resolveFloatingBounds(
  savedX: number | null | undefined,
  savedY: number | null | undefined,
  size: FloatingSize,
  workAreas: WorkAreaRect[]
): { x: number; y: number; width: number; height: number } {
  const { width, height } = FLOATING_SIZE_PRESETS[size] || FLOATING_SIZE_PRESETS.md;
  const primary = workAreas[0] || { x: 0, y: 0, width: 1280, height: 800 };

  if (typeof savedX === 'number' && Number.isFinite(savedX) && typeof savedY === 'number' && Number.isFinite(savedY)) {
    const cx = savedX + width / 2;
    const cy = savedY + height / 2;
    const host = workAreas.find(
      (a) => cx >= a.x && cx <= a.x + a.width && cy >= a.y && cy <= a.y + a.height
    );
    if (host) {
      const clampedX = Math.max(host.x, Math.min(savedX, host.x + host.width - width));
      const clampedY = Math.max(host.y, Math.min(savedY, host.y + host.height - height));
      return { x: Math.round(clampedX), y: Math.round(clampedY), width, height };
    }
  }

  return {
    x: Math.round(primary.x + Math.max(0, primary.width - width - 20)),
    y: Math.round(primary.y + Math.max(0, primary.height - height - 16)),
    width,
    height,
  };
}

export function resolveDataDir(env: NodeJS.ProcessEnv = process.env): string {
  const envDir = (env.AMADEUS_DATA_DIR || '').trim();
  if (envDir) return envDir;
  const localAppData = (env.LOCALAPPDATA || '').trim();
  if (localAppData) return path.join(localAppData, 'OpenAmadeus');
  return path.join(os.tmpdir(), 'OpenAmadeus');
}

export function loadDesktopConfig(dataDir: string): DesktopConfig {
  const cfgPath = path.join(dataDir, 'desktop_config.json');
  try {
    const raw = fs.readFileSync(cfgPath, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<DesktopConfig>;
    return {
      weights_dir: typeof parsed.weights_dir === 'string' ? parsed.weights_dir : null,
      close_to_tray: Boolean(parsed.close_to_tray),
      global_ptt_shortcut:
        typeof parsed.global_ptt_shortcut === 'string' ? parsed.global_ptt_shortcut : null,
      floating_size: normalizeFloatingSize(parsed.floating_size),
      floating_x: typeof parsed.floating_x === 'number' && Number.isFinite(parsed.floating_x) ? parsed.floating_x : null,
      floating_y: typeof parsed.floating_y === 'number' && Number.isFinite(parsed.floating_y) ? parsed.floating_y : null,
    };
  } catch {
    return { ...DEFAULT_DESKTOP_CONFIG };
  }
}

export function saveDesktopConfig(dataDir: string, next: DesktopConfig): void {
  fs.mkdirSync(dataDir, { recursive: true });
  const cfgPath = path.join(dataDir, 'desktop_config.json');
  fs.writeFileSync(cfgPath, JSON.stringify(next, null, 2), 'utf-8');
}

export function allocateBackendPort(preferred = 8000): Promise<number> {
  const tryBind = (port: number): Promise<number | null> =>
    new Promise((resolve) => {
      const server = net.createServer();
      server.unref();
      server.once('error', () => resolve(null));
      server.once('listening', () => {
        const addr = server.address();
        const bound = typeof addr === 'object' && addr ? addr.port : port;
        server.close(() => resolve(bound));
      });
      server.listen(port, '127.0.0.1');
    });

  return tryBind(preferred).then((p) => (p ? p : tryBind(0).then((ephemeral) => ephemeral ?? preferred)));
}

export function findServerDir(roots: string[]): string | null {
  for (const root of roots) {
    if (!root) continue;
    let current = path.resolve(root);
    for (let depth = 0; depth < 6; depth += 1) {
      const direct = path.join(current, 'main.py');
      if (path.basename(current) === 'server' && fs.existsSync(direct)) {
        return current;
      }
      const nested = path.join(current, 'server');
      if (fs.existsSync(path.join(nested, 'main.py'))) {
        return nested;
      }
      const parent = path.dirname(current);
      if (parent === current) break;
      current = parent;
    }
  }
  return null;
}

export function resolveExistingPython(serverDir: string, runtimeDir: string): string | null {
  const candidates = [
    path.join(runtimeDir, '.venv', 'Scripts', 'python.exe'),
    path.join(runtimeDir, '.venv', 'bin', 'python'),
    path.join(serverDir, '.venv', 'Scripts', 'python.exe'),
    path.join(serverDir, '.venv', 'bin', 'python'),
    path.join(serverDir, 'rvc_env', 'Scripts', 'python.exe'),
    path.join(serverDir, 'rvc_env', 'bin', 'python'),
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand)) return cand;
  }
  return null;
}

export function normalizeAccelerator(shortcut: string): string {
  const cleaned = shortcut.trim();
  if (!cleaned) return '';
  return cleaned
    .split('+')
    .map((part) => {
      const p = part.trim();
      if (/^ctrl$/i.test(p) || /^control$/i.test(p)) return 'CommandOrControl';
      return p;
    })
    .join('+');
}

export function resolveSafeStaticPath(distRoot: string, urlPath: string): string | null {
  const root = path.resolve(distRoot);
  const rawPathname = urlPath.split('?')[0].split('#')[0];
  let decoded = rawPathname;
  try {
    decoded = decodeURIComponent(rawPathname);
  } catch {
    return null;
  }
  const rel = decoded.replace(/^\/+/, '');
  const candidate = path.resolve(root, rel || 'index.html');
  if (candidate !== root && !candidate.startsWith(root + path.sep)) {
    return null;
  }
  return candidate;
}

const TRUSTED_ELECTRON_PERMISSIONS = new Set([
  'media',
  'mediaKeySystem',
  'display-capture',
  'clipboard-sanitized-write',
  'clipboard-read',
]);

export function normalizeOrigin(raw: string | null | undefined): string {
  if (!raw) return '';
  try {
    return new URL(raw).origin;
  } catch {
    return '';
  }
}

export function isTrustedElectronPermission(permission: string): boolean {
  return TRUSTED_ELECTRON_PERMISSIONS.has(permission);
}

export function selectDesktopCaptureSource<T extends { id: string }>(
  sources: readonly T[],
  preferredId?: string | null
): T | null {
  if (sources.length === 0) return null;
  if (preferredId) {
    const match = sources.find((s) => s.id === preferredId);
    if (match) return match;
  }
  return sources.find((s) => s.id.startsWith('screen:')) ?? sources[0];
}

export const COMPANION_COMMAND_TYPES = new Set([
  'toggleMic',
  'stopSpeaking',
  'sendMessage',
  'toggleScreen',
  'approveTool',
  'rejectTool',
  'dismissApproval',
  'visionConsent',
  'pickDesktopSource',
  'refreshDesktopSources',
  'dismissVisionError',
  'openWorkbench',
]);

export interface ValidatedCompanionCommand {
  type: string;
  args: Record<string, unknown>;
}

export function validateCompanionCommand(raw: unknown): ValidatedCompanionCommand | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const type = typeof obj.type === 'string' ? obj.type.trim() : '';
  if (!COMPANION_COMMAND_TYPES.has(type)) return null;

  const args = obj.args && typeof obj.args === 'object' && !Array.isArray(obj.args)
    ? (obj.args as Record<string, unknown>)
    : {};

  if (type === 'sendMessage') {
    if (typeof args.text !== 'string') return null;
    const trimmed = args.text.trim();
    if (!trimmed || trimmed.length > 4000) return null;
    return { type, args: { text: trimmed } };
  }

  if (type === 'approveTool' || type === 'rejectTool' || type === 'dismissApproval') {
    if (typeof args.id !== 'string' || !args.id.trim() || args.id.length > 200) return null;
    return { type, args: { id: args.id.trim() } };
  }

  if (type === 'visionConsent') {
    const action = args.action;
    if (action !== 'approve' && action !== 'local' && action !== 'cancel') return null;
    return { type, args: { action } };
  }

  if (type === 'pickDesktopSource') {
    if (args.id !== null && args.id !== undefined && (typeof args.id !== 'string' || args.id.length > 300)) {
      return null;
    }
    return { type, args: { id: typeof args.id === 'string' ? args.id : null } };
  }

  return { type, args: {} };
}

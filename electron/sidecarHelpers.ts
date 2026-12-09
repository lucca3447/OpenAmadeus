import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';

export interface DesktopConfig {
  weights_dir?: string | null;
  close_to_tray: boolean;
  global_ptt_shortcut?: string | null;
}

export const DEFAULT_DESKTOP_CONFIG: DesktopConfig = {
  weights_dir: null,
  close_to_tray: false,
  global_ptt_shortcut: null,
};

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

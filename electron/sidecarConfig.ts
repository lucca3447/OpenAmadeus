import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';

export interface DataDirInput {
  isPackaged: boolean;
  userDataDir: string;
  repoRoot: string;
  env?: NodeJS.ProcessEnv;
}

export interface SidecarCommandInput {
  isPackaged: boolean;
  resourcesPath: string;
  repoRoot: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  existsSync?: (p: string) => boolean;
}

export interface ResolvedSidecarCommand {
  command: string;
  args: string[];
  cwd: string;
  serverDir: string;
  kind: 'frozen' | 'python';
}

export interface SidecarEnvInput {
  baseEnv?: NodeJS.ProcessEnv;
  dataDir: string;
  serverDir: string;
  backendPort: number;
  uiOrigin: string;
  uvBinPath?: string | null;
  basePythonPath?: string | null;
}

export function resolveBundledUvPath(input: {
  isPackaged: boolean;
  resourcesPath: string;
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  existsSync?: (p: string) => boolean;
}): string | null {
  const env = input.env ?? process.env;
  const envUv = (env.AMADEUS_UV_BIN || '').trim();
  if (envUv) {
    return envUv;
  }
  if (!input.isPackaged) {
    return null;
  }
  const platform = input.platform ?? process.platform;
  const exists = input.existsSync ?? fs.existsSync;
  const uvName = platform === 'win32' ? 'uv.exe' : 'uv';
  const bundled = path.join(input.resourcesPath, 'sidecar', 'bin', uvName);
  return exists(bundled) ? bundled : null;
}

export function resolveDataDir(input: DataDirInput): string {
  const env = input.env ?? process.env;
  const envDir = (env.AMADEUS_DATA_DIR || '').trim();
  if (envDir) {
    return path.resolve(envDir);
  }
  if (input.isPackaged) {
    return path.join(input.userDataDir, 'data');
  }
  return path.join(input.repoRoot, 'server', 'data');
}

export function resolveLogPath(dataDir: string, env: NodeJS.ProcessEnv = process.env): string {
  const envLog = (env.AMADEUS_LOG_PATH || '').trim();
  if (envLog) {
    return path.resolve(envLog);
  }
  return path.join(dataDir, 'logs', 'app.log');
}

export function resolveServerDir(input: {
  isPackaged: boolean;
  resourcesPath: string;
  repoRoot: string;
}): string {
  if (input.isPackaged) {
    return path.join(input.resourcesPath, 'server');
  }
  return path.join(input.repoRoot, 'server');
}

export function resolveSidecarCommand(input: SidecarCommandInput): ResolvedSidecarCommand {
  const platform = input.platform ?? process.platform;
  const exists = input.existsSync ?? fs.existsSync;
  const env = input.env ?? process.env;
  const isWin = platform === 'win32';
  const serverDir = resolveServerDir(input);
  const runnerScript = path.join(serverDir, 'run_sidecar.py');

  // 1. Explicit developer/operator override
  const envPython = (env.AMADEUS_PYTHON || '').trim();
  if (envPython) {
    return {
      command: envPython,
      args: [runnerScript],
      cwd: serverDir,
      serverDir,
      kind: 'python',
    };
  }

  // 2. Packaged standalone relocatable Python runtime (Phase 4 primary) or frozen executable
  if (input.isPackaged) {
    const bundledPy = isWin
      ? path.join(input.resourcesPath, 'sidecar', 'python', 'python.exe')
      : path.join(input.resourcesPath, 'sidecar', 'python', 'bin', 'python3');
    if (exists(bundledPy)) {
      return {
        command: bundledPy,
        args: [runnerScript],
        cwd: serverDir,
        serverDir,
        kind: 'python',
      };
    }

    const frozenName = isWin ? 'amadeus-server.exe' : 'amadeus-server';
    const frozenPath = path.join(input.resourcesPath, 'sidecar', frozenName);
    if (exists(frozenPath)) {
      return {
        command: frozenPath,
        args: [],
        cwd: path.dirname(frozenPath),
        serverDir,
        kind: 'frozen',
      };
    }
  }

  // 3. Project venvs in priority order: canonical .venv > legacy rvc_env > venv
  const pyRel = isWin ? path.join('Scripts', 'python.exe') : path.join('bin', 'python');
  const venvCandidates = [
    path.join(serverDir, '.venv', pyRel),
    path.join(serverDir, 'rvc_env', pyRel),
    path.join(serverDir, 'venv', pyRel),
  ];

  for (const candidate of venvCandidates) {
    if (exists(candidate)) {
      return {
        command: candidate,
        args: [runnerScript],
        cwd: serverDir,
        serverDir,
        kind: 'python',
      };
    }
  }

  // 4. System PATH fallback
  return {
    command: isWin ? 'python' : 'python3',
    args: [runnerScript],
    cwd: serverDir,
    serverDir,
    kind: 'python',
  };
}

export function normalizeOrigin(rawUrl: string | null | undefined): string | null {
  if (!rawUrl) return null;
  try {
    return new URL(rawUrl).origin;
  } catch {
    return null;
  }
}

export function mergeCorsOrigins(existing: string | undefined, extras: string[]): string {
  const seen = new Set<string>();
  const ordered: string[] = [];
  const add = (raw: string) => {
    const normalized = raw.trim().replace(/\/+$/, '');
    if (!normalized || seen.has(normalized)) return;
    seen.add(normalized);
    ordered.push(normalized);
  };

  if (existing) {
    for (const part of existing.split(',')) {
      add(part);
    }
  }
  for (const item of extras) {
    add(item);
  }
  return ordered.join(',');
}

export function buildSidecarEnv(input: SidecarEnvInput): NodeJS.ProcessEnv {
  const base = { ...(input.baseEnv ?? process.env) };
  // Prevent host Python env vars from polluting the bundled relocatable runtime
  delete base.PYTHONPATH;
  delete base.PYTHONHOME;

  const corsOrigins = mergeCorsOrigins(base.CORS_ORIGINS, [
    input.uiOrigin,
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://127.0.0.1:5174',
  ]);

  const result: NodeJS.ProcessEnv = {
    ...base,
    AMADEUS_DESKTOP: '1',
    AMADEUS_DATA_DIR: input.dataDir,
    AMADEUS_RUNTIME_DIR: input.serverDir,
    AMADEUS_HOST: '127.0.0.1',
    AMADEUS_PORT: String(input.backendPort),
    AMADEUS_WATCH_STDIN: '1',
    PYTHONUNBUFFERED: '1',
    PYTHONIOENCODING: 'utf-8',
    PYTHONUTF8: '1',
    PYTHONNOUSERSITE: '1',
    PYTHONDONTWRITEBYTECODE: '1',
    CORS_ORIGINS: corsOrigins,
  };
  if (input.uvBinPath && !base.AMADEUS_UV_BIN) {
    result.AMADEUS_UV_BIN = input.uvBinPath;
  }
  if (input.basePythonPath && !base.AMADEUS_BASE_PYTHON) {
    result.AMADEUS_BASE_PYTHON = input.basePythonPath;
  }
  return result;
}

export function isPortFree(port: number, host: string = '127.0.0.1'): Promise<boolean> {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.unref();
    srv.once('error', () => resolve(false));
    srv.once('listening', () => {
      srv.close(() => resolve(true));
    });
    srv.listen(port, host);
  });
}

/**
 * Picks preferredPort (default 8000) when available, otherwise scans fallback range
 * (default 8010..8029, avoiding RVC 8001 and Qwen 8005).
 */
export async function pickAvailablePort(
  preferredPort: number,
  fallbackStart: number,
  fallbackEnd: number,
  host: string = '127.0.0.1',
): Promise<number> {
  if (await isPortFree(preferredPort, host)) {
    return preferredPort;
  }
  for (let p = fallbackStart; p <= fallbackEnd; p++) {
    if (await isPortFree(p, host)) {
      return p;
    }
  }
  throw new Error(`No available TCP port on ${host} (tried ${preferredPort} and ${fallbackStart}-${fallbackEnd})`);
}

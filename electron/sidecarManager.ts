import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import type { FileLogger } from './logger';
import {
  buildSidecarEnv,
  resolveBundledUvPath,
  resolveSidecarCommand,
  type ResolvedSidecarCommand,
} from './sidecarConfig';

export type SidecarState = 'starting' | 'ready' | 'error' | 'stopped';
export type SidecarStage = 'launching' | 'waiting_health' | 'ready' | 'error' | 'stopped';

export interface SidecarStatus {
  state: SidecarState;
  stage?: SidecarStage;
  backendUrl: string;
  dataDir: string;
  logPath: string;
  pid: number | null;
  error?: string | null;
}

export interface SidecarManagerOptions {
  isPackaged: boolean;
  resourcesPath: string;
  repoRoot: string;
  dataDir: string;
  logPath: string;
  backendPort: number;
  uiOrigin: string;
  logger: FileLogger;
  onStatusChange?: (status: SidecarStatus) => void;
  coldStartTimeoutMs?: number;
  gracefulStopTimeoutMs?: number;
  attachExisting?: boolean;
}

const DEFAULT_COLD_START_TIMEOUT_MS = 60_000;
// Allow >= 6s so CognitiveWorker bounded shutdown drain (5s) + uvicorn teardown finish cleanly.
const DEFAULT_GRACEFUL_STOP_TIMEOUT_MS = 7_000;
const STDERR_TAIL_LIMIT = 20;

async function probeAmadeusHealth(backendUrl: string, timeoutMs: number = 1500): Promise<boolean> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${backendUrl}/api/health`, { signal: ctrl.signal });
    if (!res.ok) return false;
    const data = (await res.json().catch(() => null)) as { status?: string; system?: string } | null;
    return Boolean(data && data.status === 'online');
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function forceKillProcessTree(pid: number, logger: FileLogger): Promise<void> {
  return new Promise((resolve) => {
    if (process.platform === 'win32') {
      const killer = spawn('taskkill', ['/F', '/T', '/PID', String(pid)], {
        windowsHide: true,
        stdio: 'ignore',
      });
      killer.once('error', (err) => {
        logger.warn('sidecar', `taskkill failed for PID ${pid}: ${err.message}`);
        resolve();
      });
      killer.once('exit', () => resolve());
      return;
    }

    try {
      process.kill(-pid, 'SIGKILL');
    } catch {
      try {
        process.kill(pid, 'SIGKILL');
      } catch {
        // Already exited
      }
    }
    resolve();
  });
}

export class SidecarManager {
  private readonly opts: SidecarManagerOptions;
  private readonly backendUrl: string;
  private readonly stderrTail: string[] = [];
  private child: ChildProcess | null = null;
  private owned = false;
  private stopping = false;
  private stopPromise: Promise<void> | null = null;
  private status: SidecarStatus;

  constructor(opts: SidecarManagerOptions) {
    this.opts = opts;
    this.backendUrl = `http://127.0.0.1:${opts.backendPort}`;
    this.status = {
      state: 'starting',
      stage: 'launching',
      backendUrl: this.backendUrl,
      dataDir: opts.dataDir,
      logPath: opts.logPath,
      pid: null,
      error: null,
    };
  }

  getStatus(): SidecarStatus {
    return { ...this.status };
  }

  private setStatus(patch: Partial<SidecarStatus>): void {
    this.status = { ...this.status, ...patch };
    this.opts.onStatusChange?.(this.getStatus());
  }

  async start(): Promise<SidecarStatus> {
    const { logger } = this.opts;

    // Optional dev convenience: attach to already running FastAPI if explicitly enabled
    if (this.opts.attachExisting && (await probeAmadeusHealth(this.backendUrl, 1200))) {
      logger.info('sidecar', `Attached to existing OpenAmadeus backend at ${this.backendUrl}`);
      this.owned = false;
      this.setStatus({ state: 'ready', stage: 'ready', pid: null, error: null });
      return this.getStatus();
    }

    fs.mkdirSync(this.opts.dataDir, { recursive: true });
    const resolved: ResolvedSidecarCommand = resolveSidecarCommand({
      isPackaged: this.opts.isPackaged,
      resourcesPath: this.opts.resourcesPath,
      repoRoot: this.opts.repoRoot,
    });

    if (resolved.kind === 'python' && resolved.args[0] && !fs.existsSync(resolved.args[0])) {
      const msg = `Sidecar launcher script not found: ${resolved.args[0]}`;
      logger.error('sidecar', msg);
      this.setStatus({ state: 'error', stage: 'error', pid: null, error: msg });
      return this.getStatus();
    }

    const uvBinPath = resolveBundledUvPath({
      isPackaged: this.opts.isPackaged,
      resourcesPath: this.opts.resourcesPath,
    });
    const env = buildSidecarEnv({
      dataDir: this.opts.dataDir,
      serverDir: resolved.serverDir,
      backendPort: this.opts.backendPort,
      uiOrigin: this.opts.uiOrigin,
      uvBinPath,
      basePythonPath: resolved.kind === 'python' ? resolved.command : null,
    });

    logger.info(
      'sidecar',
      `Spawning sidecar (${resolved.kind}): ${resolved.command} ${resolved.args.join(' ')} (port=${this.opts.backendPort}, dataDir=${this.opts.dataDir})`,
    );

    const child = spawn(resolved.command, resolved.args, {
      cwd: resolved.cwd,
      env,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      detached: process.platform !== 'win32',
    });

    this.child = child;
    this.owned = true;
    this.stopping = false;
    this.stderrTail.length = 0;
    this.setStatus({ state: 'starting', stage: 'waiting_health', pid: child.pid ?? null, error: null });

    logger.attachStream(child.stdout, 'sidecar:out', 'INFO');
    logger.attachStream(child.stderr, 'sidecar:err', 'INFO', (line) => {
      this.stderrTail.push(line);
      if (this.stderrTail.length > STDERR_TAIL_LIMIT) {
        this.stderrTail.shift();
      }
    });

    let earlyExitError: string | null = null;

    child.once('error', (err) => {
      const msg = `Failed to spawn Python sidecar (${resolved.command}): ${err.message}`;
      earlyExitError = msg;
      logger.error('sidecar', msg);
      if (!this.stopping) {
        this.setStatus({ state: 'error', stage: 'error', pid: null, error: msg });
      }
    });

    child.once('exit', (code, signal) => {
      const tail = this.stderrTail.slice(-5).join(' | ');
      logger.info('sidecar', `Sidecar exited (code=${code ?? 'null'}, signal=${signal ?? 'null'})`);
      if (this.child === child) {
        this.child = null;
      }
      if (!this.stopping) {
        const msg = `Sidecar exited unexpectedly (code=${code ?? 'null'}, signal=${signal ?? 'null'})${tail ? `: ${tail}` : ''}`;
        earlyExitError = msg;
        logger.error('sidecar', msg);
        this.setStatus({ state: 'error', stage: 'error', pid: null, error: msg });
      } else {
        this.setStatus({ state: 'stopped', stage: 'stopped', pid: null });
      }
    });

    // Wait for /api/health with fast fail if the child crashes during cold start
    const deadline = Date.now() + (this.opts.coldStartTimeoutMs ?? DEFAULT_COLD_START_TIMEOUT_MS);
    let delayMs = 250;

    while (Date.now() < deadline) {
      if (this.stopping) {
        return this.getStatus();
      }
      if (earlyExitError) {
        return this.getStatus();
      }
      if (await probeAmadeusHealth(this.backendUrl, 1200)) {
        logger.info('sidecar', `FastAPI sidecar ready at ${this.backendUrl} (PID ${child.pid ?? 'unknown'})`);
        this.setStatus({ state: 'ready', stage: 'ready', pid: child.pid ?? null, error: null });
        return this.getStatus();
      }
      await sleep(delayMs);
      delayMs = Math.min(500, delayMs + 50);
    }

    const timeoutMsg = `Sidecar did not respond on ${this.backendUrl}/api/health within ${Math.round((this.opts.coldStartTimeoutMs ?? DEFAULT_COLD_START_TIMEOUT_MS) / 1000)}s`;
    logger.error('sidecar', timeoutMsg);
    this.setStatus({ state: 'error', stage: 'error', error: timeoutMsg });
    return this.getStatus();
  }

  stop(): Promise<void> {
    if (this.stopPromise) return this.stopPromise;
    this.stopPromise = this.performStop();
    return this.stopPromise;
  }

  private async performStop(): Promise<void> {
    const { logger } = this.opts;
    this.stopping = true;

    const proc = this.child;
    if (!proc || !this.owned) {
      this.setStatus({ state: 'stopped', stage: 'stopped', pid: null });
      return;
    }

    const pid = proc.pid;
    if (proc.exitCode !== null || proc.signalCode !== null) {
      this.child = null;
      this.setStatus({ state: 'stopped', stage: 'stopped', pid: null });
      return;
    }

    logger.info('sidecar', `Stopping sidecar gracefully (PID ${pid ?? 'unknown'})...`);

    const exited = new Promise<boolean>((resolve) => {
      proc.once('exit', () => resolve(true));
    });

    // Layer 1: Signal graceful uvicorn/lifespan shutdown via stdin token + EOF
    try {
      if (proc.stdin && !proc.stdin.destroyed) {
        proc.stdin.write('SHUTDOWN\n');
        proc.stdin.end();
      }
    } catch {
      // Ignore broken pipe
    }

    if (process.platform !== 'win32' && pid) {
      try {
        process.kill(-pid, 'SIGTERM');
      } catch {
        try {
          proc.kill('SIGTERM');
        } catch {
          // Ignore
        }
      }
    }

    const graceMs = this.opts.gracefulStopTimeoutMs ?? DEFAULT_GRACEFUL_STOP_TIMEOUT_MS;
    const clean = await Promise.race([
      exited,
      sleep(graceMs).then(() => false),
    ]);

    if (!clean && pid) {
      // Layer 2: Force-kill entire process tree if graceful shutdown timed out
      logger.warn('sidecar', `Graceful shutdown exceeded ${graceMs}ms; force-killing process tree for PID ${pid}`);
      await forceKillProcessTree(pid, logger);
      await Promise.race([exited, sleep(1500)]);
    }

    this.child = null;
    this.setStatus({ state: 'stopped', stage: 'stopped', pid: null });
    logger.info('sidecar', 'Sidecar shutdown complete.');
  }
}

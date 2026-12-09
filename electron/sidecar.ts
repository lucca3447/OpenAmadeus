import { ChildProcess, spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {
  DesktopConfig,
  findServerDir,
  resolveExistingPython,
  saveDesktopConfig,
} from './sidecarHelpers.js';

export type BootProgressEmitter = (message: string) => void;

export class SidecarManager {
  public readonly port: number;
  public readonly dataDir: string;
  public config: DesktopConfig;
  private child: ChildProcess | null = null;
  private shuttingDown = false;

  constructor(port: number, dataDir: string, config: DesktopConfig) {
    this.port = port;
    this.dataDir = dataDir;
    this.config = config;
  }

  public updateConfig(patch: Partial<DesktopConfig>): void {
    this.config = { ...this.config, ...patch };
    try {
      saveDesktopConfig(this.dataDir, this.config);
    } catch {
      // Non-fatal config write error
    }
  }

  public get closeToTray(): boolean {
    return Boolean(this.config.close_to_tray);
  }

  private resolvePython(serverDir: string, runtimeDir: string, emit: BootProgressEmitter): string {
    const existing = resolveExistingPython(serverDir, runtimeDir);
    if (existing) return existing;

    const uvCandidates = [
      path.join(process.resourcesPath || '', 'uv.exe'),
      path.join(runtimeDir, 'uv.exe'),
    ];
    const uvBin = uvCandidates.find((p) => p && fs.existsSync(p));
    if (uvBin) {
      emit('Preparando ambiente Python isolado (uv)...');
      const venvDir = path.join(runtimeDir, '.venv');
      spawnSync(uvBin, ['venv', venvDir, '--python', '3.11'], {
        windowsHide: true,
        stdio: 'ignore',
      });
      const py = path.join(venvDir, 'Scripts', 'python.exe');
      const reqs = path.join(serverDir, 'requirements.txt');
      if (fs.existsSync(py) && fs.existsSync(reqs)) {
        emit('Instalando dependências do Amadeus Core...');
        spawnSync(uvBin, ['pip', 'install', '--python', py, '-r', reqs], {
          windowsHide: true,
          stdio: 'ignore',
        });
        return py;
      }
    }

    return 'python';
  }

  public spawn(uiOrigin: string, emit: BootProgressEmitter): void {
    const serverDir = findServerDir([
      path.join(process.resourcesPath || '', 'server'),
      process.cwd(),
      path.dirname(process.execPath),
    ]);
    if (!serverDir) {
      emit('Diretório server/ não encontrado.');
      return;
    }

    const runtimeDir = path.join(this.dataDir, 'runtime');
    fs.mkdirSync(runtimeDir, { recursive: true });
    fs.mkdirSync(this.dataDir, { recursive: true });

    const pyExe = this.resolvePython(serverDir, runtimeDir, emit);
    const logPath = path.join(this.dataDir, 'sidecar.log');
    const logFd = fs.openSync(logPath, 'a');

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      AMADEUS_HOST: '127.0.0.1',
      AMADEUS_PORT: String(this.port),
      AMADEUS_DESKTOP: '1',
      AMADEUS_FRONTEND_ORIGIN: uiOrigin,
      AMADEUS_PARENT_PID: String(process.pid),
      AMADEUS_DATA_DIR: this.dataDir,
      AMADEUS_RUNTIME_DIR: runtimeDir,
      PYTHONUNBUFFERED: '1',
    };
    if (this.config.weights_dir && this.config.weights_dir.trim()) {
      env.AMADEUS_WEIGHTS_DIR = this.config.weights_dir.trim();
    }

    const child = spawn(pyExe, ['main.py'], {
      cwd: serverDir,
      env,
      windowsHide: true,
      stdio: ['ignore', logFd, logFd],
    });

    this.child = child;
    child.once('exit', () => {
      try {
        fs.closeSync(logFd);
      } catch {
        // ignore
      }
      if (this.child === child) {
        this.child = null;
      }
    });

    emit('Amadeus Core iniciado.');
  }

  public postLocal(endpointPath: string, timeoutMs = 600): Promise<void> {
    return new Promise((resolve) => {
      const req = http.request(
        {
          hostname: '127.0.0.1',
          port: this.port,
          path: endpointPath,
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': 2,
          },
          timeout: timeoutMs,
        },
        (res) => {
          res.resume();
          res.once('end', () => resolve());
        }
      );
      req.once('error', () => resolve());
      req.once('timeout', () => {
        req.destroy();
        resolve();
      });
      req.write('{}');
      req.end();
    });
  }

  public async shutdown(): Promise<void> {
    if (this.shuttingDown) return;
    this.shuttingDown = true;

    const child = this.child;
    if (!child) return;

    // Explicitly unload GPU voice workers (Qwen3 / RVC / Local STT) before tearing down FastAPI
    await this.postLocal('/api/voice/hub/unload-vram', 1500);
    await this.postLocal('/api/system/shutdown', 600);

    if (child.exitCode === null) {
      await new Promise<void>((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          resolve();
        };
        child.once('exit', done);
        setTimeout(done, 800);
      });
    }

    if (child.pid) {
      if (process.platform === 'win32') {
        spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
          windowsHide: true,
          stdio: 'ignore',
        });
      } else if (child.exitCode === null) {
        try {
          child.kill('SIGKILL');
        } catch {
          // ignore
        }
      }
    }
    this.child = null;
  }
}

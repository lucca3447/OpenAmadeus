import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const DEV_HOST = '127.0.0.1';
const DEV_PORT = Number.parseInt(process.env.AMADEUS_DEV_PORT || '5173', 10) || 5173;
const DEV_URL = `http://${DEV_HOST}:${DEV_PORT}`;

function buildElectronMain() {
  const tscBin = path.join(REPO_ROOT, 'node_modules', 'typescript', 'bin', 'tsc');
  const res = spawnSync(process.execPath, [tscBin, '-p', 'tsconfig.electron.json'], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
  });
  if (res.status !== 0) {
    process.exit(res.status ?? 1);
  }
  const distElectronPkg = path.join(REPO_ROOT, 'dist-electron', 'package.json');
  fs.mkdirSync(path.dirname(distElectronPkg), { recursive: true });
  fs.writeFileSync(distElectronPkg, JSON.stringify({ type: 'commonjs' }, null, 2) + '\n', 'utf8');
}

async function isHttpReachable(url) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1000);
  try {
    const res = await fetch(url, { signal: ctrl.signal });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function waitForVite(url, timeoutMs = 30_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await isHttpReachable(url)) return;
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Vite dev server did not become ready at ${url} within ${timeoutMs}ms`);
}

function killTree(child) {
  if (!child || child.exitCode !== null || !child.pid) return;
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/F', '/T', '/PID', String(child.pid)], {
      windowsHide: true,
      stdio: 'ignore',
    });
    return;
  }
  try {
    child.kill('SIGTERM');
  } catch {
    // Ignore
  }
}

async function main() {
  buildElectronMain();

  let viteProc = null;
  if (!(await isHttpReachable(DEV_URL))) {
    const viteBin = path.join(REPO_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
    viteProc = spawn(
      process.execPath,
      [viteBin, '--host', DEV_HOST, '--port', String(DEV_PORT), '--strictPort'],
      {
        cwd: REPO_ROOT,
        stdio: 'inherit',
      },
    );
    viteProc.once('exit', (code) => {
      if (code && code !== 0) {
        process.stderr.write(`[dev-electron] Vite exited unexpectedly with code ${code}\n`);
      }
    });
    await waitForVite(DEV_URL);
  }

  const electronBinary = require('electron');
  const electronProc = spawn(electronBinary, ['.'], {
    cwd: REPO_ROOT,
    stdio: 'inherit',
    env: {
      ...process.env,
      AMADEUS_DEV_URL: DEV_URL,
    },
  });

  let shuttingDown = false;
  const cleanupAndExit = (code) => {
    if (shuttingDown) return;
    shuttingDown = true;
    killTree(viteProc);
    process.exit(code ?? 0);
  };

  for (const sig of ['SIGINT', 'SIGTERM']) {
    process.on(sig, () => {
      if (electronProc.exitCode === null) {
        try {
          electronProc.kill(sig);
        } catch {
          // Ignore
        }
        setTimeout(() => {
          killTree(electronProc);
          cleanupAndExit(0);
        }, 5000);
      } else {
        cleanupAndExit(0);
      }
    });
  }

  electronProc.once('exit', (code) => {
    cleanupAndExit(code ?? 0);
  });
}

main().catch((err) => {
  process.stderr.write(`[dev-electron] Fatal: ${err instanceof Error ? err.stack || err.message : String(err)}\n`);
  process.exit(1);
});

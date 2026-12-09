import { spawn } from 'node:child_process';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const devUrl = 'http://127.0.0.1:5173';
const tscBin = path.join(rootDir, 'node_modules', 'typescript', 'bin', 'tsc');
const viteBin = path.join(rootDir, 'node_modules', 'vite', 'bin', 'vite.js');
const electronBin = path.join(rootDir, 'node_modules', 'electron', 'cli.js');

function runNodeScript(scriptPath, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [scriptPath, ...args], {
      cwd: rootDir,
      stdio: 'inherit',
    });
    child.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`${path.basename(scriptPath)} exited with ${code}`))));
    child.on('error', reject);
  });
}

function waitForUrl(url, timeoutMs = 30000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const attempt = () => {
      const req = http.get(url, (res) => {
        res.resume();
        if (res.statusCode && res.statusCode < 500) {
          resolve();
        } else {
          retry();
        }
      });
      req.on('error', retry);
      req.setTimeout(1000, () => {
        req.destroy();
        retry();
      });
    };
    const retry = () => {
      if (Date.now() - start > timeoutMs) {
        reject(new Error(`Timed out waiting for ${url}`));
        return;
      }
      setTimeout(attempt, 250);
    };
    attempt();
  });
}

async function main() {
  await runNodeScript(tscBin, ['-p', 'tsconfig.electron.json']);

  const vite = spawn(process.execPath, [viteBin, '--host', '127.0.0.1', '--port', '5173', '--strictPort'], {
    cwd: rootDir,
    stdio: 'inherit',
  });

  const cleanup = () => {
    if (!vite.killed) {
      vite.kill();
    }
  };
  process.on('SIGINT', () => {
    cleanup();
    process.exit(0);
  });
  process.on('SIGTERM', () => {
    cleanup();
    process.exit(0);
  });

  try {
    await waitForUrl(devUrl);
  } catch (err) {
    cleanup();
    throw err;
  }

  const electron = spawn(process.execPath, [electronBin, '.'], {
    cwd: rootDir,
    stdio: 'inherit',
    env: {
      ...process.env,
      AMADEUS_ELECTRON_DEV_URL: devUrl,
      ELECTRON_DISABLE_SECURITY_WARNINGS: 'true',
    },
  });

  electron.on('exit', (code) => {
    cleanup();
    process.exit(code ?? 0);
  });
}

main().catch((err) => {
  console.error('[electron:dev]', err);
  process.exit(1);
});

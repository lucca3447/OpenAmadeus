/**
 * Stages a clean, relocatable CPython 3.12 standalone runtime + desktop dependencies
 * into build/sidecar-runtime/python for electron-builder extraResources.
 *
 * Strategy:
 * - Uses Astral python-build-standalone (via `uv python find --managed-python 3.12`) so
 *   there are zero hardcoded machine venv paths, SQLite FTS5 is enabled, MCP stdio
 *   subprocesses run natively, and Windows Defender false positives stay minimal.
 * - Installs only `server/requirements-desktop.txt` (no PyTorch/CUDA/Gradio bloat).
 * - Runs an isolated import self-check (`python.exe -I`) before succeeding.
 */
import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const REQUIREMENTS_FILE = path.join(REPO_ROOT, 'server', 'requirements-desktop.txt');
const STAGE_ROOT = path.join(REPO_ROOT, 'build', 'sidecar-runtime');
const STAGE_PYTHON_DIR = path.join(STAGE_ROOT, 'python');
const STAGE_BIN_DIR = path.join(STAGE_ROOT, 'bin');
const STAGE_UV_EXE = path.join(STAGE_BIN_DIR, process.platform === 'win32' ? 'uv.exe' : 'uv');
const STAMP_FILE = path.join(STAGE_ROOT, '.build-stamp.json');

const PYTHON_VERSION = process.env.AMADEUS_SIDECAR_PYTHON_VERSION || '3.12';
const FORCE_REBUILD = process.argv.includes('--force') || process.env.AMADEUS_REBUILD_SIDECAR === '1';

function runOrThrow(cmd, args, opts = {}) {
  const res = spawnSync(cmd, args, {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    stdio: opts.capture ? ['ignore', 'pipe', 'pipe'] : 'inherit',
    env: opts.env ?? process.env,
  });
  if (res.error) {
    throw new Error(`Failed to execute ${cmd}: ${res.error.message}`);
  }
  if (res.status !== 0) {
    const detail = opts.capture ? `\n${(res.stderr || res.stdout || '').trim()}` : '';
    throw new Error(`Command failed (${res.status}): ${cmd} ${args.join(' ')}${detail}`);
  }
  return res;
}

function makeCleanPythonEnv() {
  const cleanEnv = { ...process.env };
  delete cleanEnv.VIRTUAL_ENV;
  delete cleanEnv.CONDA_PREFIX;
  delete cleanEnv.PYTHONPATH;
  delete cleanEnv.PYTHONHOME;
  cleanEnv.PYTHONDONTWRITEBYTECODE = '1';
  return cleanEnv;
}

function findOrInstallStandalonePython() {
  const override = (process.env.AMADEUS_STANDALONE_PYTHON_DIR || '').trim();
  if (override && fs.existsSync(path.join(override, 'python.exe'))) {
    return override;
  }

  const cleanEnv = makeCleanPythonEnv();
  const findArgs = ['python', 'find', '--managed-python', '--no-project', '--system', PYTHON_VERSION];
  let res = spawnSync('uv', findArgs, {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: cleanEnv,
  });

  if (res.status !== 0 || !res.stdout?.trim()) {
    console.log(`[build-sidecar] Installing managed standalone CPython ${PYTHON_VERSION} via uv...`);
    runOrThrow('uv', ['python', 'install', PYTHON_VERSION], { env: cleanEnv });
    res = runOrThrow('uv', findArgs, { capture: true, env: cleanEnv });
  }

  const pyExe = res.stdout.trim().split(/\r?\n/)[0].trim();
  const pyDir = path.dirname(pyExe);
  if (!fs.existsSync(path.join(pyDir, 'python.exe')) || !fs.existsSync(path.join(pyDir, 'Lib', 'os.py'))) {
    throw new Error(`Standalone Python directory invalid (expected CPython root with Lib/os.py): ${pyDir}`);
  }
  return pyDir;
}

function rmIfExists(target) {
  if (fs.existsSync(target)) {
    fs.rmSync(target, { recursive: true, force: true });
  }
}

function pruneTree(rootDir) {
  // Prune unneeded stdlib/build-only folders
  const topPrune = [
    'tcl',
    'tk',
    'include',
    'libs',
    'Doc',
    'Tools',
    path.join('Lib', 'test'),
    path.join('Lib', 'tkinter'),
    path.join('Lib', 'idlelib'),
    path.join('Lib', 'turtledemo'),
    path.join('Lib', 'ensurepip'),
    path.join('Lib', 'lib2to3'),
  ];
  for (const rel of topPrune) {
    rmIfExists(path.join(rootDir, rel));
  }

  // Strip __pycache__ and .pyc/.pyo recursively; strip test dirs inside site-packages only
  const sitePackages = path.join(rootDir, 'Lib', 'site-packages');
  const walk = (dir, insideSitePackages) => {
    let entries;
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === '__pycache__') {
          fs.rmSync(full, { recursive: true, force: true });
          continue;
        }
        if (insideSitePackages && (entry.name === 'tests' || entry.name === 'test') && path.dirname(full) !== sitePackages) {
          // Keep top-level packages; only prune nested test suites inside installed packages
          fs.rmSync(full, { recursive: true, force: true });
          continue;
        }
        walk(full, insideSitePackages || full === sitePackages);
      } else if (entry.name.endsWith('.pyc') || entry.name.endsWith('.pyo')) {
        fs.rmSync(full, { force: true });
      }
    }
  };
  walk(rootDir, false);
}

function findHostUvBinary() {
  const override = (process.env.AMADEUS_UV_BIN || '').trim();
  if (override && fs.existsSync(override)) {
    return override;
  }
  const locator = process.platform === 'win32' ? 'where' : 'which';
  const res = runOrThrow(locator, ['uv'], { capture: true });
  const first = (res.stdout || '').trim().split(/\r?\n/)[0]?.trim();
  if (!first || !fs.existsSync(first)) {
    throw new Error('Could not locate host uv executable to bundle for Model Hub.');
  }
  return first;
}

function stageUvBinary() {
  const srcUv = findHostUvBinary();
  fs.mkdirSync(STAGE_BIN_DIR, { recursive: true });
  fs.copyFileSync(srcUv, STAGE_UV_EXE);
  const ver = runOrThrow(STAGE_UV_EXE, ['--version'], { capture: true }).stdout.trim();
  const sizeMb = (fs.statSync(STAGE_UV_EXE).size / (1024 * 1024)).toFixed(1);
  console.log(`[build-sidecar] Staged ${path.basename(STAGE_UV_EXE)} (${sizeMb} MB, ${ver}) -> ${STAGE_UV_EXE}`);
}

function verifyStagedRuntime(pythonExe) {
  const serverDir = path.join(REPO_ROOT, 'server');
  const tmpDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'amadeus-sidecar-check-'));
  const checkCode = [
    'import importlib.util, sqlite3, sys',
    "assert importlib.util.find_spec('torch') is None, 'PyTorch must not be installed in CPU sidecar'",
    "assert importlib.util.find_spec('chromadb') is None, 'chromadb must not be installed in sidecar'",
    "assert importlib.util.find_spec('cv2') is None, 'OpenCV must stay opt-in via Model Hub, not base sidecar'",
    'import sqlite_vec, kreuzberg',
    "import dxcam, windows_cap, uiautomation, winrt.windows.media.ocr",
    "c = sqlite3.connect(':memory:')",
    'c.enable_load_extension(True); sqlite_vec.load(c); c.enable_load_extension(False)',
    "vec_ver = c.execute('SELECT vec_version()').fetchone()[0]",
    "c.execute('CREATE VIRTUAL TABLE t USING fts5(x)')",
    "c.execute('CREATE VIRTUAL TABLE v USING vec0(id TEXT PRIMARY KEY, emb float[4])')",
    'import fastapi, uvicorn, pydantic, edge_tts, httpx, openai, google.genai, dotenv',
    'import onnxruntime, tokenizers, jsonschema, numpy, PIL.Image',
    'import importlib.metadata, mcp; from mcp.server.mcpserver import MCPServer',
    "_mcp_ver = tuple(int(p) for p in importlib.metadata.version('mcp').split('.')[:3] if p.isdigit())",
    "assert _mcp_ver >= (2, 3, 0), f'mcp>=2.3.0 required (CVE-2026-59951), got {_mcp_ver}'",
    'import kokoro_onnx, espeakng_loader, faster_whisper, ctranslate2, av, soundfile, sherpa_onnx',
    `sys.path.insert(0, ${JSON.stringify(serverDir)})`,
    'import main',
    "print('SIDECAR_SELF_CHECK_OK', sys.version.split()[0], 'sqlite', sqlite3.sqlite_version, 'sqlite-vec', vec_ver, 'app', main.app.version)",
  ].join('; ');

  const cleanEnv = { ...process.env };
  delete cleanEnv.PYTHONPATH;
  delete cleanEnv.PYTHONHOME;
  cleanEnv.PYTHONNOUSERSITE = '1';
  cleanEnv.PYTHONDONTWRITEBYTECODE = '1';
  cleanEnv.PYTHONUTF8 = '1';
  cleanEnv.AMADEUS_DATA_DIR = tmpDataDir;

  try {
    const res = runOrThrow(pythonExe, ['-I', '-c', checkCode], { capture: true, env: cleanEnv });
    console.log(`[build-sidecar] ${res.stdout.trim()}`);
  } finally {
    rmIfExists(tmpDataDir);
  }
}

function measureDirMb(dir) {
  let bytes = 0;
  const stack = [dir];
  while (stack.length > 0) {
    const cur = stack.pop();
    for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
      const full = path.join(cur, entry.name);
      if (entry.isDirectory()) stack.push(full);
      else bytes += fs.statSync(full).size;
    }
  }
  return (bytes / (1024 * 1024)).toFixed(1);
}

function main() {
  if (!fs.existsSync(REQUIREMENTS_FILE)) {
    throw new Error(`Missing ${REQUIREMENTS_FILE}`);
  }

  const reqHash = crypto
    .createHash('sha256')
    .update(fs.readFileSync(REQUIREMENTS_FILE))
    .digest('hex')
    .slice(0, 16);

  const stagedPyExe = path.join(STAGE_PYTHON_DIR, 'python.exe');
  if (!FORCE_REBUILD && fs.existsSync(STAMP_FILE) && fs.existsSync(stagedPyExe)) {
    try {
      const stamp = JSON.parse(fs.readFileSync(STAMP_FILE, 'utf8'));
      if (stamp.reqHash === reqHash && stamp.pythonVersion === PYTHON_VERSION) {
        if (!fs.existsSync(STAGE_UV_EXE)) {
          stageUvBinary();
        }
        console.log(`[build-sidecar] Reusing cached sidecar runtime (hash=${reqHash}). Running self-check...`);
        verifyStagedRuntime(stagedPyExe);
        return;
      }
    } catch {
      // Rebuild on invalid stamp
    }
  }

  const srcPyDir = findOrInstallStandalonePython();
  console.log(`[build-sidecar] Copying standalone CPython from ${srcPyDir} -> ${STAGE_PYTHON_DIR}`);
  rmIfExists(STAGE_PYTHON_DIR);
  fs.mkdirSync(STAGE_ROOT, { recursive: true });
  fs.cpSync(srcPyDir, STAGE_PYTHON_DIR, { recursive: true, dereference: true });
  // Guarantee a clean site-packages so host-installed packages never leak into the staged sidecar
  const stagedSitePackages = path.join(STAGE_PYTHON_DIR, 'Lib', 'site-packages');
  rmIfExists(stagedSitePackages);
  fs.mkdirSync(stagedSitePackages, { recursive: true });
  rmIfExists(path.join(STAGE_PYTHON_DIR, 'EXTERNALLY-MANAGED'));
  rmIfExists(path.join(STAGE_PYTHON_DIR, 'Lib', 'EXTERNALLY-MANAGED'));

  console.log(`[build-sidecar] Installing desktop requirements via uv...`);
  const cleanEnv = makeCleanPythonEnv();

  runOrThrow(
    'uv',
    [
      'pip',
      'install',
      '--python',
      stagedPyExe,
      '--break-system-packages',
      '--no-compile',
      '--require-hashes',
      '--no-deps',
      '-r',
      REQUIREMENTS_FILE,
    ],
    { env: cleanEnv },
  );

  console.log('[build-sidecar] Pruning test suites and caches...');
  pruneTree(STAGE_PYTHON_DIR);

  console.log('[build-sidecar] Running isolated native import self-check...');
  verifyStagedRuntime(stagedPyExe);
  stageUvBinary();

  const totalMb = measureDirMb(STAGE_PYTHON_DIR);
  fs.writeFileSync(
    STAMP_FILE,
    JSON.stringify({ reqHash, pythonVersion: PYTHON_VERSION, sizeMb: Number(totalMb), builtAt: new Date().toISOString() }, null, 2) + '\n',
    'utf8',
  );
  console.log(`[build-sidecar] Staged sidecar runtime ready (${totalMb} MB unpacked).`);
}

main();

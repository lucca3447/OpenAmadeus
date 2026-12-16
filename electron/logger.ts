import fs from 'node:fs';
import path from 'node:path';
import type { Readable } from 'node:stream';

export type LogLevel = 'INFO' | 'WARN' | 'ERROR';

export interface DesktopLogEntry {
  id: number;
  ts: string;
  source: string;
  level: LogLevel;
  message: string;
  line: string;
}

export interface FileLoggerOptions {
  logPath: string;
  maxBytes?: number;
  maxEntries?: number;
  mirrorToConsole?: boolean;
}

const DEFAULT_MAX_BYTES = 5 * 1024 * 1024; // 5 MB
const DEFAULT_MAX_ENTRIES = 800;

export function rotateLogIfNeeded(logPath: string, maxBytes: number = DEFAULT_MAX_BYTES): void {
  try {
    const stat = fs.statSync(logPath);
    if (stat.size >= maxBytes) {
      const backupPath = `${logPath}.1`;
      try {
        fs.rmSync(backupPath, { force: true });
      } catch {
        // Ignore locked backup file; rename below will best-effort overwrite
      }
      fs.renameSync(logPath, backupPath);
    }
  } catch {
    // Log file does not exist yet
  }
}

export class FileLogger {
  readonly logPath: string;
  private readonly mirrorToConsole: boolean;
  private readonly maxEntries: number;
  private readonly ring: DesktopLogEntry[] = [];
  private readonly listeners = new Set<(entry: DesktopLogEntry) => void>();
  private nextId = 1;
  private stream: fs.WriteStream | null = null;
  private closed = false;

  constructor(options: FileLoggerOptions) {
    this.logPath = path.resolve(options.logPath);
    this.mirrorToConsole = Boolean(options.mirrorToConsole);
    this.maxEntries = Math.max(50, options.maxEntries ?? DEFAULT_MAX_ENTRIES);
    fs.mkdirSync(path.dirname(this.logPath), { recursive: true });
    rotateLogIfNeeded(this.logPath, options.maxBytes ?? DEFAULT_MAX_BYTES);
    this.stream = fs.createWriteStream(this.logPath, { flags: 'a', encoding: 'utf8' });
    this.stream.on('error', () => {
      // Avoid throwing unhandled stream errors during shutdown
    });
  }

  getEntries(): DesktopLogEntry[] {
    return this.ring.slice();
  }

  subscribe(listener: (entry: DesktopLogEntry) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  write(source: string, level: LogLevel, message: string): void {
    const cleaned = message.replace(/\r?\n$/, '');
    const ts = new Date().toISOString();
    const line = `[${ts}] [${source}] [${level}] ${cleaned}`;
    const entry: DesktopLogEntry = {
      id: this.nextId++,
      ts,
      source,
      level,
      message: cleaned,
      line,
    };

    this.ring.push(entry);
    if (this.ring.length > this.maxEntries) {
      this.ring.splice(0, this.ring.length - this.maxEntries);
    }

    if (!this.closed && this.stream) {
      this.stream.write(`${line}\n`);
    }
    if (this.mirrorToConsole) {
      if (level === 'ERROR') {
        process.stderr.write(`${line}\n`);
      } else {
        process.stdout.write(`${line}\n`);
      }
    }
    for (const listener of this.listeners) {
      try {
        listener(entry);
      } catch {
        // Never allow a slow/broken subscriber to disrupt logging
      }
    }
  }

  info(source: string, message: string): void {
    this.write(source, 'INFO', message);
  }

  warn(source: string, message: string): void {
    this.write(source, 'WARN', message);
  }

  error(source: string, message: string): void {
    this.write(source, 'ERROR', message);
  }

  /**
   * Line-buffered reader for child stdout/stderr streams so chunked UTF-8 output
   * never tears mid-line in app.log.
   */
  attachStream(
    readable: Readable | null | undefined,
    source: string,
    level: LogLevel,
    onLine?: (line: string) => void,
  ): void {
    if (!readable) return;
    let remainder = '';
    readable.setEncoding('utf8');

    readable.on('data', (chunk: string) => {
      remainder += chunk;
      const lines = remainder.split(/\r?\n/);
      remainder = lines.pop() ?? '';
      for (const raw of lines) {
        if (!raw) continue;
        this.write(source, level, raw);
        onLine?.(raw);
      }
    });

    readable.on('end', () => {
      if (remainder.trim().length > 0) {
        this.write(source, level, remainder);
        onLine?.(remainder);
      }
      remainder = '';
    });
  }

  close(): Promise<void> {
    this.listeners.clear();
    if (this.closed || !this.stream) return Promise.resolve();
    this.closed = true;
    const active = this.stream;
    this.stream = null;
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, 1000);
      active.end(() => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}

export interface LogBatcherOptions {
  flushMs?: number;
  maxBatchSize?: number;
  maxQueueSize?: number;
  onFlush: (entries: DesktopLogEntry[]) => void;
}

/**
 * Throttles bursts of log entries into bounded IPC batches so heavy Python
 * stdout/stderr output never floods the Electron renderer.
 */
export class LogBatcher {
  private readonly flushMs: number;
  private readonly maxBatchSize: number;
  private readonly maxQueueSize: number;
  private readonly onFlush: (entries: DesktopLogEntry[]) => void;
  private queue: DesktopLogEntry[] = [];
  private timer: NodeJS.Timeout | null = null;

  constructor(options: LogBatcherOptions) {
    this.flushMs = Math.max(20, options.flushMs ?? 120);
    this.maxBatchSize = Math.max(1, options.maxBatchSize ?? 50);
    this.maxQueueSize = Math.max(this.maxBatchSize, options.maxQueueSize ?? DEFAULT_MAX_ENTRIES);
    this.onFlush = options.onFlush;
  }

  push(entry: DesktopLogEntry): void {
    this.queue.push(entry);
    if (this.queue.length > this.maxQueueSize) {
      this.queue.splice(0, this.queue.length - this.maxQueueSize);
    }
    if (this.queue.length >= this.maxBatchSize) {
      this.flush();
      return;
    }
    if (!this.timer) {
      this.timer = setTimeout(() => {
        this.flush();
      }, this.flushMs);
    }
  }

  flush(): void {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.queue.length === 0) return;
    const batch = this.queue;
    this.queue = [];
    this.onFlush(batch);
  }

  dispose(): void {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.queue = [];
  }
}

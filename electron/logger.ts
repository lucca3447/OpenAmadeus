import fs from 'node:fs';
import path from 'node:path';
import type { Readable } from 'node:stream';

export type LogLevel = 'INFO' | 'WARN' | 'ERROR';

export interface FileLoggerOptions {
  logPath: string;
  maxBytes?: number;
  mirrorToConsole?: boolean;
}

const DEFAULT_MAX_BYTES = 5 * 1024 * 1024; // 5 MB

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
  private stream: fs.WriteStream | null = null;
  private closed = false;

  constructor(options: FileLoggerOptions) {
    this.logPath = path.resolve(options.logPath);
    this.mirrorToConsole = Boolean(options.mirrorToConsole);
    fs.mkdirSync(path.dirname(this.logPath), { recursive: true });
    rotateLogIfNeeded(this.logPath, options.maxBytes ?? DEFAULT_MAX_BYTES);
    this.stream = fs.createWriteStream(this.logPath, { flags: 'a', encoding: 'utf8' });
    this.stream.on('error', () => {
      // Avoid throwing unhandled stream errors during shutdown
    });
  }

  write(source: string, level: LogLevel, message: string): void {
    const cleaned = message.replace(/\r?\n$/, '');
    const line = `[${new Date().toISOString()}] [${source}] [${level}] ${cleaned}`;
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

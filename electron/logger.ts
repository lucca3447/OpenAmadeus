import fs from 'node:fs';
import path from 'node:path';

const MAX_LOG_BYTES = 2 * 1024 * 1024; // 2 MB

export type LogLevel = 'INFO' | 'WARN' | 'ERROR';

export class AppLogger {
  private readonly logPath: string;

  constructor(dataDir: string) {
    fs.mkdirSync(dataDir, { recursive: true });
    this.logPath = path.join(dataDir, 'app.log');
    this.rotateIfNeeded();
  }

  private rotateIfNeeded(): void {
    try {
      if (fs.existsSync(this.logPath) && fs.statSync(this.logPath).size > MAX_LOG_BYTES) {
        const prev = path.join(path.dirname(this.logPath), 'app.prev.log');
        fs.rmSync(prev, { force: true });
        fs.renameSync(this.logPath, prev);
      }
    } catch {
      // non-fatal
    }
  }

  public write(level: LogLevel, source: string, message: string): void {
    const line = `[${new Date().toISOString()}] [${level}] [${source}] ${message}\n`;
    if (level === 'ERROR') {
      console.error(line.trimEnd());
    } else if (level === 'WARN') {
      console.warn(line.trimEnd());
    } else {
      console.log(line.trimEnd());
    }
    try {
      fs.appendFileSync(this.logPath, line, 'utf-8');
    } catch {
      // non-fatal
    }
  }

  public info(source: string, message: string): void {
    this.write('INFO', source, message);
  }

  public warn(source: string, message: string): void {
    this.write('WARN', source, message);
  }

  public error(source: string, message: string): void {
    this.write('ERROR', source, message);
  }
}

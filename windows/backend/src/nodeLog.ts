/**
 * Ring-buffer node log mirroring NodeLog.kt.
 * Forwards entries to AgyConsoleHandler via an optional registered sink to avoid circular init issues.
 */
const MAX_LINES = 2000;

export type LogListener = () => void;
export type ConsoleSink = (entry: string) => void;

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

function formatTime(d: Date): string {
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

export class NodeLogBuffer {
  private readonly lines: string[] = [];
  private readonly listeners = new Set<LogListener>();
  private sink: ConsoleSink | null = null;

  setConsoleSink(sink: ConsoleSink | null): void {
    this.sink = sink;
  }

  add(msg: string): void {
    const entry = `[${formatTime(new Date())}] ${msg}`;
    if (this.lines.length >= MAX_LINES) this.lines.shift();
    this.lines.push(entry);
    this.sink?.(entry);
    for (const l of this.listeners) {
      try {
        l();
      } catch {
        /* ignore listener errors */
      }
    }
  }

  dump(): string {
    return this.lines.join("\n");
  }

  clear(): void {
    this.lines.length = 0;
  }

  subscribe(listener: LogListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  unsubscribe(listener: LogListener): void {
    this.listeners.delete(listener);
  }
}

export const NodeLog = new NodeLogBuffer();

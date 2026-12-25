import { spawn, ChildProcess } from "child_process";

/**
 * ConPTY / PTY wrapper using optional `node-pty` native addon, with a safe
 * `child_process.spawn` pipe fallback when `node-pty` is unavailable (e.g. Linux CI without rebuild).
 * Mirrors PtyProcess.kt.
 */
export interface IPtyLike {
  readonly pid: number;
  readonly isAlive: boolean;
  readonly usingNodePty: boolean;
  write(data: string): void;
  resize(cols: number, rows: number): void;
  onData(cb: (chunk: string) => void): { dispose(): void };
  onExit(cb: (ev: { exitCode: number }) => void): { dispose(): void };
  destroy(): void;
}

export interface PtySpawnOptions {
  cols?: number;
  rows?: number;
  cwd?: string;
  env?: Record<string, string | undefined>;
}

interface NodePtyModule {
  spawn(
    file: string,
    args: string[],
    opts: {
      name?: string;
      cols?: number;
      rows?: number;
      cwd?: string;
      env?: Record<string, string>;
    },
  ): {
    pid: number;
    write(data: string): void;
    resize(cols: number, rows: number): void;
    kill(signal?: string): void;
    onData(cb: (data: string) => void): { dispose(): void };
    onExit(cb: (ev: { exitCode: number; signal?: number }) => void): { dispose(): void };
  };
}

let cachedNodePty: NodePtyModule | null | undefined;

export function loadNodePty(): NodePtyModule | null {
  if (cachedNodePty !== undefined) return cachedNodePty;
  try {
    // Dynamic require so builds succeed even when optional native addon is absent.
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const mod = require("node-pty") as NodePtyModule;
    cachedNodePty = typeof mod?.spawn === "function" ? mod : null;
  } catch {
    cachedNodePty = null;
  }
  return cachedNodePty;
}

function toStringEnv(env?: Record<string, string | undefined>): Record<string, string> {
  const out: Record<string, string> = {};
  const src = env ?? process.env;
  for (const [k, v] of Object.entries(src)) {
    if (v !== undefined) out[k] = v;
  }
  return out;
}

export class PtyProcess implements IPtyLike {
  private alive = true;
  private readonly dataCbs = new Set<(chunk: string) => void>();
  private readonly exitCbs = new Set<(ev: { exitCode: number }) => void>();

  private constructor(
    readonly pid: number,
    readonly usingNodePty: boolean,
    private readonly impl: {
      write(data: string): void;
      resize(cols: number, rows: number): void;
      kill(): void;
    },
  ) {}

  get isAlive(): boolean {
    return this.alive;
  }

  write(data: string): void {
    if (!this.alive) return;
    try {
      this.impl.write(data);
    } catch {
      /* ignore write after close */
    }
  }

  resize(cols: number, rows: number): void {
    if (!this.alive) return;
    try {
      this.impl.resize(Math.max(10, cols), Math.max(4, rows));
    } catch {
      /* ignore */
    }
  }

  onData(cb: (chunk: string) => void): { dispose(): void } {
    this.dataCbs.add(cb);
    return { dispose: () => this.dataCbs.delete(cb) };
  }

  onExit(cb: (ev: { exitCode: number }) => void): { dispose(): void } {
    this.exitCbs.add(cb);
    return { dispose: () => this.exitCbs.delete(cb) };
  }

  destroy(): void {
    if (!this.alive) return;
    this.alive = false;
    try {
      this.impl.kill();
    } catch {
      /* ignore */
    }
  }

  private emitData(chunk: string): void {
    for (const cb of this.dataCbs) {
      try {
        cb(chunk);
      } catch {
        /* ignore */
      }
    }
  }

  private emitExit(exitCode: number): void {
    if (!this.alive && this.exitCbs.size === 0) return;
    this.alive = false;
    for (const cb of this.exitCbs) {
      try {
        cb({ exitCode });
      } catch {
        /* ignore */
      }
    }
    this.exitCbs.clear();
  }

  static spawn(file: string, args: string[] = [], opts: PtySpawnOptions = {}): PtyProcess {
    const cols = opts.cols ?? 120;
    const rows = opts.rows ?? 36;
    const env = toStringEnv(opts.env);

    const npty = loadNodePty();
    if (npty) {
      try {
        const p = npty.spawn(file, args, {
          name: "xterm-256color",
          cols,
          rows,
          cwd: opts.cwd,
          env,
        });
        const inst = new PtyProcess(p.pid, true, {
          write: (d) => p.write(d),
          resize: (c, r) => p.resize(c, r),
          kill: () => p.kill(),
        });
        p.onData((chunk) => inst.emitData(chunk));
        p.onExit((ev) => inst.emitExit(ev.exitCode ?? 0));
        return inst;
      } catch {
        /* fall through to pipe fallback */
      }
    }

    const child: ChildProcess = spawn(file, args, {
      cwd: opts.cwd,
      env,
      windowsHide: true,
      stdio: ["pipe", "pipe", "pipe"],
    });
    const inst = new PtyProcess(child.pid ?? -1, false, {
      write: (d) => {
        if (child.stdin && !child.stdin.destroyed) child.stdin.write(d);
      },
      resize: () => {
        /* no-op on pipe fallback */
      },
      kill: () => {
        try {
          if (process.platform === "win32" && child.pid) {
            spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], {
              windowsHide: true,
              stdio: "ignore",
            });
          }
          child.kill("SIGKILL");
        } catch {
          /* ignore */
        }
      },
    });
    child.stdout?.on("data", (d: Buffer | string) => inst.emitData(d.toString()));
    child.stderr?.on("data", (d: Buffer | string) => inst.emitData(d.toString()));
    child.on("error", (err) => {
      inst.emitData(`\r\n[pty error] ${err.message}\r\n`);
      inst.emitExit(1);
    });
    child.on("close", (code) => inst.emitExit(code ?? 0));
    return inst;
  }
}

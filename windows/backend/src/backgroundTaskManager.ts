import { spawn as nodeSpawn, ChildProcess, SpawnOptions } from "child_process";
import { randomUUID } from "crypto";

export type TaskStatus = "running" | "done" | "failed" | "cancelled";
export type SpawnFn = (cmd: string, args: string[], opts: SpawnOptions) => ChildProcess;
export type TaskCompletedCb = (title: string, status: string, summary: string) => void;

export interface TaskJson {
  taskId: string;
  title: string;
  kind: "shell" | "worker";
  status: TaskStatus;
  startedAtMs: number;
  completedAtMs?: number;
  exitCode?: number;
  output?: string;
}

const MAX_BUF = 16_000;

export class TaskEntry {
  completedAtMs = 0;
  status: TaskStatus = "running";
  exitCode = -1;
  process: ChildProcess | null = null;
  cancel: (() => void) | null = null;
  private outputBuf = "";

  constructor(
    readonly id: string,
    readonly title: string,
    readonly kind: "shell" | "worker",
    readonly startedAtMs: number,
  ) {}

  appendOutput(chunk: string): void {
    this.outputBuf += chunk;
    if (this.outputBuf.length > MAX_BUF) this.outputBuf = this.outputBuf.slice(this.outputBuf.length - MAX_BUF);
  }

  snapshotOutput(tailChars = 4000): string {
    return this.outputBuf.length <= tailChars ? this.outputBuf : this.outputBuf.slice(-tailChars);
  }

  toJson(includeOutput = true): TaskJson {
    const o: TaskJson = {
      taskId: this.id,
      title: this.title,
      kind: this.kind,
      status: this.status,
      startedAtMs: this.startedAtMs,
    };
    if (this.completedAtMs > 0) o.completedAtMs = this.completedAtMs;
    if (this.exitCode >= 0) o.exitCode = this.exitCode;
    if (includeOutput) o.output = this.snapshotOutput();
    return o;
  }
}

export interface BackgroundTaskManagerOptions {
  workspaceDir: string;
  onTaskCompleted?: TaskCompletedCb;
  spawn?: SpawnFn;
  /** Shell executable; default powershell.exe (Windows) */
  shell?: string;
  shellArgs?: (command: string) => string[];
  now?: () => number;
}

/**
 * Manages asynchronous child-process and background worker tasks so the agent
 * can delegate long-running work without blocking the primary conversational flow.
 */
export class BackgroundTaskManager {
  private readonly tasks = new Map<string, TaskEntry>();
  private readonly spawnFn: SpawnFn;
  private readonly now: () => number;

  constructor(private readonly opts: BackgroundTaskManagerOptions) {
    this.spawnFn = opts.spawn ?? (nodeSpawn as unknown as SpawnFn);
    this.now = opts.now ?? Date.now;
  }

  private newId(): string {
    return "task-" + randomUUID().slice(0, 8);
  }

  spawnShellTask(title: string, command: string) {
    const id = this.newId();
    const cleanTitle = title.trim() || command.trim().slice(0, 40) || "Background command";
    const entry = new TaskEntry(id, cleanTitle, "shell", this.now());
    this.tasks.set(id, entry);
    const cb = this.opts.onTaskCompleted;

    const fail = (e: unknown) => {
      if (entry.status === "running") {
        entry.status = "failed";
        entry.appendOutput("\nError: " + (e instanceof Error ? e.message : String(e)));
      }
      entry.completedAtMs = this.now();
      cb?.(cleanTitle, entry.status, e instanceof Error ? e.message : String(e) || "error");
    };

    try {
      const shell = this.opts.shell ?? "powershell.exe";
      const args = this.opts.shellArgs
        ? this.opts.shellArgs(command)
        : ["-NoProfile", "-NonInteractive", "-Command", command];
      const proc = this.spawnFn(shell, args, {
        cwd: this.opts.workspaceDir,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
      });
      entry.process = proc;
      proc.stdout?.on("data", (d: Buffer | string) => entry.appendOutput(d.toString()));
      proc.stderr?.on("data", (d: Buffer | string) => entry.appendOutput(d.toString()));
      let finished = false;
      proc.on("error", (e) => {
        if (finished) return;
        finished = true;
        fail(e);
      });
      proc.on("close", (code) => {
        if (finished) return;
        finished = true;
        const c = code ?? 1;
        entry.exitCode = c < 0 ? 1 : c;
        entry.completedAtMs = this.now();
        if (entry.status === "running") entry.status = c === 0 ? "done" : "failed";
        cb?.(cleanTitle, entry.status, entry.snapshotOutput(300));
      });
    } catch (e) {
      fail(e);
    }
    return { ok: true, taskId: id, title: cleanTitle, kind: "shell" as const, status: "running" as const };
  }

  spawnWorkerTask(title: string, work: () => string | Promise<string>) {
    const id = this.newId();
    const cleanTitle = title.trim() || "Background worker";
    const entry = new TaskEntry(id, cleanTitle, "worker", this.now());
    this.tasks.set(id, entry);
    const cb = this.opts.onTaskCompleted;
    Promise.resolve()
      .then(work)
      .then((result) => {
        entry.appendOutput(result);
        entry.exitCode = 0;
        entry.completedAtMs = this.now();
        if (entry.status === "running") entry.status = "done";
        cb?.(cleanTitle, entry.status, result.slice(0, 300));
      })
      .catch((e) => {
        const msg = e instanceof Error ? e.message : String(e);
        if (entry.status === "running") {
          entry.status = "failed";
          entry.appendOutput("Error: " + msg);
        }
        entry.completedAtMs = this.now();
        cb?.(cleanTitle, entry.status, msg || "error");
      });
    return { ok: true, taskId: id, title: cleanTitle, kind: "worker" as const, status: "running" as const };
  }

  getTask(taskId: string): TaskJson | null {
    return this.tasks.get(taskId.trim())?.toJson(true) ?? null;
  }

  listTasks(): TaskJson[] {
    return [...this.tasks.values()]
      .sort((a, b) => b.startedAtMs - a.startedAtMs)
      .slice(0, 25)
      .map((t) => t.toJson(false));
  }

  cancelTask(taskId: string): { ok: boolean; taskId?: string; status?: string; error?: string } {
    const entry = this.tasks.get(taskId.trim());
    if (!entry) return { ok: false, error: `Task not found: ${taskId}` };
    entry.status = "cancelled";
    entry.completedAtMs = this.now();
    try {
      const p = entry.process;
      if (p && p.pid && process.platform === "win32") {
        // kill whole tree on Windows
        this.spawnFn("taskkill", ["/pid", String(p.pid), "/T", "/F"], { windowsHide: true, stdio: "ignore" });
      }
      p?.kill("SIGKILL");
    } catch {
      /* ignore */
    }
    return { ok: true, taskId: entry.id, status: "cancelled" };
  }

  activeSummary(): [number, string] {
    const running = [...this.tasks.values()]
      .filter((t) => t.status === "running")
      .sort((a, b) => b.startedAtMs - a.startedAtMs);
    return [running.length, running[0]?.title ?? ""];
  }
}

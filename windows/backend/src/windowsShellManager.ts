import * as os from "os";
import * as fs from "fs";
import { spawn } from "child_process";
import { randomUUID } from "crypto";
import { PtyProcess, IPtyLike } from "./ptyProcess";
import type { ExecOptions, ExecResult, ShellSession, WindowsShell } from "./ports/windowsShell";

/**
 * Direct Windows PowerShell / cmd execution & interactive ConPTY session manager.
 * Replaces ShizukuShellManager.kt + ShizukuRawShellUserService.kt + ProotTerminalEmulator.kt.
 * Keeps `/shizuku/*` and `/adb/*` JSON shapes compatible so existing tools/UI work unchanged.
 */
interface ManagedSession extends ShellSession {
  readonly id: string;
  readonly shell: string;
  readonly cwd: string;
  readonly createdAtMs: number;
  readonly pty: IPtyLike;
  seq: number;
  chunks: Array<{ seq: number; text: string }>;
  closed: boolean;
  exitCode: number | null;
  waiters: Array<() => void>;
}

const MAX_SESSION_CHUNKS = 400;

export function detectDefaultPowerShell(): string {
  if (process.platform === "win32") {
    return "powershell.exe";
  }
  if (fs.existsSync("/usr/bin/pwsh")) return "/usr/bin/pwsh";
  if (fs.existsSync("/bin/sh")) return "/bin/sh";
  return "sh";
}

export function normalizeAdbInvocation(rawInput: string): [string | null, string | null] {
  const trimmed = (rawInput ?? "").trim();
  if (!trimmed) return [null, null];

  // Not starting with "adb " -> pass straight through
  if (!/^adb(?:\s+|$)/i.test(trimmed)) {
    return [trimmed, null];
  }

  // Strip "adb" and optional flags like -d, -e, -s <serial>
  let rest = trimmed.replace(/^adb\s+/i, "").trim();
  while (rest) {
    const flagSerial = /^-(?:s|t|P|H)\s+\S+\s*/i.exec(rest);
    if (flagSerial) {
      rest = rest.slice(flagSerial[0].length).trim();
      continue;
    }
    const flagSimple = /^-[de]\s+/i.exec(rest);
    if (flagSimple) {
      rest = rest.slice(flagSimple[0].length).trim();
      continue;
    }
    break;
  }

  if (/^devices(?:\s+.*)?$/i.test(rest)) {
    return [null, "List of devices attached\nshizuku-local\tdevice product:windows model:Atmosphere_Host transport_id:1\n"];
  }
  if (/^shell\s+/i.test(rest)) {
    return [rest.replace(/^shell\s+/i, "").trim(), null];
  }
  if (/^shell$/i.test(rest)) {
    return ["", null];
  }
  if (/^logcat$/i.test(rest)) {
    return ["logcat -d -t 200", null];
  }
  if (/^version$/i.test(rest)) {
    return [null, "Android Debug Bridge compatible (Atmosphere Windows Shell)\n"];
  }
  return [rest, null];
}

export class WindowsShellManager implements WindowsShell {
  private readonly sessions = new Map<string, ManagedSession>();
  readonly defaultCwd: string;

  constructor(defaultCwd?: string) {
    this.defaultCwd = defaultCwd ?? process.cwd();
  }

  private isWindowsPowerShell(exe: string): boolean {
    const low = exe.toLowerCase();
    return low.includes("powershell") || low.includes("pwsh");
  }

  private runWithShell(file: string, args: string[], opts: ExecOptions = {}): Promise<ExecResult> {
    const timeoutMs = Math.max(50, opts.timeoutMs ?? 30_000);
    const cwd = opts.cwd && fs.existsSync(opts.cwd) ? opts.cwd : this.defaultCwd;
    const env = { ...process.env, ...(opts.env ?? {}) };

    return new Promise((resolve) => {
      let stdout = "";
      let stderr = "";
      let timedOut = false;
      let done = false;

      const finish = (exitCode: number) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve({ exitCode, stdout, stderr, ...(timedOut ? { timedOut: true } : {}) });
      };

      let child;
      try {
        child = spawn(file, args, {
          cwd,
          env,
          windowsHide: true,
          stdio: ["pipe", "pipe", "pipe"],
        });
      } catch (e) {
        stderr = e instanceof Error ? e.message : String(e);
        finish(1);
        return;
      }

      const timer = setTimeout(() => {
        timedOut = true;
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
        finish(-1);
      }, timeoutMs);

      child.stdout?.on("data", (d: Buffer | string) => {
        stdout += d.toString();
      });
      child.stderr?.on("data", (d: Buffer | string) => {
        stderr += d.toString();
      });
      child.on("error", (err) => {
        stderr += err.message;
        finish(1);
      });
      child.on("close", (code) => {
        finish(timedOut ? -1 : (code ?? 0));
      });

      if (child.stdin) {
        if (opts.stdin !== undefined) {
          child.stdin.write(opts.stdin);
        }
        child.stdin.end();
      }
    });
  }

  exec(command: string, opts: ExecOptions = {}): Promise<ExecResult> {
    if (process.platform === "win32") {
      return this.powershell(command, opts);
    }
    return this.runWithShell("/bin/sh", ["-c", command], opts);
  }

  powershell(script: string, opts: ExecOptions = {}): Promise<ExecResult> {
    const exe = detectDefaultPowerShell();
    if (this.isWindowsPowerShell(exe)) {
      return this.runWithShell(exe, ["-NoProfile", "-NonInteractive", "-Command", script], opts);
    }
    return this.runWithShell(exe, ["-c", script], opts);
  }

  cmd(command: string, opts: ExecOptions = {}): Promise<ExecResult> {
    if (process.platform === "win32") {
      return this.runWithShell("cmd.exe", ["/d", "/s", "/c", command], opts);
    }
    return this.runWithShell("/bin/sh", ["-c", command], opts);
  }

  spawn(file: string, args: string[], opts: ExecOptions = {}): Promise<ExecResult> {
    return this.runWithShell(file, args, opts);
  }

  async openSession(opts: ExecOptions & { shell?: "powershell" | "cmd"; initCommand?: string } = {}): Promise<ShellSession> {
    const id = `shz_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
    const cwd = opts.cwd && fs.existsSync(opts.cwd) ? opts.cwd : this.defaultCwd;
    const isWin = process.platform === "win32";
    const wantShell = opts.shell ?? "powershell";
    const exe = isWin
      ? wantShell === "cmd"
        ? "cmd.exe"
        : "powershell.exe"
      : detectDefaultPowerShell();
    const args =
      isWin && wantShell === "powershell"
        ? ["-NoLogo", "-NoProfile"]
        : isWin
          ? []
          : [];

    const pty = PtyProcess.spawn(exe, args, {
      cwd,
      env: { ...process.env, ...(opts.env ?? {}) },
      cols: 120,
      rows: 36,
    });

    const session: ManagedSession = {
      id,
      shell: exe,
      cwd,
      createdAtMs: Date.now(),
      pty,
      seq: 0,
      chunks: [],
      closed: false,
      exitCode: null,
      waiters: [],
      write(data: string) {
        pty.write(data);
      },
      read(): string {
        return session.chunks.map((c) => c.text).join("");
      },
      close() {
        if (session.closed) return;
        session.closed = true;
        pty.destroy();
        for (const w of session.waiters.splice(0)) w();
      },
    };

    const notify = () => {
      for (const w of session.waiters.splice(0)) w();
    };

    pty.onData((text) => {
      session.seq++;
      session.chunks.push({ seq: session.seq, text });
      if (session.chunks.length > MAX_SESSION_CHUNKS) {
        session.chunks.shift();
      }
      notify();
    });
    pty.onExit(({ exitCode }) => {
      session.closed = true;
      session.exitCode = exitCode;
      notify();
    });

    this.sessions.set(id, session);

    if (opts.initCommand && opts.initCommand.trim()) {
      const nl = isWin ? "\r\n" : "\n";
      pty.write(opts.initCommand.trim() + nl);
    }

    return session;
  }

  getSession(id: string): ShellSession | undefined {
    return this.sessions.get(id);
  }

  private getManaged(id: string): ManagedSession | undefined {
    return this.sessions.get((id ?? "").trim());
  }

  private waitForOutput(session: ManagedSession, since: number, waitMs: number): Promise<void> {
    if (session.seq > since || session.closed || waitMs <= 0) return Promise.resolve();
    return new Promise((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(done, Math.min(waitMs, 15_000));
      session.waiters.push(done);
    });
  }

  // ---- Shizuku-compatible JSON API ----

  getStatusJson(): Record<string, unknown> {
    const exe = detectDefaultPowerShell();
    return {
      ok: true,
      available: true,
      binderAlive: true,
      permissionGranted: true,
      uid: process.platform === "win32" ? 0 : (process.getuid?.() ?? 1000),
      privilege: process.platform === "win32" ? "windows-shell" : "posix-shell",
      shell: exe,
      platform: os.platform(),
      activeSessions: [...this.sessions.values()].filter((s) => !s.closed).length,
    };
  }

  async execRaw(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    const rawCmd = String(body.command ?? body.cmd ?? "").trim();
    if (!rawCmd) {
      return { ok: false, error: "Missing command", exitCode: -1, stdout: "", stderr: "Missing command" };
    }
    const [normalized, synthetic] = normalizeAdbInvocation(rawCmd);
    if (synthetic !== null) {
      return { ok: true, exitCode: 0, stdout: synthetic, stderr: "", command: rawCmd };
    }
    const cmd = normalized ?? rawCmd;
    const cwd = typeof body.cwd === "string" && body.cwd.trim() ? body.cwd.trim() : undefined;
    const timeoutMs = Number(body.timeoutMs ?? body.timeout_ms ?? 30_000) || 30_000;
    const stdin = typeof body.stdin === "string" ? body.stdin : undefined;
    const envObj =
      body.env && typeof body.env === "object" && !Array.isArray(body.env)
        ? (body.env as Record<string, string>)
        : undefined;
    const wantShell = String(body.shell ?? "").toLowerCase();

    const res =
      wantShell === "cmd"
        ? await this.cmd(cmd, { cwd, timeoutMs, stdin, env: envObj })
        : wantShell === "powershell"
          ? await this.powershell(cmd, { cwd, timeoutMs, stdin, env: envObj })
          : await this.exec(cmd, { cwd, timeoutMs, stdin, env: envObj });

    return {
      ok: res.exitCode === 0 && !res.timedOut,
      exitCode: res.exitCode,
      stdout: res.stdout,
      stderr: res.stderr,
      ...(res.timedOut ? { timedOut: true } : {}),
    };
  }

  async openSessionJson(body: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    const cwd = typeof body.cwd === "string" && body.cwd.trim() ? body.cwd.trim() : undefined;
    const shell =
      String(body.shell ?? "").toLowerCase() === "cmd" ? ("cmd" as const) : ("powershell" as const);
    const initCommand = typeof body.initCommand === "string" ? body.initCommand : undefined;
    const s = (await this.openSession({ cwd, shell, initCommand })) as ManagedSession;
    return {
      ok: true,
      sessionId: s.id,
      shell: s.shell,
      cwd: s.cwd,
      createdAtMs: s.createdAtMs,
    };
  }

  listSessionsJson(): Record<string, unknown> {
    const sessions = [...this.sessions.values()].map((s) => ({
      sessionId: s.id,
      shell: s.shell,
      cwd: s.cwd,
      createdAtMs: s.createdAtMs,
      alive: !s.closed,
      nextSeq: s.seq,
      ...(s.exitCode !== null ? { exitCode: s.exitCode } : {}),
    }));
    return { ok: true, sessions };
  }

  async writeSessionJson(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    const sid = String(body.sessionId ?? body.id ?? "").trim();
    const s = this.getManaged(sid);
    if (!s) return { ok: false, error: `Session not found: ${sid}` };
    const since = Number(body.since ?? s.seq) || 0;
    const waitMs = Number(body.waitMs ?? 0) || 0;
    const raw =
      typeof body.input === "string"
        ? body.input
        : typeof body.command === "string"
          ? body.command + (process.platform === "win32" ? "\r\n" : "\n")
          : "";
    if (raw) s.write(raw);
    if (waitMs > 0) {
      await this.waitForOutput(s, since, waitMs);
      // Small settle window to collect multi-chunk output
      if (!s.closed && s.seq > since) {
        await new Promise((r) => setTimeout(r, 80));
      }
    }
    const output = s.chunks
      .filter((c) => c.seq > since)
      .map((c) => c.text)
      .join("");
    return {
      ok: true,
      sessionId: s.id,
      output,
      nextSeq: s.seq,
      alive: !s.closed,
      ...(s.exitCode !== null ? { exitCode: s.exitCode } : {}),
    };
  }

  async pollSessionJson(body: Record<string, unknown>): Promise<Record<string, unknown>> {
    const sid = String(body.sessionId ?? body.id ?? "").trim();
    const s = this.getManaged(sid);
    if (!s) return { ok: false, error: `Session not found: ${sid}` };
    const since = Number(body.since ?? 0) || 0;
    const waitMs = Number(body.waitMs ?? 0) || 0;
    if (waitMs > 0 && s.seq <= since && !s.closed) {
      await this.waitForOutput(s, since, waitMs);
      if (!s.closed && s.seq > since) {
        await new Promise((r) => setTimeout(r, 50));
      }
    }
    const output = s.chunks
      .filter((c) => c.seq > since)
      .map((c) => c.text)
      .join("");
    return {
      ok: true,
      sessionId: s.id,
      output,
      nextSeq: s.seq,
      alive: !s.closed,
      ...(s.exitCode !== null ? { exitCode: s.exitCode } : {}),
    };
  }

  closeSessionJson(sessionId: string): Record<string, unknown> {
    const s = this.getManaged(sessionId);
    if (!s) return { ok: false, error: `Session not found: ${sessionId}` };
    s.close();
    this.sessions.delete(s.id);
    return { ok: true, sessionId: s.id, closed: true };
  }

  closeAll(): void {
    for (const s of this.sessions.values()) {
      s.close();
    }
    this.sessions.clear();
  }
}

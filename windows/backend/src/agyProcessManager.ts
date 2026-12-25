import { spawn, ChildProcess } from "child_process";
import * as fs from "fs";
import * as path from "path";
import { NodeLog } from "./nodeLog";
import { PtyProcess } from "./ptyProcess";
import { PythonRuntimeManager } from "./pythonRuntimeManager";
import { WindowsShellManager } from "./windowsShellManager";
import { BackgroundTaskManager } from "./backgroundTaskManager";
import { AgentMemoryStore } from "./agentMemoryStore";

/**
 * Manages the warm Windows `agy` / `agy.exe` CLI process with `--input-format stream-json`
 * and `--output-format stream-json`, plus direct CLI commands and interactive OAuth flow.
 * Port of AgyProcessManager.kt.
 */
export interface AgyTurnEvent {
  type: string;
  conversationId?: string;
  conversation_id?: string;
  status?: string;
  delta?: string;
  text?: string;
  reply?: string;
  tool?: Record<string, unknown>;
  phase?: Record<string, unknown>;
  steps?: Record<string, unknown>[];
  error?: string;
  [key: string]: unknown;
}

export interface AgyProcessManagerOptions {
  baseDir: string;
  workspaceDir: string;
  bridgePort?: number;
  getToken?: () => string;
  binaryPath?: string;
  skipPermissions?: () => boolean;
}

export class AgyProcessManager {
  readonly baseDir: string;
  readonly homeDir: string;
  readonly tmpDir: string;
  readonly binDir: string;
  readonly workspaceDir: string;
  readonly mcpDir: string;
  readonly bridgePort: number;
  readonly pythonRuntime: PythonRuntimeManager;
  readonly shell: WindowsShellManager;
  readonly backgroundTasks: BackgroundTaskManager;
  readonly memoryStore: AgentMemoryStore;

  private readonly getToken: () => string;
  private readonly skipPermissions: () => boolean;
  private readonly explicitBinary?: string;

  private proc: ChildProcess | null = null;
  private activeModel: string | null = null;
  private cachedModels: Array<{ id: string; label: string }> | null = null;
  private recentStderr: string[] = [];
  private stdoutBuf = "";
  private lineListeners = new Set<(line: string) => void>();
  private authPty: PtyProcess | null = null;

  conversationId: string | null = null;
  isBusy = false;

  constructor(opts: AgyProcessManagerOptions) {
    this.baseDir = opts.baseDir;
    this.workspaceDir = opts.workspaceDir;
    this.homeDir = path.join(opts.baseDir, "home");
    this.tmpDir = path.join(opts.baseDir, "tmp");
    this.binDir = path.join(opts.baseDir, "bin");
    this.mcpDir = path.join(opts.workspaceDir, "tools", "mcp");
    this.bridgePort = opts.bridgePort ?? 8766;
    this.getToken = opts.getToken ?? (() => "");
    this.skipPermissions = opts.skipPermissions ?? (() => false);
    this.explicitBinary = opts.binaryPath;

    fs.mkdirSync(this.homeDir, { recursive: true });
    fs.mkdirSync(this.tmpDir, { recursive: true });
    fs.mkdirSync(this.binDir, { recursive: true });
    fs.mkdirSync(this.workspaceDir, { recursive: true });
    fs.mkdirSync(this.mcpDir, { recursive: true });

    this.pythonRuntime = new PythonRuntimeManager(opts.baseDir);
    this.pythonRuntime.ensureDirs();
    this.shell = new WindowsShellManager(this.workspaceDir);
    this.memoryStore = new AgentMemoryStore(this.workspaceDir);
    this.backgroundTasks = new BackgroundTaskManager({
      workspaceDir: this.workspaceDir,
      shell: process.platform === "win32" ? "powershell.exe" : "/bin/sh",
      shellArgs:
        process.platform === "win32"
          ? (cmd) => ["-NoProfile", "-NonInteractive", "-Command", cmd]
          : (cmd) => ["-c", cmd],
    });
  }

  resolveBinary(): string {
    if (this.explicitBinary) return this.explicitBinary;
    if (process.platform === "win32") {
      const localExe = path.join(this.binDir, "agy.exe");
      if (fs.existsSync(localExe)) return localExe;
      return "agy.exe";
    }
    const localBin = path.join(this.binDir, "agy");
    if (fs.existsSync(localBin)) return localBin;
    return "agy";
  }

  isWarm(): boolean {
    return this.proc !== null && this.proc.exitCode === null && !this.proc.killed;
  }

  private buildEnv(): Record<string, string> {
    const env: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (v !== undefined) env[k] = v;
    }
    env.HOME = this.homeDir;
    env.USERPROFILE = env.USERPROFILE || this.homeDir;
    env.XDG_CONFIG_HOME = path.join(this.homeDir, ".config");
    env.XDG_CACHE_HOME = path.join(this.homeDir, ".cache");
    env.TMPDIR = this.tmpDir;
    env.TERM = "dumb";
    env.PAGER = "cat";
    env.AGY_BIN = this.resolveBinary();
    env.AGY_WORKSPACE = this.workspaceDir;
    env.AGY_BRIDGE_URL = `http://127.0.0.1:${this.bridgePort}`;
    env.AGY_BRIDGE_TOKEN = this.getToken();
    this.pythonRuntime.applyEnv(env);
    return env;
  }

  private recordStderr(line: string): void {
    const clean = line.trim();
    if (!clean || clean.includes("logging before google.Init")) return;
    if (this.recentStderr.length >= 12) this.recentStderr.shift();
    this.recentStderr.push(clean);
  }

  recentStderrSummary(): string {
    return this.recentStderr.join("\n").trim();
  }

  closeProcess(preserveConversation = false): void {
    const p = this.proc;
    this.proc = null;
    this.activeModel = null;
    this.stdoutBuf = "";
    if (!preserveConversation) {
      this.conversationId = null;
    }
    if (p) {
      try {
        if (process.platform === "win32" && p.pid) {
          spawn("taskkill", ["/pid", String(p.pid), "/T", "/F"], {
            windowsHide: true,
            stdio: "ignore",
          });
        }
        p.kill("SIGTERM");
        setTimeout(() => {
          try {
            if (p.exitCode === null) p.kill("SIGKILL");
          } catch {
            /* ignore */
          }
        }, 500).unref?.();
      } catch {
        /* ignore */
      }
    }
  }

  private async spawnAgy(targetModel: string | null, resumeCid: string | null): Promise<boolean> {
    const bin = this.resolveBinary();
    this.recentStderr = [];
    const args = ["--input-format", "stream-json", "--output-format", "stream-json"];
    if (this.skipPermissions()) {
      args.push("--dangerously-skip-permissions");
    } else {
      args.push("--mode", "accept-edits");
    }
    if (targetModel) args.push("--model", targetModel);
    if (resumeCid) args.push("--conversation", resumeCid);

    NodeLog.add(
      `Spawning ${bin} (model=${targetModel ?? "default"}${resumeCid ? `, resume=${resumeCid.slice(0, 8)}` : ""})`,
    );

    let child: ChildProcess;
    try {
      child = spawn(bin, args, {
        cwd: this.workspaceDir,
        env: this.buildEnv(),
        windowsHide: true,
        stdio: ["pipe", "pipe", "pipe"],
      });
    } catch (e) {
      this.recordStderr(e instanceof Error ? e.message : String(e));
      return false;
    }

    this.proc = child;
    this.activeModel = targetModel;
    this.stdoutBuf = "";

    child.stdout?.on("data", (d: Buffer | string) => {
      this.stdoutBuf += d.toString();
      const lines = this.stdoutBuf.split(/\r?\n/);
      this.stdoutBuf = lines.pop() ?? "";
      for (const ln of lines) {
        if (!ln.trim()) continue;
        for (const cb of this.lineListeners) cb(ln);
      }
    });
    child.stderr?.on("data", (d: Buffer | string) => {
      for (const ln of d.toString().split(/\r?\n/)) {
        if (ln.trim()) {
          NodeLog.add(`[agy] ${ln.trim()}`);
          this.recordStderr(ln);
        }
      }
    });
    child.on("close", () => {
      if (this.proc === child) {
        this.proc = null;
        this.activeModel = null;
      }
    });

    return await new Promise<boolean>((resolve) => {
      let settled = false;
      const done = (ok: boolean) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.lineListeners.delete(onFirstLine);
        resolve(ok);
      };
      const onFirstLine = (line: string) => {
        const trimmed = line.trim();
        if (trimmed.startsWith("{")) {
          try {
            const obj = JSON.parse(trimmed);
            if (typeof obj.conversation_id === "string" && obj.conversation_id) {
              this.conversationId = obj.conversation_id;
            }
          } catch {
            /* ignore */
          }
        }
        done(child.exitCode === null);
      };
      const timer = setTimeout(() => done(child.exitCode === null), 20_000);
      this.lineListeners.add(onFirstLine);
      child.once("error", (err) => {
        this.recordStderr(err.message);
        done(false);
      });
      child.once("close", () => done(false));
    });
  }

  private async ensureProcess(
    requestedModel?: string | null,
    requestedConversationId?: string | null,
  ): Promise<ChildProcess> {
    const target =
      requestedModel && requestedModel.trim() && requestedModel.toLowerCase() !== "default"
        ? requestedModel.trim()
        : null;
    const wantCid = requestedConversationId?.trim() || null;
    if (
      this.isWarm() &&
      this.activeModel === target &&
      (!wantCid || wantCid === this.conversationId)
    ) {
      return this.proc!;
    }
    const resumeId = wantCid ?? this.conversationId;
    this.closeProcess(true);
    if (resumeId) {
      if (await this.spawnAgy(target, resumeId)) return this.proc!;
      NodeLog.add(`[agy] Could not resume conversation ${resumeId.slice(0, 8)}; starting fresh session`);
      this.closeProcess(false);
    }
    if (await this.spawnAgy(target, null)) return this.proc!;
    const detail = this.recentStderrSummary();
    this.closeProcess(false);
    throw new Error(
      detail
        ? `agy failed to start: ${detail}`
        : "agy failed to start (verify agy.exe is installed and signed in)",
    );
  }

  async runTurn(opts: {
    prompt: string;
    model?: string | null;
    conversationId?: string | null;
    onEvent: (ev: AgyTurnEvent) => void;
    timeoutMs?: number;
  }): Promise<{ reply: string; conversationId: string | null; tools: Record<string, unknown>[] }> {
    this.isBusy = true;
    let reply = "";
    const tools: Record<string, unknown>[] = [];
    const timeoutMs = opts.timeoutMs ?? 120_000;

    try {
      const child = await this.ensureProcess(opts.model, opts.conversationId);
      const payload = JSON.stringify({
        type: "user",
        message: { role: "user", content: opts.prompt },
      });

      await new Promise<void>((resolve, reject) => {
        let settled = false;
        const finish = (err?: Error) => {
          if (settled) return;
          settled = true;
          clearTimeout(stallTimer);
          this.lineListeners.delete(onLine);
          if (err) reject(err);
          else resolve();
        };
        let stallTimer = setTimeout(() => finish(new Error("agy turn timed out")), timeoutMs);
        const resetStall = () => {
          clearTimeout(stallTimer);
          stallTimer = setTimeout(() => finish(new Error("agy turn stalled")), timeoutMs);
        };

        const onLine = (line: string) => {
          resetStall();
          const trimmed = line.trim();
          if (!trimmed.startsWith("{")) return;
          let ev: Record<string, unknown>;
          try {
            ev = JSON.parse(trimmed);
          } catch {
            return;
          }
          if (typeof ev.conversation_id === "string" && ev.conversation_id) {
            this.conversationId = ev.conversation_id;
          }
          const evType = String(ev.type ?? "");
          if (evType === "result") {
            const rText = typeof ev.result === "string" ? ev.result : "";
            if (rText && !reply) reply = rText;
            opts.onEvent({ type: "done", reply, conversationId: this.conversationId ?? undefined });
            finish();
            return;
          }
          if (evType === "assistant" && typeof ev.delta === "string") {
            reply += ev.delta;
            opts.onEvent({ type: "delta", delta: ev.delta, conversationId: this.conversationId ?? undefined });
            return;
          }
          if (typeof ev.delta === "string") {
            reply += ev.delta;
          }
          if (ev.tool && typeof ev.tool === "object") {
            tools.push(ev.tool as Record<string, unknown>);
          }
          opts.onEvent(ev as AgyTurnEvent);
        };

        this.lineListeners.add(onLine);
        child.once("close", () => finish());
        child.stdin?.write(`${payload}\n`, "utf8", (err) => {
          if (err) finish(err);
        });
      });

      return { reply, conversationId: this.conversationId, tools };
    } finally {
      this.isBusy = false;
    }
  }

  async listModels(force = false): Promise<Array<{ id: string; label: string }>> {
    if (!force && this.cachedModels) return this.cachedModels;
    const bin = this.resolveBinary();
    const res = await this.shell.spawn(bin, ["models"], {
      cwd: this.workspaceDir,
      env: this.buildEnv(),
      timeoutMs: 15_000,
    });
    if (res.exitCode !== 0 && !res.stdout.trim()) return [];
    const out: Array<{ id: string; label: string }> = [];
    for (const raw of res.stdout.split(/\r?\n/)) {
      const line = raw.trim();
      const tab = line.indexOf("\t");
      if (tab > 0) {
        const id = line.slice(0, tab).trim();
        const label = line.slice(tab + 1).trim();
        if (id && label) out.push({ id, label });
      }
    }
    if (out.length > 0) this.cachedModels = out;
    return out;
  }

  async runDirectCli(args: string[]): Promise<string> {
    const bin = this.resolveBinary();
    const res = await this.shell.spawn(bin, args, {
      cwd: this.workspaceDir,
      env: this.buildEnv(),
      timeoutMs: 30_000,
    });
    const combined = `${res.stdout}\n${res.stderr}`
      .split(/\r?\n/)
      .filter((ln) => !ln.includes("logging before google.Init"))
      .join("\n")
      .trim();
    return combined || `(agy exited with code ${res.exitCode})`;
  }

  triggerAuthFlow(onUrl: (url: string) => void, onDone: (msg: string) => void): void {
    try {
      this.authPty?.destroy();
    } catch {
      /* ignore */
    }
    const bin = this.resolveBinary();
    const env = { ...this.buildEnv(), TERM: "xterm-256color", BROWSER: "echo", NO_COLOR: "1" };
    const authLog = path.join(this.tmpDir, "agy-auth.log");
    const pty = PtyProcess.spawn(bin, ["--log-file", authLog], {
      cwd: this.workspaceDir,
      env,
    });
    this.authPty = pty;
    let urlFound = false;
    pty.onData((chunk) => {
      const m = /https:\/\/accounts\.google\.com\/\S+/.exec(chunk)?.[0];
      if (m && !urlFound) {
        urlFound = true;
        onUrl(m);
      }
    });
    pty.onExit(({ exitCode }) => {
      if (this.authPty === pty) this.authPty = null;
      onDone(`Auth flow exited with code ${exitCode}`);
    });
  }

  sendAuthInput(text: string): void {
    this.authPty?.write(text + (process.platform === "win32" ? "\r\n" : "\n"));
  }
}

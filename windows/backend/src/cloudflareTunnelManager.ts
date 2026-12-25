import { spawn, ChildProcess } from "child_process";
import * as fs from "fs";
import * as path from "path";
import { NodeLog } from "./nodeLog";

/**
 * Manages cloudflared.exe (or cloudflared on POSIX) for:
 *  - Persistent Cloudflare Named Tunnels (`tunnel run --token <token>`)
 *  - Zero-config Quick Tunnels (`tunnel --url http://127.0.0.1:<port>`)
 * Port of CloudflareTunnelManager.kt without Android Doze checks.
 */
export type TunnelStateCallback = (publicUrl: string | null, status: string) => void;

export interface TunnelStartOptions {
  port: number;
  namedToken?: string;
  customHostname?: string;
  onStateChanged?: TunnelStateCallback;
}

export class CloudflareTunnelManager {
  private proc: ChildProcess | null = null;
  private wantedRunning = false;
  private sessionSeq = 0;
  private backoffMs = 2000;
  private retryTimer: NodeJS.Timeout | null = null;
  private activeConnections = 0;
  private namedMode = false;

  publicUrl: string | null = null;
  isConnected = false;
  status = "stopped";

  constructor(
    private readonly binaryPath?: string,
    private readonly homeDir?: string,
  ) {}

  resolveBinary(): string {
    if (this.binaryPath) return this.binaryPath;
    if (process.platform === "win32") {
      const local = path.join(process.cwd(), "cloudflared.exe");
      return fs.existsSync(local) ? local : "cloudflared.exe";
    }
    return "cloudflared";
  }

  start(opts: TunnelStartOptions): void {
    this.stop();
    const bin = this.resolveBinary();
    const mySession = ++this.sessionSeq;
    this.wantedRunning = true;
    this.backoffMs = 2000;
    this.namedMode = Boolean((opts.namedToken ?? "").trim());
    this.status = "starting";
    opts.onStateChanged?.(null, this.status);

    const normalizedHost = (opts.customHostname ?? "")
      .trim()
      .replace(/\/+$/, "");
    const finalHost = !normalizedHost
      ? ""
      : /^https?:\/\//i.test(normalizedHost)
        ? normalizedHost
        : `https://${normalizedHost}`;

    const launch = () => {
      if (!this.wantedRunning || this.sessionSeq !== mySession) return;
      const args = this.namedMode
        ? [
            "tunnel",
            "--no-autoupdate",
            "--protocol", "http2",
            "--edge-ip-version", "4",
            "--retries", "10",
            "run",
            "--token", opts.namedToken!.trim(),
          ]
        : [
            "tunnel",
            "--url", `http://127.0.0.1:${opts.port}`,
            "--protocol", "http2",
            "--edge-ip-version", "4",
            "--retries", "10",
            "--no-autoupdate",
          ];

      const env = { ...process.env };
      if (this.homeDir) {
        fs.mkdirSync(this.homeDir, { recursive: true });
        env.HOME = this.homeDir;
        env.USERPROFILE = this.homeDir;
      }

      NodeLog.add(
        this.namedMode
          ? "[tunnel] Starting persistent Cloudflare Named Tunnel…"
          : "[tunnel] Starting Cloudflare Quick Tunnel…",
      );

      this.activeConnections = 0;
      let pendingUrl: string | null = this.namedMode && finalHost ? finalHost : null;

      let child: ChildProcess;
      try {
        child = spawn(bin, args, { env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
      } catch (e) {
        this.status = "error";
        NodeLog.add(`[tunnel] Failed to spawn ${bin}: ${e instanceof Error ? e.message : String(e)}`);
        opts.onStateChanged?.(null, "error");
        return;
      }
      this.proc = child;

      const urlRe = /https:\/\/[a-z0-9]+-[a-z0-9-]+\.trycloudflare\.com/;
      const onLine = (line: string) => {
        if (!this.wantedRunning || this.sessionSeq !== mySession) return;
        if (!this.namedMode) {
          const m = urlRe.exec(line)?.[0];
          if (m && !m.includes("://api.") && pendingUrl !== m) {
            pendingUrl = m;
            this.backoffMs = 2000;
            NodeLog.add(`[tunnel] Endpoint assigned: ${m} (waiting for edge registration…)`);
          }
        }
        if (line.includes("Registered tunnel connection")) {
          this.activeConnections++;
          this.backoffMs = 2000;
          this.isConnected = true;
          if (pendingUrl) {
            this.publicUrl = pendingUrl;
            this.status = "live";
            NodeLog.add(`[tunnel] Live: ${pendingUrl}/chat`);
            opts.onStateChanged?.(pendingUrl, "live");
          } else if (this.namedMode) {
            this.status = "live";
            opts.onStateChanged?.(null, "live");
          }
        } else if (line.includes("Unregistered tunnel connection")) {
          this.activeConnections = Math.max(0, this.activeConnections - 1);
          if (this.activeConnections === 0) {
            this.isConnected = false;
            NodeLog.add("[tunnel] Edge connections dropped; waiting for cloudflared auto-reconnect…");
          }
        } else if (line.includes("ERR ") || line.includes("failed")) {
          NodeLog.add(`[tunnel] ${line}`);
        }
      };

      let outBuf = "";
      const handleChunk = (chunk: Buffer | string) => {
        outBuf += chunk.toString();
        const lines = outBuf.split(/\r?\n/);
        outBuf = lines.pop() ?? "";
        for (const ln of lines) {
          if (ln.trim()) onLine(ln.trim());
        }
      };

      child.stdout?.on("data", handleChunk);
      child.stderr?.on("data", handleChunk);
      child.on("error", (err) => {
        NodeLog.add(`[tunnel] Error: ${err.message}`);
        this.status = "error";
        opts.onStateChanged?.(null, "error");
      });
      child.on("close", (code) => {
        this.isConnected = false;
        this.activeConnections = 0;
        if (!this.wantedRunning || this.sessionSeq !== mySession) return;
        const delay = this.backoffMs;
        this.backoffMs = Math.min(30_000, this.backoffMs * 2);
        NodeLog.add(`[tunnel] Disconnected (exit ${code ?? -1}); reconnecting in ${Math.round(delay / 1000)}s…`);
        this.status = "reconnecting";
        if (!this.namedMode) this.publicUrl = null;
        opts.onStateChanged?.(this.namedMode ? this.publicUrl : null, "reconnecting");
        this.retryTimer = setTimeout(launch, delay);
      });
    };

    launch();
  }

  stop(): void {
    this.sessionSeq++;
    this.wantedRunning = false;
    this.isConnected = false;
    this.publicUrl = null;
    this.status = "stopped";
    this.activeConnections = 0;
    if (this.retryTimer) {
      clearTimeout(this.retryTimer);
      this.retryTimer = null;
    }
    const p = this.proc;
    this.proc = null;
    if (p) {
      try {
        p.kill("SIGTERM");
        setTimeout(() => {
          try {
            if (!p.killed) p.kill("SIGKILL");
          } catch {
            /* ignore */
          }
        }, 1500).unref?.();
      } catch {
        /* ignore */
      }
    }
  }
}

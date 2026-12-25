import crypto from "crypto";
import os from "os";
import { ConsoleLineEvent, NativeState, PairScope, ShortPairState, TargetMode } from "./ipc";

export interface BackendCallbacks {
  onState: (state: NativeState) => void;
  onConsole: (line: ConsoleLineEvent) => void;
  onShortPair: (res: ShortPairState) => void;
  onAttachmentReady: (id: string) => void;
  onRunningChanged?: (running: boolean) => void;
}

export interface NodeInfo {
  endpoint: string;
  token: string;
  label: string;
  isRemote: boolean;
}

/**
 * Standalone mock backend so the Electron shell runs cleanly before wiring
 * the live TypeScript backend under `windows/backend/`.
 */
export class MockBackend {
  private readonly port = 8766;
  private readonly localToken = crypto.randomBytes(16).toString("hex");
  private readonly localEndpoint = `http://127.0.0.1:${this.port}`;
  private readonly startedAt = Date.now();
  private readonly deviceLabel = os.hostname() || "Windows PC";

  private running = false;
  private targetMode: TargetMode = "local";
  private remoteEndpoint = "";
  private remoteToken = "";
  private skipPermissions = false;
  private cfToken = "";
  private cfHostname = "";
  private pendingAttachments = new Map<string, string>();
  private telemetryTimer: NodeJS.Timeout | null = null;
  private shortPairCache = new Map<string, { code: string; shortUrl: string; provider: string; createdAtMs: number }>();

  constructor(private readonly callbacks: BackendCallbacks) {}

  start(): void {
    this.emitState();
    this.callbacks.onConsole({
      html: "Atmosphere desktop shell ready (mock backend active).",
      cls: "line-sys",
    });
    this.telemetryTimer = setInterval(() => this.emitState(), 3000);
  }

  dispose(): void {
    if (this.telemetryTimer) {
      clearInterval(this.telemetryTimer);
      this.telemetryTimer = null;
    }
  }

  isRunning(): boolean {
    return this.running;
  }

  resolveNodeForScope(scope: PairScope): NodeInfo {
    const isRemoteActive = this.targetMode === "remote" && this.remoteEndpoint.trim().length > 0;
    if (scope === "local") {
      return { endpoint: this.localEndpoint, token: this.localToken, label: this.deviceLabel, isRemote: false };
    }
    if (scope === "remote" && this.remoteEndpoint.trim().length > 0) {
      return { endpoint: this.remoteEndpoint, token: this.remoteToken, label: "Atmosphere", isRemote: true };
    }
    if (isRemoteActive) {
      return { endpoint: this.remoteEndpoint, token: this.remoteToken, label: "Atmosphere", isRemote: true };
    }
    return { endpoint: this.localEndpoint, token: this.localToken, label: this.deviceLabel, isRemote: false };
  }

  buildPairUrl(info: NodeInfo): string {
    return (
      `https://atmosphere.local/pair#ep=${encodeURIComponent(info.endpoint)}` +
      `&tok=${encodeURIComponent(info.token)}` +
      `&label=${encodeURIComponent(info.label)}`
    );
  }

  buildPairCode(info: NodeInfo): string {
    const payload = JSON.stringify({ ep: info.endpoint, tok: info.token, label: info.label });
    return `atmpair://${Buffer.from(payload, "utf8").toString("base64url")}`;
  }

  buildPairingText(asJson: boolean, scope: PairScope): string {
    const info = this.resolveNodeForScope(scope);
    if (asJson) {
      return JSON.stringify({ endpointUrl: info.endpoint, apiKey: info.token, adapter: "http" }, null, 2);
    }
    return `${info.endpoint}\nToken: ${info.token}`;
  }

  buildShareText(scope: PairScope): string {
    const info = this.resolveNodeForScope(scope);
    const cacheKey = `${info.endpoint}|${info.token}`;
    const cached = this.shortPairCache.get(cacheKey);
    const base = `${info.label}\nEndpoint: ${info.endpoint}\nToken: ${info.token}\n${this.buildPairCode(info)}`;
    if (cached && Date.now() - cached.createdAtMs < 12 * 60_000) {
      return `${info.label} — Pair Code: ${cached.code}\nhttps://${cached.shortUrl}\n\n${base}`;
    }
    return base;
  }

  getState(): NativeState {
    const totalMb = Math.round(os.totalmem() / (1024 * 1024));
    const usedMb = Math.max(0, totalMb - Math.round(os.freemem() / (1024 * 1024)));
    const isRemoteActive = this.targetMode === "remote" && this.remoteEndpoint.trim().length > 0;

    const localInfo = this.resolveNodeForScope("local");
    const localPairUrl = this.buildPairUrl(localInfo);
    const localPairCode = this.buildPairCode(localInfo);

    const hasRemote = this.remoteEndpoint.trim().length > 0;
    const remoteInfo: NodeInfo = {
      endpoint: this.remoteEndpoint,
      token: this.remoteToken,
      label: "Atmosphere",
      isRemote: true,
    };
    const remotePairUrl = hasRemote ? this.buildPairUrl(remoteInfo) : "";
    const remotePairCode = hasRemote ? this.buildPairCode(remoteInfo) : "";

    const activeEndpoint = isRemoteActive ? this.remoteEndpoint : this.localEndpoint;
    const activeToken = isRemoteActive ? this.remoteToken : this.localToken;

    return {
      port: this.port,
      token: this.localToken,
      running: this.running,
      status: this.running ? "running" : "stopped",
      targetMode: this.targetMode,
      localEndpoint: this.localEndpoint,
      localPairCode,
      localPairUrl,
      localQrDataUrl: "",
      remoteEndpoint: this.remoteEndpoint,
      remoteToken: this.remoteToken,
      remotePairCode,
      remotePairUrl,
      remoteQrDataUrl: "",
      activeEndpoint,
      endpoint: this.running || isRemoteActive ? activeEndpoint : "",
      activeToken,
      activeIsRemote: isRemoteActive,
      pairCode: isRemoteActive ? remotePairCode : localPairCode,
      pairUrl: isRemoteActive ? remotePairUrl : localPairUrl,
      qrDataUrl: "",
      skipPermissions: this.skipPermissions,
      cfToken: this.cfToken,
      cfHostname: this.cfHostname,
      storageGranted: true,
      batteryPct: 100,
      charging: true,
      tempC: 42,
      ramUsedMb: usedMb,
      ramTotalMb: totalMb,
      uptimeSec: Math.floor((Date.now() - this.startedAt) / 1000),
      platform: process.platform,
      materialYou: {},
    };
  }

  emitState(): void {
    this.callbacks.onState(this.getState());
  }

  toggleNode(): void {
    this.running = !this.running;
    this.callbacks.onConsole({
      html: this.running
        ? `Node started (mock) on ${this.localEndpoint}`
        : "Node stopped (mock)",
      cls: "line-sys",
    });
    this.callbacks.onRunningChanged?.(this.running);
    this.emitState();
  }

  startSignIn(): void {
    this.callbacks.onConsole({
      html: "Starting Google AI Ultra auth flow (mock)…",
      cls: "line-sys",
    });
  }

  setSkipPermissions(enabled: boolean): void {
    this.skipPermissions = !!enabled;
    this.callbacks.onConsole({
      html: `Auto-approve tools: ${this.skipPermissions}`,
      cls: "line-sys",
    });
    this.emitState();
  }

  saveTunnelConfig(token: string, hostname: string): void {
    this.cfToken = (token || "").trim();
    this.cfHostname = (hostname || "").trim();
    this.callbacks.onConsole({
      html: this.cfToken
        ? "Saved persistent Cloudflare Named Tunnel — reconnecting (mock)…"
        : "Switched back to Cloudflare Quick Tunnel — reconnecting (mock)…",
      cls: "line-sys",
    });
    this.emitState();
  }

  setTargetMode(mode: string): void {
    this.targetMode = mode === "remote" ? "remote" : "local";
    this.emitState();
  }

  requestShortPair(scope: PairScope, forceRefresh = false): void {
    const info = this.resolveNodeForScope(scope);
    if (!info.isRemote && !this.running) {
      this.callbacks.onShortPair({
        ok: false,
        notRunning: true,
        scope,
        endpoint: info.endpoint,
        error: "Start Node to generate a 6-char code",
      });
      return;
    }

    const cacheKey = `${info.endpoint}|${info.token}`;
    const existing = !forceRefresh ? this.shortPairCache.get(cacheKey) : undefined;
    if (existing && Date.now() - existing.createdAtMs < 10 * 60_000) {
      this.callbacks.onShortPair({
        ok: true,
        scope,
        endpoint: info.endpoint,
        code: existing.code,
        shortUrl: existing.shortUrl,
        provider: existing.provider,
      });
      return;
    }

    const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let code = "";
    for (let i = 0; i < 6; i++) {
      code += alphabet[Math.floor(Math.random() * alphabet.length)];
    }
    const shortUrl = `is.gd/${code.toLowerCase()}`;
    const provider = "is.gd";
    this.shortPairCache.set(cacheKey, { code, shortUrl, provider, createdAtMs: Date.now() });

    this.callbacks.onShortPair({
      ok: true,
      scope,
      endpoint: info.endpoint,
      code,
      shortUrl,
      provider,
    });
  }

  pairFromCode(raw: string): void {
    const trimmed = (raw || "").trim();
    if (!trimmed) {
      this.callbacks.onConsole({ html: "Empty pairing code.", cls: "line-err" });
      return;
    }

    try {
      let ep = "";
      let tok = "";
      if (trimmed.startsWith("atmpair://")) {
        const b64 = trimmed.slice("atmpair://".length);
        const decoded = JSON.parse(Buffer.from(b64, "base64url").toString("utf8"));
        ep = String(decoded.ep || decoded.endpoint || "");
        tok = String(decoded.tok || decoded.token || "");
      } else if (trimmed.includes("#ep=")) {
        const hash = trimmed.split("#")[1] || "";
        const params = new URLSearchParams(hash);
        ep = params.get("ep") || "";
        tok = params.get("tok") || "";
      } else if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
        ep = trimmed;
      }

      if (!ep) {
        this.callbacks.onConsole({ html: "Could not parse pairing code.", cls: "line-err" });
        return;
      }

      this.remoteEndpoint = ep;
      this.remoteToken = tok;
      this.targetMode = "remote";
      this.callbacks.onConsole({ html: `Paired remote node: ${escapeHtml(ep)}`, cls: "line-ok" });
      this.emitState();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.callbacks.onConsole({ html: `Pairing failed: ${escapeHtml(msg)}`, cls: "line-err" });
    }
  }

  stageAttachment(payload: Record<string, unknown>): string {
    const id = crypto.randomUUID();
    this.pendingAttachments.set(id, JSON.stringify({ id, ...payload }));
    this.callbacks.onAttachmentReady(id);
    return id;
  }

  consumePendingAttachment(id: string): string {
    const val = this.pendingAttachments.get(id) ?? "";
    this.pendingAttachments.delete(id);
    return val;
  }

  onConsoleInput(rawText: string): void {
    const text = (rawText || "").trim();
    this.callbacks.onConsole({ html: `&gt; ${escapeHtml(text)}`, cls: "line-in" });
    if (!text) return;

    const lower = text.toLowerCase();
    if (lower === "/models") {
      this.callbacks.onConsole({ html: "  • Gemini Neon (medium) (default)", cls: "" });
      this.callbacks.onConsole({ html: "  • Atmosphere Local Engine (local-gguf)", cls: "" });
    } else if (lower === "/reload" || lower === "/reset") {
      this.callbacks.onConsole({ html: "Reloaded warm agy session (mock).", cls: "line-ok" });
    } else if (text.startsWith("/agy")) {
      const args = text.slice(4).trim() || "--help";
      this.callbacks.onConsole({ html: `(mock) agy ${escapeHtml(args)}`, cls: "line-sys" });
    } else {
      this.callbacks.onConsole({ html: `(mock) ok: ${escapeHtml(text)}`, cls: "" });
    }
  }

  onConsoleCtrlC(): void {
    this.callbacks.onConsole({ html: "^C", cls: "line-sys" });
    this.callbacks.onConsole({ html: "Stopped active agy process (mock).", cls: "line-sys" });
  }
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

import { app, shell } from "electron";
import { randomUUID } from "crypto";
import fs from "fs";
import os from "os";
import path from "path";
import { ConsoleLineEvent, NativeState, PairScope, ShortPairState, TargetMode } from "./ipc";

export interface LiveBackendCallbacks {
  onState: (state: NativeState) => void;
  onConsole: (line: ConsoleLineEvent) => void;
  onShortPair: (res: ShortPairState) => void;
  onAttachmentReady: (id: string) => void;
  onRunningChanged: (running: boolean) => void;
}

interface PersistedSettings {
  skipPermissions: boolean;
  cfToken: string;
  cfHostname: string;
  targetMode: TargetMode;
  remoteEndpoint: string;
  remoteToken: string;
}

interface BackendModule {
  createAtmosphereBackend: (opts: {
    dataDir?: string;
    workspaceDir?: string;
    port?: number;
    host?: string;
    skipPermissions?: () => boolean;
  }) => {
    dataDir: string;
    workspaceDir: string;
    token: string;
    port: number;
    shell: {
      execRaw: (body: Record<string, unknown>) => Promise<{ ok?: boolean; stdout?: string; stderr?: string; exitCode?: number }>;
    };
    agy: {
      triggerAuthFlow: (onUrl: (url: string) => void, onDone: (msg: string) => void) => void;
      sendAuthInput: (text: string) => void;
      resolveBinary: () => string;
      closeProcess: (preserve?: boolean) => void;
    };
    localGguf: {
      isEngineAvailable: () => boolean;
      engineBinaryFile: string;
      isAblConfigured: () => boolean;
      ablBaseUrl: string;
      ablModels: string[];
      unload: () => void;
      statusJson: () => Record<string, unknown>;
    };
    tunnel: {
      start: (opts: {
        port: number;
        namedToken?: string;
        customHostname?: string;
        onStateChanged?: (publicUrl: string | null, status: string) => void;
      }) => void;
      stop: () => void;
      publicUrl?: string | null;
      status?: string;
    };
    server: {
      currentEndpoint?: string;
    };
    start: () => Promise<number>;
    stop: () => Promise<void>;
  };
  NodeLog: {
    add: (msg: string) => void;
    subscribe: (fn: (line: string) => void) => void;
    unsubscribe: (fn: (line: string) => void) => void;
  };
  PairingHelper: {
    buildPairCode?: (endpoint: string, token: string, name?: string) => string;
    buildPairUrl?: (endpoint: string, token: string, name?: string) => string;
    parsePairingDetails?: (raw: string) => { url?: string; token?: string } | null;
  };
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getLanIp(): string {
  const nets = os.networkInterfaces();
  for (const name of Object.keys(nets)) {
    for (const net of nets[name] ?? []) {
      if (net.family === "IPv4" && !net.internal) {
        return net.address;
      }
    }
  }
  return "127.0.0.1";
}

function resolveBackendEntry(): string {
  const candidates = app.isPackaged
    ? [
        path.join(process.resourcesPath, "backend", "src", "index.js"),
        path.join(process.resourcesPath, "backend", "index.js"),
      ]
    : [
        path.join(__dirname, "..", "..", "backend", "dist", "src", "index.js"),
        path.join(__dirname, "..", "..", "backend", "dist", "index.js"),
      ];
  return candidates.find((p) => fs.existsSync(p)) ?? candidates[0];
}

function resolveEngineBinary(): string {
  const exe = process.platform === "win32" ? "atmosphere-engine.exe" : "atmosphere-engine";
  if (app.isPackaged) {
    return path.join(process.resourcesPath, "engine", exe);
  }
  const winBuild = path.join(__dirname, "..", "..", "engine", "build", exe);
  if (fs.existsSync(winBuild)) return winBuild;
  return path.join(__dirname, "..", "..", "engine", "build-win64", exe);
}

/**
 * Live Windows backend adapter wrapping the real `windows/backend` Node server,
 * `AgyProcessManager`, `LocalGgufManager` (`atmosphere-engine.exe`), `PairingHelper`,
 * `CloudflareTunnelManager`, and `WindowsShellManager` (PowerShell/cmd/ConPTY).
 */
export class LiveBackend {
  private readonly callbacks: LiveBackendCallbacks;
  private readonly settingsPath: string;
  private readonly pendingAttachments = new Map<string, string>();
  private readonly mod: BackendModule;
  private readonly inst: ReturnType<BackendModule["createAtmosphereBackend"]>;

  private settings: PersistedSettings;
  private running = false;
  private status: "running" | "stopped" | "starting" = "stopped";
  private authActive = false;
  private startedAt = Date.now();
  private tickTimer: NodeJS.Timeout | null = null;
  private unsubLog: (() => void) | null = null;

  constructor(callbacks: LiveBackendCallbacks) {
    this.callbacks = callbacks;

    const entry = resolveBackendEntry();
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    this.mod = require(entry) as BackendModule;

    const dataDir =
      process.platform === "win32" && process.env.APPDATA
        ? path.join(process.env.APPDATA, "Atmosphere")
        : path.join(os.homedir(), ".atmosphere");
    fs.mkdirSync(dataDir, { recursive: true });
    this.settingsPath = path.join(dataDir, "shell_settings.json");
    this.settings = this.loadSettings();

    const engineBin = resolveEngineBinary();
    const binDir = path.join(dataDir, "bin");
    fs.mkdirSync(binDir, { recursive: true });
    // Ensure engine binary is discoverable in dataDir/bin as well as explicit path.
    if (fs.existsSync(engineBin)) {
      const targetEngine = path.join(binDir, path.basename(engineBin));
      try {
        if (!fs.existsSync(targetEngine) || fs.statSync(targetEngine).size !== fs.statSync(engineBin).size) {
          fs.copyFileSync(engineBin, targetEngine);
        }
      } catch {
        // Non-fatal; explicit path is also patched below.
      }
    }

    this.inst = this.mod.createAtmosphereBackend({
      dataDir,
      port: 8766,
      host: "0.0.0.0",
      skipPermissions: () => this.settings.skipPermissions,
    });

    // If localGgufManager didn't locate the packaged engine via cwd/dataDir, point it directly.
    if (fs.existsSync(engineBin)) {
      (this.inst.localGguf as unknown as { explicitEngineBin?: string }).explicitEngineBin = engineBin;
    }

    const logListener = (line: string) => {
      this.emitConsole(escapeHtml(line), "line-out");
    };
    this.mod.NodeLog.subscribe(logListener);
    this.unsubLog = () => this.mod.NodeLog.unsubscribe(logListener);
  }

  private loadSettings(): PersistedSettings {
    try {
      if (fs.existsSync(this.settingsPath)) {
        const raw = JSON.parse(fs.readFileSync(this.settingsPath, "utf8"));
        return {
          skipPermissions: Boolean(raw.skipPermissions),
          cfToken: String(raw.cfToken ?? ""),
          cfHostname: String(raw.cfHostname ?? ""),
          targetMode: raw.targetMode === "remote" ? "remote" : "local",
          remoteEndpoint: String(raw.remoteEndpoint ?? ""),
          remoteToken: String(raw.remoteToken ?? ""),
        };
      }
    } catch {
      // Fall through to defaults.
    }
    return {
      skipPermissions: false,
      cfToken: "",
      cfHostname: "",
      targetMode: "local",
      remoteEndpoint: "",
      remoteToken: "",
    };
  }

  private saveSettings(): void {
    try {
      fs.writeFileSync(this.settingsPath, JSON.stringify(this.settings, null, 2), "utf8");
    } catch (err) {
      this.emitConsole(`Could not save settings: ${escapeHtml(String(err))}`, "line-err");
    }
  }

  isRunning(): boolean {
    return this.running;
  }

  start(): void {
    const enginePath = resolveEngineBinary();
    this.emitConsole(
      `Atmosphere Windows x64 backend initialized. Engine: ${fs.existsSync(enginePath) ? escapeHtml(path.basename(enginePath)) : "not found"}`,
      "line-sys"
    );
    this.emitState();
    this.startNode();

    this.tickTimer = setInterval(() => {
      if (this.running) this.emitState();
    }, 5000);
  }

  private async startNode(): Promise<void> {
    if (this.running || this.status === "starting") return;
    this.status = "starting";
    this.emitState();
    try {
      const boundPort = await this.inst.start();
      this.running = true;
      this.status = "running";
      this.startedAt = Date.now();
      this.callbacks.onRunningChanged(true);
      this.emitConsole(
        `Bridge HTTP/SSE server listening on http://127.0.0.1:${boundPort} (LAN: http://${getLanIp()}:${boundPort})`,
        "line-ok"
      );
      if (this.settings.cfToken && this.settings.cfHostname) {
        try {
          this.inst.tunnel.start({
            port: boundPort,
            namedToken: this.settings.cfToken,
            customHostname: this.settings.cfHostname,
            onStateChanged: () => this.emitState(),
          });
        } catch (err) {
          this.emitConsole(`Tunnel start error: ${escapeHtml(String(err))}`, "line-err");
        }
      }
      this.emitState();
    } catch (err) {
      this.running = false;
      this.status = "stopped";
      this.callbacks.onRunningChanged(false);
      this.emitConsole(
        `Failed to start Atmosphere backend server: ${escapeHtml(err instanceof Error ? err.message : String(err))}`,
        "line-err"
      );
      this.emitState();
    }
  }

  private async stopNode(): Promise<void> {
    if (!this.running && this.status !== "starting") return;
    try {
      await this.inst.stop();
    } catch {
      // Ignore shutdown errors.
    }
    this.running = false;
    this.status = "stopped";
    this.callbacks.onRunningChanged(false);
    this.emitConsole("Atmosphere node stopped.", "line-sys");
    this.emitState();
  }

  toggleNode(): void {
    if (this.running) {
      void this.stopNode();
    } else {
      void this.startNode();
    }
  }

  startSignIn(): void {
    const bin = this.inst.agy.resolveBinary();
    this.emitConsole(`Starting Google sign-in via ${escapeHtml(bin)}…`, "line-sys");
    this.authActive = true;
    try {
      this.inst.agy.triggerAuthFlow(
        (url) => {
          this.emitConsole(
            `Google OAuth URL opened in your browser: <a href="${escapeHtml(url)}" target="_blank">${escapeHtml(url)}</a>`,
            "line-ok"
          );
          this.emitConsole("Complete sign-in in your browser. If prompted for a code, paste it in the console below.", "line-sys");
          void shell.openExternal(url);
        },
        (msg) => {
          this.authActive = false;
          this.emitConsole(escapeHtml(msg), "line-sys");
          this.emitState();
        }
      );
    } catch (err) {
      this.authActive = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.emitConsole(`Could not start agy sign-in: ${escapeHtml(msg)}`, "line-err");
      this.emitConsole(
        `Make sure agy.exe is installed on PATH or placed in ${escapeHtml(path.join(this.inst.dataDir, "bin", "agy.exe"))}.`,
        "line-sys"
      );
    }
  }

  setSkipPermissions(enabled: boolean): void {
    this.settings.skipPermissions = Boolean(enabled);
    this.saveSettings();
    this.emitConsole(
      `Skip permissions ${this.settings.skipPermissions ? "enabled" : "disabled"}.`,
      "line-sys"
    );
    this.emitState();
  }

  saveTunnelConfig(token: string, hostname: string): void {
    this.settings.cfToken = String(token ?? "").trim();
    this.settings.cfHostname = String(hostname ?? "").trim();
    this.saveSettings();
    try {
      if (this.settings.cfToken && this.settings.cfHostname) {
        this.inst.tunnel.start({
          port: this.inst.port,
          namedToken: this.settings.cfToken,
          customHostname: this.settings.cfHostname,
          onStateChanged: () => this.emitState(),
        });
        this.emitConsole(`Cloudflare tunnel configured for ${escapeHtml(this.settings.cfHostname)}.`, "line-ok");
      } else {
        this.inst.tunnel.stop();
        this.emitConsole("Cloudflare tunnel config cleared.", "line-sys");
      }
    } catch (err) {
      this.emitConsole(`Tunnel config error: ${escapeHtml(String(err))}`, "line-err");
    }
    this.emitState();
  }

  setTargetMode(mode: string): void {
    this.settings.targetMode = mode === "remote" ? "remote" : "local";
    this.saveSettings();
    this.emitState();
  }

  pairFromCode(raw: string): void {
    const trimmed = String(raw ?? "").trim();
    if (!trimmed) return;
    let endpoint = "";
    let token = "";
    const parsed = this.mod.PairingHelper?.parsePairingDetails?.(trimmed);
    if (parsed) {
      endpoint = String(parsed.url ?? "").trim();
      token = String(parsed.token ?? "").trim();
    } else if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
      endpoint = trimmed;
    }
    if (!endpoint) {
      this.emitConsole("Could not parse pairing code or URL.", "line-err");
      return;
    }
    this.settings.remoteEndpoint = endpoint;
    if (token) this.settings.remoteToken = token;
    this.settings.targetMode = "remote";
    this.saveSettings();
    this.emitConsole(`Paired with remote node: ${escapeHtml(endpoint)}`, "line-ok");
    this.emitState();
  }

  resolveNodeForScope(scope: PairScope): { endpoint: string; token: string } {
    const publicUrl = this.inst.tunnel.publicUrl;
    const localEndpoint = publicUrl
      ? `${publicUrl.replace(/\/+$/, "")}/chat`
      : `http://${getLanIp()}:${this.inst.port}/chat`;
    const localToken = this.inst.token;

    if (scope === "remote" || (scope === "active" && this.settings.targetMode === "remote" && this.settings.remoteEndpoint)) {
      return { endpoint: this.settings.remoteEndpoint, token: this.settings.remoteToken };
    }
    return { endpoint: localEndpoint, token: localToken };
  }

  buildPairCode(info: { endpoint: string; token: string }): string {
    if (this.mod.PairingHelper?.buildPairCode) {
      return this.mod.PairingHelper.buildPairCode(info.endpoint, info.token, os.hostname());
    }
    const payload = Buffer.from(JSON.stringify({ endpointUrl: info.endpoint, token: info.token, name: os.hostname() }), "utf8")
      .toString("base64url");
    return `atmpair://${payload}`;
  }

  buildPairUrl(info: { endpoint: string; token: string }): string {
    if (this.mod.PairingHelper?.buildPairUrl) {
      return this.mod.PairingHelper.buildPairUrl(info.endpoint, info.token, os.hostname());
    }
    const payload = Buffer.from(JSON.stringify({ endpointUrl: info.endpoint, token: info.token, name: os.hostname() }), "utf8")
      .toString("base64url");
    return `${info.endpoint.replace(/\/chat$/, "")}/pair#${payload}`;
  }

  buildPairingText(asJson: boolean, scope: PairScope): string {
    const info = this.resolveNodeForScope(scope);
    if (asJson) {
      return JSON.stringify({ endpointUrl: info.endpoint, apiKey: info.token, adapter: "http" }, null, 2);
    }
    return this.buildPairCode(info);
  }

  buildShareText(scope: PairScope): string {
    const info = this.resolveNodeForScope(scope);
    return `Atmosphere Node (${os.hostname()})\nEndpoint: ${info.endpoint}\nPair code: ${this.buildPairCode(info)}`;
  }

  requestShortPair(scope: PairScope, _forceRefresh: boolean): void {
    if (!this.running) {
      this.callbacks.onShortPair({
        ok: false,
        notRunning: true,
        scope,
        endpoint: "",
        error: "Start the node first to generate a pairing link.",
      });
      return;
    }
    const info = this.resolveNodeForScope(scope);
    this.callbacks.onShortPair({
      ok: true,
      scope,
      endpoint: info.endpoint,
      code: this.buildPairCode(info),
      shortUrl: this.buildPairUrl(info),
      provider: "local",
    });
  }

  stageAttachment(payload: Record<string, unknown>): void {
    const id = randomUUID();
    this.pendingAttachments.set(id, JSON.stringify(payload));
    this.callbacks.onAttachmentReady(id);
  }

  consumePendingAttachment(id: string): string {
    const val = this.pendingAttachments.get(id) ?? "";
    this.pendingAttachments.delete(id);
    return val;
  }

  onConsoleInput(rawText: string): void {
    const cmd = String(rawText ?? "");
    if (!cmd.trim()) return;
    if (this.authActive) {
      this.inst.agy.sendAuthInput(cmd);
      this.emitConsole("&gt; [auth input sent]", "line-sys");
      return;
    }
    this.emitConsole(`&gt; ${escapeHtml(cmd)}`, "line-in");
    void this.inst.shell
      .execRaw({ command: cmd })
      .then((res) => {
        if (res.stdout) this.emitConsole(escapeHtml(res.stdout), "line-out");
        if (res.stderr) this.emitConsole(escapeHtml(res.stderr), "line-err");
      })
      .catch((err) => {
        this.emitConsole(escapeHtml(err instanceof Error ? err.message : String(err)), "line-err");
      });
  }

  onConsoleCtrlC(): void {
    if (this.authActive) {
      this.authActive = false;
      this.emitConsole("^C (auth flow canceled)", "line-sys");
      return;
    }
    this.inst.agy.closeProcess(true);
    this.emitConsole("^C", "line-sys");
  }

  emitConsole(html: string, cls: string): void {
    this.callbacks.onConsole({ html, cls });
  }

  buildState(): NativeState {
    const localInfo = this.resolveNodeForScope("local");
    const remoteInfo = { endpoint: this.settings.remoteEndpoint, token: this.settings.remoteToken };
    const isRemote = this.settings.targetMode === "remote" && Boolean(remoteInfo.endpoint);
    const active = isRemote ? remoteInfo : localInfo;
    const totalMb = Math.round(os.totalmem() / (1024 * 1024));
    const freeMb = Math.round(os.freemem() / (1024 * 1024));
    const localPairCode = this.buildPairCode(localInfo);
    const localPairUrl = this.buildPairUrl(localInfo);
    const remotePairCode = remoteInfo.endpoint ? this.buildPairCode(remoteInfo) : "";
    const remotePairUrl = remoteInfo.endpoint ? this.buildPairUrl(remoteInfo) : "";

    return {
      port: this.inst.port,
      token: this.inst.token,
      running: this.running,
      status: this.status,
      targetMode: this.settings.targetMode,
      localEndpoint: localInfo.endpoint,
      localPairCode,
      localPairUrl,
      localQrDataUrl: "",
      remoteEndpoint: remoteInfo.endpoint,
      remoteToken: remoteInfo.token,
      remotePairCode,
      remotePairUrl,
      remoteQrDataUrl: "",
      activeEndpoint: active.endpoint,
      endpoint: active.endpoint,
      activeToken: active.token,
      activeIsRemote: isRemote,
      pairCode: isRemote ? remotePairCode : localPairCode,
      pairUrl: isRemote ? remotePairUrl : localPairUrl,
      qrDataUrl: "",
      skipPermissions: this.settings.skipPermissions,
      cfToken: this.settings.cfToken,
      cfHostname: this.settings.cfHostname,
      storageGranted: true,
      batteryPct: 100,
      charging: true,
      tempC: 0,
      ramUsedMb: Math.max(0, totalMb - freeMb),
      ramTotalMb: totalMb,
      uptimeSec: this.running ? Math.floor((Date.now() - this.startedAt) / 1000) : 0,
      platform: `${process.platform}-${process.arch}`,
      materialYou: {},
    };
  }

  emitState(): void {
    this.callbacks.onState(this.buildState());
  }

  dispose(): void {
    if (this.tickTimer) {
      clearInterval(this.tickTimer);
      this.tickTimer = null;
    }
    if (this.unsubLog) {
      this.unsubLog();
      this.unsubLog = null;
    }
    try {
      this.inst.localGguf.unload();
      this.inst.tunnel.stop();
      void this.inst.stop();
    } catch {
      // Ignore cleanup errors during quit.
    }
  }
}

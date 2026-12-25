import { spawn, ChildProcess } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { NodeLog } from "./nodeLog";

/**
 * Discovers on-disk GGUF models and manages the Windows `atmosphere-engine.exe`
 * (or fallback `llama-server.exe`) on 127.0.0.1:8767 for offline local LLM inference.
 * Port of LocalGgufManager.kt.
 */
export interface GgufModelInfo {
  id: string;
  name: string;
  path: string;
  sizeBytes: number;
}

export interface PerfTuning {
  effectiveProfile: string;
  threadsGen: number;
  threadsBatch: number;
  batchSize: number;
  ubatchSize: number;
  ctxSize: number;
}

export interface LocalGgufManagerOptions {
  baseDir: string;
  workspaceDir: string;
  port?: number;
  engineBinaryPath?: string;
  llamaServerBinaryPath?: string;
}

export class LocalGgufManager {
  readonly baseDir: string;
  readonly workspaceDir: string;
  readonly internalModelsDir: string;
  readonly port: number;
  readonly baseUrl: string;

  private readonly lastGgufFile: string;
  private readonly ablConfigFile: string;
  private readonly explicitEngineBin?: string;
  private readonly explicitLlamaBin?: string;

  private serverProcess: ChildProcess | null = null;

  loadedModelPath: string | null = null;
  loadedModelName: string | null = null;
  loadedBackend = "atmosphere-engine";
  lastError: string | null = null;
  lastBenchmarkText = "";
  lastEffectiveProfile = "balanced";
  gpuOffloadEnabled = true;
  perfProfile: "auto" | "eco" | "balanced" | "turbo" = "auto";
  engineBackend: "atmosphere-engine" | "llama.cpp" = "atmosphere-engine";
  moeTopKCap = 0;

  ablApiKey = "";
  ablBaseUrl = "https://api.abliteration.ai/v1";
  ablModels: string[] = [];

  constructor(opts: LocalGgufManagerOptions) {
    this.baseDir = opts.baseDir;
    this.workspaceDir = opts.workspaceDir;
    this.port = opts.port ?? 8767;
    this.baseUrl = `http://127.0.0.1:${this.port}`;
    this.internalModelsDir = path.join(opts.workspaceDir, "models");
    this.lastGgufFile = path.join(opts.workspaceDir, ".agents", "last_gguf.txt");
    this.ablConfigFile = path.join(opts.baseDir, "abl_config.json");
    this.explicitEngineBin = opts.engineBinaryPath;
    this.explicitLlamaBin = opts.llamaServerBinaryPath;
    fs.mkdirSync(this.internalModelsDir, { recursive: true });
    this.loadAblConfig();
  }

  get engineBinaryFile(): string {
    if (this.explicitEngineBin) return this.explicitEngineBin;
    const exeName = process.platform === "win32" ? "atmosphere-engine.exe" : "atmosphere-engine";
    const candidates = [
      path.join(this.baseDir, "bin", exeName),
      path.join(process.cwd(), "..", "engine", "build", exeName),
      path.join(process.cwd(), "engine", exeName),
    ];
    return candidates.find((c) => fs.existsSync(c)) ?? candidates[0];
  }

  get llamaBinaryFile(): string {
    if (this.explicitLlamaBin) return this.explicitLlamaBin;
    const exeName = process.platform === "win32" ? "llama-server.exe" : "llama-server";
    return path.join(this.baseDir, "bin", exeName);
  }

  isEngineAvailable(): boolean {
    return fs.existsSync(this.engineBinaryFile);
  }

  isBinaryAvailable(): boolean {
    return fs.existsSync(this.llamaBinaryFile);
  }

  isRunning(): boolean {
    return this.serverProcess !== null && this.serverProcess.exitCode === null && !this.serverProcess.killed;
  }

  isAblConfigured(): boolean {
    return Boolean(this.ablApiKey.trim());
  }

  private loadAblConfig(): void {
    try {
      if (!fs.existsSync(this.ablConfigFile)) return;
      const obj = JSON.parse(fs.readFileSync(this.ablConfigFile, "utf8"));
      const k = String(obj.apiKey ?? "").trim();
      const b = String(obj.baseUrl ?? "https://api.abliteration.ai/v1").trim().replace(/\/+$/, "");
      if (k) {
        this.ablApiKey = k;
        this.ablBaseUrl = /^https?:\/\//i.test(b) ? b : "https://api.abliteration.ai/v1";
        this.ablModels = Array.isArray(obj.models)
          ? obj.models.map((x: unknown) => String(x ?? "").trim()).filter(Boolean)
          : ["abliterated-model"];
      }
    } catch {
      /* ignore */
    }
  }

  async configureAbl(
    rawKey: string,
    rawBaseUrl = "",
    disconnect = false,
  ): Promise<[boolean, string]> {
    const cleanBase =
      (rawBaseUrl ?? "").trim().replace(/\/+$/, "") ||
      this.ablBaseUrl ||
      "https://api.abliteration.ai/v1";
    if (disconnect) {
      this.ablApiKey = "";
      this.ablBaseUrl = "https://api.abliteration.ai/v1";
      this.ablModels = [];
      try {
        if (fs.existsSync(this.ablConfigFile)) fs.unlinkSync(this.ablConfigFile);
      } catch {
        /* ignore */
      }
      return [true, "Abliteration.ai API disconnected"];
    }
    const cleanKey = (rawKey ?? "").trim() || this.ablApiKey.trim();
    if (!cleanKey) return [false, "Enter an Abliteration.ai API key first."];
    if (!/^https?:\/\//i.test(cleanBase)) {
      return [false, "Base URL must start with https:// or http://"];
    }
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 8000);
      const res = await fetch(`${cleanBase}/models`, {
        headers: { Authorization: `Bearer ${cleanKey}`, Accept: "application/json" },
        signal: ctrl.signal,
      });
      clearTimeout(t);
      if (res.status === 401 || res.status === 403) {
        return [false, `Invalid Abliteration.ai API key (HTTP ${res.status})`];
      }
      if (!res.ok) {
        return [false, `Abliteration.ai /models failed (HTTP ${res.status})`];
      }
      const parsed = (await res.json().catch(() => ({}))) as { data?: Array<{ id?: string }> };
      const models = (parsed.data ?? [])
        .map((m) => String(m?.id ?? "").trim())
        .filter(Boolean);
      if (models.length === 0) models.push("abliterated-model");
      this.ablApiKey = cleanKey;
      this.ablBaseUrl = cleanBase;
      this.ablModels = models;
      fs.mkdirSync(path.dirname(this.ablConfigFile), { recursive: true });
      fs.writeFileSync(
        this.ablConfigFile,
        JSON.stringify({ apiKey: cleanKey, baseUrl: cleanBase, models }),
        { encoding: "utf8", mode: 0o600 },
      );
      return [true, `Connected (${models.length} model(s): ${models[0]})`];
    } catch (e) {
      return [false, `Could not reach ${cleanBase}: ${e instanceof Error ? e.message : String(e)}`];
    }
  }

  searchDirectories(): string[] {
    const home = os.homedir();
    return [
      this.internalModelsDir,
      path.join(home, "Downloads"),
      path.join(home, "Models"),
      path.join(home, "Atmosphere", "models"),
    ];
  }

  private walkGguf(dir: string, depth: number, out: Map<string, GgufModelInfo>): void {
    if (depth < 0) return;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        this.walkGguf(full, depth - 1, out);
      } else if (ent.isFile() && ent.name.toLowerCase().endsWith(".gguf")) {
        try {
          const st = fs.statSync(full);
          if (st.size <= 1024 * 1024) continue;
          const canon = fs.realpathSync(full);
          if (!out.has(canon)) {
            out.set(canon, {
              id: `gguf:${canon}`,
              name: ent.name,
              path: canon,
              sizeBytes: st.size,
            });
          }
        } catch {
          /* ignore */
        }
      }
    }
  }

  discoverModels(): GgufModelInfo[] {
    const found = new Map<string, GgufModelInfo>();
    for (const dir of this.searchDirectories()) {
      if (fs.existsSync(dir)) this.walkGguf(dir, 3, found);
    }
    return [...found.values()].sort((a, b) => a.name.toLowerCase().localeCompare(b.name.toLowerCase()));
  }

  resolveModelPath(modelSpec: string): string | null {
    const raw = (modelSpec ?? "").replace(/^gguf:/, "").trim();
    if (!raw) return null;
    if (fs.existsSync(raw) && fs.statSync(raw).isFile()) return raw;
    const inInternal = path.join(this.internalModelsDir, raw);
    if (fs.existsSync(inInternal) && fs.statSync(inInternal).isFile()) return inInternal;
    const match = this.discoverModels().find(
      (m) => m.name.toLowerCase() === raw.toLowerCase() || m.path === raw,
    );
    return match ? match.path : null;
  }

  formatSize(bytes: number): string {
    const gb = bytes / (1024 * 1024 * 1024);
    if (gb >= 1) return `${gb.toFixed(2)} GB`;
    const mb = bytes / (1024 * 1024);
    return `${Math.round(mb)} MB`;
  }

  resolveTuning(tempC?: number | null): PerfTuning {
    const cores = Math.max(2, os.cpus().length || 4);
    let eff: string = this.perfProfile;
    if (eff === "auto") {
      eff = (tempC ?? 34) >= 85 ? "eco" : (tempC ?? 34) >= 75 ? "balanced" : "turbo";
    }
    if (eff === "turbo") {
      return {
        effectiveProfile: "turbo",
        threadsGen: cores,
        threadsBatch: cores,
        batchSize: 512,
        ubatchSize: 512,
        ctxSize: 4096,
      };
    }
    if (eff === "eco") {
      return {
        effectiveProfile: "eco",
        threadsGen: Math.max(2, Math.floor(cores / 2)),
        threadsBatch: Math.max(2, Math.floor(cores / 2)),
        batchSize: 256,
        ubatchSize: 256,
        ctxSize: 2048,
      };
    }
    return {
      effectiveProfile: "balanced",
      threadsGen: Math.max(2, cores - 2),
      threadsBatch: cores,
      batchSize: 512,
      ubatchSize: 256,
      ctxSize: 4096,
    };
  }

  statusJson(): Record<string, unknown> {
    const models = this.discoverModels().map((m) => ({
      id: m.id,
      name: m.name,
      path: m.path,
      sizeBytes: m.sizeBytes,
      sizeLabel: this.formatSize(m.sizeBytes),
      loaded: this.isRunning() && this.loadedModelPath === m.path,
    }));
    return {
      ok: true,
      binaryAvailable: this.isBinaryAvailable() || this.isEngineAvailable(),
      agyEngineAvailable: this.isEngineAvailable(),
      engineBackend: this.engineBackend,
      ablConfigured: this.isAblConfigured(),
      ablBaseUrl: this.ablBaseUrl,
      ablModels: this.ablModels,
      ablKeyHint: this.ablApiKey.length >= 4 ? `••••${this.ablApiKey.slice(-4)}` : "",
      running: this.isRunning(),
      loadedModelPath: this.loadedModelPath,
      loadedModelName: this.loadedModelName,
      loadedBackend: this.loadedBackend,
      perfProfile: this.perfProfile,
      effectiveProfile: this.lastEffectiveProfile,
      lastBenchmark: this.lastBenchmarkText,
      gpuOffloadEnabled: this.gpuOffloadEnabled,
      lastError: this.lastError,
      models,
      searchDirs: this.searchDirectories(),
    };
  }

  async checkHealth(): Promise<boolean> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1000);
    try {
      const res = await fetch(`${this.baseUrl}/health`, { signal: ctrl.signal });
      return res.status === 200;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  async ensureModelLoaded(opts: {
    modelSpec: string;
    ctxSize?: number | null;
    threads?: number | null;
    tempC?: number | null;
    onProgress?: (msg: string) => void;
  }): Promise<[boolean, string]> {
    const filePath = this.resolveModelPath(opts.modelSpec);
    if (!filePath) return [false, `GGUF model not found on disk: ${opts.modelSpec}`];
    if (!this.isEngineAvailable() && !this.isBinaryAvailable()) {
      return [false, "No local GGUF engine binary found (atmosphere-engine.exe / llama-server.exe)."];
    }
    const targetPath = fs.realpathSync(filePath);
    if (this.isRunning() && this.loadedModelPath === targetPath && (await this.checkHealth())) {
      return [true, targetPath];
    }

    this.unload();
    this.lastError = null;
    const tuning = this.resolveTuning(opts.tempC);
    const effCtx = Math.min(32_768, Math.max(1024, opts.ctxSize ?? tuning.ctxSize));
    const effThreads = Math.max(1, opts.threads ?? tuning.threadsGen);
    const useEngine = this.engineBackend === "atmosphere-engine" && this.isEngineAvailable();
    const bin = useEngine ? this.engineBinaryFile : this.llamaBinaryFile;
    const kvDir = path.join(this.workspaceDir, ".agents", "kv");
    fs.mkdirSync(kvDir, { recursive: true });

    const args = useEngine
      ? [
          "--model", targetPath,
          "--host", "127.0.0.1",
          "--port", String(this.port),
          "--ctx-size", String(effCtx),
          "--threads", String(effThreads),
          "--gpu-layers", this.gpuOffloadEnabled ? "999" : "0",
          ...(tuning.effectiveProfile === "turbo" ? ["--prio", "4"] : []),
          "--kv-dir", kvDir,
          ...(this.moeTopKCap > 0 ? ["--moe-top-k", String(this.moeTopKCap)] : []),
        ]
      : [
          "--model", targetPath,
          "--host", "127.0.0.1",
          "--port", String(this.port),
          "--ctx-size", String(effCtx),
          "--threads", String(effThreads),
          "--n-gpu-layers", this.gpuOffloadEnabled ? "99" : "0",
          "--batch-size", String(tuning.batchSize),
          "--ubatch-size", String(tuning.ubatchSize),
          "--jinja",
        ];

    opts.onProgress?.(`Loading ${path.basename(targetPath)} via ${path.basename(bin)}…`);
    NodeLog.add(`[gguf] Spawning ${bin} for ${path.basename(targetPath)} (ctx=${effCtx}, t=${effThreads})`);

    const proc = spawn(bin, args, {
      cwd: this.workspaceDir,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    this.serverProcess = proc;
    this.loadedModelPath = targetPath;
    this.loadedModelName = path.basename(targetPath);
    this.loadedBackend = useEngine ? `atmosphere-engine (${tuning.effectiveProfile})` : `llama.cpp (${tuning.effectiveProfile})`;
    this.lastEffectiveProfile = tuning.effectiveProfile;

    proc.stdout?.on("data", (d: Buffer | string) => {
      for (const ln of d.toString().split(/\r?\n/)) {
        if (ln.trim()) NodeLog.add(`[engine] ${ln.trim().slice(0, 220)}`);
      }
    });
    proc.stderr?.on("data", (d: Buffer | string) => {
      for (const ln of d.toString().split(/\r?\n/)) {
        if (ln.trim()) NodeLog.add(`[engine] ${ln.trim().slice(0, 220)}`);
      }
    });

    const deadline = Date.now() + 120_000;
    while (Date.now() < deadline) {
      if (proc.exitCode !== null) {
        this.lastError = `${path.basename(bin)} exited early (code ${proc.exitCode})`;
        this.unload();
        return [false, this.lastError];
      }
      if (await this.checkHealth()) {
        try {
          fs.mkdirSync(path.dirname(this.lastGgufFile), { recursive: true });
          fs.writeFileSync(this.lastGgufFile, targetPath, "utf8");
        } catch {
          /* ignore */
        }
        NodeLog.add(`[engine] Model ready: ${this.loadedModelName}`);
        return [true, targetPath];
      }
      await new Promise((r) => setTimeout(r, 250));
    }
    this.lastError = `Timed out waiting for ${path.basename(bin)} health check.`;
    this.unload();
    return [false, this.lastError];
  }

  unload(): void {
    const p = this.serverProcess;
    this.serverProcess = null;
    this.loadedModelPath = null;
    this.loadedModelName = null;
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
        }, 1000).unref?.();
      } catch {
        /* ignore */
      }
    }
  }
}

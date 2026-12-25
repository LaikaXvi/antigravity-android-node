import * as http from "http";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { randomBytes } from "crypto";
import { NodeLog } from "./nodeLog";
import { AgyProcessManager } from "./agyProcessManager";
import { DeviceHardwareManager } from "./deviceHardwareManager";
import { NodeConversationStore, ChatMessage } from "./nodeConversationStore";
import { NodeAccountStore } from "./nodeAccountStore";
import { LocalGgufManager } from "./localGgufManager";
import { CloudflareTunnelManager } from "./cloudflareTunnelManager";
import { BrowserRelayClient } from "./browserRelayClient";
import { PairingHelper } from "./pairingHelper";
import { isMindSleeping } from "./agentMemoryStore";

/**
 * HTTP/1.1 + SSE bridge server (default port 8766, Bearer auth).
 * 1:1 port of BridgeHttpServer.kt with identical protocol/JSON shapes so
 * Atmosphere Slide-Out and the Electron UI work seamlessly against Windows.
 */
interface PairTicket {
  id: string;
  expiresAtMs: number;
  remainingUses: number;
}

export interface BridgeHttpServerOptions {
  port?: number;
  host?: string;
  token: string;
  agy: AgyProcessManager;
  hardware: DeviceHardwareManager;
  convStore: NodeConversationStore;
  accountStore: NodeAccountStore;
  localGguf: LocalGgufManager;
  tunnel?: CloudflareTunnelManager;
  browserRelay?: BrowserRelayClient;
  nodeName?: string;
}

const MIME_BY_EXT: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".gif": "image/gif",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".mp4": "video/mp4",
  ".pdf": "application/pdf",
};

function mimeFor(filePath: string): string {
  return MIME_BY_EXT[path.extname(filePath).toLowerCase()] ?? "application/octet-stream";
}

function sendJson(res: http.ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(payload, "utf8"),
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Atmosphere-Session, X-File-Path",
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, HEAD",
    "Cache-Control": "no-store",
  });
  res.end(payload);
}

function sendText(res: http.ServerResponse, status: number, contentType: string, text: string): void {
  const buf = Buffer.from(text, "utf8");
  res.writeHead(status, {
    "Content-Type": contentType,
    "Content-Length": buf.length,
    "Access-Control-Allow-Origin": "*",
    "Cache-Control": "no-store",
  });
  res.end(buf);
}

function readBody(req: http.IncomingMessage, maxBytes = 48 * 1024 * 1024): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    req.on("data", (chunk: Buffer) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error("PAYLOAD_TOO_LARGE"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

function parseJsonBody(buf: Buffer): Record<string, unknown> {
  const s = buf.toString("utf8").trim();
  if (!s) return {};
  try {
    const parsed = JSON.parse(s);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

export class BridgeHttpServer {
  readonly port: number;
  readonly host: string;
  private readonly token: string;
  private readonly agy: AgyProcessManager;
  private readonly hardware: DeviceHardwareManager;
  readonly convStore: NodeConversationStore;
  readonly accountStore: NodeAccountStore;
  readonly localGguf: LocalGgufManager;
  private readonly tunnel?: CloudflareTunnelManager;
  private readonly browserRelay: BrowserRelayClient;
  private readonly nodeName: string;

  private server: http.Server | null = null;
  private readonly pairTickets = new Map<string, PairTicket>();
  private readonly startedAtMs = Date.now();
  private systemPrompt = "";

  constructor(opts: BridgeHttpServerOptions) {
    this.port = opts.port ?? 8766;
    this.host = opts.host ?? "0.0.0.0";
    this.token = opts.token;
    this.agy = opts.agy;
    this.hardware = opts.hardware;
    this.convStore = opts.convStore;
    this.accountStore = opts.accountStore;
    this.localGguf = opts.localGguf;
    this.tunnel = opts.tunnel;
    this.browserRelay = opts.browserRelay ?? new BrowserRelayClient(() => this.token);
    this.nodeName = opts.nodeName ?? (os.hostname() || "Windows Node");
  }

  get lanEndpoint(): string {
    const ifaces = os.networkInterfaces();
    for (const entries of Object.values(ifaces)) {
      for (const addr of entries ?? []) {
        if (addr.family === "IPv4" && !addr.internal) {
          return `http://${addr.address}:${this.port}/chat`;
        }
      }
    }
    return `http://127.0.0.1:${this.port}/chat`;
  }

  get currentEndpoint(): string {
    const pub = this.tunnel?.publicUrl?.replace(/\/+$/, "");
    if (pub) return pub.endsWith("/chat") ? pub : `${pub}/chat`;
    return this.lanEndpoint;
  }

  private mintPairTicket(): PairTicket {
    const now = Date.now();
    for (const [k, v] of this.pairTickets) {
      if (v.expiresAtMs < now || v.remainingUses <= 0) this.pairTickets.delete(k);
    }
    const alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    const rnd = randomBytes(10);
    let id = "";
    for (let i = 0; i < 10; i++) id += alphabet[rnd[i] % alphabet.length];
    const ticket: PairTicket = { id, expiresAtMs: now + 15 * 60_000, remainingUses: 5 };
    this.pairTickets.set(id, ticket);
    return ticket;
  }

  private resolveSafeWorkspacePath(relPath: string): string | null {
    const root = path.resolve(this.agy.workspaceDir);
    const cleaned = (relPath ?? "").replace(/^[/\\]+/, "");
    if (!cleaned) return root;
    const resolved = path.resolve(root, cleaned);
    if (resolved === root) return root;
    if (!resolved.startsWith(root + path.sep)) return null;
    return resolved;
  }

  private listWorkspaceFiles(includeHidden: boolean): Record<string, unknown> {
    const root = path.resolve(this.agy.workspaceDir);
    const files: Array<Record<string, unknown>> = [];
    const walk = (dir: string, depth: number) => {
      if (depth > 3 || files.length >= 200) return;
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        if (!includeHidden && ent.name.startsWith(".")) continue;
        const full = path.join(dir, ent.name);
        const rel = path.relative(root, full).replace(/\\/g, "/");
        try {
          const st = fs.statSync(full);
          files.push({
            name: ent.name,
            path: rel,
            isDir: ent.isDirectory(),
            size: ent.isDirectory() ? 0 : st.size,
            modifiedAt: st.mtimeMs,
          });
          if (ent.isDirectory()) walk(full, depth + 1);
        } catch {
          /* ignore */
        }
      }
    };
    walk(root, 0);
    return { ok: true, root, files };
  }

  start(): Promise<number> {
    if (this.server) return Promise.resolve(this.port);
    return new Promise((resolve, reject) => {
      const srv = http.createServer((req, res) => {
        this.handleRequest(req, res).catch((err) => {
          NodeLog.add(`[http] Handler error: ${err instanceof Error ? err.message : String(err)}`);
          if (!res.headersSent) {
            sendJson(res, 500, { ok: false, error: "Internal server error" });
          } else {
            res.end();
          }
        });
      });
      srv.on("error", reject);
      srv.listen(this.port, this.host, () => {
        this.server = srv;
        const addr = srv.address();
        const boundPort = typeof addr === "object" && addr ? addr.port : this.port;
        NodeLog.add(`HTTP/SSE bridge listening on ${this.host}:${boundPort}`);
        resolve(boundPort);
      });
    });
  }

  stop(): Promise<void> {
    this.agy.shell.closeAll();
    this.agy.closeProcess();
    this.localGguf.unload();
    const srv = this.server;
    this.server = null;
    if (!srv) return Promise.resolve();
    return new Promise((resolve) => {
      srv.close(() => {
        NodeLog.add("HTTP/SSE bridge stopped.");
        resolve();
      });
    });
  }

  private async handleRequest(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
    const method = (req.method ?? "GET").toUpperCase();
    const parsedUrl = new URL(req.url ?? "/", `http://127.0.0.1:${this.port}`);
    const pathname = parsedUrl.pathname;
    const query = parsedUrl.searchParams;

    if (method === "OPTIONS") {
      res.writeHead(204, {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Atmosphere-Session, X-File-Path",
        "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, HEAD",
      });
      res.end();
      return;
    }

    const authHeader = String(req.headers.authorization ?? "");
    const bearer = authHeader.toLowerCase().startsWith("bearer ")
      ? authHeader.slice(7).trim()
      : "";
    const sessionToken = String(req.headers["x-atmosphere-session"] ?? "").trim();

    // Public routes
    if (pathname === "/health" && method === "GET") {
      const mind = this.agy.memoryStore.loadMindState();
      const [bgCount, bgTitle] = this.agy.backgroundTasks.activeSummary();
      const statusLabel = this.agy.isBusy
        ? mind.currentFocus
          ? `Working: ${mind.currentFocus}`
          : "Thinking…"
        : bgCount > 0
          ? `Running ${bgCount} task${bgCount > 1 ? "s" : ""}: ${bgTitle}`
          : isMindSleeping(mind)
            ? "Sleeping"
            : mind.currentFocus || "Ready";
      const payload: Record<string, unknown> = {
        ok: true,
        backend: "agy-windows-node",
        nodeId: this.convStore.nodeId,
        nodeTag: this.convStore.nodeTag,
        nodeName: this.nodeName,
        agentStatus: statusLabel,
        currentFocus: mind.currentFocus,
        phase: mind.phase,
        activeTaskCount: bgCount,
        activeTaskTitle: bgTitle,
        warm: this.agy.isWarm(),
        busy: this.agy.isBusy,
        conversationId: this.agy.conversationId,
        supportsHistoryResume: true,
        shizukuReady: true,
        shizukuPrivilege: process.platform === "win32" ? "windows-shell" : "posix-shell",
        uptimeSec: Math.floor((Date.now() - this.startedAtMs) / 1000),
      };
      if (this.token && bearer === this.token) {
        payload.tunnelStatus = this.tunnel?.status ?? "stopped";
        if (this.tunnel?.publicUrl) {
          const clean = this.tunnel.publicUrl.replace(/\/+$/, "");
          payload.publicEndpointUrl = clean.endsWith("/chat") ? clean : `${clean}/chat`;
        }
        if (this.lanEndpoint) payload.lanEndpointUrl = this.lanEndpoint;
      }
      sendJson(res, 200, payload);
      return;
    }

    if (pathname === "/tasks" && method === "GET") {
      sendJson(res, 200, { ok: true, tasks: this.agy.backgroundTasks.listTasks() });
      return;
    }

    if (pathname === "/pair" && method === "GET") {
      const html = `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Pair Atmosphere</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1115;color:#e6e8ec;font-family:system-ui,sans-serif;padding:20px}.card{max-width:440px;width:100%;background:#161920;border:1px solid #252a35;border-radius:14px;padding:22px;display:flex;flex-direction:column;gap:12px}h1{margin:0;font-size:18px}p{margin:0;color:#8e96a4;font-size:13px;line-height:1.5}.mono{font-family:monospace;font-size:12px;background:#0a0c10;border:1px solid #252a35;border-radius:8px;padding:10px;word-break:break-all}button{padding:10px 14px;border:none;border-radius:9px;background:#8ab4f8;color:#0f1115;font-weight:700;font-size:13.5px;cursor:pointer}</style></head><body><div class="card"><h1>Pair with Atmosphere</h1><p>Copy the single pairing code below and paste it into the <b>Quick Pair</b> box in Atmosphere Slide-Out Settings.</p><div class="mono" id="codeBox">Reading pairing fragment…</div><button id="copyBtn">Copy Pairing Code</button></div><script>const frag=(location.hash||"").replace(/^#/,"");const code=frag?"atmpair://"+frag:"";document.getElementById("codeBox").textContent=code||"Missing #fragment in URL.";document.getElementById("copyBtn").onclick=()=>{if(!code)return;navigator.clipboard.writeText(code).then(()=>{document.getElementById("copyBtn").textContent="Copied!";});};</script></body></html>`;
      sendText(res, 200, "text/html; charset=utf-8", html);
      return;
    }

    if (pathname.startsWith("/p/") && method === "GET") {
      const tid = pathname.slice(3).trim();
      const ticket = this.pairTickets.get(tid);
      const wantsJson =
        String(req.headers.accept ?? "").toLowerCase().includes("application/json") ||
        query.get("format") === "json";
      if (!ticket || ticket.expiresAtMs < Date.now() || ticket.remainingUses <= 0) {
        this.pairTickets.delete(tid);
        if (wantsJson) sendJson(res, 410, { ok: false, error: "Pairing code expired" });
        else sendText(res, 410, "text/html; charset=utf-8", "<h2>Pairing Code Expired</h2>");
        return;
      }
      ticket.remainingUses--;
      if (ticket.remainingUses <= 0) this.pairTickets.delete(tid);
      const ep = this.currentEndpoint;
      const lanEp = this.lanEndpoint;
      if (wantsJson) {
        sendJson(res, 200, {
          ok: true,
          url: ep,
          token: this.token,
          name: this.nodeName,
          ...(lanEp !== ep ? { lanUrl: lanEp } : {}),
        });
      } else {
        const pairCode = PairingHelper.buildPairCode(ep, this.token, this.nodeName, lanEp);
        sendText(
          res,
          200,
          "text/html; charset=utf-8",
          `<!doctype html><html><body><pre>${pairCode}</pre></body></html>`,
        );
      }
      return;
    }

    // Auth check: Bearer header OR ?token= query param
    const authed = !this.token || bearer === this.token || query.get("token") === this.token;
    if (!authed) {
      sendJson(res, 401, { ok: false, error: "Unauthorized" });
      return;
    }

    // Streaming binary upload route
    if (
      (method === "PUT" && pathname.startsWith("/files/")) ||
      (method === "POST" && pathname === "/files/upload")
    ) {
      const rawRel =
        method === "PUT"
          ? pathname.slice("/files/".length)
          : query.get("path") ?? String(req.headers["x-file-path"] ?? "");
      const rel = decodeURIComponent(rawRel);
      const target = this.resolveSafeWorkspacePath(rel);
      if (!target || target === path.resolve(this.agy.workspaceDir)) {
        sendJson(res, 400, { ok: false, error: "Invalid upload path" });
        return;
      }
      fs.mkdirSync(path.dirname(target), { recursive: true });
      const ws = fs.createWriteStream(target);
      req.pipe(ws);
      ws.on("finish", () => {
        sendJson(res, 200, { ok: true, path: rel });
      });
      ws.on("error", (e) => {
        sendJson(res, 500, { ok: false, error: e.message });
      });
      return;
    }

    let bodyBuf: Buffer;
    try {
      bodyBuf = method === "GET" || method === "HEAD" ? Buffer.alloc(0) : await readBody(req);
    } catch {
      sendJson(res, 413, { ok: false, error: "Request payload too large" });
      return;
    }
    const body = parseJsonBody(bodyBuf);

    // ---- Authenticated Routes ----
    if (pathname === "/pair-ticket" && method === "POST") {
      const ticket = this.mintPairTicket();
      const ep = this.currentEndpoint;
      const base = ep.replace(/\/chat$/, "").replace(/\/$/, "");
      sendJson(res, 200, {
        ok: true,
        ticketId: ticket.id,
        ticketUrl: `${base}/p/${ticket.id}`,
        endpoint: ep,
        expiresInSec: 900,
      });
      return;
    }

    if (pathname === "/node-info" && method === "GET") {
      sendJson(res, 200, {
        ok: true,
        name: this.nodeName,
        endpoint: this.currentEndpoint,
        lanEndpoint: this.lanEndpoint,
        tunnelUrl: this.tunnel?.publicUrl ?? "",
        warm: this.agy.isWarm(),
        busy: this.agy.isBusy,
        conversationId: this.agy.conversationId,
      });
      return;
    }

    if (pathname === "/models" && method === "GET") {
      const list = await this.agy.listModels(query.get("refresh") === "1");
      const models: Array<Record<string, unknown>> = list.map((m) => ({
        id: m.id,
        label: m.label,
      }));
      if (this.localGguf.isAblConfigured()) {
        const ablList = this.localGguf.ablModels.length
          ? this.localGguf.ablModels
          : ["abliterated-model"];
        for (const mId of ablList) {
          models.push({ id: `abl:${mId}`, label: `Abliteration · ${mId}`, abl: true });
        }
      }
      for (const g of this.localGguf.discoverModels()) {
        models.push({
          id: g.id,
          label: `Local GGUF · ${g.name} (${this.localGguf.formatSize(g.sizeBytes)})`,
          localGguf: true,
        });
      }
      sendJson(res, 200, { ok: true, models });
      return;
    }

    if (pathname === "/gguf/models" && method === "GET") {
      sendJson(res, 200, {
        ...this.localGguf.statusJson(),
        systemPrompt: this.systemPrompt,
        isCustomSystemPrompt: Boolean(this.systemPrompt.trim()),
      });
      return;
    }

    if (pathname === "/gguf/load" && method === "POST") {
      const spec = String(body.path || body.id || "");
      const [ok, message] = await this.localGguf.ensureModelLoaded({
        modelSpec: spec,
        ctxSize: typeof body.ctxSize === "number" ? body.ctxSize : null,
        threads: typeof body.threads === "number" ? body.threads : null,
      });
      sendJson(res, ok ? 200 : 400, { ...this.localGguf.statusJson(), ok, message });
      return;
    }

    if (pathname === "/gguf/profile" && method === "POST") {
      const prof = String(body.perfProfile ?? "").toLowerCase();
      if (prof === "auto" || prof === "eco" || prof === "balanced" || prof === "turbo") {
        this.localGguf.perfProfile = prof;
      }
      if (typeof body.gpuOffload === "boolean") this.localGguf.gpuOffloadEnabled = body.gpuOffload;
      if (body.engineBackend === "atmosphere-engine" || body.engineBackend === "llama.cpp") {
        this.localGguf.engineBackend = body.engineBackend;
      }
      sendJson(res, 200, this.localGguf.statusJson());
      return;
    }

    if (pathname === "/gguf/unload" && method === "POST") {
      this.localGguf.unload();
      sendJson(res, 200, this.localGguf.statusJson());
      return;
    }

    if (pathname === "/abl/config" && method === "POST") {
      const [ok, message] = await this.localGguf.configureAbl(
        String(body.apiKey ?? ""),
        String(body.baseUrl ?? ""),
        Boolean(body.disconnect),
      );
      sendJson(res, ok ? 200 : 400, { ...this.localGguf.statusJson(), ok, message });
      return;
    }

    // Compatible shell / proot aliases
    if (pathname === "/proot/status" && method === "GET") {
      sendJson(res, 200, this.agy.pythonRuntime.getStatusJson());
      return;
    }
    if (pathname === "/proot/bootstrap" && method === "POST") {
      sendJson(res, 200, { ok: true, message: "Native Windows host — no proot container required." });
      return;
    }
    if ((pathname === "/shizuku/status" || pathname === "/adb/status") && method === "GET") {
      sendJson(res, 200, this.agy.shell.getStatusJson());
      return;
    }
    if ((pathname === "/shizuku/permission" || pathname === "/adb/permission") && method === "POST") {
      sendJson(res, 200, this.agy.shell.getStatusJson());
      return;
    }
    if ((pathname === "/shizuku/exec" || pathname === "/adb/shell") && method === "POST") {
      const result = await this.agy.shell.execRaw(body);
      sendJson(res, 200, result);
      return;
    }
    if ((pathname === "/shizuku/session/open" || pathname === "/adb/session/open") && method === "POST") {
      const result = await this.agy.shell.openSessionJson(body);
      sendJson(res, result.ok ? 200 : 503, result);
      return;
    }
    if ((pathname === "/shizuku/sessions" || pathname === "/adb/sessions") && method === "GET") {
      sendJson(res, 200, this.agy.shell.listSessionsJson());
      return;
    }
    if ((pathname === "/shizuku/session/write" || pathname === "/adb/session/write") && method === "POST") {
      const result = await this.agy.shell.writeSessionJson(body);
      sendJson(res, result.ok ? 200 : 400, result);
      return;
    }
    if (
      (pathname === "/shizuku/session/poll" || pathname === "/adb/session/poll") &&
      (method === "GET" || method === "POST")
    ) {
      const reqObj =
        method === "POST"
          ? body
          : {
              sessionId: query.get("sessionId") || query.get("id") || "",
              since: Number(query.get("since") ?? 0),
              waitMs: Number(query.get("waitMs") ?? 0),
            };
      const result = await this.agy.shell.pollSessionJson(reqObj);
      sendJson(res, result.ok ? 200 : 404, result);
      return;
    }
    if ((pathname === "/shizuku/session/close" || pathname === "/adb/session/close") && method === "POST") {
      const sid = String(body.sessionId ?? body.id ?? "");
      const result = this.agy.shell.closeSessionJson(sid);
      sendJson(res, result.ok ? 200 : 404, result);
      return;
    }

    // System prompt
    if (pathname === "/system-prompt" && method === "GET") {
      sendJson(res, 200, {
        ok: true,
        systemPrompt: this.systemPrompt,
        isCustomSystemPrompt: Boolean(this.systemPrompt.trim()),
      });
      return;
    }
    if ((pathname === "/system-prompt" || pathname === "/gguf/prompt") && method === "POST") {
      this.systemPrompt = String(body.systemPrompt ?? "");
      sendJson(res, 200, {
        ok: true,
        systemPrompt: this.systemPrompt,
        isCustomSystemPrompt: Boolean(this.systemPrompt.trim()),
      });
      return;
    }

    // Mind endpoints
    if (pathname === "/mind/status" && method === "GET") {
      sendJson(res, 200, { ok: true, state: this.agy.memoryStore.loadMindState() });
      return;
    }
    if (pathname === "/mind/sleep" && method === "POST") {
      const st = this.agy.memoryStore.enterSleep(
        Number(body.minutes ?? 60),
        String(body.reason ?? "Resting and recharging"),
      );
      sendJson(res, 200, { ok: true, state: st });
      return;
    }
    if (pathname === "/mind/wake" && method === "POST") {
      const st = this.agy.memoryStore.wakeFromSleep(String(body.reason ?? "Woken up"));
      sendJson(res, 200, { ok: true, state: st });
      return;
    }
    if (pathname === "/mind/memory" && method === "GET") {
      sendJson(res, 200, {
        ok: true,
        memory: this.agy.memoryStore.loadMemoryText(16_000),
        intentions: this.agy.memoryStore.loadIntentions(4_000),
        diary: this.agy.memoryStore.recentDiaryEntries(60, 16_000),
      });
      return;
    }

    // Device / notify / clipboard
    if (pathname === "/device" && method === "GET") {
      sendJson(res, 200, await this.hardware.getTelemetry());
      return;
    }
    if (pathname === "/notify" && method === "POST") {
      const id = await this.hardware.sendNotification(
        String(body.title ?? "Atmosphere Agent"),
        String(body.body ?? ""),
      );
      sendJson(res, 200, { ok: true, notificationId: id });
      return;
    }
    if (pathname === "/clipboard" && method === "GET") {
      sendJson(res, 200, { ok: true, text: await this.hardware.getClipboard() });
      return;
    }
    if (pathname === "/clipboard" && method === "POST") {
      const ok = await this.hardware.setClipboard(String(body.text ?? ""));
      sendJson(res, 200, { ok });
      return;
    }

    // Workspace files
    if (pathname === "/files" && method === "GET") {
      const incHidden = query.get("includeHidden") === "1" || query.get("includeHidden") === "true";
      sendJson(res, 200, this.listWorkspaceFiles(incHidden));
      return;
    }
    if (pathname === "/files/mkdir" && method === "POST") {
      const target = this.resolveSafeWorkspacePath(String(body.path ?? ""));
      if (!target) {
        sendJson(res, 400, { ok: false, error: "Invalid path" });
        return;
      }
      fs.mkdirSync(target, { recursive: true });
      sendJson(res, 200, { ok: true });
      return;
    }
    if (pathname === "/files/move" && method === "POST") {
      const src = this.resolveSafeWorkspacePath(String(body.from ?? ""));
      const dst = this.resolveSafeWorkspacePath(String(body.to ?? ""));
      if (!src || !dst || !fs.existsSync(src)) {
        sendJson(res, 400, { ok: false, error: "Invalid move source/destination" });
        return;
      }
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.renameSync(src, dst);
      sendJson(res, 200, { ok: true });
      return;
    }
    if (pathname.startsWith("/files/") && (method === "GET" || method === "HEAD")) {
      const rel = decodeURIComponent(pathname.slice("/files/".length));
      const target = this.resolveSafeWorkspacePath(rel);
      if (!target || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
        sendJson(res, 404, { ok: false, error: "File not found" });
        return;
      }
      const st = fs.statSync(target);
      res.writeHead(200, {
        "Content-Type": mimeFor(target),
        "Content-Length": st.size,
        "Access-Control-Allow-Origin": "*",
      });
      if (method === "HEAD") res.end();
      else fs.createReadStream(target).pipe(res);
      return;
    }
    if (pathname.startsWith("/files/") && method === "DELETE") {
      const rel = decodeURIComponent(pathname.slice("/files/".length));
      const target = this.resolveSafeWorkspacePath(rel);
      if (!target || target === path.resolve(this.agy.workspaceDir) || !fs.existsSync(target)) {
        sendJson(res, 404, { ok: false, error: "File not found" });
        return;
      }
      fs.rmSync(target, { recursive: true, force: true });
      sendJson(res, 200, { ok: true });
      return;
    }

    // Auth routes
    if (pathname === "/auth/register" && method === "POST") {
      const r = this.accountStore.register({
        rawUsername: String(body.username ?? ""),
        password: String(body.password ?? ""),
        email: String(body.email ?? ""),
        preferredColor: String(body.color ?? ""),
        preferredAvatar: String(body.avatar ?? ""),
        preferredClientId: String(body.clientId ?? ""),
        preferredTag: String(body.tag ?? ""),
        initialSettings: (body.settings as Record<string, unknown>) ?? null,
      });
      sendJson(res, r.status, r.body);
      return;
    }
    if (pathname === "/auth/login" && method === "POST") {
      const r = this.accountStore.login(
        String(body.identifier ?? body.email ?? body.username ?? ""),
        String(body.password ?? ""),
      );
      sendJson(res, r.status, r.body);
      return;
    }
    if (pathname === "/auth/check-username" && method === "GET") {
      const u = query.get("username") ?? "";
      const exclude = query.get("excludeId") ?? "";
      sendJson(res, 200, { ok: true, available: this.accountStore.isUsernameAvailable(u, exclude) });
      return;
    }
    if (pathname === "/auth/firebase-sync" && method === "POST") {
      const r = await this.accountStore.syncFirebaseAccount({
        idTokenRaw: String(body.idToken ?? ""),
        requestedUsername: String(body.username ?? ""),
        strictClaim: Boolean(body.strictClaim),
        preferredColor: String(body.color ?? ""),
        preferredAvatar: typeof body.avatar === "string" ? body.avatar : null,
        settingsPatch: (body.settings as Record<string, unknown>) ?? null,
      });
      sendJson(res, r.status, r.body);
      return;
    }
    if (pathname === "/auth/me" && method === "GET") {
      const acc = await this.accountStore.getSessionAccount(sessionToken);
      if (!acc) sendJson(res, 401, { ok: false, error: "Not signed in" });
      else sendJson(res, 200, { ok: true, account: acc });
      return;
    }
    if (pathname === "/auth/logout" && method === "POST") {
      sendJson(res, 200, { ok: this.accountStore.logout(sessionToken) });
      return;
    }
    if (pathname === "/auth/settings" && method === "POST") {
      const r = await this.accountStore.updateSettings({
        sessionToken,
        settingsPatch: (body.settings as Record<string, unknown>) ?? null,
        newColor: String(body.color ?? ""),
        newAvatar: typeof body.avatar === "string" ? body.avatar : null,
      });
      sendJson(res, r.status, r.body);
      return;
    }
    if (pathname === "/auth/accounts" && method === "GET") {
      sendJson(res, 200, { ok: true, accounts: this.accountStore.listAccounts() });
      return;
    }
    if (pathname === "/auth/role" && method === "POST") {
      const r = await this.accountStore.setAccountRole(
        sessionToken,
        String(body.accountId ?? ""),
        String(body.role ?? ""),
        Array.isArray(body.groups) ? (body.groups as string[]) : null,
      );
      sendJson(res, r.status, r.body);
      return;
    }

    // Typing / Users / Conversations
    if (pathname === "/typing" && method === "POST") {
      const sender = this.convStore.parseSender((body.sender as Record<string, unknown>) ?? body);
      const cid = String(body.conversationId ?? "");
      if (sender && cid) {
        this.convStore.setTyping(cid, sender, body.isTyping !== false);
      }
      sendJson(res, 200, { ok: true });
      return;
    }
    if (pathname === "/typing" && method === "GET") {
      const cid = query.get("conversationId") ?? "";
      const exclude = query.get("excludeUserId") ?? "";
      sendJson(res, 200, { ok: true, typing: this.convStore.getTyping(cid, exclude) });
      return;
    }
    if (pathname === "/users" && method === "GET") {
      sendJson(res, 200, { ok: true, users: this.convStore.listUsers() });
      return;
    }
    if (pathname === "/users/profile" && method === "POST") {
      const sender = this.convStore.parseSender(body);
      if (!sender) {
        sendJson(res, 400, { ok: false, error: "Invalid user profile" });
        return;
      }
      const user = this.convStore.upsertUser(sender, Boolean(body.overwriteAvatar));
      sendJson(res, 200, { ok: true, user });
      return;
    }
    if (pathname.startsWith("/users/") && method === "DELETE") {
      const id = decodeURIComponent(pathname.slice("/users/".length));
      sendJson(res, 200, { ok: this.convStore.deleteUser(id) });
      return;
    }
    if (pathname === "/conversations" && method === "GET") {
      sendJson(res, 200, {
        ok: true,
        conversations: this.convStore.listSummaries(this.agy.conversationId),
      });
      return;
    }
    if (pathname === "/conversations/create" && method === "POST") {
      const conv = this.convStore.createConversation(
        String(body.title ?? ""),
        String(body.folder ?? ""),
      );
      sendJson(res, 200, { ok: true, conversation: conv });
      return;
    }
    if (pathname === "/conversations/rename" && method === "POST") {
      const ok = this.convStore.renameConversation(
        String(body.id ?? body.conversationId ?? ""),
        String(body.title ?? ""),
      );
      sendJson(res, ok ? 200 : 404, { ok });
      return;
    }
    if (pathname === "/conversations/folder" && method === "POST") {
      const ok = this.convStore.setConversationFolder(
        String(body.id ?? body.conversationId ?? ""),
        String(body.folder ?? ""),
      );
      sendJson(res, ok ? 200 : 404, { ok });
      return;
    }
    if (pathname.startsWith("/conversations/") && method === "GET") {
      const id = decodeURIComponent(pathname.slice("/conversations/".length));
      const conv = this.convStore.getConversation(id);
      if (!conv) sendJson(res, 404, { ok: false, error: "Conversation not found" });
      else sendJson(res, 200, { ok: true, conversation: conv });
      return;
    }
    if (pathname.startsWith("/conversations/") && method === "DELETE") {
      const id = decodeURIComponent(pathname.slice("/conversations/".length));
      sendJson(res, 200, { ok: this.convStore.deleteConversation(id) });
      return;
    }

    // Direct CLI / browser relay / lifecycle
    if (pathname === "/agy" && method === "POST") {
      const args = Array.isArray(body.args)
        ? body.args.map((a) => String(a))
        : String(body.command ?? "")
            .trim()
            .split(/\s+/)
            .filter(Boolean);
      const output = await this.agy.runDirectCli(args);
      sendJson(res, 200, { ok: true, output });
      return;
    }
    if (pathname === "/browser/tool" && method === "POST") {
      const name = String(body.name ?? "");
      const args = (body.args as Record<string, unknown>) ?? {};
      const [ok, output] = await this.browserRelay.executeTool(name, args);
      sendJson(res, ok ? 200 : 502, { ok, output });
      return;
    }
    if (pathname === "/reset" && method === "POST") {
      this.agy.closeProcess(false);
      sendJson(res, 200, { ok: true });
      return;
    }
    if (pathname === "/reload" && method === "POST") {
      this.agy.closeProcess(true);
      sendJson(res, 200, { ok: true });
      return;
    }

    // Streaming SSE chat endpoint
    if (pathname === "/chat" && method === "POST") {
      const userText = String(body.prompt ?? body.message ?? body.text ?? "");
      const reqCid = typeof body.conversationId === "string" ? body.conversationId : null;
      const model = typeof body.model === "string" ? body.model : null;
      const priorMessages = Array.isArray(body.messages) ? (body.messages as ChatMessage[]) : null;
      const sender = this.convStore.parseSender(
        (body.sender as Record<string, unknown>) ?? null,
      );
      const userOnly = Boolean(body.userOnly);

      if (userOnly) {
        const cid = this.convStore.appendUserOnlyMessage(reqCid, userText, sender, priorMessages);
        sendJson(res, 200, { ok: true, conversationId: cid, userOnly: true });
        return;
      }

      res.writeHead(200, {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "Access-Control-Allow-Origin": "*",
        "X-Accel-Buffering": "no",
      });

      const writeEvent = (obj: Record<string, unknown>) => {
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify(obj)}\n\n`);
        }
      };

      const turnKey = this.convStore.startTurn(reqCid, userText, priorMessages, sender, true);
      writeEvent({ type: "start", conversationId: turnKey });

      try {
        const result = await this.agy.runTurn({
          prompt: userText,
          model,
          conversationId: reqCid,
          onEvent: (ev) => {
            this.convStore.updateLiveTurn(turnKey, ev);
            writeEvent(ev);
          },
        });
        this.convStore.finishTurn({
          turnKey,
          finalConversationId: result.conversationId ?? turnKey,
          userText,
          reply: result.reply,
          tools: result.tools,
          priorMessages,
          sender,
        });
        writeEvent({
          type: "done",
          conversationId: result.conversationId ?? turnKey,
          reply: result.reply,
        });
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        this.convStore.finishTurn({
          turnKey,
          finalConversationId: turnKey,
          userText,
          reply: `Error: ${msg}`,
          priorMessages,
          sender,
        });
        writeEvent({ type: "error", error: msg });
      } finally {
        if (!res.writableEnded) res.end();
      }
      return;
    }

    sendJson(res, 404, { ok: false, error: `Not found: ${method} ${pathname}` });
  }
}

import { createCipheriv, createDecipheriv, createHash, randomBytes, randomUUID } from "crypto";

/**
 * Encrypted ntfy.sh relay client matching Atmosphere-slideout/background.js (`ag-browser-dom-*`).
 * 1:1 port of BrowserRelayClient.kt using Node crypto AES-256-GCM.
 */
const NTFY_BASE = "https://ntfy.sh";
const CHUNK_SIZE = 2800;

export const BROWSER_TOOL_NAMES = new Set<string>([
  "list_tabs",
  "read_page",
  "click_element",
  "type_text",
  "scroll_page",
  "navigate",
  "query_dom",
  "inspect_dom",
  "edit_dom",
  "undo_dom",
  "inject_css",
]);

function sha256(input: string): Buffer {
  return createHash("sha256").update(input, "utf8").digest();
}

function sha256Hex(input: string): string {
  return sha256(input).toString("hex");
}

function encryptPayload(key: Buffer, payload: Record<string, unknown>): string {
  const iv = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", key, iv);
  const plain = Buffer.from(JSON.stringify(payload), "utf8");
  const ct = Buffer.concat([cipher.update(plain), cipher.final()]);
  const tag = cipher.getAuthTag(); // 16 bytes, appended after ciphertext like Java AES/GCM/NoPadding
  return Buffer.concat([iv, ct, tag]).toString("base64");
}

function decryptPayload(key: Buffer, b64: string): Record<string, unknown> {
  const blob = Buffer.from(b64.trim(), "base64");
  if (blob.length < 28) throw new Error("Ciphertext too short");
  const iv = blob.subarray(0, 12);
  const tag = blob.subarray(blob.length - 16);
  const ct = blob.subarray(12, blob.length - 16);
  const decipher = createDecipheriv("aes-256-gcm", key, iv);
  decipher.setAuthTag(tag);
  const plain = Buffer.concat([decipher.update(ct), decipher.final()]);
  return JSON.parse(plain.toString("utf8"));
}

export class BrowserRelayClient {
  static readonly BROWSER_TOOL_NAMES = BROWSER_TOOL_NAMES;

  constructor(private readonly getToken: () => string) {}

  async executeTool(
    name: string,
    args: Record<string, unknown>,
    timeoutMs = 16_000,
  ): Promise<[boolean, string]> {
    const token = (this.getToken() ?? "").trim();
    if (!token) {
      return [false, "Browser relay unavailable: World Token not initialized."];
    }
    const key = sha256(`ag-browser-dom-key:${token}`);
    const cmdTopic = "agb-" + sha256Hex(`ag-browser-dom-cmd:${token}`).slice(0, 24);
    const resTopic = "agb-" + sha256Hex(`ag-browser-dom-res:${token}`).slice(0, 24);
    const reqId = "req_" + randomUUID().replace(/-/g, "").slice(0, 12);

    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeoutMs);
    const chunks = new Map<number, string>();
    let expectedTotal = -1;
    let streamError = "";

    const listenPromise = (async (): Promise<Record<string, unknown> | null> => {
      try {
        const res = await fetch(`${NTFY_BASE}/${resTopic}/json?since=now`, {
          headers: { Accept: "application/x-ndjson" },
          signal: ac.signal,
        });
        if (!res.ok || !res.body) {
          streamError = `HTTP ${res.status}`;
          return null;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split(/\r?\n/);
          buf = lines.pop() ?? "";
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed) continue;
            let msgJson: Record<string, unknown>;
            try {
              msgJson = JSON.parse(trimmed);
            } catch {
              continue;
            }
            if (msgJson.event !== "message") continue;
            const raw = String(msgJson.message ?? "");
            const idx1 = raw.indexOf(":");
            const idx2 = idx1 >= 0 ? raw.indexOf(":", idx1 + 1) : -1;
            const idx3 = idx2 >= 0 ? raw.indexOf(":", idx2 + 1) : -1;
            if (idx1 < 0 || idx2 < 0 || idx3 < 0) continue;
            const rId = raw.slice(0, idx1);
            if (rId !== reqId) continue;
            const idx = Number.parseInt(raw.slice(idx1 + 1, idx2), 10);
            const total = Number.parseInt(raw.slice(idx2 + 1, idx3), 10);
            if (!Number.isFinite(idx) || !Number.isFinite(total) || total <= 0) continue;
            expectedTotal = total;
            chunks.set(idx, raw.slice(idx3 + 1));
            if (chunks.size >= expectedTotal) {
              let combined = "";
              for (let i = 0; i < expectedTotal; i++) combined += chunks.get(i) ?? "";
              ac.abort();
              return decryptPayload(key, combined);
            }
          }
        }
        return null;
      } catch (e) {
        if (!ac.signal.aborted) {
          streamError = e instanceof Error ? e.message : String(e);
        }
        return null;
      }
    })();

    try {
      // Brief pause so SSE/NDJSON subscription connects before publishing command
      await new Promise((r) => setTimeout(r, 150));
      const enc = encryptPayload(key, { id: reqId, name, args });
      const total = Math.max(1, Math.ceil(enc.length / CHUNK_SIZE));
      for (let i = 0; i < total; i++) {
        const body = `${reqId}:${i}:${total}:${enc.slice(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE)}`;
        const postRes = await fetch(`${NTFY_BASE}/${cmdTopic}`, {
          method: "POST",
          headers: { "Content-Type": "text/plain; charset=utf-8" },
          body,
        });
        if (!postRes.ok) {
          ac.abort();
          return [false, `Browser relay publish failed (HTTP ${postRes.status}).`];
        }
      }

      const result = await listenPromise;
      if (!result) {
        const errNote = streamError ? ` (${streamError})` : "";
        return [
          false,
          `Browser extension did not respond within ${Math.round(timeoutMs / 1000)}s${errNote}. Make sure the Atmosphere Slideout extension is open and paired in Chrome.`,
        ];
      }
      const ok = result.ok !== false;
      const formatted = JSON.stringify(result, null, 2);
      const clipped = formatted.length > 20_000 ? `${formatted.slice(0, 20_000)}\n… [truncated]` : formatted;
      return [ok, clipped];
    } catch (e) {
      ac.abort();
      return [false, `Browser relay error: ${e instanceof Error ? e.message : String(e)}`];
    } finally {
      clearTimeout(timer);
    }
  }
}

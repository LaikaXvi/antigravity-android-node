import { createHash, createHmac, randomBytes } from "crypto";

/**
 * Pairing code, short-link rendezvous, and HMAC-signed tunnel beacon helpers.
 * 1:1 port of PairingHelper.kt (QR bitmap/ZXing stays in UI/Electron renderer if needed).
 */
export interface ShortPairResult {
  code: string;
  shortUrl: string;
  provider: string;
  expiresInSec: number;
}

export interface ParsedPairing {
  url: string;
  token: string;
  name?: string;
  lanUrl?: string;
}

const CLEAN_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789";

const PRIVATE_HOST_RE =
  /^https?:\/\/(127\.0\.0\.1|localhost|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|\[(::1|fc|fd|fe80))/i;

function generateCleanCode6(): string {
  const bytes = randomBytes(6);
  let out = "";
  for (let i = 0; i < 6; i++) {
    out += CLEAN_ALPHABET[bytes[i] % CLEAN_ALPHABET.length];
  }
  return out;
}

function sha256Hex(input: string): string {
  return createHash("sha256").update(input, "utf8").digest("hex");
}

function hmacSha256Hex(secret: string, message: string): string {
  return createHmac("sha256", secret).update(message, "utf8").digest("hex");
}

function base64UrlEncode(str: string): string {
  return Buffer.from(str, "utf8")
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
}

function base64UrlDecode(b64: string): string {
  let normalized = b64.replace(/-/g, "+").replace(/_/g, "/");
  const rem = normalized.length % 4;
  if (rem !== 0) normalized += "=".repeat(4 - rem);
  return Buffer.from(normalized, "base64").toString("utf8");
}

export function isNonLoopbackLanUrl(lanUrl: string | null | undefined): string | null {
  const clean = (lanUrl ?? "").trim();
  if (!clean) return null;
  if (
    clean.startsWith("http://") &&
    !clean.startsWith("http://127.0.0.1") &&
    !clean.startsWith("http://localhost")
  ) {
    return clean;
  }
  return null;
}

export function encodePayload(
  endpointUrl: string,
  token: string,
  name = "Windows Node",
  lanUrl?: string | null,
): string {
  const obj: Record<string, string> = {
    url: endpointUrl,
    token,
    name,
  };
  const cleanLan = isNonLoopbackLanUrl(lanUrl);
  if (cleanLan && cleanLan !== endpointUrl) {
    obj.lanUrl = cleanLan;
  }
  return base64UrlEncode(JSON.stringify(obj));
}

export function buildPairCode(
  endpointUrl: string,
  token: string,
  name = "Windows Node",
  lanUrl?: string | null,
): string {
  return `atmpair://${encodePayload(endpointUrl, token, name, lanUrl)}`;
}

export function buildPairUrl(
  endpointUrl: string,
  token: string,
  name = "Windows Node",
  lanUrl?: string | null,
): string {
  const base = endpointUrl.replace(/\/chat$/, "").replace(/\/$/, "");
  return `${base}/pair#${encodePayload(endpointUrl, token, name, lanUrl)}`;
}

export function buildShareText(
  endpointUrl: string,
  token: string,
  label = "Atmosphere",
  lanUrl?: string | null,
): string {
  const code = buildPairCode(endpointUrl, token, label, lanUrl);
  const url = buildPairUrl(endpointUrl, token, label, lanUrl);
  return `${label} — Quick Pair\n${code}\n\nBrowser / Sidebar link:\n${url}`;
}

export function parsePairingString(raw: string): [string, string] | null {
  const parsed = parsePairingDetails(raw);
  return parsed ? [parsed.url, parsed.token] : null;
}

export function parsePairingDetails(raw: string): ParsedPairing | null {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return null;

  // 1. atmpair://<b64> (or legacy agpair://<b64>) or https://.../pair#<b64>
  const agMatch = /(?:atm|ag)pair:\/\/([A-Za-z0-9_\-+/=]+)/i.exec(trimmed)?.[1];
  const fragMatch = /\/pair#([A-Za-z0-9_\-+/=]+)/.exec(trimmed)?.[1];
  const b64 = agMatch || fragMatch;
  if (b64) {
    try {
      const obj = JSON.parse(base64UrlDecode(b64));
      const u = String(obj.url || obj.endpointUrl || "");
      const t = String(obj.token || obj.apiKey || "");
      if (u.startsWith("http")) {
        return {
          url: u,
          token: t,
          name: typeof obj.name === "string" ? obj.name : undefined,
          lanUrl: typeof obj.lanUrl === "string" ? obj.lanUrl : undefined,
        };
      }
    } catch {
      /* ignore invalid base64/json */
    }
  }

  // 2. Raw JSON
  if (trimmed.startsWith("{")) {
    try {
      const obj = JSON.parse(trimmed);
      const u = String(obj.url || obj.endpointUrl || "");
      const t = String(obj.token || obj.apiKey || "");
      if (u.startsWith("http")) {
        return {
          url: u,
          token: t,
          name: typeof obj.name === "string" ? obj.name : undefined,
          lanUrl: typeof obj.lanUrl === "string" ? obj.lanUrl : undefined,
        };
      }
    } catch {
      /* ignore */
    }
  }

  // 3. Two-line "https://.../chat\nToken: ..."
  const urlMatch = /https?:\/\/\S+/.exec(trimmed)?.[0];
  const tokMatch = /Token:\s*(\S+)/i.exec(trimmed)?.[1];
  if (urlMatch && tokMatch) return { url: urlMatch, token: tokMatch };

  return null;
}

export function deriveTunnelBeaconTopic(token: string): string {
  const digest = sha256Hex(`atmosphere-tunnel-beacon-v1:${token.trim()}`);
  return `atmsync-${digest.slice(0, 24)}`;
}

export function buildSignedBeaconPayload(
  endpointUrl: string,
  token: string,
  lanUrl?: string | null,
  tsMs: number = Date.now(),
): string | null {
  const cleanUrl = endpointUrl.trim().replace(/\/+$/, "");
  const cleanTok = token.trim();
  if (!cleanUrl.startsWith("https://") || !cleanTok) return null;
  const finalUrl = cleanUrl.endsWith("/chat") ? cleanUrl : `${cleanUrl}/chat`;
  const sig = hmacSha256Hex(cleanTok, `${finalUrl}|${tsMs}`);
  const cleanLanRaw = isNonLoopbackLanUrl(lanUrl)?.replace(/\/+$/, "") ?? null;
  const cleanLan = cleanLanRaw
    ? cleanLanRaw.endsWith("/chat")
      ? cleanLanRaw
      : `${cleanLanRaw}/chat`
    : null;
  const payload: Record<string, unknown> = {
    v: 1,
    url: finalUrl,
    ts: tsMs,
    sig,
  };
  if (cleanLan) {
    payload.lanUrl = cleanLan;
    payload.lanSig = hmacSha256Hex(cleanTok, `${cleanLan}|${tsMs}`);
  }
  return JSON.stringify(payload);
}

async function httpRequest(
  urlStr: string,
  opts: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
    timeoutMs?: number;
  } = {},
): Promise<{ status: number; body: string; location: string }> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), opts.timeoutMs ?? 10_000);
  try {
    const res = await fetch(urlStr, {
      method: opts.method ?? "GET",
      headers: {
        "User-Agent": "atmosphere/1.0",
        ...(opts.headers ?? {}),
      },
      body: opts.body,
      redirect: "manual",
      signal: ctrl.signal,
    });
    const text = await res.text().catch(() => "");
    return { status: res.status, body: text.trim(), location: res.headers.get("location") ?? "" };
  } finally {
    clearTimeout(timer);
  }
}

export async function publishTunnelBeacon(
  endpointUrl: string,
  token: string,
  _lanUrl?: string | null,
): Promise<boolean> {
  const cleanTok = token.trim();
  // Privacy: never broadcast local/LAN IPs to external ntfy.sh topics.
  const payload = buildSignedBeaconPayload(endpointUrl, cleanTok, null);
  if (!payload) return false;
  try {
    const topic = deriveTunnelBeaconTopic(cleanTok);
    const { status } = await httpRequest(`https://ntfy.sh/${topic}`, {
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8", "X-Cache": "yes" },
      body: payload,
      timeoutMs: 8_000,
    });
    return status >= 200 && status < 300;
  } catch {
    return false;
  }
}

export async function createShortPairLink(
  endpointUrl: string,
  token: string,
  label = "Atmosphere",
  _isLocalNode = false,
  _lanUrl?: string | null,
): Promise<ShortPairResult> {
  if (PRIVATE_HOST_RE.test(endpointUrl.trim())) {
    return {
      code: "",
      shortUrl: "LAN only — use QR / atmpair://",
      provider: "local-only",
      expiresInSec: 0,
    };
  }
  const pairUrl = buildPairUrl(endpointUrl, token, label, null);
  const pairCode = buildPairCode(endpointUrl, token, label, null);
  const encoded = encodeURIComponent(pairUrl);
  const preferredCode = generateCleanCode6();

  // 1. Primary: spoo.me
  for (const alias of [preferredCode, ""]) {
    try {
      const form = alias ? `url=${encoded}&alias=${alias}` : `url=${encoded}`;
      const { status, body } = await httpRequest("https://spoo.me/", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/x-www-form-urlencoded",
        },
        body: form,
      });
      if (status >= 200 && status < 300 && body.startsWith("{")) {
        const shortUrl = String(JSON.parse(body).short_url ?? "").trim();
        const slug = shortUrl.split("/").pop()?.trim() ?? "";
        if (shortUrl.includes("spoo.me/") && slug.length >= 1 && slug.length <= 6) {
          httpRequest(`https://ntfy.sh/atmpair-${slug.toLowerCase()}`, {
            method: "POST",
            headers: { "Content-Type": "text/plain; charset=utf-8", "X-Cache": "yes" },
            body: pairCode,
            timeoutMs: 5_000,
          }).catch(() => {});
          return { code: slug, shortUrl: `spoo.me/${slug}`, provider: "spoo.me", expiresInSec: 900 };
        }
      }
    } catch {
      /* try next */
    }
  }

  // 2. Universal fallback: ntfy.sh
  try {
    const { status } = await httpRequest(`https://ntfy.sh/atmpair-${preferredCode}`, {
      method: "POST",
      headers: { "Content-Type": "text/plain; charset=utf-8", "X-Cache": "yes" },
      body: pairCode,
    });
    if (status >= 200 && status < 300) {
      return {
        code: preferredCode,
        shortUrl: `Type code ${preferredCode}`,
        provider: "ntfy.sh",
        expiresInSec: 900,
      };
    }
  } catch {
    /* try next */
  }

  // 3. Secondary fallback: dpaste.org
  try {
    const form = `content=${encodeURIComponent(pairCode)}&expires=3600&format=url`;
    const { status, body } = await httpRequest("https://dpaste.org/api/", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: form,
    });
    const shortUrl = (body.split(/\r?\n/)[0] ?? "").trim().replace(/\/+$/, "");
    const slug = shortUrl.split("/").pop()?.trim() ?? "";
    if (status >= 200 && status < 300 && shortUrl.includes("dpaste.org/") && slug.length >= 1 && slug.length <= 6) {
      return { code: slug, shortUrl: `dpaste.org/${slug}`, provider: "dpaste.org", expiresInSec: 900 };
    }
  } catch {
    /* fall through */
  }

  throw new Error("Could not reach pairing relay — check internet connection or use QR.");
}

async function redeemTicketUrl(ticketUrl: string): Promise<[string, string] | null> {
  const sep = ticketUrl.includes("?") ? "&" : "?";
  const { status, body } = await httpRequest(`${ticketUrl}${sep}format=json`, {
    headers: { Accept: "application/json" },
  });
  if (status >= 200 && status < 300 && body.startsWith("{")) {
    const obj = JSON.parse(body);
    const u = String(obj.url || obj.endpointUrl || "");
    const t = String(obj.token || obj.apiKey || "");
    if (u.startsWith("http")) return [u, t];
  }
  return null;
}

async function expandSpooMe(slug: string): Promise<string | null> {
  const enc = encodeURIComponent(slug);
  try {
    const { status, body } = await httpRequest(`https://spoo.me/stats/${enc}`, {
      method: "POST",
      headers: { Accept: "application/json" },
      timeoutMs: 8_000,
    });
    if (status >= 200 && status < 300 && body.startsWith("{")) {
      const u = String(JSON.parse(body).url ?? "");
      if (u.startsWith("http")) return u;
    }
  } catch {
    /* fallback below */
  }
  try {
    const { location } = await httpRequest(`https://spoo.me/${enc}`, { timeoutMs: 8_000 });
    return location.startsWith("http") ? location : null;
  } catch {
    return null;
  }
}

async function expandNtfy(code6: string): Promise<string | null> {
  const enc = encodeURIComponent(code6.toLowerCase());
  const topics = [`atmpair-${enc}`, `agpair-${enc}`];
  const pollOnce = async (): Promise<string | null> => {
    for (const topic of topics) {
      try {
        const { status, body } = await httpRequest(`https://ntfy.sh/${topic}/json?poll=1&since=all`, {
          headers: { Accept: "application/x-ndjson" },
          timeoutMs: 8_000,
        });
        if (status < 200 || status >= 300 || !body) continue;
        let latest: string | null = null;
        for (const line of body.split(/\r?\n/)) {
          const t = line.trim();
          if (!t.startsWith("{")) continue;
          try {
            const obj = JSON.parse(t);
            if (obj.event === "message") {
              const msg = String(obj.message ?? "").trim();
              if (msg.startsWith("http") || msg.startsWith("atmpair://") || msg.startsWith("agpair://")) {
                latest = msg;
              }
            }
          } catch {
            /* skip */
          }
        }
        if (latest) return latest;
      } catch {
        /* try next */
      }
    }
    return null;
  };
  return (await pollOnce()) ?? (await new Promise((r) => setTimeout(r, 1200)).then(pollOnce));
}

async function expandDpaste(slug: string): Promise<string | null> {
  try {
    const { status, body } = await httpRequest(`https://dpaste.org/${encodeURIComponent(slug)}/raw`, {
      timeoutMs: 8_000,
    });
    const expanded = (body.split(/\r?\n/)[0] ?? "").trim();
    if (
      status >= 200 &&
      status < 300 &&
      (expanded.startsWith("http") || expanded.startsWith("atmpair://") || expanded.startsWith("agpair://"))
    ) {
      return expanded;
    }
  } catch {
    /* ignore */
  }
  return null;
}

export async function resolvePairingInput(raw: string): Promise<[string, string] | null> {
  const direct = parsePairingString(raw);
  if (direct) return direct;
  const trimmed = (raw ?? "").trim();
  if (!trimmed) return null;

  const directTicket = /https?:\/\/\S+\/p\/[A-Za-z0-9_-]+/.exec(trimmed)?.[0];
  if (directTicket) {
    try {
      return await redeemTicketUrl(directTicket);
    } catch {
      return null;
    }
  }

  let expandedUrl: string | null = null;
  const spooMatch = /(?:https?:\/\/)?(?:www\.)?spoo\.me\/([A-Za-z0-9_-]{1,12})/i.exec(trimmed);
  const dpasteMatch = /(?:https?:\/\/)?(?:www\.)?dpaste\.org\/([A-Za-z0-9_-]{1,12})/i.exec(trimmed);
  const hintCodeMatch =
    /(?:pair\s*code\s*:|wi-fi\s*code\s*[·:-]\s*(?:type\s+)?|type(?:\s+code)?\s+)\s*([A-Za-z0-9]{4,6})\b/i.exec(
      trimmed,
    );

  if (spooMatch) {
    const slug = spooMatch[1];
    expandedUrl =
      (await expandSpooMe(slug)) ??
      (slug !== slug.toLowerCase() ? await expandSpooMe(slug.toLowerCase()) : null) ??
      (await expandNtfy(slug.toLowerCase()));
  } else if (dpasteMatch) {
    expandedUrl = await expandDpaste(dpasteMatch[1]);
  } else if (/^[A-Za-z0-9]{4,6}$/.test(trimmed) || hintCodeMatch) {
    const code = /^[A-Za-z0-9]{4,6}$/.test(trimmed) ? trimmed : hintCodeMatch![1];
    const lower = code.toLowerCase();
    expandedUrl =
      (await expandSpooMe(code)) ??
      (lower !== code ? await expandSpooMe(lower) : null) ??
      (await expandNtfy(lower)) ??
      (await expandDpaste(code));
  }

  if (!expandedUrl) return null;
  const parsed = parsePairingString(expandedUrl);
  if (parsed) return parsed;
  if (expandedUrl.includes("/p/")) {
    try {
      return await redeemTicketUrl(expandedUrl);
    } catch {
      return null;
    }
  }
  return null;
}

export const PairingHelper = {
  encodePayload,
  buildPairCode,
  buildPairUrl,
  buildShareText,
  parsePairingString,
  parsePairingDetails,
  deriveTunnelBeaconTopic,
  buildSignedBeaconPayload,
  publishTunnelBeacon,
  createShortPairLink,
  resolvePairingInput,
  isNonLoopbackLanUrl,
};

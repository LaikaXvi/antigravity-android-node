import { NodeLog } from "./nodeLog";

/**
 * Cleans AGY/PTY output so the terminal UI never fills with unreadable TUI goop,
 * converts ANSI SGR color sequences to clean HTML spans, and routes interactive user input.
 * 1:1 port of AgyConsoleHandler.kt.
 */
export interface ConsoleLine {
  html: string;
  cssClass: string;
  plain: string;
}

export type ConsoleListener = (line: ConsoleLine) => void;

const MAX_LINES = 2500;

const NON_SGR_CSI = /\u001B\[[0-9;?]*[A-LN-Za-ln-z]/g;
const OSC_SEQ = /\u001B\][^\u0007\u001B]*(?:\u0007|\u001B\\)/g;
const SGR_SEQ = /\u001B\[([0-9;]*)m/g;
const BOX_BORDER_ONLY = /^[\s\u2500-\u25FF\u2800-\u28FF•·_\-=|/\\<>~`'^()\[\]{}+#@:;.,]+$/;
const BLOCK_OR_BOX_CHARS = /[\u2500-\u259F]/g;
const ART_SYMBOL_CHARS = /[\u2500-\u25FF\u2800-\u28FF/\\|_\-=+*~^`'".,:;()\[\]{}#@<>·•]/g;
const URL_REGEX = /https:\/\/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+/g;
const LOG_PREFIX_REGEX = /^(\[\d{2}:\d{2}:\d{2}\])\s*(\[[a-zA-Z0-9_-]+\])?\s*(.*)$/;

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function linkify(escaped: string): string {
  return escaped.replace(URL_REGEX, (u) => `<a href="${u}">${u}</a>`);
}

function ansiToHtml(input: string): string {
  let out = "";
  let lastIdx = 0;
  let openSpan = false;
  SGR_SEQ.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = SGR_SEQ.exec(input)) !== null) {
    if (match.index > lastIdx) {
      out += linkify(escapeHtml(input.slice(lastIdx, match.index)));
    }
    if (openSpan) {
      out += "</span>";
      openSpan = false;
    }
    const codes = match[1]
      .split(";")
      .map((s) => (s === "" ? NaN : Number.parseInt(s, 10)))
      .filter((n) => Number.isFinite(n));
    const classes: string[] = [];
    for (const c of codes) {
      switch (c) {
        case 0:
          classes.length = 0;
          break;
        case 1:
          classes.push("ansi-bold");
          break;
        case 2:
          classes.push("ansi-dim");
          break;
        case 30:
        case 90:
          classes.push("ansi-muted");
          break;
        case 31:
        case 91:
          classes.push("ansi-red");
          break;
        case 32:
        case 92:
          classes.push("ansi-green");
          break;
        case 33:
        case 93:
          classes.push("ansi-yellow");
          break;
        case 34:
        case 94:
          classes.push("ansi-blue");
          break;
        case 35:
        case 95:
          classes.push("ansi-magenta");
          break;
        case 36:
        case 96:
          classes.push("ansi-cyan");
          break;
      }
    }
    if (classes.length > 0) {
      out += `<span class="${classes.join(" ")}">`;
      openSpan = true;
    }
    lastIdx = match.index + match[0].length;
  }

  if (lastIdx < input.length) {
    out += linkify(escapeHtml(input.slice(lastIdx)));
  }
  if (openSpan) out += "</span>";
  return out;
}

function isNoisyLine(plain: string): boolean {
  if (plain.includes("logging before google.Init")) return true;
  if (plain.includes("https://")) return false;
  const m = LOG_PREFIX_REGEX.exec(plain);
  const tagLow = (m?.[2] ?? "").toLowerCase();
  if (tagLow === "[mind]" || tagLow === "[tool]" || tagLow === "[python]" || tagLow === "[sh]" || tagLow === "[web]") {
    return false;
  }
  if (BOX_BORDER_ONLY.test(plain)) return true;
  const boxMatches = plain.match(BLOCK_OR_BOX_CHARS);
  if (boxMatches && boxMatches.length >= 3) return true;
  const body = (m?.[3] ?? plain).trim();
  if (!body) return true;
  const nonWs = body.replace(/\s+/g, "");
  if (nonWs.length >= 4) {
    const artMatches = nonWs.match(ART_SYMBOL_CHARS);
    const artCount = artMatches ? artMatches.length : 0;
    if ((artCount * 100) / nonWs.length >= 55) return true;
  }
  return false;
}

function formatStructuredLine(piece: string): string {
  const m = LOG_PREFIX_REGEX.exec(piece);
  if (!m) return ansiToHtml(piece);
  const ts = m[1];
  const tag = m[2] ?? "";
  const rest = m[3] ?? "";
  let sb = `<span class="sol-ts">${escapeHtml(ts)}</span> `;
  if (tag) {
    const tagLow = tag.toLowerCase();
    let tagCls = "sol-orange";
    if (tagLow === "[auth]") tagCls = "sol-blue";
    else if (tagLow === "[tunnel]" || tagLow === "[web]") tagCls = "sol-cyan";
    else if (tagLow === "[node]" || tagLow === "[tool]") tagCls = "sol-green";
    else if (tagLow === "[mcp]" || tagLow === "[python]") tagCls = "sol-violet";
    else if (tagLow === "[bin]" || tagLow === "[warn]" || tagLow === "[sh]") tagCls = "sol-yellow";
    else if (tagLow === "[err]" || tagLow === "[error]") tagCls = "sol-red";
    sb += `<span class="sol-tag ${tagCls}">${escapeHtml(tag)}</span> `;
  }
  sb += ansiToHtml(rest);
  return sb;
}

export class AgyConsole {
  private readonly buffer: ConsoleLine[] = [];
  private readonly listeners = new Set<ConsoleListener>();
  private lastCleanText = "";

  emitRaw(raw: string, defaultClass = ""): void {
    const stripped = raw
      .replace(NON_SGR_CSI, "")
      .replace(OSC_SEQ, "")
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n");

    const firstLinePlain = (stripped.split("\n")[0] ?? "").replace(SGR_SEQ, "").trim();
    const headerMatch = LOG_PREFIX_REGEX.exec(firstLinePlain);
    const inheritedPrefix =
      headerMatch && (headerMatch[2] ?? "").toLowerCase() === "[mind]"
        ? `${headerMatch[1]} [mind] `
        : "";

    const pieces = stripped.split("\n");
    for (let idx = 0; idx < pieces.length; idx++) {
      const rawPiece = pieces[idx];
      const rawPlain = rawPiece.replace(SGR_SEQ, "").trim();
      const piece =
        idx > 0 && inheritedPrefix && rawPiece.trim() && !LOG_PREFIX_REGEX.test(rawPlain)
          ? `${inheritedPrefix}  ${rawPiece}`
          : rawPiece;
      const plain = piece.replace(SGR_SEQ, "").trim();
      if (!plain) continue;
      if (!inheritedPrefix && isNoisyLine(plain)) continue;

      const pm = LOG_PREFIX_REGEX.exec(plain);
      const dedupKey = pm ? `${pm[2] ?? ""} ${pm[3] ?? ""}`.trim() : plain;
      if (dedupKey === this.lastCleanText) continue;
      this.lastCleanText = dedupKey;

      const lower = plain.toLowerCase();
      let cls = defaultClass;
      if (!cls) {
        if (lower.includes("error") || lower.includes("err ") || lower.includes("failed")) {
          cls = "line-err";
        } else if (lower.includes("warn")) {
          cls = "line-warn";
        } else if (
          lower.includes("live:") ||
          lower.includes("ready!") ||
          lower.includes("signed in") ||
          lower.includes("running") ||
          lower.includes("paired to")
        ) {
          cls = "line-ok";
        }
      }
      this.push({ html: formatStructuredLine(piece.trimEnd()), cssClass: cls, plain });
    }
  }

  emitLink(label: string, url: string): void {
    const html = `<a href="${escapeHtml(url)}">${escapeHtml(label)}</a>`;
    this.push({ html, cssClass: "line-in", plain: `${label} (${url})` });
  }

  emitUserEcho(text: string): void {
    const shown =
      text === ""
        ? "↵"
        : (text.startsWith("4/0A") || text.startsWith("4%2F0A")) && text.length > 20
          ? "(OAuth code submitted)"
          : text;
    this.push({
      html: `<span class="sol-prompt">agy@node:~$</span> ${escapeHtml(shown)}`,
      cssClass: "line-in",
      plain: `agy@node:~$ ${shown}`,
    });
  }

  snapshot(): ConsoleLine[] {
    return [...this.buffer];
  }

  clear(): void {
    this.buffer.length = 0;
    this.lastCleanText = "";
  }

  subscribe(listener: ConsoleListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  unsubscribe(listener: ConsoleListener): void {
    this.listeners.delete(listener);
  }

  private push(line: ConsoleLine): void {
    if (this.buffer.length >= MAX_LINES) this.buffer.shift();
    this.buffer.push(line);
    for (const l of this.listeners) {
      try {
        l(line);
      } catch {
        /* ignore */
      }
    }
  }
}

export const AgyConsoleHandler = new AgyConsole();
NodeLog.setConsoleSink((entry) => AgyConsoleHandler.emitRaw(entry));

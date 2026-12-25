/**
 * Conversational intent-to-action decomposition harness for local on-device GGUF models.
 * 1:1 TypeScript port of ConversationalHarness.kt (org.json -> plain objects/arrays).
 *
 * Regex source strings are kept verbatim from Kotlin (Java regex syntax that is also valid JS).
 */
import * as fs from "fs";
import * as path from "path";

// ---- org.json-style helpers (JSONObject/JSONArray -> plain objects) ----
export type JSONObject = { [key: string]: any };
export type JSONArray = any[];

function isObj(v: any): v is JSONObject {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}
/** org.json optString(key): "" when missing/null, else string coercion. */
export function optString(o: JSONObject | null | undefined, key: string, def = ""): string {
  if (!o || !(key in o)) return def;
  const v = o[key];
  if (v === null || v === undefined) return def;
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
export function optJSONObject(o: JSONObject | JSONArray | null | undefined, k: string | number): JSONObject | null {
  if (o === null || o === undefined) return null;
  const v = (o as any)[k];
  return isObj(v) ? v : null;
}
export function optJSONArray(o: JSONObject | JSONArray | null | undefined, k: string | number): JSONArray | null {
  if (o === null || o === undefined) return null;
  const v = (o as any)[k];
  return Array.isArray(v) ? v : null;
}
export function optInt(o: JSONObject | null | undefined, key: string, def = 0): number {
  if (!o) return def;
  const v = o[key];
  if (typeof v === "number") return Math.trunc(v);
  if (typeof v === "string" && v.trim() !== "" && !isNaN(Number(v))) return Math.trunc(Number(v));
  return def;
}
export function optBoolean(o: JSONObject | null | undefined, key: string, def = false): boolean {
  if (!o) return def;
  const v = o[key];
  if (typeof v === "boolean") return v;
  if (typeof v === "string") {
    if (v.toLowerCase() === "true") return true;
    if (v.toLowerCase() === "false") return false;
  }
  return def;
}

// ---- Kotlin Regex helpers ----
function rx(src: string, flags = ""): RegExp {
  return new RegExp(src, flags);
}
const IC = "i";
function containsMatch(re: RegExp, s: string): boolean {
  return new RegExp(re.source, re.flags.replace(/[gy]/g, "")).test(s);
}
/** Kotlin Regex.matches (entire input). */
function fullMatch(re: RegExp, s: string): boolean {
  return new RegExp("^(?:" + re.source + ")$", re.flags.replace(/[gy]/g, "")).test(s);
}
function findAll(re: RegExp, s: string): RegExpMatchArray[] {
  const flags = re.flags.includes("g") ? re.flags : re.flags + "g";
  return Array.from(s.matchAll(new RegExp(re.source, flags)));
}
function find(re: RegExp, s: string): RegExpMatchArray | null {
  return new RegExp(re.source, re.flags.replace(/[gy]/g, "")).exec(s);
}
function coerceAtLeast(n: number, min: number): number {
  return n < min ? min : n;
}
function isNullOrBlank(s: string | null | undefined): boolean {
  return s === null || s === undefined || s.trim() === "";
}
function substringAfterLast(s: string, delim: string): string {
  const i = s.lastIndexOf(delim);
  return i < 0 ? s : s.substring(i + delim.length);
}

export type IntentKind =
  | "PURE_CHAT"
  | "TOOL_LIST_QUESTION"
  | "RUNTIME_CAPABILITY_QUESTION"
  | "CONCEPTUAL_CREATIVE"
  | "VERIFY_OR_RUN_ACTIVE"
  | "CREATE_OR_BUILD_CODE"
  | "MODIFY_ACTIVE_CODE"
  | "INSPECT_FILE"
  | "LIST_OR_SEARCH_WORKSPACE"
  | "RUN_PYTHON_SNIPPET"
  | "RUN_SHELL_COMMAND"
  | "WEB_RESEARCH"
  | "FETCH_URL"
  | "DEVICE_INFO"
  | "SKILL_OR_PROPOSAL"
  | "GENERAL_AGENTIC";

export interface IntentPlan {
  kind: IntentKind;
  activeFile: string | null;
  needsTools: boolean;
  forceInitialPrefill: boolean;
  initialPrefill: string;
  initialPlanSteps: Array<[string, string]>; // title to status
  taskGuidance: string;
  preferAutoVerifyWrite: boolean;
  includeActiveFileContent: boolean;
  includeWorkspaceListing: boolean;
  preferredLanguage: string | null; // "python" | "bash" | null
}

/** Mirrors Kotlin named-arg construction with defaults. */
function mkPlan(kind: IntentKind, activeFile: string | null, o: Partial<IntentPlan> = {}): IntentPlan {
  return {
    kind,
    activeFile,
    needsTools: false,
    forceInitialPrefill: false,
    initialPrefill: "",
    initialPlanSteps: [],
    taskGuidance: "",
    preferAutoVerifyWrite: false,
    includeActiveFileContent: false,
    includeWorkspaceListing: false,
    preferredLanguage: null,
    ...o,
  };
}

const WORKSPACE_FILE_REGEX = rx(
  "\\b([A-Za-z0-9_.-]+\\.(?:py|sh|bash|zsh|txt|md|json|js|ts|jsx|tsx|kt|java|c|cpp|h|go|rs|rb|lua|sql|html|css|yml|yaml|toml|csv|log))\\b"
);

const PURE_CHAT_REGEX = rx(
  "^\\s*(?:(?:hi|hey|hello|yo|sup|howdy|good\\s+(?:morning|afternoon|evening|night)|thanks?|thank\\s+you|thx|ty|cool|nice|awesome|great|sounds\\s+good|got\\s+it|ok|okay|alright|bye|goodbye|see\\s+ya|how\\s+are\\s+you|who\\s+are\\s+you|what(?:'s|\\s+is)\\s+your\\s+name)(?:[,!.?\\s]+|$)){1,3}$",
  IC
);

const CONCEPTUAL_CREATIVE_REGEX = rx(
  "\\b(poem|story|joke|haiku|essay|novel|lyrics|riddle|fable|limerick|sonnet|explain\\s+(?:how|what|why)|what\\s+does\\b[^?]*\\bmean|what\\s+is\\s+(?:a|an|the)\\s+(?:difference|meaning|definition)|define\\s+[a-z]+|translate\\s+into)\\b",
  IC
);

const EVERYDAY_BUILD_PHRASE_REGEX = rx(
  "\\b(?:make|build|create|write|code(?:\\s+up)?|put\\s+together|whip\\s+up|hack\\s+together|generate|draft|craft|implement|develop|set\\s+up)\\s+(?:me\\s+)?(?:a\\s+|an\\s+|the\\s+|some\\s+|quick\\s+|simple\\s+|small\\s+|little\\s+|basic\\s+|working\\s+|new\\s+){0,3}(?:something\\s+(?:that|to|for)|way\\s+to|thing\\s+(?:that|to)|[a-z0-9_-]+\\s+(?:that|which|to)\\s+(?:will\\s+|can\\s+)?(?:converts?|calculates?|computes?|counts?|sorts?|filters?|parses?|scrapes?|fetch(?:es)?|tracks?|logs?|saves?|reads?|writes?|checks?|verif(?:y|ies)|tests?|backs?\\s+up|backups?|organizes?|renames?|cleans?|search(?:es)?|finds?|generates?|rolls?|plays?|simulates?|formats?|validates?|summarizes?|monitors?|watch(?:es)?|downloads?|reminds?|schedules?|greets?|asks?|prints?|displays?|shows?|runs?|solves?|encrypts?|decrypts?|hash(?:es)?|compress(?:es)?))\\b",
  IC
);

const EVERYDAY_NEED_CODE_REGEX = rx(
  "\\b(?:i\\s+need|can\\s+you\\s+(?:make|build|write|create|code|give\\s+me)|could\\s+you\\s+(?:make|build|write|create|code)|let(?:'s|\\s+us)\\s+(?:make|build|write|create|code)|help\\s+me\\s+(?:make|build|write|create|code|automate))\\b[^?!\\n]{0,70}\\b(?:something\\s+(?:that|to)|script|file|program|tool|app|cli|bot|game|calculator|converter|parser|scraper|tracker|timer|generator|checker|counter|quiz|todo|to-do|backup|automation|function|python|bash|shell|\\.py|\\.sh)\\b",
  IC
);

const TOOL_WORD_REGEX = rx(
  "\\b(file|files|read_file|write_file|edit_file|code|python|python3|bash|sh|shell|cmd|command|skill|skills|proposal|propose|workspace|folder|dir|directory|search_files|list_dir|compile|debug|broken|bug|error|crash|crashes|script|agent\\.md|tools|delete|rename|git|install|pip|pip3|ls|cat|mkdir|grep|execute|pwd|cwd|uname|whoami|hostname|df|ps|printenv|tree|curl|ping|apk|gguf|web|google|internet|online|website|url|http|https|news|weather|price|look\\s+up|lookup|fetch|browse|research|get_time|sync_clock|sync_time|refactor|scrape|cli|go_to_sleep|set_next_wakeup|remember_memory|recall_memory|append_diary|update_intentions|send_message_to_user|inspect_image|edit_image|transcribe_audio|train_voice|generate_image|generate_audio|generate_video|go\\s+to\\s+sleep|take\\s+a\\s+nap|get\\s+some\\s+(?:sleep|rest)|wake\\s+up)\\b",
  IC
);

export function extractExplicitFilename(text: string): string | null {
  for (const m of findAll(WORKSPACE_FILE_REGEX, text)) {
    if (!m[1].toLowerCase().startsWith("http")) return m[1];
  }
  return null;
}

/** Resolves active file only from current text or conversation history (never disk-mtime guess). */
export function findConversationActiveFile(cleanUserText: string, priorMessages: JSONArray | null | undefined): string | null {
  const ex = extractExplicitFilename(cleanUserText);
  if (ex !== null) return ex;
  if (priorMessages) {
    const start = coerceAtLeast(priorMessages.length - 8, 0);
    for (let i = priorMessages.length - 1; i >= start; i--) {
      const pm = optJSONObject(priorMessages, i);
      if (!pm) continue;
      const tools = optJSONArray(pm, "tools");
      if (tools) {
        for (let ti = tools.length - 1; ti >= 0; ti--) {
          const t = optJSONObject(tools, ti);
          if (!t) continue;
          const tn = optString(t, "name");
          const args = optJSONObject(t, "args");
          if (["write_file", "edit_file", "read_file", "view_file"].includes(tn)) {
            const p = (args ? optString(args, "path") : "").trim();
            if (p.trim() !== "") return p;
          } else if (tn === "run_command") {
            const cmd = args ? optString(args, "command") : "";
            const f = extractExplicitFilename(cmd);
            if (f !== null) return f;
          }
        }
      }
      const content = optString(pm, "content");
      const all = findAll(WORKSPACE_FILE_REGEX, content);
      if (all.length > 0) return all[all.length - 1][1];
    }
  }
  return null;
}

function walkRecentFile(workspaceDir: string): string | null {
  let best: string | null = null;
  let bestM = -Infinity;
  const walk = (dir: string, depth: number) => {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const full = path.join(dir, e.name);
      if (e.isDirectory()) {
        if (depth >= 2) continue;
        if (!e.name.startsWith(".") && !["__pycache__", "models", "uploads"].includes(e.name)) walk(full, depth + 1);
      } else if (e.isFile() && depth <= 2) {
        if (!e.name.startsWith(".") && fullMatch(WORKSPACE_FILE_REGEX, e.name)) {
          let m = 0;
          try { m = fs.statSync(full).mtimeMs; } catch { /* ignore */ }
          if (m > bestM) { bestM = m; best = full; }
        }
      }
    }
  };
  walk(workspaceDir, 1);
  return best;
}

export function findActiveWorkspaceFile(
  cleanUserText: string,
  priorMessages: JSONArray | null | undefined,
  workspaceDir: string | null | undefined
): string | null {
  const conv = findConversationActiveFile(cleanUserText, priorMessages);
  if (conv !== null) return conv;
  let isDir = false;
  try { isDir = !!workspaceDir && fs.statSync(workspaceDir).isDirectory(); } catch { isDir = false; }
  if (workspaceDir && isDir) {
    const recent = walkRecentFile(workspaceDir);
    if (recent !== null) {
      let rel: string;
      try { rel = path.relative(workspaceDir, recent).replace(/\\/g, "/"); } catch { rel = path.basename(recent); }
      if (rel.trim() !== "") return rel;
    }
  }
  return null;
}

export function hasConversationalBackReference(cleanUserText: string): boolean {
  return containsMatch(
    rx(
      "\\b(?:to\\s+it|in\\s+it|into\\s+it|from\\s+it|on\\s+it|with\\s+it|for\\s+it|about\\s+it|run\\s+it|test\\s+it|try\\s+it|fix\\s+it|edit\\s+it|update\\s+it|change\\s+it|modify\\s+it|clean\\s+it|rewrite\\s+it|convert\\s+it|turn\\s+it|make\\s+it|have\\s+it|let\\s+it|show\\s+(?:me\\s+)?it|see\\s+it|read\\s+it|open\\s+it|check\\s+it|verify\\s+it|does\\s+it|will\\s+it|did\\s+it|can\\s+it|is\\s+it|it(?:'s|\\s+is)\\s+(?:broken|failing|crashing|not\\s+working|empty|wrong)|(?:will|does|did|can|should|is|run|test|try|fix|edit|update|change|modify|rewrite|convert|turn|check|verify|show|read|open|delete|remove|make|have|let|in|into|to|from|on|with)\\s+that|that(?:'s|\\s+(?:file|script|code|program|function|tool|app|is|was|looks|doesn't|didn't|won't|runs?|works?|crashes?|fails?))|the\\s+(?:file|script|code|program|function|tool|app)|what\\s+you\\s+(?:wrote|made|created|just\\s+wrote|just\\s+made)|the\\s+one\\s+you\\s+(?:wrote|made|created))\\b",
      IC
    ),
    cleanUserText
  );
}

export function isRunnableScript(p: string | null | undefined): boolean {
  if (isNullOrBlank(p)) return false;
  const low = p!.toLowerCase();
  return low.endsWith(".py") || low.endsWith(".sh") || low.endsWith(".bash");
}

export function runCommandForFile(p: string): string {
  const safePath = p.includes(" ") ? `"${p}"` : p;
  const low = p.toLowerCase();
  if (low.endsWith(".py")) return `python3 ${safePath}`;
  if (low.endsWith(".sh") || low.endsWith(".bash")) return `bash ${safePath}`;
  return `cat ${safePath}`;
}

/**
 * Detects conversational remarks or rhetorical complaints about the agent's own latency/state
 * that happen to mention words like "file", "command", or "workspace" without requesting a tool action.
 */
export function extractPrefetchUrl(text: string): string | null {
  const m = text.match(/https?:\/\/[^\s"'<>)\]]+/i);
  return m ? m[0].replace(/[.,;:!?]+$/, "") : null;
}

export function isConversationalMetaRemark(cleanUserText: string): boolean {
  const t = cleanUserText.trim();
  if (t.length === 0 || t.length > 360 || t.includes("```")) return false;
  if (extractExplicitFilename(t) !== null || extractPrefetchUrl(t) !== null) return false;
  const aboutAgentStallOrPacing = containsMatch(
    rx(
      "\\b(?:you(?:'re|\\s+are|\\s+were|\\s+got)|still)\\s+(?:hung|stuck|stalled|looping|spinning|frozen|grinding|taking\\s+(?:so\\s+long|\\d+\\s+minutes?))\\b|" +
        "\\bwhy\\s+(?:are|were|did)\\s+you\\s+(?:hung|stuck|stalled|take|taking|lose|losing|spend|spending)\\b|" +
        "\\b(?:lose|lost|wasting|spent|took)\\s+\\d+\\s+(?:minutes?|mins?|seconds?|secs?)\\s+on\\s+a\\b",
      IC
    ),
    t
  );
  if (!aboutAgentStallOrPacing) return false;
  const hasDirectImperative = containsMatch(
    rx(
      "(?:^|[.!;]\\s*)(?:please\\s+|now\\s+|go\\s+ahead\\s+and\\s+)?(?:search|grep|find|list|ls|read|open|cat|write|create|edit|fix|run|execute|delete|install)\\b",
      IC
    ),
    t
  );
  return !hasDirectImperative;
}

export function promptNeedsTools(prompt: string, priorMessages: JSONArray | null = null, activeFile: string | null = null): boolean {
  const clean = substringAfterLast(prompt, "[User message]\n").replace(rx("^\\[From [^\\]]+\\]:\\s*"), "").trim();
  if (fullMatch(PURE_CHAT_REGEX, clean) || isConversationalMetaRemark(clean)) return false;
  if (containsMatch(TOOL_WORD_REGEX, clean)) return true;
  if (containsMatch(EVERYDAY_BUILD_PHRASE_REGEX, clean) || containsMatch(EVERYDAY_NEED_CODE_REGEX, clean)) return true;
  if (!isNullOrBlank(activeFile) && hasConversationalBackReference(clean)) return true;
  if (priorMessages !== null && hasConversationalBackReference(clean)) {
    const start = coerceAtLeast(priorMessages.length - 4, 0);
    for (let i = start; i < priorMessages.length; i++) {
      const pm = optJSONObject(priorMessages, i);
      if (!pm) continue;
      if ((optJSONArray(pm, "tools")?.length ?? 0) > 0) return true;
      const c = optString(pm, "content");
      if (c.includes("<tool_call>") || c.includes("<write_file") || containsMatch(TOOL_WORD_REGEX, c)) return true;
    }
  }
  return false;
}

export type SolveDepth = "INSTANT" | "DIRECT_TOOL" | "STANDARD" | "DEEP_SYSTEMATIC";

const ARCHITECTURAL_CUE_REGEX =
  /\b(unit\s+tests?|test\s+suite|pytest|unittest|sqlite|database|cli\s+app|multi[- ]?step|end[- ]?to[- ]?end|refactor|architecture|module|class\s+and|with\s+tests?|subcommands?|crud|api\s+and)\b/i;

export function classifySolveDepth(
  plan: IntentPlan,
  cleanUserText: string,
  hasDirectAction: boolean,
): SolveDepth {
  if (!plan.needsTools) return "INSTANT";
  if (hasDirectAction) return "DIRECT_TOOL";
  if (
    plan.kind === "CREATE_OR_BUILD_CODE" ||
    plan.kind === "MODIFY_ACTIVE_CODE" ||
    plan.kind === "GENERAL_AGENTIC"
  ) {
    const fileRe = new RegExp(WORKSPACE_FILE_REGEX.source, "gi");
    const files = new Set<string>();
    let m: RegExpExecArray | null;
    while ((m = fileRe.exec(cleanUserText)) !== null) {
      if (m[1]) files.add(m[1].toLowerCase());
    }
    const wordCount = cleanUserText.trim().split(/\s+/).filter(Boolean).length;
    if (files.size >= 2 || ARCHITECTURAL_CUE_REGEX.test(cleanUserText) || wordCount >= 22) {
      return "DEEP_SYSTEMATIC";
    }
  }
  return "STANDARD";
}


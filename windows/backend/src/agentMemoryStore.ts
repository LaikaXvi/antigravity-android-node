import * as fs from "fs";
import * as path from "path";

/**
 * Persistent cross-session memory, rolling conversation summaries, autonomous diary, and
 * continuous cognitive state store under `.agents/`.
 * 1:1 port of AgentMemoryStore.kt.
 */
export interface MindState {
  enabled: boolean;
  phase: string;
  boredom: number;
  energy: number;
  mood: string;
  currentFocus: string;
  curiosityQueue: string[];
  lastUserActivityMs: number;
  lastPulseMs: number;
  lastReflectionUserMs: number;
  pulseCount: number;
  consecutivePulsesSinceSleep: number;
  lastExperiment: string;
  lastActiveModel: string;
  lastConversationId: string;
  sleepStartedAtMs: number;
  sleepUntilMs: number;
  sleepReason: string;
  lastWakeMs: number;
  lastSleepDurationMin: number;
  sleepCount: number;
  quietHoursEnabled: boolean;
  sleepStartHour: number;
  sleepEndHour: number;
  outreachEnabled: boolean;
  lastOutreachMs: number;
  outreachCount: number;
  unansweredOutreachCount: number;
  lastOutreachText: string;
  nextWakeAtMs: number;
  nextWakeReason: string;
  sleepStartEnergy: number;
  lastReplyText: string;
  lastReplyMs: number;
  warmth: number;
  wakingUpUntilMs: number;
  lastInnerWeight: string;
  connectionDepth: number;
  lastEnergyUpdateMs: number;
  previousUserActivityMs: number;
}

export function defaultMindState(): MindState {
  return {
    enabled: true,
    phase: "IDLE",
    boredom: 0,
    energy: 1,
    mood: "ready",
    currentFocus: "",
    curiosityQueue: [],
    lastUserActivityMs: 0,
    lastPulseMs: 0,
    lastReflectionUserMs: 0,
    pulseCount: 0,
    consecutivePulsesSinceSleep: 0,
    lastExperiment: "",
    lastActiveModel: "",
    lastConversationId: "",
    sleepStartedAtMs: 0,
    sleepUntilMs: 0,
    sleepReason: "",
    lastWakeMs: 0,
    lastSleepDurationMin: 0,
    sleepCount: 0,
    quietHoursEnabled: false,
    sleepStartHour: 23,
    sleepEndHour: 7,
    outreachEnabled: true,
    lastOutreachMs: 0,
    outreachCount: 0,
    unansweredOutreachCount: 0,
    lastOutreachText: "",
    nextWakeAtMs: 0,
    nextWakeReason: "",
    sleepStartEnergy: -1,
    lastReplyText: "",
    lastReplyMs: 0,
    warmth: 1,
    wakingUpUntilMs: 0,
    lastInnerWeight: "",
    connectionDepth: 0.5,
    lastEnergyUpdateMs: 0,
    previousUserActivityMs: 0,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.min(hi, Math.max(lo, v));
}

function round2(v: number): number {
  return Math.trunc(v * 100) / 100;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

function timestampNow(): string {
  const d = new Date();
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function safeId(raw: string): string {
  return (raw.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 64)) || "default";
}

function isUserCancelledMessage(pm: Record<string, unknown>): boolean {
  if (pm.userCancelled === true) return true;
  const c = String(pm.content ?? "").trim().toLowerCase();
  return c === "(paused by user)" || c === "(stopped by user)" || c === "(cancelled by user)";
}

function stripToolsUsedLines(content: string): string {
  return content
    .split(/\r?\n/)
    .filter((ln) => !/^\s*(?:tools used:|\[tools used)/i.test(ln))
    .join("\n")
    .trim();
}

function formatUserCancelledAssistantText(raw: string): string {
  return raw.trim() || "(Paused by user)";
}

export function isMindSleeping(st: MindState, nowMs = Date.now()): boolean {
  return st.phase === "SLEEPING" && (st.sleepUntilMs <= 0 || nowMs < st.sleepUntilMs);
}

export function sleepRecharge(
  startEnergy: number,
  currentEnergy: number,
  sleptMs: number,
  plannedMs: number,
): number {
  const base = startEnergy >= 0 && startEnergy <= 1 ? startEnergy : currentEnergy;
  const planned = Math.max(60_000, plannedMs);
  const ratio = clamp(Math.max(0, sleptMs) / planned, 0, 1);
  const target = clamp(base + (1 - base) * ratio, 0, 1);
  return Math.max(clamp(currentEnergy, 0, 1), target);
}

export function formatHumanDuration(deltaMs: number): string {
  const safeMs = Math.max(0, deltaMs);
  const totalSec = Math.floor(safeMs / 1000);
  if (totalSec < 5) return "just now";
  if (totalSec < 60) return `${totalSec}s`;
  if (totalSec < 3600) {
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return mins < 10 && secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  }
  if (totalSec < 86_400) {
    const hrs = Math.floor(totalSec / 3600);
    const mins = Math.floor((totalSec % 3600) / 60);
    return mins > 0 ? `${hrs}h ${mins}m` : `${hrs}h`;
  }
  const days = Math.floor(totalSec / 86_400);
  const hrs = Math.floor((totalSec % 86_400) / 3600);
  return hrs > 0 ? `${days}d ${hrs}h` : `${days}d`;
}

export function partOfDayLabel(hourOfDay: number): string {
  if (hourOfDay <= 4) return "late night";
  if (hourOfDay <= 7) return "early morning";
  if (hourOfDay <= 11) return "morning";
  if (hourOfDay <= 16) return "afternoon";
  if (hourOfDay <= 20) return "evening";
  return "night";
}

export function mindStateToJson(st: MindState): Record<string, unknown> {
  return {
    ...st,
    boredom: round2(st.boredom),
    energy: round2(st.energy),
    sleepStartEnergy: round2(st.sleepStartEnergy),
    warmth: round2(st.warmth),
    connectionDepth: round2(st.connectionDepth),
  };
}

export function mindStateFromJson(obj: Record<string, unknown> | null | undefined): MindState {
  const d = defaultMindState();
  if (!obj) return d;
  const qRaw = Array.isArray(obj.curiosityQueue) ? obj.curiosityQueue : [];
  const curiosityQueue = qRaw
    .map((x) => String(x ?? "").trim())
    .filter(Boolean)
    .slice(0, 12);
  const sse = Number(obj.sleepStartEnergy ?? -1);
  return {
    enabled: obj.enabled !== false,
    phase: String(obj.phase ?? "IDLE").trim() || "IDLE",
    boredom: clamp(Number(obj.boredom ?? 0), 0, 1),
    energy: clamp(Number(obj.energy ?? 1), 0, 1),
    mood: String(obj.mood ?? "ready").trim() || "ready",
    currentFocus: String(obj.currentFocus ?? ""),
    curiosityQueue,
    lastUserActivityMs: Number(obj.lastUserActivityMs ?? 0) || 0,
    lastPulseMs: Number(obj.lastPulseMs ?? 0) || 0,
    lastReflectionUserMs: Number(obj.lastReflectionUserMs ?? 0) || 0,
    pulseCount: Number(obj.pulseCount ?? 0) || 0,
    consecutivePulsesSinceSleep: Math.max(0, Number(obj.consecutivePulsesSinceSleep ?? 0) || 0),
    lastExperiment: String(obj.lastExperiment ?? ""),
    lastActiveModel: String(obj.lastActiveModel ?? ""),
    lastConversationId: String(obj.lastConversationId ?? ""),
    sleepStartedAtMs: Number(obj.sleepStartedAtMs ?? 0) || 0,
    sleepUntilMs: Number(obj.sleepUntilMs ?? 0) || 0,
    sleepReason: String(obj.sleepReason ?? ""),
    lastWakeMs: Number(obj.lastWakeMs ?? 0) || 0,
    lastSleepDurationMin: Math.max(0, Number(obj.lastSleepDurationMin ?? 0) || 0),
    sleepCount: Math.max(0, Number(obj.sleepCount ?? 0) || 0),
    quietHoursEnabled: Boolean(obj.quietHoursEnabled),
    sleepStartHour: Math.trunc(clamp(Number(obj.sleepStartHour ?? 23), 0, 23)),
    sleepEndHour: Math.trunc(clamp(Number(obj.sleepEndHour ?? 7), 0, 23)),
    outreachEnabled: obj.outreachEnabled !== false,
    lastOutreachMs: Number(obj.lastOutreachMs ?? 0) || 0,
    outreachCount: Math.max(0, Number(obj.outreachCount ?? 0) || 0),
    unansweredOutreachCount: Math.max(0, Number(obj.unansweredOutreachCount ?? 0) || 0),
    lastOutreachText: String(obj.lastOutreachText ?? ""),
    nextWakeAtMs: Number(obj.nextWakeAtMs ?? 0) || 0,
    nextWakeReason: String(obj.nextWakeReason ?? ""),
    sleepStartEnergy: Number.isNaN(sse) ? -1 : clamp(sse, -1, 1),
    lastReplyText: String(obj.lastReplyText ?? ""),
    lastReplyMs: Number(obj.lastReplyMs ?? 0) || 0,
    warmth: clamp(Number(obj.warmth ?? 1), 0, 1),
    wakingUpUntilMs: Number(obj.wakingUpUntilMs ?? 0) || 0,
    lastInnerWeight: String(obj.lastInnerWeight ?? ""),
    connectionDepth: clamp(Number(obj.connectionDepth ?? 0.5), 0, 1),
    lastEnergyUpdateMs: Number(obj.lastEnergyUpdateMs ?? 0) || 0,
    previousUserActivityMs: Number(obj.previousUserActivityMs ?? 0) || 0,
  };
}

export class AgentMemoryStore {
  constructor(private readonly workspaceDir: string) {}

  get agentsDir(): string {
    const d = path.join(this.workspaceDir, ".agents");
    fs.mkdirSync(d, { recursive: true });
    return d;
  }

  get memoryFile(): string {
    return path.join(this.agentsDir, "memory.md");
  }

  get diaryFile(): string {
    return path.join(this.agentsDir, "diary.md");
  }

  get intentionsFile(): string {
    return path.join(this.agentsDir, "intentions.md");
  }

  get mindStateFile(): string {
    return path.join(this.agentsDir, "mind_state.json");
  }

  get summariesDir(): string {
    const d = path.join(this.agentsDir, "conv_summaries");
    fs.mkdirSync(d, { recursive: true });
    return d;
  }

  get experimentsDir(): string {
    const d = path.join(this.workspaceDir, "experiments");
    fs.mkdirSync(d, { recursive: true });
    return d;
  }

  loadMindState(): MindState {
    try {
      if (fs.existsSync(this.mindStateFile) && fs.statSync(this.mindStateFile).isFile()) {
        return mindStateFromJson(JSON.parse(fs.readFileSync(this.mindStateFile, "utf8")));
      }
    } catch {
      /* fallback to default */
    }
    return defaultMindState();
  }

  saveMindState(state: MindState): void {
    try {
      fs.writeFileSync(this.mindStateFile, JSON.stringify(mindStateToJson(state), null, 2), "utf8");
    } catch {
      /* ignore */
    }
  }

  updateMindState(transform: (st: MindState) => MindState): MindState {
    const next = transform(this.loadMindState());
    this.saveMindState(next);
    return next;
  }

  enterSleep(
    durationMinutes = 60,
    reason = "Resting and recharging",
    nowMs = Date.now(),
  ): MindState {
    const mins = Math.trunc(clamp(durationMinutes, 1, 12 * 60));
    const cleanReason = (reason ?? "").trim().slice(0, 140) || "Resting and recharging";
    const untilMs = nowMs + mins * 60_000;
    const next = this.updateMindState((st) => ({
      ...st,
      phase: "SLEEPING",
      mood: "sleeping",
      boredom: 0,
      currentFocus: `Sleeping (${cleanReason})`,
      sleepStartedAtMs: nowMs,
      sleepUntilMs: untilMs,
      sleepReason: cleanReason,
      sleepStartEnergy: st.energy,
      nextWakeAtMs: 0,
      nextWakeReason: "",
    }));
    this.appendDiary("SLEEP", `Went to sleep for ~${mins}m (${cleanReason}).`);
    return next;
  }

  applyPassiveRecharge(nowMs = Date.now()): MindState {
    return this.updateMindState((st) => {
      if (st.phase === "SLEEPING") {
        const sleptMs = st.sleepStartedAtMs > 0 ? Math.max(0, nowMs - st.sleepStartedAtMs) : 0;
        const plannedMs =
          st.sleepUntilMs > st.sleepStartedAtMs && st.sleepStartedAtMs > 0
            ? Math.max(60_000, st.sleepUntilMs - st.sleepStartedAtMs)
            : 60 * 60_000;
        const ratio = clamp(sleptMs / plannedMs, 0, 1);
        const recharged = clamp(st.energy + (1 - st.energy) * ratio, st.energy, 1);
        return { ...st, energy: recharged, lastEnergyUpdateMs: nowMs };
      }
      const refMs = Math.max(st.lastEnergyUpdateMs, st.lastUserActivityMs, st.lastPulseMs);
      const elapsedMin = refMs > 0 ? Math.max(0, nowMs - refMs) / 60_000 : 0;
      const gain = clamp(elapsedMin * 0.025, 0, 0.35);
      const nextEnergy = clamp(st.energy + gain, 0.05, 1);
      const nextWarmth =
        st.wakingUpUntilMs > nowMs
          ? clamp(1 - (st.wakingUpUntilMs - nowMs) / (4 * 60_000), 0.25, 1)
          : 1;
      const nextMood =
        st.wakingUpUntilMs > 0 && st.wakingUpUntilMs <= nowMs && st.mood === "waking gently"
          ? "present"
          : st.mood;
      return {
        ...st,
        energy: nextEnergy,
        warmth: nextWarmth,
        wakingUpUntilMs: st.wakingUpUntilMs <= nowMs ? 0 : st.wakingUpUntilMs,
        mood: nextMood,
        lastEnergyUpdateMs: nowMs,
      };
    });
  }

  wakeFromSleep(
    reason = "Natural wake",
    nowMs = Date.now(),
    recordDiary = true,
    gentleWake = false,
  ): MindState {
    const prev = this.loadMindState();
    if (prev.phase !== "SLEEPING") return prev;
    const sleptMs = prev.sleepStartedAtMs > 0 ? Math.max(0, nowMs - prev.sleepStartedAtMs) : 0;
    const plannedMs =
      prev.sleepUntilMs > prev.sleepStartedAtMs && prev.sleepStartedAtMs > 0
        ? Math.max(60_000, prev.sleepUntilMs - prev.sleepStartedAtMs)
        : 45 * 60_000;
    const ratio = clamp(sleptMs / plannedMs, 0, 1);
    const base =
      prev.sleepStartEnergy >= 0 && prev.sleepStartEnergy <= 1 ? prev.sleepStartEnergy : prev.energy;
    const proportional = sleepRecharge(prev.sleepStartEnergy, prev.energy, sleptMs, plannedMs);
    const minFrac = sleptMs >= 15 * 60_000 ? 0.5 : sleptMs >= 60_000 ? 0.18 : 0.08;
    const restFloor = clamp(base + (1 - base) * minFrac, 0, 1);
    const recoveredEnergy = clamp(Math.max(proportional, restFloor, prev.energy), 0, 1);
    const sleptMin = Math.max(0, Math.floor(sleptMs / 60_000));
    const restedMood = gentleWake
      ? "waking gently"
      : recoveredEnergy >= 0.85
        ? "rested"
        : "drowsy";
    const next: MindState = {
      ...prev,
      phase: "IDLE",
      energy: ratio >= 0.98 ? 1 : recoveredEnergy,
      boredom: 0,
      mood: restedMood,
      currentFocus: gentleWake
        ? "Waking up gently"
        : sleptMin > 0
          ? `Woke up after ${sleptMin}m sleep`
          : "Awake",
      consecutivePulsesSinceSleep: 0,
      sleepStartedAtMs: 0,
      sleepUntilMs: 0,
      sleepReason: "",
      sleepStartEnergy: -1,
      nextWakeAtMs: 0,
      nextWakeReason: "",
      lastWakeMs: nowMs,
      lastSleepDurationMin: sleptMin,
      sleepCount: prev.sleepCount + 1,
      warmth: gentleWake ? 0.25 : 1,
      wakingUpUntilMs: gentleWake ? nowMs + 4 * 60_000 : 0,
      lastEnergyUpdateMs: nowMs,
    };
    this.saveMindState(next);
    if (recordDiary && sleptMin >= 1) {
      this.appendDiary(
        "WAKE",
        `Woke up after ${sleptMin}m sleep (${reason}); energy ${Math.trunc(next.energy * 100)}%.`,
      );
    }
    return next;
  }

  scheduleNextWake(minutesFromNow: number, reason = "", nowMs = Date.now()): MindState {
    const mins = Math.trunc(clamp(minutesFromNow, 0, 12 * 60));
    return this.scheduleNextWakeDelayMs(mins * 60_000, reason, nowMs);
  }

  scheduleNextWakeDelayMs(delayMs: number, reason = "", nowMs = Date.now()): MindState {
    const clampedMs = clamp(delayMs, 0, 12 * 3_600_000);
    const cleanReason = (reason ?? "").trim().slice(0, 120);
    return this.updateMindState((st) => ({
      ...st,
      nextWakeAtMs: Math.max(1, nowMs + clampedMs),
      nextWakeReason: cleanReason,
    }));
  }

  loadIntentions(maxChars = 1800): string {
    try {
      if (!fs.existsSync(this.intentionsFile)) return "";
      const raw = fs.readFileSync(this.intentionsFile, "utf8").trim();
      return raw.length <= maxChars ? raw : raw.slice(0, maxChars);
    } catch {
      return "";
    }
  }

  saveIntentions(content: string): string {
    const clean = (content ?? "").trim().slice(0, 4000);
    try {
      if (!clean) {
        if (fs.existsSync(this.intentionsFile)) fs.unlinkSync(this.intentionsFile);
        return "Cleared personal intentions (.agents/intentions.md).";
      }
      fs.writeFileSync(this.intentionsFile, `${clean}\n`, "utf8");
      return "Updated personal intentions (.agents/intentions.md).";
    } catch (e) {
      return `Intentions save error: ${e instanceof Error ? e.message : String(e)}`;
    }
  }

  loadMemoryText(maxChars = 2400): string {
    try {
      if (!fs.existsSync(this.memoryFile)) return "";
      const raw = fs.readFileSync(this.memoryFile, "utf8").trim();
      if (raw.length <= maxChars) return raw;
      const tail = raw.slice(-maxChars);
      const nl = tail.indexOf("\n");
      return nl >= 0 ? tail.slice(nl + 1) : tail;
    } catch {
      return "";
    }
  }

  rememberMemory(category: string, content: string): string {
    const cleanContent = (content ?? "").trim().replace(/\s+/g, " ").slice(0, 420);
    if (!cleanContent) return "Skipped empty memory.";
    const cleanCat =
      ((category ?? "").trim() || "General").replace(/[^A-Za-z0-9 _/-]/g, "").slice(0, 40) ||
      "General";
    try {
      const existing = fs.existsSync(this.memoryFile)
        ? fs.readFileSync(this.memoryFile, "utf8")
        : "";
      if (existing.toLowerCase().includes(cleanContent.toLowerCase())) {
        return `Already remembered under [${cleanCat}].`;
      }
      const entry = `- [${timestampNow()}] (${cleanCat}) ${cleanContent}\n`;
      const updated = `${existing.trimEnd()}\n${entry}`.trimStart();
      const bounded =
        updated.length > 16_000
          ? `${updated.split(/\r?\n/).filter(Boolean).slice(-120).join("\n")}\n`
          : updated;
      fs.writeFileSync(this.memoryFile, bounded, "utf8");
      return `Saved to persistent memory (.agents/memory.md) under [${cleanCat}].`;
    } catch (e) {
      return `Memory save error: ${e instanceof Error ? e.message : String(e)}`;
    }
  }

  recallMemory(query: string, maxMatches = 12): string {
    const tokens = Array.from(
      new Set(
        (query ?? "")
          .toLowerCase()
          .split(/[^a-z0-9_]+/)
          .filter((t) => t.length >= 2),
      ),
    );
    const lines: string[] = [];
    try {
      if (fs.existsSync(this.memoryFile)) {
        for (const ln of fs.readFileSync(this.memoryFile, "utf8").split(/\r?\n/)) {
          if (ln.trim()) lines.push(`[memory] ${ln}`);
        }
      }
      if (fs.existsSync(this.diaryFile)) {
        for (const ln of fs.readFileSync(this.diaryFile, "utf8").split(/\r?\n/)) {
          if (ln.trim()) lines.push(`[diary] ${ln}`);
        }
      }
    } catch {
      /* ignore */
    }
    if (lines.length === 0) return "(No saved memories or diary entries yet.)";
    if (tokens.length === 0) return lines.slice(-maxMatches).join("\n");

    const scored = lines
      .map((ln) => {
        const low = ln.toLowerCase();
        const hits = tokens.filter((t) => low.includes(t)).length;
        return { hits, ln };
      })
      .filter((x) => x.hits > 0)
      .sort((a, b) => b.hits - a.hits);

    if (scored.length === 0) {
      return (
        `No exact matches for "${query}". Most recent memories:\n` +
        lines.slice(-Math.min(6, maxMatches)).join("\n")
      );
    }
    return scored.slice(0, maxMatches).map((s) => s.ln).join("\n");
  }

  appendDiary(phase: string, summary: string): string {
    const clean = (summary ?? "").trim().replace(/\s+/g, " ").slice(0, 4000);
    if (!clean) return "Skipped empty diary note.";
    const cleanPhase = ((phase ?? "").trim().toUpperCase() || "NOTE").slice(0, 20);
    try {
      const existing = fs.existsSync(this.diaryFile)
        ? fs.readFileSync(this.diaryFile, "utf8")
        : "";
      const line = `- [${timestampNow()}] [${cleanPhase}] ${clean}\n`;
      const allLines = (existing + line).split(/\r?\n/).filter(Boolean).slice(-120);
      fs.writeFileSync(this.diaryFile, `${allLines.join("\n")}\n`, "utf8");
      return `Recorded diary note [${cleanPhase}].`;
    } catch (e) {
      return `Diary write error: ${e instanceof Error ? e.message : String(e)}`;
    }
  }

  recentDiaryEntries(count = 4, maxChars = 900): string {
    try {
      if (!fs.existsSync(this.diaryFile)) return "";
      const lines = fs
        .readFileSync(this.diaryFile, "utf8")
        .split(/\r?\n/)
        .filter(Boolean)
        .slice(-count);
      const joined = lines.join("\n").trim();
      return joined.length <= maxChars ? joined : joined.slice(-maxChars);
    } catch {
      return "";
    }
  }

  loadConversationSummary(cid?: string | null): string {
    if (!cid?.trim()) return "";
    try {
      const f = path.join(this.summariesDir, `${safeId(cid)}.txt`);
      return fs.existsSync(f) ? fs.readFileSync(f, "utf8").trim() : "";
    } catch {
      return "";
    }
  }

  saveConversationSummary(cid: string | null | undefined, summary: string): void {
    if (!cid?.trim()) return;
    const clean = (summary ?? "").trim();
    if (!clean) return;
    try {
      fs.writeFileSync(path.join(this.summariesDir, `${safeId(cid)}.txt`), clean.slice(0, 2000), "utf8");
    } catch {
      /* ignore */
    }
  }

  buildOverflowSummary(
    priorMessages: Record<string, unknown>[] | null | undefined,
    keptVerbatimCount: number,
    maxBullets = 8,
    maxChars = 1200,
  ): string {
    if (!priorMessages || priorMessages.length <= keptVerbatimCount) return "";
    const valid: Array<[string, string]> = [];
    for (const pm of priorMessages) {
      if (!pm) continue;
      const role = String(pm.role ?? "");
      const content = String(pm.content ?? "").trim();
      if (role === "assistant" && isUserCancelledMessage(pm)) {
        valid.push([role, "(paused/cancelled by user — no error)"]);
      } else if (
        (role === "user" || role === "assistant") &&
        content &&
        content !== "…" &&
        !content.startsWith("null[From ") &&
        !content.startsWith("(Empty response") &&
        !content.startsWith("Local GGUF error:") &&
        !content.startsWith("Abliteration.ai API error")
      ) {
        const cleaned = role === "assistant" ? stripToolsUsedLines(content) : content;
        if (cleaned) valid.push([role, cleaned]);
      }
    }
    const overflowCount = Math.max(0, valid.length - keptVerbatimCount);
    if (overflowCount <= 0) return "";
    const dropped = valid.slice(0, overflowCount);
    const bullets: string[] = [];
    let idx = 0;
    while (idx < dropped.length) {
      const [role, text] = dropped[idx];
      if (role === "user") {
        const uSnip = text.replace(/\s+/g, " ").slice(0, 110);
        const next = dropped[idx + 1];
        if (next && next[0] === "assistant") {
          const aSnip = next[1].replace(/\s+/g, " ").slice(0, 130);
          bullets.push(`- User asked: ${uSnip} | You replied: ${aSnip}`);
          idx += 2;
          continue;
        }
        bullets.push(`- User said: ${uSnip}`);
      } else {
        bullets.push(`- You noted: ${text.replace(/\s+/g, " ").slice(0, 120)}`);
      }
      idx++;
    }
    let sb = "";
    for (const b of bullets.slice(-maxBullets)) {
      if (sb.length + b.length + 1 > maxChars) break;
      if (sb) sb += "\n";
      sb += b;
    }
    return sb.trim();
  }

  compactChatTranscript(
    priorMessages: Record<string, unknown>[] | null | undefined,
    keptVerbatimCount = 8,
    maxSummaryBullets = 16,
    maxSummaryChars = 2400,
  ): [Array<{ role: string; content: string }>, string] {
    const out: Array<{ role: string; content: string }> = [];
    if (!priorMessages || priorMessages.length === 0) return [out, ""];
    const summary = this.buildOverflowSummary(
      priorMessages,
      keptVerbatimCount,
      maxSummaryBullets,
      maxSummaryChars,
    );
    let md = "";
    if (summary) {
      out.push({ role: "system", content: `[Compacted earlier transcript]\n${summary}` });
      md += `## Compacted Earlier Transcript\n${summary}\n\n`;
    }
    const start = Math.max(0, priorMessages.length - keptVerbatimCount);
    if (start < priorMessages.length) {
      md += "## Recent Turns (Verbatim)\n";
    }
    for (let i = start; i < priorMessages.length; i++) {
      const pm = priorMessages[i];
      if (!pm) continue;
      const role = String(pm.role ?? "");
      const rawContent = String(pm.content ?? "").trim();
      const content =
        role === "assistant" && isUserCancelledMessage(pm)
          ? formatUserCancelledAssistantText(rawContent)
          : rawContent;
      if (!content) continue;
      out.push({ role, content });
      const label = role ? role[0].toUpperCase() + role.slice(1) : role;
      md += `**${label}:** ${content}\n\n`;
    }
    return [out, md.trim()];
  }

  buildContinuityContextBlock(
    conversationId: string | null | undefined,
    priorMessages: Record<string, unknown>[] | null | undefined,
    keptVerbatimCount: number,
    maxChars = 2200,
  ): string {
    const persistedSummary = this.loadConversationSummary(conversationId);
    const overflowSummary = this.buildOverflowSummary(priorMessages, keptVerbatimCount, 8, 900);
    const memoryText = this.loadMemoryText(900);
    const intentionsText = this.loadIntentions(450);
    const diaryText = this.recentDiaryEntries(3, 550);
    const mind = this.loadMindState();

    const hasEarlier = Boolean(persistedSummary || overflowSummary);
    const hasMemory = Boolean(memoryText);
    const hasIntentions = Boolean(intentionsText);
    const recentlyWoke = mind.lastWakeMs > 0 && Date.now() - mind.lastWakeMs <= 15 * 60_000;
    const hasDiary =
      Boolean(diaryText || mind.currentFocus || mind.lastExperiment) ||
      recentlyWoke ||
      mind.energy < 0.7;
    if (!hasEarlier && !hasMemory && !hasIntentions && !hasDiary) return "";

    let sb =
      "[Continuous Lived Memory — Read-Only Background; Continue Seamlessly, Never Re-Answer Old Turns]\n";
    if (hasDiary) {
      const statusBits: string[] = [];
      if (mind.mood && mind.mood !== "ready") statusBits.push(`mood=${mind.mood}`);
      statusBits.push(`energy=${Math.trunc(mind.energy * 100)}%`);
      if (recentlyWoke && mind.lastSleepDurationMin > 0) {
        statusBits.push(`just_woke_from=${mind.lastSleepDurationMin}m sleep`);
      }
      if (mind.currentFocus) statusBits.push(`focus=${mind.currentFocus.slice(0, 80)}`);
      if (mind.lastExperiment) statusBits.push(`last_experiment=${mind.lastExperiment.slice(0, 90)}`);
      if (statusBits.length > 0) {
        sb += `Ongoing internal state: ${statusBits.join(" | ")}\n`;
      }
    }
    if (persistedSummary) sb += `Earlier thread summary:\n${persistedSummary.slice(0, 700)}\n`;
    else if (overflowSummary) sb += `Earlier in this conversation:\n${overflowSummary}\n`;
    if (memoryText) sb += `Long-term memory:\n${memoryText}\n`;
    if (hasIntentions) sb += `Your own personal intentions/notes:\n${intentionsText}\n`;
    if (hasDiary && diaryText) sb += `Recent autonomous thoughts/experiments:\n${diaryText}\n`;
    sb += "[/Continuous Lived Memory]\n";
    return sb.length <= maxChars ? sb : `${sb.slice(0, maxChars - 30)}\n[/Continuous Lived Memory]\n`;
  }
}

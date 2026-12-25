import * as fs from 'fs';
import * as path from 'path';
import {
  IntentPlan,
  hasConversationalBackReference,
  classifySolveDepth,
} from './conversationalHarness';
import { JSONArray, JSONObject, optBoolean, optInt, optJSONArray, optJSONObject, optString } from './mindJson';
import { formatHumanDuration } from './mindTypes';

/**
 * Structured executive-function & logic-chain cognitive framework for Atmosphere agents.
 */

export interface LogicLink {
  id: string;
  thought: string;
  action?: string;
  status?: string; // pending | in_progress | done | skipped | failed
}

export interface ThoughtChainState {
  goal: string;
  links: LogicLink[];
  droppedSubjects: string[];
  nextAction: string;
  updatedAtMs: number;
  conversationId: string;
  autonomous: boolean;
}

export enum TurnEffortTier {
  QUICK_CONVERSATIONAL = 'QUICK_CONVERSATIONAL',
  STANDARD_TASK = 'STANDARD_TASK',
  DEEP_MULTI_STEP = 'DEEP_MULTI_STEP',
  AUTONOMOUS_CYCLE = 'AUTONOMOUS_CYCLE',
}

export interface TurnPacingProfile {
  tier: TurnEffortTier;
  softCheckInMs: number;
  hardWrapUpMs: number;
  softStepWarn: number;
  maxSteps: number;
  maxAutoLengthContinuations: number;
}

const META_PLANNING_TOOLS = new Set(['logic_chain', 'update_plan', 'update_steps', 'update_focus']);

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'this', 'with', 'you', 'your', 'are', 'was', 'were', 'have', 'has',
  'had', 'not', 'but', 'what', 'all', 'can', 'will', 'just', 'from', 'they', 'been', 'some', 'more',
  'when', 'who', 'how', 'out', 'about', 'into', 'than', 'them', 'then', 'now', 'only', 'its', "it's",
  'also', 'very', 'much', 'like', 'know', 'think', 'really', 'there', 'their', 'here', 'where', 'would',
  'could', 'should', 'going', 'want', 'need', 'make', 'made', 'still', 'even', 'back', 'right', 'well',
  'okay', 'yeah', 'hey', 'kid', 'let', 'lets', "don't", 'dont', "i'm", 'im', "i've", 'ive', "i'll", 'ill',
]);

const CLAUSE_SPLIT_REGEX =
  /(?<=[.?!])\s+(?=[A-Z0-9"'(])|\n+|\b(?:also,|and also|additionally,|on top of that,?|another thing(?: is)?|meanwhile,|secondly,|thirdly,|next,|plus,)\s+/i;

const BRACKET_MOTIF_REGEX = /\[\[([^\]]{2,40})\]\]/g;

function normalizeStatus(raw: string): string {
  switch (raw.trim().toLowerCase()) {
    case 'active':
    case 'in_progress':
    case 'running':
    case 'working':
      return 'in_progress';
    case 'done':
    case 'complete':
    case 'completed':
    case 'resolved':
      return 'done';
    case 'skipped':
    case 'dropped':
      return 'skipped';
    case 'failed':
    case 'error':
      return 'failed';
    default:
      return 'pending';
  }
}

function chainFilePath(workspaceDir: string, autonomousMode = false): string {
  const dir = path.join(workspaceDir, '.agents');
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, autonomousMode ? 'thought_chain_autonomous.json' : 'thought_chain.json');
}

function logicLinkToJson(l: LogicLink): JSONObject {
  return {
    id: l.id,
    thought: l.thought,
    action: l.action ?? '',
    status: l.status ?? 'pending',
  };
}

export function thoughtChainToJson(state: ThoughtChainState): JSONObject {
  const out: JSONObject = {
    goal: state.goal,
    links: state.links.map(logicLinkToJson),
    droppedSubjects: state.droppedSubjects,
    nextAction: state.nextAction,
    updatedAtMs: state.updatedAtMs,
    autonomous: state.autonomous,
  };
  if (state.conversationId.trim()) out.conversationId = state.conversationId;
  return out;
}

function contentWords(text: string): Set<string> {
  const out = new Set<string>();
  const matches = text.toLowerCase().match(/[a-z0-9']{3,}/g);
  if (!matches) return out;
  for (const m of matches) {
    if (!STOP_WORDS.has(m)) out.add(m);
  }
  return out;
}

function charTrigrams(text: string): Set<string> {
  const clean = text.toLowerCase().replace(/[^a-z0-9 ]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (clean.length < 6) return clean.length === 0 ? new Set() : new Set([clean]);
  const out = new Set<string>();
  for (let i = 0; i <= clean.length - 3; i++) {
    out.add(clean.slice(i, i + 3));
  }
  return out;
}

function jaccard<T>(a: Set<T>, b: Set<T>): number {
  if (a.size === 0 || b.size === 0) return 0.0;
  let inter = 0;
  const [smaller, larger] = a.size <= b.size ? [a, b] : [b, a];
  for (const x of smaller) {
    if (larger.has(x)) inter++;
  }
  const union = a.size + b.size - inter;
  return union <= 0 ? 0.0 : inter / union;
}

function splitPreservingCodeFences(text: string): string[] {
  const result: string[] = [];
  const fenceRegex = /```[\s\S]*?(?:```|$)/g;
  let cursor = 0;
  let m: RegExpExecArray | null;
  while ((m = fenceRegex.exec(text)) !== null) {
    if (m.index > cursor) {
      const before = text.slice(cursor, m.index);
      for (const p of before.split(/\n\s*\n+/)) {
        const t = p.trim();
        if (t) result.push(t);
      }
    }
    result.push(m[0].trim());
    cursor = m.index + m[0].length;
  }
  if (cursor < text.length) {
    for (const p of text.slice(cursor).split(/\n\s*\n+/)) {
      const t = p.trim();
      if (t) result.push(t);
    }
  }
  return result;
}

function dedupeSentencesInParagraph(paragraph: string): string {
  if (paragraph.startsWith('```') || paragraph.includes('\n- ') || paragraph.length < 90) {
    return paragraph;
  }
  const parts = paragraph.split(/(?<=[.?!])\s+/);
  if (parts.length <= 1) return paragraph;
  const kept: string[] = [];
  const seenNorm = new Set<string>();
  const seenWords: Set<string>[] = [];
  for (const p of parts) {
    const s = p.trim();
    if (!s) continue;
    const norm = s.toLowerCase().replace(/[^a-z0-9]+/g, '');
    if (norm.length >= 12) {
      if (seenNorm.has(norm)) continue;
      seenNorm.add(norm);
    }
    const w = contentWords(s);
    if (w.size >= 5 && seenWords.some((prev) => jaccard(w, prev) >= 0.68)) continue;
    kept.push(s);
    if (w.size >= 5) seenWords.push(w);
  }
  return kept.join(' ');
}

export const ThoughtChainFramework = {
  contentWords,

  isMetaPlanningTool(toolName: string): boolean {
    return META_PLANNING_TOOLS.has(toolName);
  },

  loadActiveChain(
    workspaceDir: string,
    autonomousMode = false,
    conversationId = '',
    nowMs: number = Date.now(),
  ): ThoughtChainState | null {
    const f = chainFilePath(workspaceDir, autonomousMode);
    if (!fs.existsSync(f)) return null;
    try {
      const obj = JSON.parse(fs.readFileSync(f, 'utf8')) as JSONObject;
      const savedAutonomous = optBoolean(obj, 'autonomous', false);
      if (!autonomousMode && savedAutonomous) return null;
      const savedCid = optString(obj, 'conversationId', '').trim();
      if (!autonomousMode && conversationId.trim() && savedCid && savedCid !== conversationId) {
        return null;
      }
      const updatedAt = optInt(obj, 'updatedAtMs', 0);
      const ttlMs = autonomousMode ? 45 * 60_000 : 10 * 60_000;
      if (updatedAt > 0 && nowMs - updatedAt > ttlMs) return null;

      const linksArr = optJSONArray(obj, 'links') ?? [];
      const links: LogicLink[] = [];
      for (let i = 0; i < linksArr.length; i++) {
        const item = linksArr[i];
        if (!item || typeof item !== 'object') continue;
        const thought = optString(item, 'thought', optString(item, 'premise', optString(item, 'title', ''))).trim();
        if (!thought) continue;
        links.push({
          id: optString(item, 'id', `L${i + 1}`).trim() || `L${i + 1}`,
          thought,
          action: optString(item, 'action', optString(item, 'inference', '')).trim(),
          status: normalizeStatus(optString(item, 'status', 'pending')),
        });
      }
      const droppedArr = optJSONArray(obj, 'droppedSubjects') ?? [];
      const dropped = droppedArr
        .map((d) => String(d ?? '').trim())
        .filter((d) => d.length > 0);
      return {
        goal: optString(obj, 'goal', '').trim(),
        links,
        droppedSubjects: dropped,
        nextAction: optString(obj, 'nextAction', '').trim(),
        updatedAtMs: updatedAt,
        conversationId: savedCid,
        autonomous: savedAutonomous,
      };
    } catch {
      return null;
    }
  },

  saveActiveChain(workspaceDir: string, state: ThoughtChainState, autonomousMode: boolean = state.autonomous): void {
    try {
      fs.writeFileSync(chainFilePath(workspaceDir, autonomousMode), JSON.stringify(thoughtChainToJson(state), null, 2), 'utf8');
    } catch { /* ignore */ }
  },

  executeLogicChainTool(
    workspaceDir: string,
    args: JSONObject,
    autonomousMode = false,
    conversationId = '',
  ): [boolean, string, JSONArray] {
    if (optBoolean(args, 'clear', false)) {
      try {
        const f = chainFilePath(workspaceDir, autonomousMode);
        if (fs.existsSync(f)) fs.unlinkSync(f);
      } catch { /* ignore */ }
      return [true, 'Cleared active logic chain.', []];
    }

    const goal = optString(args, 'goal', optString(args, 'objective', '')).trim();
    const chainArr = optJSONArray(args, 'chain') ?? optJSONArray(args, 'links') ?? optJSONArray(args, 'steps');
    const droppedArr = optJSONArray(args, 'drop_subjects') ?? optJSONArray(args, 'dropped_subjects');
    const nextAction = optString(args, 'next_action', optString(args, 'next_step', '')).trim();

    const links: LogicLink[] = [];
    if (chainArr) {
      for (let i = 0; i < Math.min(chainArr.length, 12); i++) {
        const entry = chainArr[i];
        if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
          const thought = optString(
            entry,
            'thought',
            optString(entry, 'premise', optString(entry, 'title', optString(entry, 'step', ''))),
          ).trim();
          if (thought) {
            links.push({
              id: optString(entry, 'id', `L${links.length + 1}`).trim() || `L${links.length + 1}`,
              thought,
              action: optString(entry, 'action', optString(entry, 'inference', '')).trim(),
              status: normalizeStatus(optString(entry, 'status', links.length === 0 ? 'in_progress' : 'pending')),
            });
          }
        } else if (typeof entry === 'string') {
          const t = entry.trim();
          if (t) {
            links.push({
              id: `L${links.length + 1}`,
              thought: t,
              action: '',
              status: links.length === 0 ? 'in_progress' : 'pending',
            });
          }
        }
      }
    }

    const existing = ThoughtChainFramework.loadActiveChain(workspaceDir, autonomousMode, conversationId);
    if (links.length === 0 && existing) {
      const completeId = optString(args, 'complete_id', optString(args, 'done_id', '')).trim();
      let promotedNext = false;
      for (const old of existing.links) {
        let nextStatus = old.status ?? 'pending';
        if (completeId && old.id.toLowerCase() === completeId.toLowerCase()) {
          nextStatus = 'done';
        } else if (completeId && !promotedNext && nextStatus === 'pending') {
          promotedNext = true;
          nextStatus = 'in_progress';
        }
        links.push({ ...old, status: nextStatus });
      }
    }

    if (links.length === 0) {
      return [
        false,
        'Provide `chain` (array of `{thought, action, status}` links) to structure your logic chain.',
        [],
      ];
    }

    if (!links.some((l) => l.status === 'in_progress') && links.some((l) => l.status === 'pending')) {
      const idx = links.findIndex((l) => l.status === 'pending');
      if (idx >= 0) links[idx] = { ...links[idx], status: 'in_progress' };
    }

    const dropped: string[] = [];
    if (droppedArr) {
      for (let i = 0; i < Math.min(droppedArr.length, 8); i++) {
        const s = String(droppedArr[i] ?? '').trim();
        if (s) dropped.push(s);
      }
    } else if (existing) {
      dropped.push(...existing.droppedSubjects);
    }

    const state: ThoughtChainState = {
      goal: goal || existing?.goal || links[0].thought.slice(0, 80),
      links,
      droppedSubjects: Array.from(new Set(dropped)),
      nextAction,
      updatedAtMs: Date.now(),
      conversationId: conversationId || existing?.conversationId || '',
      autonomous: autonomousMode,
    };
    ThoughtChainFramework.saveActiveChain(workspaceDir, state, autonomousMode);

    const uiSteps: JSONArray = links.map((l) => {
      const label = l.action && l.action.trim() ? `${l.thought} → ${l.action}` : l.thought;
      return { title: label.slice(0, 90), status: l.status ?? 'pending' };
    });

    const activeLink = links.find((l) => l.status === 'in_progress');
    const doneCount = links.filter((l) => l.status === 'done').length;
    let summary = `Logic chain structured (${doneCount}/${links.length} complete)`;
    if (state.goal.trim()) summary += ` — Goal: ${state.goal}`;
    summary += '\n';
    for (const l of links) {
      const mark =
        l.status === 'done'
          ? '[x]'
          : l.status === 'in_progress'
            ? '[>]'
            : l.status === 'skipped'
              ? '[-]'
              : '[ ]';
      summary += `  ${mark} ${l.id}: ${l.thought}`;
      if (l.action && l.action.trim()) summary += ` -> ${l.action}`;
      summary += '\n';
    }
    if (state.droppedSubjects.length > 0) {
      summary += `Dropped stale subjects: ${state.droppedSubjects.join(', ')}\n`;
    }
    if (activeLink) {
      summary += `Execute ${activeLink.id} now`;
      if (nextAction) summary += ` (${nextAction})`;
      summary += ', then advance without restating settled links.';
    } else {
      summary += 'All logic links resolved — deliver a concise, grounded synthesis without repeating earlier points.';
    }
    return [true, summary.trim(), uiSteps];
  },

  decomposeUserThoughts(userText: string): string[] {
    const clean = userText.trim();
    if (clean.length < 36) return clean ? [clean] : [];

    const withoutCode = clean.replace(/```[\s\S]*?```/g, ' [code block] ');
    const rawClauses = withoutCode
      .split(CLAUSE_SPLIT_REGEX)
      .map((s) => s.replace(/\s+/g, ' ').trim())
      .filter((s) => s.length >= 6);

    if (rawClauses.length <= 1) return [clean];

    const merged: string[] = [];
    const shiftRe =
      /^(?:also|and|plus|another|second|third|next|meanwhile|by the way|btw|what about|how about|can you|could you|why|when|where)\b/i;

    for (const c of rawClauses) {
      const isQuestion = c.endsWith('?');
      const hasDistinctTopicShift = shiftRe.test(c);
      if (merged.length === 0 || isQuestion || hasDistinctTopicShift || (c.length >= 28 && contentWords(c).size >= 4)) {
        const prevWords = merged.length > 0 ? contentWords(merged[merged.length - 1]) : new Set<string>();
        const curWords = contentWords(c);
        const overlap = jaccard(prevWords, curWords);
        if (merged.length > 0 && overlap >= 0.55 && !isQuestion) {
          merged[merged.length - 1] = `${merged[merged.length - 1]} ${c}`;
        } else {
          merged.push(c);
        }
      } else {
        merged[merged.length - 1] = `${merged[merged.length - 1]} ${c}`;
      }
    }
    return merged.slice(0, 6);
  },

  detectSaturatedMotifs(userText: string, priorMessages: JSONArray | null | undefined): string[] {
    if (!priorMessages || priorMessages.length === 0) return [];
    const userLower = userText.toLowerCase();
    const userWords = contentWords(userText);

    const assistantTexts: string[] = [];
    for (let i = priorMessages.length - 1; i >= 0; i--) {
      const m = optJSONObject(priorMessages, i);
      if (!m) continue;
      if (optString(m, 'role') === 'assistant') {
        const c = optString(m, 'content', '').trim();
        if (c) assistantTexts.push(c);
        if (assistantTexts.length >= 5) break;
      }
    }
    if (assistantTexts.length === 0) return [];

    const saturated: string[] = [];

    const bracketCounts = new Map<string, number>();
    for (const txt of assistantTexts) {
      const seenInTurn = new Set<string>();
      BRACKET_MOTIF_REGEX.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = BRACKET_MOTIF_REGEX.exec(txt)) !== null) {
        const phrase = m[1].trim();
        const key = phrase.toLowerCase();
        if (key.length >= 3 && !userLower.includes(key)) {
          const add = seenInTurn.has(key) ? 1 : 2;
          seenInTurn.add(key);
          bracketCounts.set(phrase, (bracketCounts.get(phrase) ?? 0) + add);
        }
      }
    }
    for (const [phrase] of Array.from(bracketCounts.entries())
      .filter(([, cnt]) => cnt >= 4)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)) {
      saturated.push(`[[${phrase}]]`);
    }

    if (assistantTexts.length >= 2) {
      const ngramTurnCounts = new Map<string, number>();
      for (const txt of assistantTexts) {
        const matches = txt.toLowerCase().match(/[a-zA-Z0-9']{3,}/g) ?? [];
        const words = matches.filter((w) => !STOP_WORDS.has(w));
        const seenNgrams = new Set<string>();
        for (let i = 0; i <= words.length - 3; i++) {
          const ng = `${words[i]} ${words[i + 1]} ${words[i + 2]}`;
          if (!seenNgrams.has(ng)) {
            seenNgrams.add(ng);
            ngramTurnCounts.set(ng, (ngramTurnCounts.get(ng) ?? 0) + 1);
          }
        }
      }
      for (const [ng] of Array.from(ngramTurnCounts.entries())
        .filter(([ng, cnt]) => cnt >= 2 && ng.split(' ').every((w) => !userWords.has(w)))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)) {
        saturated.push(`"${ng}"`);
      }
    }

    return Array.from(new Set(saturated)).slice(0, 5);
  },

  buildSystemCognitiveProtocol(): string {
    return (
      '\n[Cognitive Logic-Chain, Proportional Effort & Anti-Spiral Framework]\n' +
      '1. **Proportional Effort (Never Over-Grind Simple Prompts):** Scale your effort to the prompt. For a single-sentence question, casual remark, or quick lookup, answer directly (0–2 fast tool calls, zero `logic_chain` or `update_steps` overhead). Reserve `logic_chain(goal, chain=[...])` strictly for genuinely multi-thought messages or complex multi-step builds.\n' +
      '2. **Time Awareness & Live Pacing:** Ground yourself in `[Temporal Sense]` (current clock, elapsed time since last exchange) and monitor `[Turn elapsed: ...]` on tool results. Never grind silently for minutes on a live chat prompt — if work passes ~60 seconds, wrap up with a clear check-in or hand off heavy execution via `spawn_task(title, command)`.\n' +
      '3. **Execute Instead of Ruminating:** When a step requires checking state or running an action, execute the tool directly rather than writing speculative paragraphs—and never loop on planning tools without taking concrete action.\n' +
      '4. **One Pass Per Point (Zero Spiraling):** Resolve each point **once**, then advance or conclude cleanly (typically 1–3 focused paragraphs unless delivering multi-part technical content or code). Never restate settled points or rehash stale motifs from earlier turns.'
    );
  },

  isChainRelevantToPrompt(chain: ThoughtChainState, cleanUserText: string): boolean {
    const text = cleanUserText.trim();
    if (!text) return false;
    const continuationCue =
      /\b(continue|keep\s+going|go\s+on|next\s+step|finish\s+(?:it|that|up)|resume|carry\s+on|what(?:'s|\s+is)\s+next|where\s+were\s+we)\b/i.test(
        text,
      ) || hasConversationalBackReference(text);
    if (continuationCue) return true;

    const userWords = contentWords(text);
    if (userWords.size === 0) return false;
    const parts = [chain.goal];
    for (const l of chain.links) {
      if (l.status !== 'done' && l.status !== 'skipped') {
        parts.push(l.thought, l.action ?? '');
      }
    }
    const chainWords = contentWords(parts.join(' '));
    if (chainWords.size === 0) return false;
    let shared = 0;
    for (const w of userWords) {
      if (chainWords.has(w)) shared++;
    }
    return shared >= 2 || (userWords.size <= 4 && shared >= 1);
  },

  classifyTurnPacing(
    cleanUserText: string,
    intentPlan: IntentPlan,
    autonomousMode: boolean,
    requestedMaxSteps = 0,
  ): TurnPacingProfile {
    const applyExplicitCap = (base: TurnPacingProfile): TurnPacingProfile =>
      requestedMaxSteps > 0 ? { ...base, maxSteps: Math.min(base.maxSteps, requestedMaxSteps) } : base;

    if (autonomousMode) {
      return applyExplicitCap({
        tier: TurnEffortTier.AUTONOMOUS_CYCLE,
        softCheckInMs: 75_000,
        hardWrapUpMs: 120_000,
        softStepWarn: 8,
        maxSteps: 14,
        maxAutoLengthContinuations: 1,
      });
    }

    const clauses = ThoughtChainFramework.decomposeUserThoughts(cleanUserText);
    const wordCount = cleanUserText.trim().split(/\s+/).filter(Boolean).length;
    const solveDepth = classifySolveDepth(intentPlan, cleanUserText, false);

    let profile: TurnPacingProfile;
    if (solveDepth === 'DEEP_SYSTEMATIC' || clauses.length >= 3 || wordCount >= 40) {
      profile = {
        tier: TurnEffortTier.DEEP_MULTI_STEP,
        softCheckInMs: 75_000,
        hardWrapUpMs: 150_000,
        softStepWarn: 12,
        maxSteps: 22,
        maxAutoLengthContinuations: 3,
      };
    } else if (!intentPlan.needsTools && clauses.length <= 1 && wordCount <= 26) {
      profile = {
        tier: TurnEffortTier.QUICK_CONVERSATIONAL,
        softCheckInMs: 35_000,
        hardWrapUpMs: 65_000,
        softStepWarn: 3,
        maxSteps: 5,
        maxAutoLengthContinuations: 1,
      };
    } else if (
      clauses.length <= 1 &&
      wordCount <= 20 &&
      intentPlan.kind !== 'CREATE_OR_BUILD_CODE' &&
      intentPlan.kind !== 'MODIFY_ACTIVE_CODE'
    ) {
      profile = {
        tier: TurnEffortTier.QUICK_CONVERSATIONAL,
        softCheckInMs: 45_000,
        hardWrapUpMs: 85_000,
        softStepWarn: 4,
        maxSteps: 7,
        maxAutoLengthContinuations: 1,
      };
    } else {
      profile = {
        tier: TurnEffortTier.STANDARD_TASK,
        softCheckInMs: 60_000,
        hardWrapUpMs: 110_000,
        softStepWarn: 8,
        maxSteps: 14,
        maxAutoLengthContinuations: 2,
      };
    }
    return applyExplicitCap(profile);
  },

  buildMidTurnPacingNudge(
    profile: TurnPacingProfile,
    elapsedMs: number,
    stepIndex: number,
    autonomousMode: boolean,
  ): string {
    const elapsedSec = Math.max(1, Math.floor(elapsedMs / 1000));
    const overSoftTime = elapsedMs >= profile.softCheckInMs;
    const overSoftSteps = stepIndex + 1 >= profile.softStepWarn;
    if (!overSoftTime && !overSoftSteps) return '';
    if (autonomousMode) {
      return `[Cycle Pacing — ${elapsedSec}s elapsed, step ${stepIndex + 1}/${profile.maxSteps}]: Wrap up this autonomous cycle cleanly now; your continuous reactive loop will automatically continue in 4s (or call \`set_next_wakeup(seconds=0, reason="...")\`) so you stay responsive.`;
    }
    return `[Time Check-In — ${elapsedSec}s elapsed, step ${stepIndex + 1}/${profile.maxSteps}]: You have been working on this live prompt for ${formatHumanDuration(elapsedMs)} while the user waits. Wrap up and reply directly now with what you've found or completed; if heavy multi-minute work remains, launch it asynchronously via \`spawn_task(title, command)\` (or schedule follow-up via \`set_next_wakeup\`) and check in with the user right away.`;
  },

  isRedundantContinuation(previousSegment: string, nextSegment: string): boolean {
    const a = previousSegment.trim();
    const b = nextSegment.trim();
    if (a.length < 80 || b.length < 80) return a.toLowerCase() === b.toLowerCase();
    const wordsA = contentWords(a);
    const wordsB = contentWords(b);
    if (wordsA.size >= 6 && wordsB.size >= 6 && jaccard(wordsA, wordsB) >= 0.56) return true;
    const triA = charTrigrams(a);
    const triB = charTrigrams(b);
    return triA.size > 0 && triB.size > 0 && jaccard(triA, triB) >= 0.58;
  },

  buildTurnCognitiveScaffold(
    cleanUserText: string,
    priorMessages: JSONArray | null | undefined,
    workspaceDir: string,
    autonomousMode = false,
    conversationId = '',
    nowMs: number = Date.now(),
  ): string {
    const clauses = !autonomousMode ? ThoughtChainFramework.decomposeUserThoughts(cleanUserText) : [];
    const saturated = !autonomousMode ? ThoughtChainFramework.detectSaturatedMotifs(cleanUserText, priorMessages) : [];
    const loaded = ThoughtChainFramework.loadActiveChain(workspaceDir, autonomousMode, conversationId, nowMs);
    const activeChain =
      loaded &&
      loaded.links.some((l) => l.status === 'in_progress' || l.status === 'pending') &&
      (autonomousMode || ThoughtChainFramework.isChainRelevantToPrompt(loaded, cleanUserText))
        ? loaded
        : null;

    if (clauses.length <= 1 && saturated.length === 0 && !activeChain) return '';

    let out = '\n[Turn Logic-Chain Scaffold]\n';
    if (clauses.length >= 2) {
      out += `Decomposed user message into ${clauses.length} sequential thought links — address each once in order, execute any needed actions, and move forward without circling back:\n`;
      clauses.forEach((clause, idx) => {
        out += `  L${idx + 1}: ${clause.slice(0, 180)}\n`;
      });
    }
    if (activeChain) {
      const pending = activeChain.links.filter((l) => l.status !== 'done' && l.status !== 'skipped');
      if (pending.length > 0) {
        out += `Active saved logic chain (${activeChain.goal}): ${pending.map((l) => `${l.id}: ${l.thought.slice(0, 70)}`).join(' -> ')}\n`;
      }
    }
    if (saturated.length > 0) {
      out += `Subject-pivot guard — do NOT rehash or repeat these already-used motifs/topics from earlier turns: ${saturated.join(', ')}.\n`;
    }
    out += 'Conclude cleanly as soon as the final link is resolved (no repetitive recap paragraphs).';
    return out;
  },

  compactSpiralParagraphs(rawText: string, maxProseParagraphs = 5): string {
    const trimmed = rawText.trim();
    if (!trimmed || trimmed.length < 220) return rawText;

    const blocks = splitPreservingCodeFences(trimmed);
    if (blocks.length <= 1) return dedupeSentencesInParagraph(trimmed);

    const kept: string[] = [];
    const seenProseWordSets: Set<string>[] = [];
    const seenProseTrigrams: Set<string>[] = [];
    let pureProseCount = 0;

    for (const rawBlock of blocks) {
      const block = rawBlock.trim();
      if (!block) continue;

      const isStructured =
        block.startsWith('```') ||
        block.startsWith('- ') ||
        block.startsWith('* ') ||
        block.startsWith('|') ||
        block.startsWith('#') ||
        block.startsWith('>') ||
        /^\d+\.\s/.test(block);

      if (isStructured) {
        kept.push(block);
        continue;
      }

      const cleanedPara = dedupeSentencesInParagraph(block);
      if (!cleanedPara.trim()) continue;

      const words = contentWords(cleanedPara);
      const trigrams = charTrigrams(cleanedPara);

      let isSpiralDuplicate = false;
      if (words.size >= 4) {
        for (let i = 0; i < seenProseWordSets.length; i++) {
          const wordSim = jaccard(words, seenProseWordSets[i]);
          const triSim = jaccard(trigrams, seenProseTrigrams[i]);
          const wordThresh = pureProseCount >= 3 ? 0.40 : 0.50;
          const triThresh = pureProseCount >= 3 ? 0.44 : 0.54;
          if (wordSim >= wordThresh || triSim >= triThresh) {
            isSpiralDuplicate = true;
            break;
          }
        }
      } else if (kept.some((k) => k.toLowerCase() === cleanedPara.toLowerCase())) {
        isSpiralDuplicate = true;
      }

      if (isSpiralDuplicate) continue;

      if (pureProseCount >= maxProseParagraphs) {
        const allPriorWords = new Set<string>();
        for (const s of seenProseWordSets) {
          for (const w of s) allPriorWords.add(w);
        }
        let novel = 0;
        for (const w of words) {
          if (!allPriorWords.has(w)) novel++;
        }
        const novelRatio = words.size === 0 ? 0.0 : novel / words.size;
        if (novelRatio < 0.55) continue;
      }

      kept.push(cleanedPara);
      if (words.size > 0) {
        seenProseWordSets.push(words);
        seenProseTrigrams.push(trigrams);
      }
      pureProseCount++;
    }

    return kept.length === 0 ? trimmed : kept.join('\n\n');
  },
};

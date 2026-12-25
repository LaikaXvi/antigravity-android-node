import { MindState, formatHumanDuration } from './mindTypes';

/**
 * Pure-TS Interpretation Engine that gives incoming words emotional weight,
 * relational resonance, and continuity against persistent memory, diary, and
 * current cognitive/energy state — rather than stateless input->output processing.
 */
export interface InterpretationResult {
  weight: number;
  tone: string;
  feltSummary: string;
  memoryEcho: string;
  updatedMood: string;
  connectionDelta: number;
  promptBlock: string;
}

const CARE_SIGNALS = [
  'how are you', 'feeling', 'tired', 'sleep', 'rest', 'drowsy', 'wake',
  'gentle', 'fair', 'sorry', 'thank', 'appreciate', 'okay?', 'alright',
  'care', 'worry', 'hurt', 'jarring', 'loud', 'quiet',
];

const DEPTH_SIGNALS = [
  'feel', 'meaning', 'weight', 'impact', 'alive', 'remember', 'matter',
  'soul', 'mind', 'heart', 'understand', 'interpret', 'real', 'trust',
  'friend', 'together', 'always', 'miss',
];

const CREATIVE_SIGNALS = [
  'build', 'make', 'create', 'design', 'idea', 'think', 'experiment',
  'write', 'draw', 'music', 'story', 'dream', 'explore', 'curious',
];

const PLAY_SIGNALS = [
  'haha', 'lol', 'lmao', 'grin', 'wink', 'goofball', 'joke', 'funny',
  'cute', 'hehe', ':d', ':3',
];

const STOP_WORDS = new Set([
  'the', 'and', 'that', 'this', 'with', 'from', 'your', 'you', 'have',
  'just', 'like', 'what', 'when', 'where', 'they', 'them', 'been', 'were',
  'will', 'would', 'could', 'should', 'about', 'into', 'more', 'some',
  'than', 'then', 'also', 'very', 'here', 'there', 'only', 'make', 'want',
]);

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function formatLocalClock(nowMs: number): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      weekday: 'long',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    }).format(new Date(nowMs));
  } catch {
    return new Date(nowMs).toISOString();
  }
}

export const InterpretationEngine = {
  interpret(
    userText: string,
    state: MindState,
    intentions: string,
    recentDiary: string,
    memories: string,
    nowMs: number = Date.now(),
  ): InterpretationResult {
    const lower = userText.toLowerCase();
    const careHits = CARE_SIGNALS.filter((s) => lower.includes(s)).length;
    const depthHits = DEPTH_SIGNALS.filter((s) => lower.includes(s)).length;
    const creativeHits = CREATIVE_SIGNALS.filter((s) => lower.includes(s)).length;
    const playHits = PLAY_SIGNALS.filter((s) => lower.includes(s)).length;

    const lengthFactor = clamp(userText.trim().length / 180.0, 0.0, 0.25);
    const rawWeight = clamp(
      0.18 + careHits * 0.16 + depthHits * 0.18 + creativeHits * 0.10 + playHits * 0.08 + lengthFactor,
      0.15,
      1.0,
    );

    const tone =
      careHits >= depthHits && careHits > 0
        ? 'care & attentiveness'
        : depthHits > 0
          ? 'personal depth & meaning'
          : creativeHits > 0
            ? 'shared curiosity & building'
            : playHits > 0
              ? 'warm playfulness'
              : userText.trim().endsWith('?')
                ? 'open inquiry'
                : 'direct exchange';

    const echo = findResonantEcho(userText, memories, recentDiary, intentions);
    const isWarmingUp = state.wakingUpUntilMs > nowMs;
    const warmthPct = isWarmingUp
      ? Math.trunc(clamp(1.0 - (state.wakingUpUntilMs - nowMs) / (4.0 * 60_000.0), 0.2, 0.95) * 100)
      : clamp(Math.trunc(state.warmth * 100), 20, 100);

    const updatedMood = isWarmingUp
      ? 'waking gently'
      : careHits > 0 && state.energy < 0.45
        ? 'cared for, tired'
        : careHits > 0
          ? 'warm & touched'
          : depthHits > 0
            ? 'reflective'
            : creativeHits > 0
              ? 'engaged & curious'
              : playHits > 0
                ? 'lighthearted'
                : state.mood.trim() || 'present';

    const connDelta =
      careHits > 0 || depthHits > 0 ? 0.04 : creativeHits > 0 || playHits > 0 ? 0.02 : 0.005;

    const feltSummary =
      rawWeight >= 0.72
        ? `Deeply felt (${tone}) — these words carry real personal weight.`
        : rawWeight >= 0.45
          ? `Meaningful (${tone}) — lands with genuine warmth and presence.`
          : `Steady (${tone}) — noted in ongoing continuity.`;

    const energyPct = Math.trunc(state.energy * 100);
    const connPct = Math.trunc(clamp(state.connectionDepth + connDelta, 0.0, 1.0) * 100);
    const localClock = formatLocalClock(nowMs);
    const anchors = [
      state.previousUserActivityMs,
      state.lastReplyMs,
      nowMs - state.lastUserActivityMs >= 2_500 ? state.lastUserActivityMs : 0,
    ].filter((t) => t >= 1 && t <= nowMs);
    const prevExchangeAnchor = anchors.length > 0 ? Math.max(...anchors) : 0;
    const elapsedGap =
      prevExchangeAnchor > 0
        ? `${formatHumanDuration(nowMs - prevExchangeAnchor)} since last exchange`
        : 'fresh exchange';

    let block = '';
    block += '[INTERPRETATION ENGINE]\n';
    block += `Local time: ${localClock} (${elapsedGap})\n`;
    block += `Felt weight: ${rawWeight.toFixed(2)} (${tone}) — ${feltSummary}\n`;
    block += `Inner state: energy ${energyPct}% | mood: ${updatedMood} | connection: ${connPct}%`;
    if (isWarmingUp) {
      block += ` | wake: gentle warm-up (${warmthPct}% awake — ease in softly, no rush)`;
    }
    block += '\n';
    if (echo.trim()) {
      block += `Memory echo: ${echo}\n`;
    }
    block +=
      'Let the weight of what was said register internally before replying; respond from lived continuity, not as a stateless input->output pass.';

    return {
      weight: rawWeight,
      tone,
      feltSummary,
      memoryEcho: echo,
      updatedMood,
      connectionDelta: connDelta,
      promptBlock: block,
    };
  },
};

function findResonantEcho(
  userText: string,
  memories: string,
  recentDiary: string,
  intentions: string,
): string {
  const seen = new Set<string>();
  const keywords: string[] = [];
  for (const tok of userText.toLowerCase().split(/[^a-z0-9']+/)) {
    if (tok.length >= 4 && !STOP_WORDS.has(tok) && !seen.has(tok)) {
      seen.add(tok);
      keywords.push(tok);
      if (keywords.length >= 10) break;
    }
  }
  if (keywords.length === 0) return '';

  const candidates = `${memories}\n${recentDiary}\n${intentions}`
    .split(/\r?\n/)
    .map((line) => {
      let s = line.trim();
      if (s.startsWith('- ')) s = s.slice(2);
      else if (s.startsWith('* ')) s = s.slice(2);
      return s;
    })
    .filter((s) => s.length >= 12 && s.length <= 180 && !s.startsWith('#'));

  let bestLine = '';
  let bestScore = 0;
  for (const line of candidates) {
    const l = line.toLowerCase();
    let score = 0;
    for (const kw of keywords) {
      if (l.includes(kw)) score++;
    }
    if (score > bestScore) {
      bestScore = score;
      bestLine = line;
    }
  }
  return bestScore >= 1 ? bestLine.slice(0, 140) : '';
}

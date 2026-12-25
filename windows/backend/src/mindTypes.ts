/**
 * Shared cognitive/mind state type definitions and duration helpers matching
 * Kotlin's `AgentMemoryStore.MindState` without introducing a hard dependency
 * on infrastructure files owned by Backend Core.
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

export function createDefaultMindState(overrides: Partial<MindState> = {}): MindState {
  return {
    enabled: true,
    phase: 'IDLE',
    boredom: 0.0,
    energy: 1.0,
    mood: 'ready',
    currentFocus: '',
    curiosityQueue: [],
    lastUserActivityMs: 0,
    lastPulseMs: 0,
    lastReflectionUserMs: 0,
    pulseCount: 0,
    consecutivePulsesSinceSleep: 0,
    lastExperiment: '',
    lastActiveModel: '',
    lastConversationId: '',
    sleepStartedAtMs: 0,
    sleepUntilMs: 0,
    sleepReason: '',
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
    lastOutreachText: '',
    nextWakeAtMs: 0,
    nextWakeReason: '',
    sleepStartEnergy: -1.0,
    lastReplyText: '',
    lastReplyMs: 0,
    warmth: 1.0,
    wakingUpUntilMs: 0,
    lastInnerWeight: '',
    connectionDepth: 0.5,
    lastEnergyUpdateMs: 0,
    previousUserActivityMs: 0,
    ...overrides,
  };
}

export function isMindSleeping(state: Pick<MindState, 'phase' | 'sleepUntilMs'>, nowMs = Date.now()): boolean {
  return state.phase === 'SLEEPING' && (state.sleepUntilMs <= 0 || nowMs < state.sleepUntilMs);
}

export function formatHumanDuration(deltaMs: number): string {
  const safeMs = Math.max(0, deltaMs);
  const totalSec = Math.floor(safeMs / 1000);
  if (totalSec < 5) return 'just now';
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
  if (hourOfDay >= 0 && hourOfDay <= 4) return 'late night';
  if (hourOfDay >= 5 && hourOfDay <= 8) return 'early morning';
  if (hourOfDay >= 9 && hourOfDay <= 11) return 'morning';
  if (hourOfDay >= 12 && hourOfDay <= 16) return 'afternoon';
  if (hourOfDay >= 17 && hourOfDay <= 20) return 'evening';
  return 'night';
}

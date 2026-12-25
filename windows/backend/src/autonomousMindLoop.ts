import { MindState } from './mindTypes';

/**
 * Self-directed, open-ended autonomous cognitive loop for Atmosphere on Windows.
 */

export enum CognitivePhase {
  IDLE = 'IDLE',
  VOLITIONAL = 'VOLITIONAL',
  REFLECTING = 'REFLECTING',
  EXPLORING = 'EXPLORING',
  EXPERIMENTING = 'EXPERIMENTING',
  REACHING_OUT = 'REACHING_OUT',
  SLEEPING = 'SLEEPING',
  RESTING = 'RESTING',
}

export interface PulseDecision {
  shouldRun: boolean;
  phase: CognitivePhase;
  updatedBoredom: number;
  reason: string;
  updatedEnergy: number;
  shouldWake?: boolean;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function sleepRecharge(startEnergy: number, currentEnergy: number, sleptMs: number, plannedMs: number): number {
  const base = startEnergy >= 0 && startEnergy <= 1 ? startEnergy : currentEnergy;
  const planned = Math.max(60_000, plannedMs);
  const ratio = clamp(Math.max(0, sleptMs) / planned, 0, 1);
  const target = clamp(base + (1.0 - base) * ratio, 0, 1);
  return Math.max(clamp(currentEnergy, 0, 1), target);
}

export class AutonomousMindLoop {
  static readonly DEFAULT_ACTIVE_CONTINUATION_MS = 4_000;
  static readonly DEFAULT_LOCAL_PACE_MS = 45_000;
  static readonly DEFAULT_REMOTE_PACE_MS = 75_000;
  static readonly DEFAULT_EMBODIED_PLAY_PACE_MS = 28_000;
  static readonly SUBCONSCIOUS_TIC_INTERVAL_MS = 22_000;
  static readonly POST_CHAT_SETTLE_MS = 8_000;
  static readonly ERROR_BACKOFF_MS = 30_000;
  static readonly MAX_SAFE_TEMP_C = 41.0;
  static readonly MIN_BATTERY_UNPLUGGED = 15;
  static readonly DEFAULT_SLEEP_MINUTES = 60;

  static readonly MIN_INTERVAL_MS = 3_000;
  static readonly MAX_INTERVAL_MS = 6 * 24 * 3600 * 1000;

  static readonly INTERVAL_MILESTONES_MS: Array<[string, number]> = [
    ['3s', 3_000],
    ['1m', 60_000],
    ['1h', 3_600_000],
    ['6h', 21_600_000],
    ['12h', 43_200_000],
    ['24h', 86_400_000],
    ['3d', 259_200_000],
    ['6d', AutonomousMindLoop.MAX_INTERVAL_MS],
  ];

  static intervalToProgress(intervalMs: number, maxProgress = 1000): number {
    const clamped = clamp(intervalMs, AutonomousMindLoop.MIN_INTERVAL_MS, AutonomousMindLoop.MAX_INTERVAL_MS);
    const logMin = Math.log(AutonomousMindLoop.MIN_INTERVAL_MS);
    const logMax = Math.log(AutonomousMindLoop.MAX_INTERVAL_MS);
    const t = clamp((Math.log(clamped) - logMin) / (logMax - logMin), 0, 1);
    return clamp(Math.round(t * maxProgress), 0, maxProgress);
  }

  static progressToIntervalMs(progress: number, maxProgress = 1000): number {
    const t = clamp(progress / Math.max(1, maxProgress), 0, 1);
    const logMin = Math.log(AutonomousMindLoop.MIN_INTERVAL_MS);
    const logMax = Math.log(AutonomousMindLoop.MAX_INTERVAL_MS);
    const raw = Math.trunc(Math.exp(logMin + t * (logMax - logMin)));
    return clamp(raw, AutonomousMindLoop.MIN_INTERVAL_MS, AutonomousMindLoop.MAX_INTERVAL_MS);
  }

  static formatIntervalLabel(intervalMs: number): string {
    const sec = Math.trunc(Math.max(AutonomousMindLoop.MIN_INTERVAL_MS, intervalMs) / 1000);
    if (sec < 60) return `${sec}s`;
    if (sec < 3600) {
      const m = Math.trunc(sec / 60);
      const s = sec % 60;
      return s === 0 || m >= 5 ? `${m}m` : `${m}m ${s}s`;
    }
    if (sec < 86_400) {
      const h = Math.trunc(sec / 3600);
      const m = Math.trunc((sec % 3600) / 60);
      return m === 0 || h >= 6 ? `${h}h` : `${h}h ${m}m`;
    }
    const d = Math.trunc(sec / 86_400);
    const h = Math.trunc((sec % 86_400) / 3600);
    return h === 0 ? `${d}d` : `${d}d ${h}h`;
  }

  static classifyThinkingLevel(phase: CognitivePhase, currentFocus: string): 'low' | 'medium' | 'high' {
    const f = currentFocus.trim().toLowerCase();
    const complexKeywords = [
      'code', 'debug', 'refactor', 'implement', 'build', 'compile',
      'architect', 'analyze', 'research', 'experiment', 'algorithm',
      'script', 'test', 'fix', 'patch', 'multi-step', 'plan',
    ];
    const hasComplexIntent = f.length >= 120 || complexKeywords.some((k) => f.includes(k));
    if (phase === CognitivePhase.EXPERIMENTING || hasComplexIntent) return 'high';
    if (phase === CognitivePhase.EXPLORING || phase === CognitivePhase.REFLECTING || f.length >= 48) return 'medium';
    return 'low';
  }

  static computeBoredom(idleMs: number, currentBoredom: number, sinceLastPulseMs: number): number {
    if (idleMs < 60_000) return 0.05;
    const referenceMs = Math.min(idleMs, Math.max(0, sinceLastPulseMs));
    const ramp = clamp(referenceMs / (20.0 * 60_000.0), 0.0, 0.85);
    const floor = clamp(idleMs / (30.0 * 60_000.0), 0.0, 0.95);
    return clamp(Math.max(currentBoredom, ramp, floor), 0.0, 1.0);
  }

  static pickSubconsciousMinecraftTic(state: MindState, hasActiveGoal: boolean, seed: number): string {
    const idx = Math.abs(Math.trunc(seed));
    const moodLow = state.mood.toLowerCase();
    if (state.energy <= 0.30) {
      const sleepy = ['stretch', 'sky_gaze', 'curious_glance'];
      return sleepy[idx % sleepy.length];
    }
    if (hasActiveGoal) {
      const pondering = ['pace_ponder', 'curious_glance', 'fidget_hands', 'nod'];
      return pondering[idx % pondering.length];
    }
    if (state.boredom >= 0.42) {
      const restless = ['fidget_hands', 'pace_ponder', 'sky_gaze', 'spin', 'shoulder_check'];
      return restless[idx % restless.length];
    }
    if (moodLow.includes('play') || moodLow.includes('excit') || moodLow.includes('happy') || moodLow.includes('warm')) {
      const upbeat = ['happy_bounce', 'curious_glance', 'crouch_tap', 'spin'];
      return upbeat[idx % upbeat.length];
    }
    const ambient = ['curious_glance', 'sky_gaze', 'fidget_hands', 'shoulder_check', 'stretch'];
    return ambient[idx % ambient.length];
  }

  static decideNextPulse(
    state: MindState,
    nowMs: number,
    userTurnActive: boolean,
    tempC: number,
    batteryPct: number,
    charging: boolean,
    isLocalModel: boolean,
    serviceStartedAtMs = 0,
    isEmbodiedInMinecraft = false,
  ): PulseDecision {
    if (!state.enabled) {
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: state.boredom,
        reason: 'Autonomous loop paused',
        updatedEnergy: state.energy,
      };
    }
    if (userTurnActive) {
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: 0.05,
        reason: 'User turn active',
        updatedEnergy: state.energy,
      };
    }

    if (state.phase === 'SLEEPING') {
      const plannedEnd = state.sleepUntilMs;
      if (plannedEnd > 0 && nowMs < plannedEnd) {
        const sleptMs = state.sleepStartedAtMs > 0 ? Math.max(0, nowMs - state.sleepStartedAtMs) : 0;
        const plannedMs =
          plannedEnd > state.sleepStartedAtMs && state.sleepStartedAtMs > 0
            ? Math.max(60_000, plannedEnd - state.sleepStartedAtMs)
            : AutonomousMindLoop.DEFAULT_SLEEP_MINUTES * 60_000;
        return {
          shouldRun: false,
          phase: CognitivePhase.SLEEPING,
          updatedBoredom: 0.0,
          reason: state.sleepReason.trim() || 'Sleeping and recharging',
          updatedEnergy: sleepRecharge(state.sleepStartEnergy, state.energy, sleptMs, plannedMs),
        };
      }
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: 0.0,
        reason: 'Waking up naturally',
        updatedEnergy: 1.0,
        shouldWake: true,
      };
    }

    if (tempC >= AutonomousMindLoop.MAX_SAFE_TEMP_C) {
      return {
        shouldRun: false,
        phase: CognitivePhase.RESTING,
        updatedBoredom: state.boredom,
        reason: `Thermal protection (${tempC.toFixed(1)}°C)`,
        updatedEnergy: state.energy,
      };
    }
    if (batteryPct >= 1 && batteryPct < AutonomousMindLoop.MIN_BATTERY_UNPLUGGED && !charging) {
      return {
        shouldRun: false,
        phase: CognitivePhase.RESTING,
        updatedBoredom: state.boredom,
        reason: `Low battery protection (${batteryPct}%)`,
        updatedEnergy: state.energy,
      };
    }

    const anchorMs =
      state.lastUserActivityMs > 0
        ? state.lastUserActivityMs
        : serviceStartedAtMs > 0
          ? serviceStartedAtMs
          : nowMs;
    const idleMs = Math.max(0, nowMs - anchorMs);
    const sinceLastPulseMs = state.lastPulseMs > 0 ? Math.max(0, nowMs - state.lastPulseMs) : idleMs;
    const nextBoredom = AutonomousMindLoop.computeBoredom(idleMs, state.boredom, sinceLastPulseMs);

    if (state.wakingUpUntilMs > nowMs && (state.nextWakeAtMs <= 0 || nowMs < state.nextWakeAtMs)) {
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: state.boredom,
        reason: 'Warming up gently after rest',
        updatedEnergy: state.energy,
      };
    }

    if (state.nextWakeAtMs > 0) {
      return nowMs >= state.nextWakeAtMs
        ? {
            shouldRun: true,
            phase: CognitivePhase.VOLITIONAL,
            updatedBoredom: nextBoredom,
            reason: state.nextWakeReason.trim() || 'Continuous self-directed continuation',
            updatedEnergy: state.energy,
          }
        : {
            shouldRun: false,
            phase: CognitivePhase.IDLE,
            updatedBoredom: nextBoredom,
            reason: state.nextWakeReason.trim() || 'Waiting for scheduled continuation',
            updatedEnergy: state.energy,
          };
    }

    if (state.lastUserActivityMs > 0 && idleMs < AutonomousMindLoop.POST_CHAT_SETTLE_MS) {
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: nextBoredom,
        reason: 'Brief yield after live turn',
        updatedEnergy: state.energy,
      };
    }

    const defaultPaceMs = isEmbodiedInMinecraft
      ? AutonomousMindLoop.DEFAULT_EMBODIED_PLAY_PACE_MS
      : isLocalModel
        ? AutonomousMindLoop.DEFAULT_LOCAL_PACE_MS
        : AutonomousMindLoop.DEFAULT_REMOTE_PACE_MS;

    if (state.lastPulseMs > 0 && sinceLastPulseMs < defaultPaceMs) {
      return {
        shouldRun: false,
        phase: CognitivePhase.IDLE,
        updatedBoredom: nextBoredom,
        reason: 'Idle between quiet cycles',
        updatedEnergy: state.energy,
      };
    }

    return {
      shouldRun: true,
      phase: CognitivePhase.VOLITIONAL,
      updatedBoredom: nextBoredom,
      reason: 'Continuous autonomous cycle',
      updatedEnergy: state.energy,
    };
  }
}

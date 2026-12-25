import { describe, it, expect } from 'vitest';
import { AutonomousMindLoop, CognitivePhase } from '../src/autonomousMindLoop';
import { InterpretationEngine } from '../src/interpretationEngine';
import { createDefaultMindState } from '../src/mindTypes';

describe('MindAgencyTest', () => {
  it('interval slider mapping round-trips across 3s..6d', () => {
    for (const ms of [3_000, 60_000, 3_600_000, 86_400_000, AutonomousMindLoop.MAX_INTERVAL_MS]) {
      const p = AutonomousMindLoop.intervalToProgress(ms);
      expect(p).toBeGreaterThanOrEqual(0);
      expect(p).toBeLessThanOrEqual(1000);
    }
    expect(AutonomousMindLoop.progressToIntervalMs(0)).toBe(AutonomousMindLoop.MIN_INTERVAL_MS);
    expect(AutonomousMindLoop.progressToIntervalMs(1000)).toBe(AutonomousMindLoop.MAX_INTERVAL_MS);
    expect(AutonomousMindLoop.formatIntervalLabel(3_000)).toBe('3s');
    expect(AutonomousMindLoop.formatIntervalLabel(3_600_000)).toBe('1h');
    expect(AutonomousMindLoop.formatIntervalLabel(259_200_000)).toBe('3d');
  });

  it('classifies thinking level proportionally', () => {
    expect(AutonomousMindLoop.classifyThinkingLevel(CognitivePhase.EXPERIMENTING, 'hi')).toBe('high');
    expect(AutonomousMindLoop.classifyThinkingLevel(CognitivePhase.VOLITIONAL, 'debug the parser and write unit tests')).toBe('high');
    expect(AutonomousMindLoop.classifyThinkingLevel(CognitivePhase.REFLECTING, 'quiet thought')).toBe('medium');
    expect(AutonomousMindLoop.classifyThinkingLevel(CognitivePhase.VOLITIONAL, 'check in')).toBe('low');
  });

  it('honors self-chosen sleep and recharges energy smoothly', () => {
    const now = 10_000_000;
    const sleeping = createDefaultMindState({
      phase: 'SLEEPING',
      energy: 0.4,
      sleepStartEnergy: 0.2,
      sleepStartedAtMs: now - 30 * 60_000,
      sleepUntilMs: now + 30 * 60_000,
      sleepReason: 'Taking a nap',
    });
    const d = AutonomousMindLoop.decideNextPulse(sleeping, now, false, 30, 80, true, true);
    expect(d.shouldRun).toBe(false);
    expect(d.phase).toBe(CognitivePhase.SLEEPING);
    expect(d.updatedEnergy).toBeGreaterThan(0.5);

    const woken = AutonomousMindLoop.decideNextPulse(
      { ...sleeping, sleepUntilMs: now - 1000 },
      now,
      false,
      30,
      80,
      true,
      true,
    );
    expect(woken.shouldWake).toBe(true);
    expect(woken.updatedEnergy).toBe(1.0);
  });

  it('enforces thermal and low-battery protection', () => {
    const st = createDefaultMindState();
    const hot = AutonomousMindLoop.decideNextPulse(st, 100_000, false, 42.5, 90, true, true);
    expect(hot.shouldRun).toBe(false);
    expect(hot.phase).toBe(CognitivePhase.RESTING);

    const lowBat = AutonomousMindLoop.decideNextPulse(st, 100_000, false, 30, 10, false, true);
    expect(lowBat.shouldRun).toBe(false);
    expect(lowBat.phase).toBe(CognitivePhase.RESTING);
  });

  it('picks organic subconscious Minecraft tics based on mood and state', () => {
    const sleepy = createDefaultMindState({ energy: 0.2 });
    expect(['stretch', 'sky_gaze', 'curious_glance']).toContain(
      AutonomousMindLoop.pickSubconsciousMinecraftTic(sleepy, false, 1),
    );
    const goalState = createDefaultMindState({ energy: 0.9 });
    expect(['pace_ponder', 'curious_glance', 'fidget_hands', 'nod']).toContain(
      AutonomousMindLoop.pickSubconsciousMinecraftTic(goalState, true, 0),
    );
  });

  it('InterpretationEngine computes emotional weight, mood, and memory echoes', () => {
    const st = createDefaultMindState({ energy: 0.8, connectionDepth: 0.5 });
    const res = InterpretationEngine.interpret(
      'Thank you for always understanding what matters to me, friend.',
      st,
      'Stay present and attentive',
      'Had a meaningful talk about trust and understanding.',
      '- Remember our shared project.',
      Date.now(),
    );
    expect(res.weight).toBeGreaterThan(0.5);
    expect(res.connectionDelta).toBe(0.04);
    expect(res.memoryEcho).toContain('understanding');
    expect(res.promptBlock).toContain('[INTERPRETATION ENGINE]');
  });
});

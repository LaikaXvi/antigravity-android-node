import { describe, it, expect } from 'vitest';
import { ThoughtChainFramework, TurnEffortTier } from '../src/thoughtChainFramework';
import { formatHumanDuration, partOfDayLabel } from '../src/mindTypes';

describe('TemporalAndTurnPacingTest', () => {
  it('formats human durations and parts of day cleanly', () => {
    expect(formatHumanDuration(2_000)).toBe('just now');
    expect(formatHumanDuration(42_000)).toBe('42s');
    expect(formatHumanDuration(125_000)).toBe('2m 5s');
    expect(formatHumanDuration(7_200_000)).toBe('2h');
    expect(formatHumanDuration(90_000_000)).toBe('1d 1h');

    expect(partOfDayLabel(2)).toBe('late night');
    expect(partOfDayLabel(7)).toBe('early morning');
    expect(partOfDayLabel(14)).toBe('afternoon');
    expect(partOfDayLabel(22)).toBe('night');
  });

  it('scales turn pacing budget proportionally to prompt effort', () => {
    const quick = ThoughtChainFramework.classifyTurnPacing(
      'hey how are you doing?',
      { kind: 'CHAT_ONLY', needsTools: false, reason: 'casual', isActionable: false } as any,
      false,
    );
    expect(quick.tier).toBe(TurnEffortTier.QUICK_CONVERSATIONAL);
    expect(quick.maxSteps).toBeLessThanOrEqual(7);

    const deep = ThoughtChainFramework.classifyTurnPacing(
      'build a sqlite cli app with unit tests and refactor the module architecture cleanly',
      { kind: 'CREATE_OR_BUILD_CODE', needsTools: true, reason: 'build', isActionable: true } as any,
      false,
    );
    expect(deep.tier).toBe(TurnEffortTier.DEEP_MULTI_STEP);
    expect(deep.maxSteps).toBeGreaterThanOrEqual(15);

    const capped = ThoughtChainFramework.classifyTurnPacing(
      'build a sqlite cli app with unit tests and refactor the module architecture cleanly',
      { kind: 'CREATE_OR_BUILD_CODE', needsTools: true, reason: 'build', isActionable: true } as any,
      false,
      6,
    );
    expect(capped.maxSteps).toBe(6);

    const auto = ThoughtChainFramework.classifyTurnPacing(
      'explore',
      { kind: 'GENERAL_AGENTIC', needsTools: true, reason: 'auto', isActionable: true } as any,
      true,
    );
    expect(auto.tier).toBe(TurnEffortTier.AUTONOMOUS_CYCLE);
  });

  it('emits mid-turn pacing nudges once soft threshold is exceeded', () => {
    const profile = ThoughtChainFramework.classifyTurnPacing(
      'hi',
      { kind: 'CHAT_ONLY', needsTools: false, reason: 'chat', isActionable: false } as any,
      false,
    );
    expect(ThoughtChainFramework.buildMidTurnPacingNudge(profile, 5_000, 0, false)).toBe('');
    expect(ThoughtChainFramework.buildMidTurnPacingNudge(profile, 40_000, 0, false)).toContain('Time Check-In');
    expect(ThoughtChainFramework.buildMidTurnPacingNudge(profile, 80_000, 0, true)).toContain('Cycle Pacing');
  });

  it('detects redundant length-continuation segments', () => {
    const seg = 'The parser reads input tokens sequentially, validates grammar rules, constructs an abstract syntax tree, and emits formatted output cleanly.';
    expect(ThoughtChainFramework.isRedundantContinuation(seg, seg)).toBe(true);
    expect(
      ThoughtChainFramework.isRedundantContinuation(
        seg,
        'Next we configure deployment scripts for Windows installers, verify packaging manifests, and run smoke checks against the built binary.',
      ),
    ).toBe(false);
  });
});

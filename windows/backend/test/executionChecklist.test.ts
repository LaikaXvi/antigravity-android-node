import { describe, it, expect } from 'vitest';
import { ExecutionChecklist } from '../src/executionChecklist';

describe('ExecutionChecklistTest', () => {
  it('dynamicAddStepsBracketsNewWorkAndAutoCompletesOnFinish', () => {
    const emissions: any[][] = [];
    const cl = new ExecutionChecklist((a) => emissions.push(a));
    cl.applyToolUpdate({
      steps: [
        { title: 'Inspect failing service', status: 'in_progress' },
        { title: 'Patch root cause', status: 'pending' },
      ],
    });
    expect(cl.agentOwned).toBe(true);
    expect(cl.size()).toBe(2);

    cl.onToolStart('Read Foo.kt');
    expect(cl.size()).toBe(2);
    expect(cl.snapshot()[0].title).toBe('Inspect failing service');

    cl.applyToolUpdate({
      complete_current: true,
      add_steps: ['Update schema migration', 'Run integration tests', 'Patch root cause'],
    });
    const mid = cl.snapshot();
    expect(mid.length).toBe(4);
    expect(mid[0].status).toBe('done');
    expect(mid[1].status).toBe('in_progress');
    expect(mid[2].title).toBe('Update schema migration');
    expect(mid[2].status).toBe('pending');
    expect(mid[3].title).toBe('Run integration tests');

    cl.finalize(false);
    const done = cl.snapshot();
    expect(done.length).toBe(4);
    for (const s of done) expect(s.status).toBe('done');
    expect(emissions.length).toBeGreaterThanOrEqual(3);
  });

  it('cancelledFinalizeDoesNotMarkUnfinishedStepsDone', () => {
    const cl = new ExecutionChecklist();
    cl.applyToolUpdate({ add_steps: ['Investigate logs', 'Apply fix'] });
    cl.finalize(true);
    const snap = cl.snapshot();
    expect(snap[0].status).toBe('skipped');
    expect(snap[1].status).toBe('pending');
  });

  it('inlineBracketedNextStepsAreExtractedAndStrippedFromProse', () => {
    const raw = [
      'Found another edge case in the parser.',
      '[NEXT_STEPS]',
      '- [x] Reproduce crash',
      '- Handle empty header',
      '- Re-run unit tests',
      '[/NEXT_STEPS]',
      'Continuing now.',
    ].join('\n');
    const [cleaned, extracted] = ExecutionChecklist.extractInlineBracketedSteps(raw);
    expect(cleaned).not.toContain('[NEXT_STEPS]');
    expect(cleaned).toContain('Found another edge case');
    expect(cleaned).toContain('Continuing now.');
    expect(extracted.length).toBe(3);
    expect(extracted[0]).toEqual(['Reproduce crash', 'done']);
    expect(extracted[1]).toEqual(['Handle empty header', null]);
    expect(extracted[2]).toEqual(['Re-run unit tests', null]);
  });
});

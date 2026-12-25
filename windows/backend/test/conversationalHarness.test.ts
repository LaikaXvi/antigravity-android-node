import { describe, it, expect } from 'vitest';
import {
  extractExplicitFilename,
  findConversationActiveFile,
  hasConversationalBackReference,
  isRunnableScript,
  runCommandForFile,
  isConversationalMetaRemark,
  promptNeedsTools,
  classifySolveDepth,
} from '../src/conversationalHarness';
import {
  canonicalToolName,
  pythonRepairCandidates,
  bashRepairCandidates,
  parseFallbackToolCalls,
} from '../src/agenticToolkit';

describe('ConversationalHarnessTest', () => {
  it('extracts explicit filenames from prompts', () => {
    expect(extractExplicitFilename('please edit snake_game.py right now')).toBe('snake_game.py');
    expect(extractExplicitFilename('check src/app.ts for bugs')).toBe('app.ts');
    expect(extractExplicitFilename('just saying hi today')).toBeNull();
  });

  it('finds active conversation file from prior messages', () => {
    const prior = [
      { role: 'user', content: 'write a script' },
      { role: 'assistant', content: 'I created `demo.py` for you.' },
    ];
    expect(findConversationActiveFile('run it again', prior)).toBe('demo.py');
  });

  it('detects conversational back-references', () => {
    expect(hasConversationalBackReference('run it')).toBe(true);
    expect(hasConversationalBackReference('fix that file please')).toBe(true);
  });

  it('recognizes runnable scripts and commands', () => {
    expect(isRunnableScript('app.py')).toBe(true);
    expect(isRunnableScript('build.sh')).toBe(true);
    expect(isRunnableScript('notes.md')).toBe(false);
    expect(runCommandForFile('app.py')).toContain('python');
  });

  it('identifies meta remarks about agent stalling without false positives', () => {
    expect(isConversationalMetaRemark("you're stuck taking 5 minutes on a file question?")).toBe(true);
    expect(isConversationalMetaRemark('read notes.txt and summarize it')).toBe(false);
  });

  it('promptNeedsTools separates casual chat from tasks', () => {
    expect(promptNeedsTools('hey, how are you?')).toBe(false);
    expect(promptNeedsTools('please write a python script foo.py and run it')).toBe(true);
  });

  it('classifySolveDepth scales depth by prompt complexity', () => {
    expect(
      classifySolveDepth(
        { kind: 'CHAT_ONLY', needsTools: false, reason: 'chat', isActionable: false } as any,
        'hello',
        false,
      ),
    ).toBe('INSTANT');

    expect(
      classifySolveDepth(
        { kind: 'CREATE_OR_BUILD_CODE', needsTools: true, reason: 'build', isActionable: true } as any,
        'build a multi-step sqlite cli app with unit tests and refactor architecture',
        false,
      ),
    ).toBe('DEEP_SYSTEMATIC');
  });

  it('repairs python indentation and parses fallback XML tool calls', () => {
    const pyFixed = pythonRepairCandidates('    def f():\n        return 1');
    expect(pyFixed.some((c) => c.startsWith('def f():'))).toBe(true);

    const shFixed = bashRepairCandidates('```bash\necho hi\n```');
    expect(shFixed).toContain('echo hi');

    const calls = parseFallbackToolCalls('<tool_call>{"name":"ls","arguments":{"path":"src"}}</tool_call>');
    expect(calls.length).toBe(1);
    expect(calls[0][0]).toBe('list_dir');
    expect(canonicalToolName('powershell')).toBe('run_command');
  });
});

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { DependencyAndLearningHarness } from '../src/dependencyAndLearningHarness';

describe('DependencyAndLearningHarnessTest', () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'atm-deps-'));
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('resolves CLI and Python package aliases and large downloads', () => {
    expect(DependencyAndLearningHarness.resolveArchPackageName('node')).toBe('nodejs');
    expect(DependencyAndLearningHarness.resolveArchPackageName('rg')).toBe('ripgrep');
    expect(DependencyAndLearningHarness.resolvePipPackageName('PIL')).toBe('pillow');
    expect(DependencyAndLearningHarness.resolvePipPackageName('cv2')).toBe('opencv-python');
    expect(DependencyAndLearningHarness.isLargeDownload('rustc')).toBe(true);
    expect(DependencyAndLearningHarness.isLargeDownload('jq')).toBe(false);
  });

  it('creates, deduplicates, captures reply, and records learned takeaway', () => {
    const req1 = DependencyAndLearningHarness.createOrUpdateRequest(
      tmpDir,
      'PDF parser',
      'Which PDF library do you prefer?',
      'preference',
      ['pymupdf'],
      ['pymupdf', 'pypdf'],
      'Need to extract tables',
      ['pymupdf'],
      'conv-1',
    );
    const req2 = DependencyAndLearningHarness.createOrUpdateRequest(
      tmpDir,
      'PDF parser',
      'which pdf library do you prefer?',
    );
    expect(req2.id).toBe(req1.id);
    expect(DependencyAndLearningHarness.getPendingRequests(tmpDir).length).toBe(1);

    const formatted = DependencyAndLearningHarness.formatQuestionForUser(req1);
    expect(formatted).toContain('Which PDF library');
    expect(formatted).toContain('Missing prerequisites: pymupdf');

    const captured = DependencyAndLearningHarness.captureUserReplyIfPending(tmpDir, 'Use pymupdf please', 'conv-1');
    expect(captured.length).toBe(1);
    expect(captured[0].status).toBe('answered');

    const ctx = DependencyAndLearningHarness.buildPendingRequestsContextBlock(tmpDir);
    expect(ctx).toContain('learn_from_answer');

    const memories: string[] = [];
    const diary: string[] = [];
    const [ok, msg] = DependencyAndLearningHarness.recordLearnedAnswer(
      tmpDir,
      {
        rememberMemory: (cat, text) => memories.push(`${cat}: ${text}`),
        appendDiary: (tag, text) => diary.push(`${tag}: ${text}`),
      },
      req1.id,
      'User prefers pymupdf for PDF table extraction',
    );
    expect(ok).toBe(true);
    expect(msg).toContain('resolved');
    expect(memories[0]).toContain('pymupdf');
    expect(diary[0]).toContain('LEARNED');
    expect(DependencyAndLearningHarness.getPendingRequests(tmpDir).length).toBe(0);
    expect(DependencyAndLearningHarness.getAnsweredUnresolvedRequests(tmpDir).length).toBe(0);
  });

  it('analyzeDependencies classifies installed vs missing vs env vs bridges', () => {
    const [ok, report] = DependencyAndLearningHarness.analyzeDependencies(
      tmpDir,
      {
        goal: 'video tool',
        packages: ['jq', 'ffmpeg', 'rustc'],
        python_modules: ['requests', 'PIL'],
        env_vars: ['MISSING_DEMO_API_KEY'],
        permissions: ['minecraft'],
      },
      { ready: true },
      false,
      false,
      (cmd) => {
        if (cmd.join(' ').includes('command -v')) {
          return [true, 'OK:jq\nMISS:ffmpeg\nMISS:rustc'];
        }
        return [true, 'OK:requests\nMISS:PIL'];
      },
    );
    expect(ok).toBe(true);
    expect(report).toContain('cli:jq');
    expect(report).toContain('ffmpeg');
    expect(report).toContain('Large downloads');
    expect(report).toContain('pillow');
    expect(report).toContain('MISSING_DEMO_API_KEY');
    expect(report).toContain('Minecraft suit bridge');
  });
});

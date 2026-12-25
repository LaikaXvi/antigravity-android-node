import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { WorkspaceFileSearch } from '../src/workspaceFileSearch';

describe('WorkspaceFileSearchTest', () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'atm-search-'));
    fs.writeFileSync(path.join(tmpDir, 'notes.txt'), 'hello atmosphere windows port\nsecond line');
    fs.mkdirSync(path.join(tmpDir, 'src'), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, 'src', 'hello.ts'), 'export const greeting = "hello";');
    fs.mkdirSync(path.join(tmpDir, 'node_modules', 'pkg'), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, 'node_modules', 'pkg', 'index.js'), 'hello from node_modules');
    fs.mkdirSync(path.join(tmpDir, '.agents', 'skills', 'demo'), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, '.agents', 'skills', 'demo', 'SKILL.md'), 'hello skill');
    fs.mkdirSync(path.join(tmpDir, '.agents', 'pkg', 'root'), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, '.agents', 'pkg', 'root', 'ignored.txt'), 'hello ignored pkg');
    fs.writeFileSync(path.join(tmpDir, 'binary.bin'), Buffer.from([0x00, 0x01, 0x02, 0x68, 0x65, 0x6c, 0x6c, 0x6f]));
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('lists directory entries non-recursively and recursively while skipping node_modules and .agents/pkg', () => {
    const flat = WorkspaceFileSearch.listWorkspaceDirectory(tmpDir, false);
    expect(flat).toContain('notes.txt');
    expect(flat).toContain('src ([DIR])');

    const rec = WorkspaceFileSearch.listWorkspaceDirectory(tmpDir, true, 4);
    expect(rec).toContain('src/hello.ts');
    expect(rec).toContain('.agents/skills/demo/SKILL.md');
    expect(rec).not.toContain('node_modules');
    expect(rec).not.toContain('ignored.txt');
  });

  it('finds filename and text matches while skipping binary files and skipped dirs', () => {
    const [ok, out] = WorkspaceFileSearch.searchWorkspace(tmpDir, 'hello');
    expect(ok).toBe(true);
    expect(out).toContain('[file] src/hello.ts');
    expect(out).toContain('notes.txt:1:');
    expect(out).toContain('.agents/skills/demo/SKILL.md:1:');
    expect(out).not.toContain('node_modules');
    expect(out).not.toContain('ignored.txt');
    expect(out).not.toContain('binary.bin');
  });

  it('supports single-file search and rejects empty queries', () => {
    const [okEmpty] = WorkspaceFileSearch.searchWorkspace(tmpDir, '   ');
    expect(okEmpty).toBe(false);

    const [okFile, outFile] = WorkspaceFileSearch.searchWorkspace(
      tmpDir,
      'windows port',
      path.join(tmpDir, 'notes.txt'),
    );
    expect(okFile).toBe(true);
    expect(outFile).toContain('notes.txt:1:');
  });
});

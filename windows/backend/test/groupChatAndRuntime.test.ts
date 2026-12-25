import { describe, it, expect } from 'vitest';
import {
  filterToolDefinitions,
  selectRelevantToolNames,
  selectRelevantToolDefinitions,
  AGENCY_TOOL_NAMES,
  AgenticToolkit,
} from '../src/agenticToolkit';
import { MindStatusFormatter } from '../src/mindStatusFormatter';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

describe('GroupChatAndRuntimeTest', () => {
  it('selects relevant tool subsets lazily per prompt domain', () => {
    const pyTools = selectRelevantToolNames('write a python script to plot data');
    expect(pyTools.has('run_python')).toBe(true);
    expect(pyTools.has('mc_observe')).toBe(false);

    const mcTools = selectRelevantToolNames('mine some iron blocks in minecraft');
    expect(mcTools.has('mc_mine_block')).toBe(true);

    const psTools = selectRelevantToolNames('run a powershell command');
    expect(psTools.has('run_command')).toBe(true);
    expect(psTools.has('adb_shell')).toBe(true);
  });

  it('filters tool definitions cleanly without dropping agency names', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'atm-grp-'));
    try {
      const tk = new AgenticToolkit(tmp);
      const allDefs = tk.toolDefinitions();
      const filtered = selectRelevantToolDefinitions(allDefs, 'read a file in the workspace');
      expect(filtered.length).toBeGreaterThan(0);
      expect(filtered.length).toBeLessThan(allDefs.length);

      const agencyOnly = filterToolDefinitions(allDefs, AGENCY_TOOL_NAMES);
      expect(agencyOnly.length).toBeGreaterThan(0);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('formats mind status safely', () => {
    const text = MindStatusFormatter.format({
      phase: 'IDLE',
      energy: 0.9,
      mood: 'curious',
      pulseCount: 3,
      enabled: true,
    } as any);
    expect(typeof text).toBe('string');
  });
});

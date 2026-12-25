import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { ThoughtChainFramework } from '../src/thoughtChainFramework';
import { MinecraftWorldBridge } from '../src/minecraftWorldBridge';

describe('ThoughtChainAndMinecraftBridgeTest', () => {
  let tmpDir: string;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'atm-tc-mc-'));
    MinecraftWorldBridge.bindWorkspace(tmpDir);
  });

  afterEach(() => {
    MinecraftWorldBridge.bindWorkspace(null);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('decomposes multi-thought prompts and detects saturated motifs', () => {
    const clauses = ThoughtChainFramework.decomposeUserThoughts(
      'Can you check why the parser crashed? Also, please add unit tests for empty headers. Additionally, update the docs.',
    );
    expect(clauses.length).toBeGreaterThanOrEqual(2);

    const prior = [
      { role: 'assistant', content: 'Checking [[BIG SHOT]] again with golden sparkle beam energy.' },
      { role: 'assistant', content: 'Still thinking about [[BIG SHOT]] and golden sparkle beam energy.' },
    ];
    const saturated = ThoughtChainFramework.detectSaturatedMotifs('what is the weather?', prior);
    expect(saturated.some((s) => s.includes('BIG SHOT'))).toBe(true);
  });

  it('executes logic_chain tool and compacts spiraling duplicate paragraphs', () => {
    const [ok, msg, steps] = ThoughtChainFramework.executeLogicChainTool(
      tmpDir,
      {
        goal: 'Fix login bug',
        chain: [
          { thought: 'Inspect auth logs', action: 'search_files' },
          { thought: 'Patch token check', action: 'edit_file' },
        ],
      },
      false,
      'conv-1',
    );
    expect(ok).toBe(true);
    expect(msg).toContain('Fix login bug');
    expect(steps.length).toBe(2);

    const [ok2, msg2] = ThoughtChainFramework.executeLogicChainTool(
      tmpDir,
      { complete_id: 'L1' },
      false,
      'conv-1',
    );
    expect(ok2).toBe(true);
    expect(msg2).toContain('1/2 complete');

    const p1 = 'The local engine initialized cleanly with quantized weights and verified memory allocation across all layers for reliable token generation.';
    const compacted = ThoughtChainFramework.compactSpiralParagraphs(`${p1}\n\n${p1}\n\nNow let us start the HTTP bridge server on port 8766.`);
    expect(compacted.split(p1).length - 1).toBe(1);
    expect(compacted).toContain('port 8766');
  });

  it('manages Minecraft play goals locally and handles sync/result RPC', async () => {
    const [okSet, outSet] = MinecraftWorldBridge.executeLocalPlayGoalTool({
      action: 'set',
      title: 'Build cozy sheep farm',
      steps: ['Gather oak fences', 'Build pen', 'Lure sheep'],
    });
    expect(okSet).toBe(true);
    expect(outSet).toContain('Build cozy sheep farm');
    expect(MinecraftWorldBridge.hasActivePlayGoal()).toBe(true);

    const [okAdv, outAdv] = MinecraftWorldBridge.executeLocalPlayGoalTool({
      action: 'advance',
      note: 'Crafted 32 oak fences',
    });
    expect(okAdv).toBe(true);
    expect(outAdv).toContain('Crafted 32 oak fences');

    // Sync heartbeat connects the suit
    const syncRes = await MinecraftWorldBridge.handleSync({
      playerName: 'AtmosphereBot',
      worldName: 'TestWorld',
      spawned: true,
      waitMs: 0,
    });
    expect(syncRes.ok).toBe(true);
    expect(MinecraftWorldBridge.isConnected()).toBe(true);
    expect(MinecraftWorldBridge.buildPromptContextBlock()).toContain('AtmosphereBot');

    // Complete command round-trip
    const toolPromise = MinecraftWorldBridge.executeTool('mc_observe', { radius: 8 });
    const dispatched = await MinecraftWorldBridge.handleSync({ waitMs: 500 });
    const cmds = dispatched.commands as Array<{ id: string; tool: string }>;
    expect(cmds.length).toBe(1);
    expect(cmds[0].tool).toBe('mc_observe');

    const resAck = MinecraftWorldBridge.handleResult({ id: cmds[0].id, ok: true, output: 'Clear meadow ahead' });
    expect(resAck.delivered).toBe(1);

    const [toolOk, toolOut] = await toolPromise;
    expect(toolOk).toBe(true);
    expect(toolOut).toBe('Clear meadow ahead');
  });
});

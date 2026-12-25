import { AgenticToolkit, canonicalToolName, parseFallbackToolCalls, stripLeadingMetaPreamble, stripPromptLeakArtifacts } from './agenticToolkit';
import { AgentTurnCallbacks, AgentTurnResult } from './ablAgent';
import { ExecutionChecklist } from './executionChecklist';
import { ThoughtChainFramework } from './thoughtChainFramework';
import { JSONArray, JSONObject, optString } from './mindJson';

/**
 * Local GGUF engine agent runner ported from LocalGgufAgent.kt.
 * Drives the local atmosphere-engine OpenAI-compatible endpoint with tool execution,
 * checklist updates, fallback XML/JSON tool parsing, and anti-spiral compaction.
 */

export interface LocalGgufAgentOptions {
  toolkit: AgenticToolkit;
  engineBaseUrl?: string;
  fetchFn?: typeof fetch;
}

export class LocalGgufAgent {
  private readonly fetchFn: typeof fetch;
  private readonly baseUrl: string;

  constructor(private readonly opts: LocalGgufAgentOptions) {
    this.fetchFn = opts.fetchFn ?? fetch;
    this.baseUrl = (opts.engineBaseUrl ?? 'http://127.0.0.1:8767/v1').replace(/\/+$/, '');
  }

  async runTurn(
    modelSpec: string,
    userPrompt: string,
    history: JSONArray = [],
    conversationId = '',
    autonomousMode = false,
    requestedMaxSteps = 0,
    callbacks: AgentTurnCallbacks = {},
  ): Promise<AgentTurnResult> {
    const checklist = new ExecutionChecklist((steps) => callbacks.onChecklist?.(steps));
    const maxSteps = requestedMaxSteps > 0 ? requestedMaxSteps : autonomousMode ? 12 : 14;
    const scaffold = ThoughtChainFramework.buildTurnCognitiveScaffold(
      userPrompt,
      history,
      this.opts.toolkit.workspaceDir,
      autonomousMode,
      conversationId,
    );
    const sysPrompt =
      this.opts.toolkit.getSystemPrompt() +
      '\n' +
      ThoughtChainFramework.buildSystemCognitiveProtocol() +
      (scaffold ? '\n' + scaffold : '');

    const messages: JSONArray = [{ role: 'system', content: sysPrompt }, ...history, { role: 'user', content: userPrompt }];
    const tools = this.opts.toolkit.toolDefinitions();
    let totalToolCalls = 0;
    let finalReply = '';
    let lastFinish = 'stop';

    try {
      for (let step = 0; step < maxSteps; step++) {
        if (callbacks.isCancelled?.()) {
          checklist.finalize(true);
          return { ok: false, reply: finalReply, toolCallsExecuted: totalToolCalls, finishReason: 'cancelled' };
        }

        const res = await this.fetchFn(`${this.baseUrl}/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: modelSpec,
            messages,
            tools,
            tool_choice: 'auto',
            stream: false,
          }),
        });

        if (!res.ok) {
          const errText = await res.text().catch(() => '');
          checklist.finalize(true);
          return {
            ok: false,
            reply: finalReply,
            toolCallsExecuted: totalToolCalls,
            finishReason: 'error',
            error: `Local engine HTTP ${res.status}: ${errText.slice(0, 400)}`,
          };
        }

        const data = (await res.json()) as JSONObject;
        const choice = Array.isArray(data.choices) ? (data.choices[0] as JSONObject) : null;
        if (!choice) {
          return { ok: false, reply: finalReply, toolCallsExecuted: totalToolCalls, finishReason: 'error', error: 'Empty local engine response.' };
        }

        lastFinish = optString(choice, 'finish_reason', 'stop');
        const msg = (choice.message ?? {}) as JSONObject;
        const content = stripLeadingMetaPreamble(stripPromptLeakArtifacts(optString(msg, 'content', '')));
        const rawToolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

        const calls: Array<{ id: string; name: string; args: JSONObject }> = [];
        for (let i = 0; i < rawToolCalls.length; i++) {
          const tc = rawToolCalls[i] as JSONObject;
          const fn = (tc.function ?? {}) as JSONObject;
          const rawName = optString(fn, 'name', '');
          const name = canonicalToolName(rawName) ?? rawName;
          let args: JSONObject = {};
          const rawArgs = fn.arguments;
          if (typeof rawArgs === 'string' && rawArgs.trim()) {
            try { args = JSON.parse(rawArgs) as JSONObject; } catch { /* ignore */ }
          } else if (rawArgs && typeof rawArgs === 'object') {
            args = rawArgs as JSONObject;
          }
          calls.push({ id: optString(tc, 'id', `local_${step}_${i}`), name, args });
        }

        if (calls.length === 0) {
          const fallback = parseFallbackToolCalls(content, false);
          fallback.forEach(([name, args], idx) => calls.push({ id: `local_fb_${step}_${idx}`, name, args }));
        }

        if (calls.length === 0) {
          finalReply = ThoughtChainFramework.compactSpiralParagraphs(content);
          if (finalReply) callbacks.onDelta?.(finalReply);
          checklist.finalize(false);
          return { ok: true, reply: finalReply, toolCallsExecuted: totalToolCalls, finishReason: lastFinish };
        }

        messages.push({
          role: 'assistant',
          content: content || null,
          tool_calls: calls.map((c) => ({
            id: c.id,
            type: 'function',
            function: { name: c.name, arguments: JSON.stringify(c.args) },
          })),
        });

        for (const call of calls) {
          totalToolCalls++;
          const label = this.opts.toolkit.actionLabel(call.name, call.args);
          callbacks.onToolStart?.(call.name, label, call.args);
          checklist.onToolStart(label);
          const [ok, output] = await this.opts.toolkit.executeTool(call.name, call.args, conversationId);
          checklist.onToolDone(ok);
          callbacks.onToolEnd?.(call.name, ok, output.slice(0, 300));
          messages.push({
            role: 'tool',
            tool_call_id: call.id,
            name: call.name,
            content: output.slice(0, 12_000),
          });
        }
      }

      checklist.finalize(false);
      return { ok: true, reply: finalReply || 'Reached max steps.', toolCallsExecuted: totalToolCalls, finishReason: 'length' };
    } catch (e) {
      checklist.finalize(true);
      return {
        ok: false,
        reply: finalReply,
        toolCallsExecuted: totalToolCalls,
        finishReason: 'error',
        error: e instanceof Error ? e.message : String(e),
      };
    }
  }
}

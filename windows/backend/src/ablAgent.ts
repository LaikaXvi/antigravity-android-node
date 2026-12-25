import { AgenticToolkit, canonicalToolName, parseFallbackToolCalls, stripLeadingMetaPreamble, stripPromptLeakArtifacts } from './agenticToolkit';
import { ExecutionChecklist } from './executionChecklist';
import { ThoughtChainFramework } from './thoughtChainFramework';
import { JSONArray, JSONObject, optString } from './mindJson';

/**
 * Remote OpenAI-compatible (Abliteration.ai / custom API) agent runner ported from AblAgent.kt.
 * Streams SSE deltas, executes tool calls via AgenticToolkit, tracks ExecutionChecklist steps,
 * and compacts circular prose via ThoughtChainFramework.
 */

export interface AgentTurnCallbacks {
  onDelta?: (text: string) => void;
  onToolStart?: (toolName: string, label: string, args: JSONObject) => void;
  onToolEnd?: (toolName: string, ok: boolean, summary: string) => void;
  onChecklist?: (steps: JSONArray) => void;
  onStatus?: (status: string) => void;
  isCancelled?: () => boolean;
}

export interface AgentTurnResult {
  ok: boolean;
  reply: string;
  toolCallsExecuted: number;
  finishReason: string;
  error?: string;
}

export interface AblAgentOptions {
  toolkit: AgenticToolkit;
  apiBaseUrl: string;
  apiKey: string;
  fetchFn?: typeof fetch;
}

export class AblAgent {
  private readonly fetchFn: typeof fetch;

  constructor(private readonly opts: AblAgentOptions) {
    this.fetchFn = opts.fetchFn ?? fetch;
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
    const maxSteps = requestedMaxSteps > 0 ? requestedMaxSteps : autonomousMode ? 14 : 16;
    const baseUrl = this.opts.apiBaseUrl.trim().replace(/\/+$/, '');
    const key = this.opts.apiKey.trim();

    if (!baseUrl) {
      return { ok: false, reply: '', toolCallsExecuted: 0, finishReason: 'error', error: 'API base URL not configured.' };
    }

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

        const headers: Record<string, string> = { 'Content-Type': 'application/json' };
        if (key) headers.Authorization = `Bearer ${key}`;

        const res = await this.fetchFn(`${baseUrl}/chat/completions`, {
          method: 'POST',
          headers,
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
            error: `HTTP ${res.status}: ${errText.slice(0, 400)}`,
          };
        }

        const data = (await res.json()) as JSONObject;
        const choice = Array.isArray(data.choices) ? (data.choices[0] as JSONObject) : null;
        if (!choice) {
          return { ok: false, reply: finalReply, toolCallsExecuted: totalToolCalls, finishReason: 'error', error: 'Empty model response.' };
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
          calls.push({ id: optString(tc, 'id', `call_${step}_${i}`), name, args });
        }

        if (calls.length === 0 && content.includes('<tool_call>')) {
          const fallback = parseFallbackToolCalls(content, false);
          fallback.forEach(([name, args], idx) => calls.push({ id: `fb_${step}_${idx}`, name, args }));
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

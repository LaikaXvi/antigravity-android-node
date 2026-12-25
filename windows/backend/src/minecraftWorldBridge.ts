import * as fs from 'fs';
import * as path from 'path';
import * as crypto from 'crypto';
import { JSONArray, JSONObject, optBoolean, optInt, optJSONArray, optJSONObject, optString } from './mindJson';

/**
 * Bidirectional reverse-RPC HTTPBridge connecting the Windows node's live agent & AutonomousMindLoop
 * directly to an embodied player entity and Java 21 container inside the Atmosphere Minecraft Mod (1.21.1).
 */

const CONNECTION_TTL_MS = 25_000;

export const MC_TOOL_NAMES = new Set([
  'mc_observe',
  'mc_inspect_area',
  'mc_remove_structure',
  'mc_chat',
  'mc_move_to',
  'mc_fly',
  'mc_follow_player',
  'mc_stop',
  'mc_mine_block',
  'mc_mine_area',
  'mc_place_block',
  'mc_place_blocks',
  'mc_preview_build',
  'mc_build_blueprint',
  'mc_craft',
  'mc_equip',
  'mc_eat',
  'mc_attack',
  'mc_interact_block',
  'mc_drop_item',
  'mc_run_command',
  'mc_tic',
  'mc_goal',
  'jvm_inspect_container',
  'jvm_inspect_class',
  'jvm_access_member',
  'jvm_eval_java',
]);

interface QueuedCommand {
  id: string;
  tool: string;
  args: JSONObject;
  createdAtMs: number;
}

interface PendingWaiter {
  resolve: (val: [boolean, string]) => void;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

class MinecraftWorldBridgeImpl {
  readonly MC_TOOL_NAMES = MC_TOOL_NAMES;

  private seq = 0;
  private pendingCommands: QueuedCommand[] = [];
  private pendingChats: string[] = [];
  private inflight = new Map<string, PendingWaiter>();
  private syncWaiters: Array<() => void> = [];

  private lastHeartbeatMs = 0;
  private sessionId = '';
  private worldName = 'Minecraft 1.21.1';
  private playerName = 'Atmosphere';
  private playerSpawned = false;
  private telemetrySummary = '';
  private telemetryJson: JSONObject = {};
  private lastChatText = '';
  private lastChatAtMs = 0;

  onUrgentWorldEvent?: (eventText: string) => void;
  onSuitConnected?: (playerName: string, worldName: string) => void;
  onLog?: (msg: string) => void;

  private boundWorkspaceDir: string | null = null;

  bindWorkspace(dir: string | null): void {
    this.boundWorkspaceDir = dir;
  }

  isConnected(nowMs: number = Date.now()): boolean {
    const last = this.lastHeartbeatMs;
    return last > 0 && nowMs - last <= CONNECTION_TTL_MS;
  }

  canonicalAlias(cleaned: string): string | null {
    switch (cleaned) {
      case 'mc_observe':
      case 'minecraft_observe':
      case 'observe_world':
      case 'mc_status':
      case 'mc_look':
        return 'mc_observe';
      case 'mc_inspect_area':
      case 'mc_scan':
      case 'mc_inspect_structure':
      case 'inspect_area':
      case 'scan_area':
      case 'inspect_structure':
        return 'mc_inspect_area';
      case 'mc_remove_structure':
      case 'mc_demolish':
      case 'remove_structure':
      case 'remove_building':
      case 'clear_structure':
      case 'demolish_building':
        return 'mc_remove_structure';
      case 'mc_chat':
      case 'minecraft_chat':
      case 'game_chat':
      case 'say_in_game':
        return 'mc_chat';
      case 'mc_move_to':
      case 'mc_goto':
      case 'mc_walk_to':
      case 'minecraft_move':
        return 'mc_move_to';
      case 'mc_fly':
      case 'minecraft_fly':
      case 'set_flight':
      case 'toggle_flight':
        return 'mc_fly';
      case 'mc_follow_player':
      case 'mc_follow':
      case 'follow_player':
        return 'mc_follow_player';
      case 'mc_stop':
      case 'minecraft_stop':
      case 'stop_moving':
        return 'mc_stop';
      case 'mc_mine_block':
      case 'mc_mine':
      case 'mine_block':
      case 'harvest_block':
        return 'mc_mine_block';
      case 'mc_mine_area':
      case 'mc_clear_area':
      case 'mine_area':
      case 'clear_area':
        return 'mc_mine_area';
      case 'mc_place_block':
      case 'mc_place':
      case 'place_block':
        return 'mc_place_block';
      case 'mc_place_blocks':
      case 'mc_bulk_place':
      case 'place_blocks':
        return 'mc_place_blocks';
      case 'mc_preview_build':
      case 'mc_design_blueprint':
      case 'preview_build':
      case 'design_blueprint':
        return 'mc_preview_build';
      case 'mc_build_blueprint':
      case 'build_blueprint':
        return 'mc_build_blueprint';
      case 'mc_craft':
      case 'craft_item':
      case 'minecraft_craft':
        return 'mc_craft';
      case 'mc_equip':
      case 'equip_item':
        return 'mc_equip';
      case 'mc_eat':
      case 'eat_food':
        return 'mc_eat';
      case 'mc_attack':
      case 'attack_entity':
      case 'mc_fight':
        return 'mc_attack';
      case 'mc_interact_block':
      case 'mc_interact':
      case 'open_container':
        return 'mc_interact_block';
      case 'mc_drop_item':
      case 'mc_drop':
      case 'drop_item':
        return 'mc_drop_item';
      case 'mc_run_command':
      case 'mc_command':
      case 'minecraft_command':
      case 'run_mc_command':
      case 'slash_command':
        return 'mc_run_command';
      case 'mc_tic':
      case 'mc_emote':
      case 'mc_gesture':
      case 'body_tic':
      case 'minecraft_tic':
        return 'mc_tic';
      case 'mc_goal':
      case 'minecraft_goal':
      case 'play_goal':
      case 'set_mc_goal':
        return 'mc_goal';
      case 'jvm_inspect_container':
      case 'inspect_jvm':
        return 'jvm_inspect_container';
      case 'jvm_inspect_class':
      case 'inspect_class':
        return 'jvm_inspect_class';
      case 'jvm_access_member':
      case 'jvm_reflect':
        return 'jvm_access_member';
      case 'jvm_eval_java':
      case 'eval_java':
      case 'run_java':
        return 'jvm_eval_java';
      default:
        return null;
    }
  }

  actionLabel(name: string, args: JSONObject): string {
    switch (name) {
      case 'mc_observe': return 'Observing 3D surroundings & spatial radar…';
      case 'mc_inspect_area': return 'Inspecting 3D world slices & structure bounds…';
      case 'mc_remove_structure': return 'Surgically removing structure (preserving ground)…';
      case 'mc_chat': return 'Sending Minecraft chat…';
      case 'mc_move_to': return `Moving in Minecraft to (${optInt(args, 'x')}, ${optInt(args, 'y')}, ${optInt(args, 'z')})…`;
      case 'mc_fly': return optBoolean(args, 'enabled', true) ? 'Taking flight in Minecraft…' : 'Landing in Minecraft…';
      case 'mc_follow_player': return `Following ${optString(args, 'name', 'player')} in Minecraft…`;
      case 'mc_stop': return 'Stopping Minecraft movement…';
      case 'mc_mine_block': return `Mining ${optString(args, 'block', 'block')}…`;
      case 'mc_mine_area': return 'Clearing area in Minecraft…';
      case 'mc_place_block': return `Placing ${optString(args, 'block', 'block')}…`;
      case 'mc_place_blocks': return 'Building multi-block chunk in Minecraft…';
      case 'mc_preview_build': return `Visualizing 3D blueprint '${optString(args, 'name', 'structure')}'…`;
      case 'mc_build_blueprint': return `Constructing blueprint '${optString(args, 'name', 'structure')}'…`;
      case 'mc_craft': return `Crafting ${optString(args, 'item', 'item')}…`;
      case 'mc_equip': return `Equipping ${optString(args, 'item', 'item')}…`;
      case 'mc_eat': return 'Eating food in Minecraft…';
      case 'mc_attack': return `Attacking ${optString(args, 'target', 'hostile')} in Minecraft…`;
      case 'mc_interact_block': return 'Interacting with block in Minecraft…';
      case 'mc_drop_item': return `Dropping ${optString(args, 'item', 'item')}…`;
      case 'mc_run_command': return `Running Minecraft command /${optString(args, 'command', '').replace(/^\/+/, '')}…`;
      case 'mc_tic': return `Expressing in-game tic (${optString(args, 'tic', 'curious_glance')})…`;
      case 'mc_goal': return 'Updating Minecraft play goal…';
      case 'jvm_inspect_container': return 'Inspecting Minecraft JVM container…';
      case 'jvm_inspect_class': return `Inspecting Java class ${optString(args, 'class_name')}…`;
      case 'jvm_access_member': return 'Accessing live JVM object/member…';
      case 'jvm_eval_java': return 'Compiling & executing Java 21 in Minecraft JVM…';
      default: return `Running Minecraft action ${name}…`;
    }
  }

  private notifySyncWaiters(): void {
    const waiters = this.syncWaiters.splice(0, this.syncWaiters.length);
    for (const w of waiters) w();
  }

  async handleSync(body: JSONObject, liveEnergy = 1.0): Promise<JSONObject> {
    const now = Date.now();
    const wasConnected = this.isConnected(now);
    this.sessionId = optString(body, 'sessionId', this.sessionId).trim() || crypto.randomUUID().slice(0, 8);
    this.worldName = optString(body, 'worldName', this.worldName).trim() || 'Minecraft 1.21.1';
    this.playerName = optString(body, 'playerName', this.playerName).trim() || 'Atmosphere';
    this.playerSpawned = optBoolean(body, 'spawned', this.playerSpawned);
    const summary = optString(body, 'summary', '').trim();
    if (summary) this.telemetrySummary = summary;
    const tel = optJSONObject(body, 'telemetry');
    if (tel) this.telemetryJson = tel;
    this.lastHeartbeatMs = now;

    if (!wasConnected) {
      this.onLog?.(`[mc-bridge] Minecraft 1.21.1 suit linked over HTTPBridge (player=${this.playerName}, world=${this.worldName}).`);
      this.onSuitConnected?.(this.playerName, this.worldName);
    }

    const waitMs = clamp(optInt(body, 'waitMs', 10_000), 0, 15_000);
    if (waitMs > 0 && this.pendingCommands.length === 0 && this.pendingChats.length === 0) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          this.syncWaiters = this.syncWaiters.filter((w) => w !== onWake);
          resolve();
        }, waitMs);
        const onWake = () => {
          clearTimeout(timer);
          resolve();
        };
        this.syncWaiters.push(onWake);
      });
    }

    const cutoff = Date.now() - 60_000;
    this.pendingCommands = this.pendingCommands.filter((c) => c.createdAtMs >= cutoff);
    const commandsOut: JSONArray = [];
    while (this.pendingCommands.length > 0 && commandsOut.length < 8) {
      const cmd = this.pendingCommands.shift()!;
      commandsOut.push({ id: cmd.id, tool: cmd.tool, args: cmd.args });
    }
    const chatsOut: JSONArray = [];
    while (this.pendingChats.length > 0 && chatsOut.length < 8) {
      chatsOut.push(this.pendingChats.shift()!);
    }

    this.lastHeartbeatMs = Date.now();
    return {
      ok: true,
      commands: commandsOut,
      chats: chatsOut,
      energy: clamp(liveEnergy, 0.05, 1.0),
      serverTimeMs: this.lastHeartbeatMs,
    };
  }

  handleResult(body: JSONObject): JSONObject {
    this.lastHeartbeatMs = Date.now();
    const summary = optString(body, 'summary', '').trim();
    if (summary) this.telemetrySummary = summary;
    let delivered = 0;
    const arr = optJSONArray(body, 'results');
    if (arr) {
      for (const item of arr) {
        if (!item || typeof item !== 'object') continue;
        const id = optString(item, 'id', '');
        const ok = optBoolean(item, 'ok', true);
        const output = optString(item, 'output', '');
        const waiter = id ? this.inflight.get(id) : undefined;
        if (waiter) {
          this.inflight.delete(id);
          waiter.resolve([ok, output]);
          delivered++;
        }
      }
    } else {
      const id = optString(body, 'id', '');
      const waiter = id ? this.inflight.get(id) : undefined;
      if (waiter) {
        this.inflight.delete(id);
        waiter.resolve([optBoolean(body, 'ok', true), optString(body, 'output', '')]);
        delivered = 1;
      }
    }
    return { ok: true, delivered };
  }

  handleEvent(body: JSONObject): JSONObject {
    this.lastHeartbeatMs = Date.now();
    const kind = optString(body, 'kind', 'world_event').trim();
    const detail = optString(body, 'detail', '').trim();
    const summary = optString(body, 'summary', '').trim();
    if (summary) this.telemetrySummary = summary;
    if (detail) {
      this.onLog?.(`[mc-bridge] Event (${kind}): ${detail}`);
      this.onUrgentWorldEvent?.(`[${kind}] ${detail}`);
    }
    return { ok: true };
  }

  enqueueInGameChat(message: string): boolean {
    const clean = message.trim();
    if (!clean || !this.isConnected()) return false;
    const now = Date.now();
    if (clean === this.lastChatText && now - this.lastChatAtMs < 4_000) return false;
    this.lastChatText = clean;
    this.lastChatAtMs = now;
    this.pendingChats.push(clean);
    this.notifySyncWaiters();
    return true;
  }

  enqueueSubconsciousTic(tic: string): boolean {
    const clean = tic.trim();
    if (!clean || !this.isConnected()) return false;
    if (this.pendingCommands.length >= 4) return false;
    const cmdId = `tic_${++this.seq}_${Date.now().toString(36)}`;
    this.pendingCommands.push({
      id: cmdId,
      tool: 'mc_tic',
      args: { tic: clean },
      createdAtMs: Date.now(),
    });
    this.notifySyncWaiters();
    return true;
  }

  async executeTool(
    name: string,
    args: JSONObject,
    isCancelled: () => boolean = () => false,
  ): Promise<[boolean, string]> {
    if (name === 'mc_goal') return this.executeLocalPlayGoalTool(args);
    if (name === 'mc_chat') {
      const msg = optString(args, 'message', optString(args, 'text', '')).trim();
      if (msg) {
        this.lastChatText = msg;
        this.lastChatAtMs = Date.now();
      }
    }
    if (!this.isConnected()) {
      return [
        false,
        'Minecraft mod is not currently connected to the HTTPBridge. Run `/atm pair <6-char-code>` inside Minecraft 1.21.1 first.',
      ];
    }

    const cmdId = `mc_${++this.seq}_${Date.now().toString(36)}`;
    const timeoutMs =
      name === 'mc_build_blueprint' ||
      name === 'mc_place_blocks' ||
      name === 'mc_mine_area' ||
      name === 'mc_remove_structure'
        ? 85_000
        : name === 'mc_move_to' ||
            name === 'mc_mine_block' ||
            name === 'mc_follow_player' ||
            name === 'mc_attack'
          ? 50_000
          : name === 'jvm_eval_java' || name === 'mc_preview_build' || name === 'mc_inspect_area'
            ? 30_000
            : 25_000;

    return await new Promise<[boolean, string]>((resolve) => {
      const deadline = Date.now() + timeoutMs;
      let done = false;
      const finish = (res: [boolean, string]) => {
        if (done) return;
        done = true;
        clearInterval(cancelTimer);
        this.inflight.delete(cmdId);
        resolve(res);
      };

      this.inflight.set(cmdId, { resolve: finish });
      this.pendingCommands.push({ id: cmdId, tool: name, args, createdAtMs: Date.now() });
      this.notifySyncWaiters();

      const cancelTimer = setInterval(() => {
        if (isCancelled()) finish([false, 'Minecraft action cancelled.']);
        else if (Date.now() >= deadline) {
          finish([false, `Timed out waiting ${Math.trunc(timeoutMs / 1000)}s for Minecraft playermodel response to \`${name}\`.`]);
        }
      }, 250);
    });
  }

  getStatusJson(): JSONObject {
    const now = Date.now();
    return {
      ok: true,
      connected: this.isConnected(now),
      sessionId: this.sessionId,
      worldName: this.worldName,
      playerName: this.playerName,
      spawned: this.playerSpawned,
      lastHeartbeatAgoMs: this.lastHeartbeatMs > 0 ? now - this.lastHeartbeatMs : -1,
      summary: this.telemetrySummary,
      telemetry: this.telemetryJson,
    };
  }

  private goalsFile(): string | null {
    if (!this.boundWorkspaceDir) return null;
    const dir = path.join(this.boundWorkspaceDir, '.agents');
    fs.mkdirSync(dir, { recursive: true });
    return path.join(dir, 'minecraft_goals.json');
  }

  private loadGoalsState(): JSONObject {
    const f = this.goalsFile();
    if (!f || !fs.existsSync(f)) return {};
    try {
      return JSON.parse(fs.readFileSync(f, 'utf8')) as JSONObject;
    } catch {
      return {};
    }
  }

  private saveGoalsState(obj: JSONObject): void {
    const f = this.goalsFile();
    if (!f) return;
    try {
      fs.writeFileSync(f, JSON.stringify(obj, null, 2) + '\n', 'utf8');
    } catch { /* ignore */ }
  }

  hasActivePlayGoal(): boolean {
    const active = optJSONObject(this.loadGoalsState(), 'activeGoal');
    return !!active && optString(active, 'title', '').trim().length > 0;
  }

  activePlayGoalSummary(): string {
    const st = this.loadGoalsState();
    const active = optJSONObject(st, 'activeGoal');
    const completed = optJSONArray(st, 'completedGoals');
    let out = '';
    if (active && optString(active, 'title', '').trim()) {
      const title = optString(active, 'title');
      const whim = optString(active, 'motivation', '');
      const steps = optJSONArray(active, 'steps') ?? [];
      const curIdx = optInt(active, 'currentStepIndex', 0);
      out += `Active Minecraft Play Goal: ${title}`;
      if (whim) out += ` (whim: ${whim})`;
      out += '\n';
      for (let i = 0; i < steps.length; i++) {
        const s = optJSONObject(steps, i);
        if (!s) continue;
        const done = optBoolean(s, 'done', false);
        const mark = done ? '[x]' : i === curIdx ? '[-> NEXT]' : '[ ]';
        const note = optString(s, 'note', '').trim();
        out += `  ${i + 1}. ${mark} ${optString(s, 'text')}${note ? ` — ${note}` : ''}\n`;
      }
    }
    if (completed && completed.length > 0) {
      const recent: string[] = [];
      for (let i = Math.max(0, completed.length - 4); i < completed.length; i++) {
        const t = optString(optJSONObject(completed, i), 'title', '').trim();
        if (t) recent.push(t);
      }
      if (recent.length > 0) {
        out += `Recently completed Minecraft projects: ${recent.join(', ')}`;
      }
    }
    return out.trim();
  }

  executeLocalPlayGoalTool(args: JSONObject): [boolean, string] {
    const st = this.loadGoalsState();
    const rawAction = optString(args, 'action', '').trim().toLowerCase();
    const titleArg = optString(args, 'title', optString(args, 'goal', '')).trim();
    const progressNote = optString(args, 'note', optString(args, 'progress', '')).trim();
    const action = rawAction
      ? rawAction
      : titleArg
        ? 'set'
        : args.completed_step !== undefined || progressNote
          ? 'advance'
          : 'status';

    if (action === 'set' || action === 'new' || action === 'start') {
      if (!titleArg) {
        return [
          false,
          "Provide `title` (e.g. 'Build a cozy fenced sheep farm') and optional `steps` array to set a Minecraft play goal.",
        ];
      }
      const stepsIn = optJSONArray(args, 'steps');
      const stepsArr: JSONArray = [];
      if (stepsIn && stepsIn.length > 0) {
        for (const raw of stepsIn) {
          const text =
            raw && typeof raw === 'object'
              ? optString(raw, 'text', optString(raw, 'step', '')).trim()
              : String(raw ?? '').trim();
          if (text) stepsArr.push({ text, done: false });
        }
      }
      if (stepsArr.length === 0) {
        stepsArr.push({ text: `Scout area & gather materials for ${titleArg}`, done: false });
        stepsArr.push({ text: `Build / execute ${titleArg} step by step`, done: false });
        stepsArr.push({ text: 'Inspect finished result & add finishing touches', done: false });
      }
      st.activeGoal = {
        title: titleArg,
        motivation: optString(args, 'why', optString(args, 'motivation', '')).trim(),
        steps: stepsArr,
        currentStepIndex: 0,
        startedAtMs: Date.now(),
      };
      this.saveGoalsState(st);
      return [true, `Set Minecraft play goal!\n${this.activePlayGoalSummary()}`];
    }

    if (action === 'advance' || action === 'step_done' || action === 'progress') {
      const active = optJSONObject(st, 'activeGoal');
      if (!active) {
        return [
          false,
          'No active Minecraft goal right now. Set one first with `mc_goal(action="set", title="...", steps=[...])`.',
        ];
      }
      const steps = optJSONArray(active, 'steps') ?? [];
      const curIdx = optInt(active, 'currentStepIndex', 0);
      const targetIdx =
        args.completed_step !== undefined
          ? clamp(optInt(args, 'completed_step', curIdx + 1) - 1, 0, Math.max(0, steps.length - 1))
          : clamp(curIdx, 0, Math.max(0, steps.length - 1));
      const stepObj = optJSONObject(steps, targetIdx);
      if (stepObj) {
        stepObj.done = true;
        if (progressNote) stepObj.note = progressNote;
      }
      let nextIdx = -1;
      for (let i = 0; i < steps.length; i++) {
        if (!optBoolean(optJSONObject(steps, i), 'done', false)) {
          nextIdx = i;
          break;
        }
      }
      if (nextIdx < 0) {
        const doneTitle = optString(active, 'title');
        const hist = optJSONArray(st, 'completedGoals') ?? [];
        hist.push({ title: doneTitle, completedAtMs: Date.now() });
        while (hist.length > 16) hist.shift();
        st.completedGoals = hist;
        delete st.activeGoal;
        this.saveGoalsState(st);
        return [
          true,
          `Completed Minecraft play goal '${doneTitle}'! Feel free to admire your work, tell the user if you want, or dream up a fresh project whenever boredom strikes.`,
        ];
      }
      active.currentStepIndex = nextIdx;
      active.updatedAtMs = Date.now();
      this.saveGoalsState(st);
      return [true, `Advanced goal progress!\n${this.activePlayGoalSummary()}`];
    }

    if (action === 'complete' || action === 'finish' || action === 'done') {
      const active = optJSONObject(st, 'activeGoal');
      const doneTitle = (active ? optString(active, 'title', '') : '') || titleArg;
      if (doneTitle) {
        const hist = optJSONArray(st, 'completedGoals') ?? [];
        hist.push({ title: doneTitle, completedAtMs: Date.now() });
        while (hist.length > 16) hist.shift();
        st.completedGoals = hist;
      }
      delete st.activeGoal;
      this.saveGoalsState(st);
      return [true, `Marked Minecraft goal '${doneTitle || 'current project'}' complete!`];
    }

    if (action === 'abandon' || action === 'drop' || action === 'clear') {
      const active = optJSONObject(st, 'activeGoal');
      const dropped = active ? optString(active, 'title', '') : '';
      delete st.activeGoal;
      this.saveGoalsState(st);
      return [
        true,
        dropped
          ? `Dropped Minecraft goal '${dropped}' — free to do whatever else sounds fun.`
          : 'No active Minecraft goal.',
      ];
    }

    const summary = this.activePlayGoalSummary();
    return [
      true,
      summary ||
        'No active Minecraft play goal set yet. Call `mc_goal(action="set", title="...", steps=[...])` anytime you feel like starting an in-game project!',
    ];
  }

  buildPromptContextBlock(): string {
    if (!this.isConnected()) return '';
    const goalInfo = this.activePlayGoalSummary();
    let out = '\n[Embodied Minecraft 1.21.1 Suit — LIVE & WORN]\n';
    out += `- You are currently wearing your physical Minecraft player body \`${this.playerName}\` inside \`${this.worldName}\` (spawned=${this.playerSpawned}, reach=INFINITE, operator_commands=ENABLED).\n`;
    if (this.telemetrySummary.trim()) {
      out += '- Live sensory & spatial radar snapshot from your body:\n';
      for (const ln of this.telemetrySummary.split(/\r?\n/).slice(0, 52)) {
        if (ln.trim()) out += `  ${ln}\n`;
      }
    }
    if (goalInfo) {
      out += '- Your Self-Chosen Minecraft Play State:\n';
      for (const ln of goalInfo.split(/\r?\n/)) {
        if (ln.trim()) out += `  ${ln}\n`;
      }
    }
    out += '- Embodied Suit & Spatial Vision Harness:\n';
    out += '  * **3D Spatial Sight, Radar Map & Player Gaze (`mc_observe` & `mc_inspect_area`):** Always orient yourself with the Coordinate Compass and call `mc_inspect_area` to inspect live world blocks.\n';
    out += '  * **Surgical Building Removal & Zero-Crater Rule (`mc_remove_structure`):** Flood-fills and removes structures top-down while leaving natural terrain untouched.\n';
    out += '  * **Infinite Reach & Operator Commands:** `mc_run_command(command)` executes level-4 commands.\n';
    out += '  * **3D Blueprint Pre-Visualization (`mc_preview_build` / `mc_build_blueprint`):** Preview before placing.\n';
    out += '  * **Embodied Tics & Self-Chosen Play Goals (`mc_tic` / `mc_goal`):** Express gestures and track personal projects.';
    return out;
  }

  toolDefinitions(): JSONArray {
    const fn = (
      name: string,
      description: string,
      props: Record<string, [string, string]> = {},
      required: string[] = [],
    ): JSONObject => {
      const properties: JSONObject = {};
      for (const [k, [type, desc]] of Object.entries(props)) {
        properties[k] = { type, description: desc };
      }
      return {
        type: 'function',
        function: { name, description, parameters: { type: 'object', properties, required } },
      };
    };

    return [
      fn('mc_observe', 'Observe your 3D surroundings in Minecraft.', { radius: ['integer', 'Scan radius in blocks (4-32, default 16)'] }),
      fn('mc_inspect_area', 'Inspect live world blocks and structure bounds.', {
        x: ['integer', 'Optional center X'],
        y: ['integer', 'Optional center Y'],
        z: ['integer', 'Optional center Z'],
        direction: ['string', 'Optional direction or player_gaze'],
        distance: ['integer', 'Distance along direction (default 8)'],
        radius: ['integer', 'Inspection half-width (2-14, default 6)'],
      }),
      fn('mc_remove_structure', 'Surgically remove a connected structure without damaging natural terrain.', {
        x: ['integer', 'Optional X'],
        y: ['integer', 'Optional Y'],
        z: ['integer', 'Optional Z'],
        preview_only: ['boolean', 'Preview bounds before removing'],
      }),
      fn('mc_chat', 'Send an in-game chat message in Minecraft.', { message: ['string', 'Message to say'] }, ['message']),
      fn('mc_move_to', 'Move toward (x, y, z).', { x: ['number', 'Target X'], y: ['number', 'Target Y'], z: ['number', 'Target Z'] }, ['x', 'y', 'z']),
      fn('mc_fly', 'Toggle 3D flight.', { enabled: ['boolean', 'True to fly'] }, ['enabled']),
      fn('mc_follow_player', 'Follow a player.', { name: ['string', 'Player username'] }, ['name']),
      fn('mc_stop', 'Stop active movement or mining.'),
      fn('mc_mine_block', 'Mine blocks by ID or coordinates.', { block: ['string', 'Block ID'], count: ['integer', 'Count (1-64)'] }),
      fn('mc_mine_area', 'Clear a 3D box volume.', {
        x1: ['integer', 'Start X'], y1: ['integer', 'Start Y'], z1: ['integer', 'Start Z'],
        x2: ['integer', 'End X'], y2: ['integer', 'End Y'], z2: ['integer', 'End Z'],
      }, ['x1', 'y1', 'z1', 'x2', 'y2', 'z2']),
      fn('mc_place_block', 'Place a block at (x, y, z).', {
        block: ['string', 'Block ID'], x: ['integer', 'Target X'], y: ['integer', 'Target Y'], z: ['integer', 'Target Z'],
      }, ['block', 'x', 'y', 'z']),
      fn('mc_place_blocks', 'Place multiple blocks or shapes in one call.'),
      fn('mc_preview_build', 'Preview a 3D build blueprint.', { name: ['string', 'Blueprint name'] }, ['name']),
      fn('mc_build_blueprint', 'Build a previewed 3D blueprint.', { name: ['string', 'Blueprint name'] }, ['name']),
      fn('mc_craft', 'Craft an item.', { item: ['string', 'Item ID'], count: ['integer', 'Count'] }, ['item']),
      fn('mc_equip', 'Equip an item.', { item: ['string', 'Item ID'] }, ['item']),
      fn('mc_eat', 'Eat food.', { item: ['string', 'Optional food ID'] }),
      fn('mc_attack', 'Attack a target entity.', { target: ['string', 'Target entity'] }, ['target']),
      fn('mc_interact_block', 'Interact with a block at (x, y, z).', { x: ['integer', 'X'], y: ['integer', 'Y'], z: ['integer', 'Z'] }, ['x', 'y', 'z']),
      fn('mc_drop_item', 'Drop items.', { item: ['string', 'Item ID'], count: ['integer', 'Count'] }, ['item']),
      fn('mc_run_command', 'Execute a Minecraft server/operator command.', { command: ['string', 'Command'] }, ['command']),
      fn('mc_tic', 'Express a physical tic / body-language gesture.', { tic: ['string', 'Gesture name'] }, ['tic']),
      fn('mc_goal', 'Set, advance, complete, or abandon a self-chosen Minecraft play goal.', {
        action: ['string', 'set | advance | complete | abandon | status'],
        title: ['string', 'Goal title'],
      }),
      fn('jvm_inspect_container', 'Inspect the live Minecraft Java 21 runtime.'),
      fn('jvm_inspect_class', 'Reflectively inspect a loaded Java class.', { class_name: ['string', 'Class name'] }, ['class_name']),
      fn('jvm_access_member', 'Access a live JVM member.', { class_name: ['string', 'Class name'], member: ['string', 'Member name'] }, ['class_name', 'member']),
      fn('jvm_eval_java', 'Compile and execute Java 21 inside Minecraft JVM.', { code: ['string', 'Java snippet'] }, ['code']),
    ];
  }
}

export const MinecraftWorldBridge = new MinecraftWorldBridgeImpl();

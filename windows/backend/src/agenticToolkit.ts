import * as fs from 'fs';
import * as path from 'path';
import { getWindowsShell } from './ports/windowsShell';
import { JSONArray, JSONObject, optBoolean, optInt, optJSONObject, optString } from './mindJson';
import { WorkspaceFileSearch } from './workspaceFileSearch';
import { ExtensibleToolManager } from './extensibleToolManager';
import { SensesToolkit, SENSES_TOOL_NAMES } from './sensesToolkit';
import { MultimodalGenerator, MULTIMODAL_TOOL_NAMES } from './multimodalGenerator';
import { MinecraftWorldBridge, MC_TOOL_NAMES } from './minecraftWorldBridge';
import { DependencyAndLearningHarness, DEPENDENCY_TOOL_NAMES } from './dependencyAndLearningHarness';
import { ThoughtChainFramework } from './thoughtChainFramework';
import { isRunnableScript } from './conversationalHarness';

/**
 * Shared systemwide agentic toolkit for Windows x64 (replaces Shizuku/proot with ports/windowsShell).
 * Keeps python/bash auto-repair and adds PowerShell syntax checks.
 */

export const DEFAULT_SYSTEM_PROMPT =
  'You are Atmosphere, a warm, natural, and direct AI companion running locally on this Windows device. ' +
  'In normal conversation, reply clearly and naturally in your own voice — keep greetings and casual remarks human and to the point. ' +
  'Honor any personality, mannerisms, or rules defined in your .agents files, and only reach for tools when the user actually asks for a task.';

export const KNOWN_TOOLS = new Set<string>([
  'read_file', 'view_file', 'write_file', 'edit_file',
  'list_dir', 'search_files', 'run_python', 'run_command', 'adb_shell', 'shizuku_status', 'device_info',
  'read_man', 'install_tool', 'run_tool',
  'web_search', 'fetch_url', 'get_time', 'spawn_task', 'task_status', 'list_tasks', 'cancel_task',
  'list_tabs', 'read_page', 'click_element', 'type_text', 'scroll_page',
  'navigate', 'query_dom', 'inspect_dom', 'edit_dom', 'undo_dom', 'inject_css',
  'read_skill', 'write_skill', 'propose_learning',
  'remember_memory', 'recall_memory', 'append_diary', 'go_to_sleep',
  'send_message_to_user', 'send_followup', 'update_intentions', 'set_next_wakeup',
  'update_plan', 'update_steps', 'update_focus', 'logic_chain',
  ...MULTIMODAL_TOOL_NAMES,
  ...SENSES_TOOL_NAMES,
  ...MC_TOOL_NAMES,
  ...DEPENDENCY_TOOL_NAMES,
]);

export const AGENCY_TOOL_NAMES = new Set<string>([
  'go_to_sleep', 'set_next_wakeup', 'remember_memory', 'recall_memory',
  'append_diary', 'update_intentions', 'get_time', 'send_message_to_user', 'send_followup',
  'logic_chain',
  ...MC_TOOL_NAMES,
  ...DEPENDENCY_TOOL_NAMES,
]);

export function filterToolDefinitions(defs: JSONArray, names: Set<string>): JSONArray {
  return defs.filter((d) => {
    if (!d || typeof d !== 'object') return false;
    const fn = optJSONObject(d, 'function');
    const n = fn ? optString(fn, 'name') : optString(d, 'name');
    return names.has(n);
  });
}

export function selectRelevantToolNames(prompt: string, autonomousMode = false): Set<string> {
  const p = prompt.toLowerCase();
  const chosen = new Set<string>();

  if (/\b(python|py|script|calculate|compute|math|plot|pandas|numpy)\b/.test(p)) {
    ['run_python', 'read_file', 'write_file'].forEach((t) => chosen.add(t));
  }
  if (/\b(bash|shell|powershell|pwsh|command|terminal|cmd|pip|pkg|winget|npm|install|git|curl|ffmpeg|adb|shizuku)\b/.test(p)) {
    ['run_command', 'install_tool', 'run_tool', 'read_man'].forEach((t) => chosen.add(t));
    if (p.includes('adb') || p.includes('shizuku') || p.includes('powershell')) chosen.add('adb_shell');
  }
  if (/\b(file|folder|dir|directory|workspace|read|write|edit|code|patch|search|grep|find|ls)\b/.test(p)) {
    ['list_dir', 'search_files', 'read_file', 'write_file', 'edit_file'].forEach((t) => chosen.add(t));
  }
  if (/\b(web|search|google|internet|url|http|https|fetch|browse|news|weather|price|lookup)\b/.test(p)) {
    ['web_search', 'fetch_url'].forEach((t) => chosen.add(t));
  }
  if (/\b(battery|ram|memory usage|storage|cpu|temp|temperature|device|hardware|specs|time|date|clock)\b/.test(p)) {
    ['device_info', 'get_time'].forEach((t) => chosen.add(t));
  }
  if (/\b(remember|recall|memorize|diary|journal|sleep|nap|rest|wake|intention|goal)\b/.test(p)) {
    ['remember_memory', 'recall_memory', 'append_diary', 'update_intentions', 'go_to_sleep', 'set_next_wakeup'].forEach((t) =>
      chosen.add(t),
    );
  }
  if (/\b(image|photo|picture|draw|paint|illustrate|vision|ocr|audio|voice|speak|speech|tts|transcribe|video)\b/.test(p)) {
    ['inspect_image', 'generate_image', 'edit_image', 'generate_audio', 'transcribe_audio'].forEach((t) => chosen.add(t));
  }
  if (/\b(skill|manual|manpage)\b/.test(p)) {
    ['read_skill', 'write_skill', 'read_man'].forEach((t) => chosen.add(t));
  }
  if (/\b(minecraft|block|mine|craft|inventory|mob|villager)\b/.test(p)) {
    MC_TOOL_NAMES.forEach((t) => chosen.add(t));
  }
  if (autonomousMode) {
    ['remember_memory', 'recall_memory', 'append_diary', 'update_intentions', 'go_to_sleep', 'set_next_wakeup', 'send_message_to_user'].forEach(
      (t) => chosen.add(t),
    );
  }
  if (chosen.size === 0) {
    ['run_python', 'run_command', 'read_file', 'write_file', 'edit_file', 'list_dir'].forEach((t) => chosen.add(t));
  }
  return chosen;
}

export function selectRelevantToolDefinitions(defs: JSONArray, prompt: string, autonomousMode = false): JSONArray {
  const names = selectRelevantToolNames(prompt, autonomousMode);
  const filtered = filterToolDefinitions(defs, names);
  return filtered.length > 0 ? filtered : defs;
}

export function canonicalToolName(rawName: string): string | null {
  const cleaned = rawName.trim().toLowerCase().replace(/[-\s]+/g, '_');
  if (!cleaned) return null;
  const senses = SensesToolkit.canonicalAlias(cleaned);
  if (senses) return senses;
  const mc = MinecraftWorldBridge.canonicalAlias(cleaned);
  if (mc) return mc;
  const dep = DependencyAndLearningHarness.canonicalAlias(cleaned);
  if (dep) return dep;

  switch (cleaned) {
    case 'read_file':
    case 'view_file':
    case 'open_file':
    case 'cat':
    case 'read':
      return 'read_file';
    case 'write_file':
    case 'create_file':
    case 'save_file':
    case 'write':
      return 'write_file';
    case 'edit_file':
    case 'replace_in_file':
    case 'patch_file':
    case 'modify_file':
    case 'edit':
      return 'edit_file';
    case 'list_dir':
    case 'list_directory':
    case 'ls':
    case 'dir':
      return 'list_dir';
    case 'search_files':
    case 'grep':
    case 'grep_search':
    case 'find_files':
    case 'find_by_name':
    case 'search':
      return 'search_files';
    case 'run_python':
    case 'python':
    case 'exec_python':
    case 'py':
      return 'run_python';
    case 'run_command':
    case 'execute_command':
    case 'shell':
    case 'bash':
    case 'powershell':
    case 'pwsh':
    case 'cmd':
    case 'terminal':
    case 'exec':
      return 'run_command';
    case 'adb_shell':
    case 'rish':
    case 'host_shell':
      return 'adb_shell';
    case 'shizuku_status':
      return 'shizuku_status';
    case 'device_info':
    case 'system_info':
      return 'device_info';
    case 'read_man':
    case 'man':
      return 'read_man';
    case 'install_tool':
    case 'install_package':
    case 'pip_install':
      return 'install_tool';
    case 'run_tool':
      return 'run_tool';
    case 'web_search':
    case 'search_web':
      return 'web_search';
    case 'fetch_url':
    case 'get_url':
    case 'read_url':
      return 'fetch_url';
    case 'get_time':
    case 'time':
    case 'now':
      return 'get_time';
    case 'logic_chain':
    case 'think_chain':
    case 'thought_chain':
      return 'logic_chain';
    case 'update_plan':
    case 'update_steps':
    case 'update_focus':
      return cleaned;
    case 'go_to_sleep':
    case 'sleep':
    case 'rest':
      return 'go_to_sleep';
    case 'set_next_wakeup':
    case 'schedule_wakeup':
      return 'set_next_wakeup';
    case 'remember_memory':
    case 'remember':
      return 'remember_memory';
    case 'recall_memory':
    case 'recall':
      return 'recall_memory';
    case 'append_diary':
    case 'diary':
      return 'append_diary';
    case 'update_intentions':
      return 'update_intentions';
    case 'send_message_to_user':
    case 'send_followup':
      return cleaned;
    case 'spawn_task':
    case 'task_status':
    case 'list_tasks':
    case 'cancel_task':
    case 'generate_image':
    case 'generate_audio':
    case 'generate_video':
    case 'read_skill':
    case 'write_skill':
    case 'propose_learning':
      return cleaned;
    default:
      return KNOWN_TOOLS.has(cleaned) ? cleaned : null;
  }
}

export function sanitizeJsonControlChars(raw: string): string {
  let out = '';
  let inStr = false;
  let esc = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (esc) {
      out += ch;
      esc = false;
      continue;
    }
    if (ch === '\\' && inStr) {
      out += ch;
      esc = true;
      continue;
    }
    if (ch === '"') {
      inStr = !inStr;
      out += ch;
      continue;
    }
    if (inStr) {
      if (ch === '\n') out += '\\n';
      else if (ch === '\r') out += '\\r';
      else if (ch === '\t') out += '\\t';
      else out += ch;
    } else {
      out += ch;
    }
  }
  return out;
}

export function extractBalancedJsonObjects(segment: string): string[] {
  const results: string[] = [];
  let depth = 0;
  let start = -1;
  let inStr = false;
  let esc = false;
  for (let i = 0; i < segment.length; i++) {
    const c = segment[i];
    if (esc) { esc = false; continue; }
    if (c === '\\' && inStr) { esc = true; continue; }
    if (c === '"') { inStr = !inStr; continue; }
    if (inStr) continue;
    if (c === '{') {
      if (depth === 0) start = i;
      depth++;
    } else if (c === '}') {
      depth--;
      if (depth === 0 && start >= 0) {
        results.push(segment.slice(start, i + 1));
        start = -1;
      } else if (depth < 0) {
        depth = 0;
      }
    }
  }
  return results;
}

export function pythonRepairCandidates(original: string): string[] {
  const candidates: string[] = [];
  const normEol = original.replace(/\r\n/g, '\n');
  if (normEol.includes('\t')) {
    candidates.push(normEol.replace(/\t/g, '    '));
  }
  // Dedent common leading whitespace
  const lines = normEol.split('\n');
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  if (nonEmpty.length > 0) {
    const minIndent = Math.min(...nonEmpty.map((l) => l.match(/^ */)?.[0].length ?? 0));
    if (minIndent > 0) {
      candidates.push(lines.map((l) => (l.length >= minIndent ? l.slice(minIndent) : l.trimStart())).join('\n'));
    }
  }
  // Strip outer markdown fence if accidentally written into file
  const stripped = normEol.trim();
  if (stripped.startsWith('```') && stripped.endsWith('```')) {
    const inner = stripped.replace(/^```[a-zA-Z0-9_-]*\n/, '').replace(/\n```$/, '');
    candidates.push(inner);
  }
  return Array.from(new Set(candidates)).filter((c) => c !== original);
}

export function bashRepairCandidates(original: string): string[] {
  const candidates: string[] = [];
  if (original.includes('\r\n')) candidates.push(original.replace(/\r\n/g, '\n'));
  const stripped = original.trim();
  if (stripped.startsWith('```') && stripped.endsWith('```')) {
    candidates.push(stripped.replace(/^```[a-zA-Z0-9_-]*\n/, '').replace(/\n```$/, ''));
  }
  return Array.from(new Set(candidates)).filter((c) => c !== original);
}

export function parseFallbackToolCalls(text: string, allowBareJson = false): Array<[string, JSONObject]> {
  const out: Array<[string, JSONObject]> = [];
  const tryAdd = (raw: string) => {
    try {
      const obj = JSON.parse(sanitizeJsonControlChars(raw)) as JSONObject;
      const rawName = optString(obj, 'name', optString(obj, 'tool', ''));
      const canonical = canonicalToolName(rawName);
      if (!canonical) return;
      const rawArgs = obj.arguments ?? obj.args ?? obj.parameters;
      const argsObj =
        rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs)
          ? (rawArgs as JSONObject)
          : typeof rawArgs === 'string'
            ? (JSON.parse(sanitizeJsonControlChars(rawArgs)) as JSONObject)
            : {};
      out.push([canonical, argsObj]);
    } catch { /* ignore */ }
  };

  const tagRe = /<tool_call>([\s\S]*?)<\/tool_call>/gi;
  let m: RegExpExecArray | null;
  while ((m = tagRe.exec(text)) !== null) {
    for (const json of extractBalancedJsonObjects(m[1])) tryAdd(json);
  }
  if (allowBareJson && out.length === 0) {
    for (const json of extractBalancedJsonObjects(text)) tryAdd(json);
  }
  return out;
}

export function stripPromptLeakArtifacts(raw: string): string {
  return raw
    .replace(/<\|im_start\|>[\s\S]*?<\|im_end\|>/g, '')
    .replace(/<\|(?:eot_id|end_of_text|im_end|im_start)\|>/g, '')
    .trim();
}

export function stripLeadingMetaPreamble(raw: string): string {
  return raw.replace(/^(?:Okay,?\s+I(?:'ll|\s+will)\s+(?:now\s+)?(?:call|use|run)\s+[^.\n]+\.\s*)+/i, '').trim();
}

export class AgenticToolkit {
  readonly extTools: ExtensibleToolManager;
  readonly senses: SensesToolkit;
  readonly multimodal: MultimodalGenerator;
  readonly skillsDir: string;
  readonly rulesDir: string;
  readonly proposalsDir: string;
  readonly systemPromptFile: string;

  constructor(readonly workspaceDir: string) {
    this.extTools = new ExtensibleToolManager(workspaceDir);
    this.senses = new SensesToolkit(workspaceDir);
    this.multimodal = new MultimodalGenerator({ workspaceDir, voiceEngine: this.senses.voice });
    this.skillsDir = path.join(workspaceDir, '.agents', 'skills');
    this.rulesDir = path.join(workspaceDir, '.agents', 'rules');
    this.proposalsDir = path.join(workspaceDir, '.agents', 'proposals');
    this.systemPromptFile = path.join(workspaceDir, '.agents', 'system_prompt.txt');
    fs.mkdirSync(this.skillsDir, { recursive: true });
    fs.mkdirSync(this.rulesDir, { recursive: true });
    fs.mkdirSync(this.proposalsDir, { recursive: true });
    this.extTools.ensureBuiltinManPages();
  }

  getSystemPrompt(): string {
    try {
      if (fs.existsSync(this.systemPromptFile)) {
        const s = fs.readFileSync(this.systemPromptFile, 'utf8').trim();
        if (s) return s;
      }
    } catch { /* ignore */ }
    return DEFAULT_SYSTEM_PROMPT;
  }

  setSystemPrompt(prompt: string): void {
    fs.mkdirSync(path.dirname(this.systemPromptFile), { recursive: true });
    fs.writeFileSync(this.systemPromptFile, prompt.trim() + '\n', 'utf8');
  }

  resolveWorkspaceFile(rawPath: string): string {
    const cleaned = rawPath.trim().replace(/\\/g, '/').replace(/^\/workspace\//, '').replace(/^\/+/, '');
    if (!cleaned) return this.workspaceDir;
    return path.isAbsolute(rawPath) && fs.existsSync(rawPath)
      ? path.resolve(rawPath)
      : path.resolve(this.workspaceDir, cleaned);
  }

  resolveSafeWorkspaceFile(rawPath: string): [string | null, string | null] {
    const ws = path.resolve(this.workspaceDir);
    const cleaned = rawPath.trim().replace(/\\/g, '/').replace(/^\/workspace\//, '').replace(/^\/+/, '');
    const target = path.resolve(ws, cleaned);
    if (target !== ws && !target.startsWith(ws + path.sep)) {
      return [null, `Access denied outside workspace: ${rawPath}`];
    }
    return [target, null];
  }

  actionLabel(name: string, args: JSONObject): string {
    if (SENSES_TOOL_NAMES.has(name)) return SensesToolkit.actionLabel(name, args);
    if (MC_TOOL_NAMES.has(name)) return MinecraftWorldBridge.actionLabel(name, args);
    if (DEPENDENCY_TOOL_NAMES.has(name)) return DependencyAndLearningHarness.actionLabel(name, args);
    switch (name) {
      case 'read_file':
      case 'view_file':
        return `Reading ${path.basename(optString(args, 'path', 'file'))}…`;
      case 'write_file':
        return `Writing ${path.basename(optString(args, 'path', 'file'))}…`;
      case 'edit_file':
        return `Editing ${path.basename(optString(args, 'path', 'file'))}…`;
      case 'list_dir':
        return `Listing ${optString(args, 'path', 'workspace')}…`;
      case 'search_files':
        return `Searching for "${optString(args, 'query')}"…`;
      case 'run_command':
      case 'adb_shell':
        return 'Running PowerShell command…';
      case 'run_python':
        return 'Running Python…';
      case 'logic_chain':
        return 'Structuring logic chain…';
      default:
        return `Running ${name}…`;
    }
  }

  async validateScriptSyntax(filePath: string): Promise<[boolean, string]> {
    const low = path.basename(filePath).toLowerCase();
    const shell = getWindowsShell();
    try {
      if (low.endsWith('.py')) {
        const checkCode =
          'import ast, sys\n' +
          'try:\n' +
          "    ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])\n" +
          'except SyntaxError as e:\n' +
          "    print(f'{type(e).__name__}: {e.msg} (line {e.lineno})')\n" +
          '    sys.exit(1)\n';
        const res = await shell.spawn('python3', ['-B', '-c', checkCode, filePath], {
          cwd: this.workspaceDir,
          timeoutMs: 8_000,
        });
        return res.exitCode === 0 ? [true, ''] : [false, (res.stderr || res.stdout).trim()];
      }
      if (low.endsWith('.sh') || low.endsWith('.bash')) {
        const res = await shell.spawn('sh', ['-n', filePath], {
          cwd: this.workspaceDir,
          timeoutMs: 8_000,
        });
        return res.exitCode === 0 ? [true, ''] : [false, (res.stderr || res.stdout).trim()];
      }
      if (low.endsWith('.ps1')) {
        const escaped = filePath.replace(/'/g, "''");
        const psCheck = `$e=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('${escaped}',[ref]$null,[ref]$e);if($e.Count -gt 0){$e|ForEach-Object{Write-Output $_.Message};exit 1}`;
        const res = await shell.powershell(psCheck, { cwd: this.workspaceDir, timeoutMs: 8_000 });
        return res.exitCode === 0 ? [true, ''] : [false, (res.stderr || res.stdout).trim()];
      }
      return [true, ''];
    } catch {
      return [true, ''];
    }
  }

  async checkAndRepairScript(filePath: string): Promise<[boolean, string, string]> {
    const low = path.basename(filePath).toLowerCase();
    if (!isRunnableScript(filePath) && !low.endsWith('.ps1')) return [true, '', ''];
    const [synOk, synErr] = await this.validateScriptSyntax(filePath);
    if (synOk) return [true, '', ''];

    let original: string;
    try {
      original = fs.readFileSync(filePath, 'utf8');
    } catch {
      return [false, synErr, ''];
    }

    const candidates = low.endsWith('.py')
      ? pythonRepairCandidates(original)
      : bashRepairCandidates(original);

    for (const cand of candidates.slice(0, 5)) {
      fs.writeFileSync(filePath, cand, 'utf8');
      const [ok2] = await this.validateScriptSyntax(filePath);
      if (ok2) {
        const note = synErr.toLowerCase().includes('indent') ? 'auto-fixed indentation' : 'auto-fixed syntax';
        return [true, '', note];
      }
    }
    fs.writeFileSync(filePath, original, 'utf8');
    return [false, synErr, ''];
  }

  toolDefinitions(): JSONArray {
    const fn = (name: string, description: string, props: Record<string, [string, string]>, required: string[] = []): JSONObject => {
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
      fn('read_file', 'Read UTF-8 text from a file inside the workspace.', { path: ['string', 'File path'] }, ['path']),
      fn('write_file', 'Write or overwrite a file in the workspace with automatic syntax validation.', {
        path: ['string', 'File path'],
        content: ['string', 'File contents'],
      }, ['path', 'content']),
      fn('edit_file', 'Replace an exact substring in an existing workspace file.', {
        path: ['string', 'File path'],
        target: ['string', 'Exact text to replace'],
        replacement: ['string', 'Replacement text'],
      }, ['path', 'target', 'replacement']),
      fn('list_dir', 'List files and directories inside the workspace.', {
        path: ['string', 'Optional relative dir path'],
        recursive: ['boolean', 'Whether to recurse'],
      }),
      fn('search_files', 'Search workspace filenames and text contents.', {
        query: ['string', 'Search query'],
        path: ['string', 'Optional directory path'],
      }, ['query']),
      fn('run_command', 'Execute a command via Windows PowerShell (or default configured shell).', {
        command: ['string', 'Command to run'],
        cwd: ['string', 'Optional working directory'],
      }, ['command']),
      fn('adb_shell', 'Windows PowerShell execution alias for run_command.', {
        command: ['string', 'PowerShell command to execute'],
      }, ['command']),
      fn('run_python', 'Execute Python code natively.', { code: ['string', 'Python source code'] }, ['code']),
      fn('read_man', 'Read manual pages for built-in or installed tools.', { name: ['string', 'Tool name or blank to list'] }),
      fn('install_tool', 'Install a tool/package/script/MCP server.', {
        name: ['string', 'Tool name'],
        kind: ['string', 'pip | npm | winget | script | mcp'],
        source: ['string', 'Package name or source'],
      }, ['name']),
      fn('run_tool', 'Run an installed extensible tool.', {
        name: ['string', 'Tool name'],
        args: ['string', 'Optional CLI arguments'],
      }, ['name']),
      fn('get_time', 'Get the current local date and time.', {}),
      fn('logic_chain', 'Structure multi-part reasoning into explicit sequential logic links.', {
        goal: ['string', 'Overall goal'],
        chain: ['string', 'JSON array of links'],
      }),
      ...this.senses.toolDefinitions(),
      ...DependencyAndLearningHarness.toolDefinitions(),
      ...MinecraftWorldBridge.toolDefinitions(),
    ];
  }

  async executeTool(name: string, args: JSONObject, conversationId = ''): Promise<[boolean, string]> {
    const canonical = canonicalToolName(name) ?? name;

    if (SENSES_TOOL_NAMES.has(canonical)) return await this.senses.executeTool(canonical, args);
    if (MULTIMODAL_TOOL_NAMES.has(canonical)) return await this.multimodal.executeTool(canonical, args);
    if (MC_TOOL_NAMES.has(canonical)) return await MinecraftWorldBridge.executeTool(canonical, args);

    switch (canonical) {
      case 'read_file':
      case 'view_file': {
        const [target, err] = this.resolveSafeWorkspaceFile(optString(args, 'path'));
        if (!target) return [false, err ?? 'Invalid path'];
        if (!fs.existsSync(target) || !fs.statSync(target).isFile()) return [false, `File not found: ${optString(args, 'path')}`];
        return [true, fs.readFileSync(target, 'utf8').slice(0, 24_000)];
      }
      case 'write_file': {
        const [target, err] = this.resolveSafeWorkspaceFile(optString(args, 'path'));
        if (!target) return [false, err ?? 'Invalid path'];
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.writeFileSync(target, optString(args, 'content', ''), 'utf8');
        const [ok, synErr, note] = await this.checkAndRepairScript(target);
        if (!ok) return [false, `Wrote ${target}, syntax error: ${synErr}`];
        return [true, `Wrote ${path.relative(this.workspaceDir, target)}${note ? ` (${note})` : ''}.`];
      }
      case 'edit_file': {
        const [target, err] = this.resolveSafeWorkspaceFile(optString(args, 'path'));
        if (!target) return [false, err ?? 'Invalid path'];
        if (!fs.existsSync(target)) return [false, `File not found: ${optString(args, 'path')}`];
        const content = fs.readFileSync(target, 'utf8');
        const findStr = optString(args, 'target');
        if (!findStr || !content.includes(findStr)) return [false, 'Target substring not found in file.'];
        const updated = content.replace(findStr, optString(args, 'replacement'));
        fs.writeFileSync(target, updated, 'utf8');
        const [ok, synErr, note] = await this.checkAndRepairScript(target);
        if (!ok) return [false, `Edited ${target}, syntax error: ${synErr}`];
        return [true, `Edited ${path.relative(this.workspaceDir, target)}${note ? ` (${note})` : ''}.`];
      }
      case 'list_dir': {
        const [target, err] = this.resolveSafeWorkspaceFile(optString(args, 'path', ''));
        if (!target) return [false, err ?? 'Invalid path'];
        return [true, WorkspaceFileSearch.listWorkspaceDirectory(target, optBoolean(args, 'recursive', false))];
      }
      case 'search_files': {
        const [target, err] = this.resolveSafeWorkspaceFile(optString(args, 'path', ''));
        if (!target) return [false, err ?? 'Invalid path'];
        return WorkspaceFileSearch.searchWorkspace(this.workspaceDir, optString(args, 'query'), target);
      }
      case 'run_command': {
        const cmd = optString(args, 'command').trim();
        if (!cmd) return [false, 'Missing command'];
        const cwd = optString(args, 'cwd', '').trim() || this.workspaceDir;
        const res = await getWindowsShell().exec(cmd, { cwd, timeoutMs: optInt(args, 'timeout_ms', 30_000) });
        const out = `${res.stdout}${res.stderr ? `\n[stderr]\n${res.stderr}` : ''}`.trim();
        return [res.exitCode === 0, out || `(exit ${res.exitCode})`];
      }
      case 'adb_shell': {
        const cmd = optString(args, 'command').trim();
        if (!cmd) return [false, 'Missing command'];
        const res = await getWindowsShell().powershell(cmd, {
          cwd: optString(args, 'cwd', '').trim() || this.workspaceDir,
          timeoutMs: optInt(args, 'timeout_ms', 30_000),
        });
        const out = `${res.stdout}${res.stderr ? `\n[stderr]\n${res.stderr}` : ''}`.trim();
        return [res.exitCode === 0, out || `(exit ${res.exitCode})`];
      }
      case 'run_python': {
        const code = optString(args, 'code');
        if (!code.trim()) return [false, 'Missing Python code'];
        const res = await getWindowsShell().spawn('python3', ['-B', '-c', code], {
          cwd: this.workspaceDir,
          timeoutMs: 30_000,
        });
        const out = `${res.stdout}${res.stderr ? `\n[stderr]\n${res.stderr}` : ''}`.trim();
        return [res.exitCode === 0, out || `(exit ${res.exitCode})`];
      }
      case 'read_man':
        return this.extTools.readMan(optString(args, 'name', ''));
      case 'install_tool':
        return await this.extTools.installTool(args);
      case 'run_tool':
        return await this.extTools.runTool(optString(args, 'name'), optString(args, 'args', ''));
      case 'get_time':
        return [true, new Date().toString()];
      case 'logic_chain': {
        const [ok, msg] = ThoughtChainFramework.executeLogicChainTool(this.workspaceDir, args, false, conversationId);
        return [ok, msg];
      }
      case 'shizuku_status':
        return [true, JSON.stringify({ ready: true, mode: 'windows-powershell', note: 'Direct Windows shell enabled (no Shizuku/ADB required).' })];
      default:
        return [false, `Unknown or unimplemented tool: ${canonical}`];
    }
  }
}

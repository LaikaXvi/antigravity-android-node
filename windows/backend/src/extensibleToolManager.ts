import * as fs from 'fs';
import * as path from 'path';
import { getWindowsShell } from './ports/windowsShell';
import { JSONObject, optString } from './mindJson';

/**
 * Unified extensible tool, package, and man-page framework shared across all model backends.
 * Adapted for Windows: no proot/pacman container — uses native Python/pip, npm, winget, and PowerShell.
 *
 * Layout inside workspace `.agents/`:
 *   - `.agents/tools/<name>/tool.json` : Tool manifest
 *   - `.agents/man/<name>.md`          : Readable man page
 *   - `.agents/bin/<name>`             : Executable / shim script
 */

export interface ToolManifest {
  name: string;
  kind: string;
  description: string;
  entrypoint: string;
  interpreter: string;
  version: string;
  installedVia: string;
}

export class ExtensibleToolManager {
  readonly toolsDir: string;
  readonly manDir: string;
  readonly agentBinDir: string;
  readonly envFile: string;

  constructor(private readonly workspaceDir: string) {
    this.toolsDir = path.join(workspaceDir, '.agents', 'tools');
    this.manDir = path.join(workspaceDir, '.agents', 'man');
    this.agentBinDir = path.join(workspaceDir, '.agents', 'bin');
    this.envFile = path.join(workspaceDir, '.agents', 'env');
    fs.mkdirSync(this.toolsDir, { recursive: true });
    fs.mkdirSync(this.manDir, { recursive: true });
    fs.mkdirSync(this.agentBinDir, { recursive: true });
  }

  sanitizeName(raw: string): string {
    return raw.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '');
  }

  ensureBuiltinManPages(): void {
    const builtins: Record<string, string> = {
      read_file: '# read_file(1) — Atmosphere Workspace File Reader\n## SYNOPSIS\n`read_file({"path": "<relative_or_absolute_path>"})`\n## DESCRIPTION\nReads UTF-8 text from a file inside the workspace (up to 24,000 chars).',
      write_file: '# write_file(1) — Atomic Syntax-Checked File Writer\n## SYNOPSIS\n`write_file({"path": "<file_path>", "content": "<full_file_text>"})`\n## DESCRIPTION\nCreates or overwrites a file in the workspace. Python (`.py`), shell (`.sh`), and PowerShell (`.ps1`) files are automatically syntax-checked.',
      edit_file: '# edit_file(1) — Exact Substring File Editor\n## SYNOPSIS\n`edit_file({"path": "<file_path>", "target": "<exact_old_text>", "replacement": "<new_text>"})`\n## DESCRIPTION\nReplaces an exact target block in an existing file and validates syntax.',
      list_dir: '# list_dir(1) — Directory Listing\n## SYNOPSIS\n`list_dir({"path": "<dir_path_or_blank>"})`\n## DESCRIPTION\nLists files and subdirectories inside the workspace.',
      search_files: '# search_files(1) — Workspace Text Search\n## SYNOPSIS\n`search_files({"query": "<substring>"})`\n## DESCRIPTION\nSearches non-hidden workspace text files for a case-insensitive substring.',
      run_command: '# run_command(1) — Windows PowerShell Command Runner\n## SYNOPSIS\n`run_command({"command": "<powershell_command>"})`\n## DESCRIPTION\nExecutes non-interactive commands directly in PowerShell (or cmd) via ConPTY / child_process.',
      adb_shell: '# adb_shell(1) — PowerShell Alias\n## SYNOPSIS\n`adb_shell({"command": "<powershell_command>"})`\n## DESCRIPTION\nWindows compatibility alias forwarding directly to PowerShell execution.',
      run_python: '# run_python(1) — Native Python Runner\n## SYNOPSIS\n`run_python({"code": "<python_statements>"})`\n## DESCRIPTION\nExecutes Python code natively in the workspace.',
      read_man: '# read_man(1) — Unified Man-Page Reader\n## SYNOPSIS\n`read_man({"name": "<tool_or_package_name>"})`\n## DESCRIPTION\nReads the man page for any built-in tool, installed extensible tool, or skill.',
      install_tool: '# install_tool(1) — Extensible Tool & Package Installer\n## SYNOPSIS\n`install_tool({"name": "<name>", "kind": "auto|pip|npm|winget|script|url|mcp", "source": "<pkg_or_url>"})`\n## DESCRIPTION\nInstalls packages, custom scripts, URL binaries, or MCP servers into `.agents/tools/<name>/` and generates man pages.',
      run_tool: '# run_tool(1) — Extensible Tool Runner\n## SYNOPSIS\n`run_tool({"name": "<tool_name>", "args": "<cli_args_or_json>"})`\n## DESCRIPTION\nExecutes any tool registered in `.agents/tools/`.',
      web_search: '# web_search(1) — Live Web Search\n## SYNOPSIS\n`web_search({"query": "<search_query>"})`',
      fetch_url: '# fetch_url(1) — Web Page Reader\n## SYNOPSIS\n`fetch_url({"url": "https://..."})`',
      device_info: '# device_info(1) — Host Telemetry\n## SYNOPSIS\n`device_info({})`',
      update_plan: '# update_plan(1) — Multi-Step Operation Checklist\n## SYNOPSIS\n`update_plan({"steps": [{"title": "...", "status": "pending|in_progress|done|failed"}]})`',
      go_to_sleep: '# go_to_sleep(7) — Voluntary Rest & Energy Recharge',
      set_next_wakeup: '# set_next_wakeup(7) — Self-Scheduled Next Moment',
      remember_memory: '# remember_memory(7) — Durable Long-Term Memory',
      recall_memory: '# recall_memory(7) — Search Long-Term Memory & Diary',
      append_diary: '# append_diary(7) — Private Self-Reflection Journal',
      update_intentions: '# update_intentions(7) — Personal Ongoing Intentions',
      send_message_to_user: '# send_message_to_user(7) — Unprompted Proactive Message',
    };

    for (const [name, body] of Object.entries(builtins)) {
      const f = path.join(this.manDir, `${name}.md`);
      if (!fs.existsSync(f)) {
        try { fs.writeFileSync(f, body + '\n', 'utf8'); } catch { /* ignore */ }
      }
    }
  }

  listToolManifests(): ToolManifest[] {
    const out: ToolManifest[] = [];
    let entries: string[];
    try { entries = fs.readdirSync(this.toolsDir).sort(); } catch { return out; }
    for (const name of entries) {
      const mf = path.join(this.toolsDir, name, 'tool.json');
      if (!fs.existsSync(mf)) continue;
      try {
        const obj = JSON.parse(fs.readFileSync(mf, 'utf8')) as JSONObject;
        out.push({
          name: optString(obj, 'name', name),
          kind: optString(obj, 'kind', 'script'),
          description: optString(obj, 'description', ''),
          entrypoint: optString(obj, 'entrypoint', ''),
          interpreter: optString(obj, 'interpreter', ''),
          version: optString(obj, 'version', '1.0'),
          installedVia: optString(obj, 'installedVia', 'extensible'),
        });
      } catch { /* ignore */ }
    }
    return out;
  }

  listInstalledToolsBrief(): string {
    const manifests = this.listToolManifests();
    if (manifests.length === 0) return 'none';
    return manifests.map((m) => `${m.name} (${m.kind})`).join(', ');
  }

  listManPageNames(): string[] {
    this.ensureBuiltinManPages();
    try {
      const names = fs
        .readdirSync(this.manDir)
        .filter((n) => n.endsWith('.md') || n.endsWith('.txt') || n.endsWith('.1'))
        .map((n) => path.basename(n, path.extname(n)));
      return Array.from(new Set(names)).sort();
    } catch {
      return [];
    }
  }

  saveToolManifest(
    name: string,
    kind: string,
    description: string,
    entrypoint: string,
    interpreter = '',
    version = '1.0',
    installedVia = 'extensible',
  ): void {
    const safe = this.sanitizeName(name);
    const dir = path.join(this.toolsDir, safe);
    fs.mkdirSync(dir, { recursive: true });
    const obj: ToolManifest = { name: safe, kind, description, entrypoint, interpreter, version, installedVia };
    fs.writeFileSync(path.join(dir, 'tool.json'), JSON.stringify(obj, null, 2), 'utf8');
  }

  writeManPage(name: string, content: string): string {
    const safe = this.sanitizeName(name) || 'tool';
    const f = path.join(this.manDir, `${safe}.md`);
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, content.trim() + '\n', 'utf8');
    return f;
  }

  readMan(rawName: string): [boolean, string] {
    this.ensureBuiltinManPages();
    const query = rawName.trim();
    if (!query) {
      return [true, `Available man pages:\n${this.listManPageNames().join(', ')}`];
    }
    const safe = this.sanitizeName(query);
    for (const candidate of [query, safe]) {
      for (const ext of ['.md', '.txt', '.1']) {
        const f = path.join(this.manDir, `${candidate}${ext}`);
        if (fs.existsSync(f) && fs.statSync(f).isFile()) {
          return [true, fs.readFileSync(f, 'utf8')];
        }
      }
    }
    return [false, `No manual entry for ${query}. Available: ${this.listManPageNames().join(', ')}`];
  }

  async installTool(args: JSONObject): Promise<[boolean, string]> {
    const name = this.sanitizeName(optString(args, 'name', ''));
    const kind = optString(args, 'kind', 'auto').trim().toLowerCase();
    const source = optString(args, 'source', '').trim();
    const description = optString(args, 'description', '').trim();
    const code = optString(args, 'code', '');

    if (!name) return [false, 'Missing tool `name`.'];

    if (kind === 'script' || (code.trim() && kind !== 'pip' && kind !== 'npm' && kind !== 'winget')) {
      const dir = path.join(this.toolsDir, name);
      fs.mkdirSync(dir, { recursive: true });
      const isPy = code.includes('python') || source.endsWith('.py');
      const isPs = code.trimStart().startsWith('#!') && code.toLowerCase().includes('pwsh');
      const ext = isPy ? '.py' : isPs ? '.ps1' : '.sh';
      const entry = path.join(dir, `${name}${ext}`);
      fs.writeFileSync(entry, code, 'utf8');
      this.saveToolManifest(name, 'script', description || `Custom script tool ${name}`, entry, isPy ? 'python3' : isPs ? 'pwsh' : 'sh');
      this.writeManPage(name, `# ${name}(1)\n## DESCRIPTION\n${description || `Custom tool ${name}`}\n## ENTRYPOINT\n\`${entry}\``);
      return [true, `Installed custom script tool \`${name}\` at ${entry}.`];
    }

    if (kind === 'mcp') {
      this.saveToolManifest(name, 'mcp', description || `MCP server ${name}`, source, '', '1.0', 'mcp');
      this.writeManPage(name, `# ${name}(1) — MCP Server\n## SOURCE\n\`${source}\``);
      return [true, `Registered MCP server \`${name}\` (${source}).`];
    }

    const shell = getWindowsShell();
    const targetPkg = source || name;
    if (kind === 'pip') {
      const res = await shell.spawn('python3', ['-m', 'pip', 'install', ...targetPkg.split(/\s+/).filter(Boolean)], {
        cwd: this.workspaceDir,
        timeoutMs: 120_000,
      });
      if (res.exitCode === 0) {
        this.saveToolManifest(name, 'pip', description || `Python package ${targetPkg}`, targetPkg, 'python3', 'latest', 'pip');
        this.writeManPage(name, `# ${name}(1) — Python Package\nInstalled via pip: \`${targetPkg}\``);
        return [true, `Installed Python package(s): ${targetPkg}\n${res.stdout.slice(-800)}`];
      }
      return [false, `pip install failed (exit ${res.exitCode}): ${res.stderr || res.stdout}`];
    }

    if (kind === 'npm') {
      const res = await shell.exec(`npm install -g ${targetPkg}`, { cwd: this.workspaceDir, timeoutMs: 120_000 });
      if (res.exitCode === 0) {
        this.saveToolManifest(name, 'npm', description || `npm package ${targetPkg}`, targetPkg, 'node', 'latest', 'npm');
        return [true, `Installed npm package(s): ${targetPkg}`];
      }
      return [false, `npm install failed (exit ${res.exitCode}): ${res.stderr || res.stdout}`];
    }

    if (kind === 'winget' || kind === 'pkg') {
      const res = await shell.exec(`winget install --accept-package-agreements --accept-source-agreements ${targetPkg}`, {
        cwd: this.workspaceDir,
        timeoutMs: 180_000,
      });
      if (res.exitCode === 0) {
        this.saveToolManifest(name, 'pkg', description || `System package ${targetPkg}`, targetPkg, '', 'latest', 'winget');
        return [true, `Installed package: ${targetPkg}`];
      }
      return [false, `winget install failed (exit ${res.exitCode}): ${res.stderr || res.stdout}`];
    }

    return [false, `Unsupported install kind '${kind}' for '${name}'. Use pip, npm, winget, script, or mcp.`];
  }

  async runTool(name: string, argsRaw = ''): Promise<[boolean, string]> {
    const safe = this.sanitizeName(name);
    const mfPath = path.join(this.toolsDir, safe, 'tool.json');
    if (!fs.existsSync(mfPath)) {
      return [false, `Tool '${name}' not found in .agents/tools/.`];
    }
    const mf = JSON.parse(fs.readFileSync(mfPath, 'utf8')) as ToolManifest;
    const shell = getWindowsShell();
    const cmd = mf.interpreter ? `${mf.interpreter} "${mf.entrypoint}" ${argsRaw}`.trim() : `"${mf.entrypoint}" ${argsRaw}`.trim();
    const res = await shell.exec(cmd, { cwd: this.workspaceDir, timeoutMs: 60_000 });
    const out = `${res.stdout}${res.stderr ? `\n[stderr]\n${res.stderr}` : ''}`.trim();
    return [res.exitCode === 0, out || `(exit ${res.exitCode})`];
  }
}

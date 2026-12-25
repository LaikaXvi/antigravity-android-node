import * as fs from 'fs';
import * as path from 'path';
import * as crypto from 'crypto';
import { JSONArray, JSONObject, optBoolean, optInt, optJSONArray, optJSONObject, optString } from './mindJson';

/**
 * Analyze -> Ask -> Learn -> Complete harness giving the agent agency over prerequisites,
 * dependencies, missing tools, and user-guided learning across all model backends.
 */

export interface MemoryStoreLike {
  rememberMemory(category: string, text: string): void;
  appendDiary(tag: string, text: string): void;
}

export const DEPENDENCY_TOOL_NAMES = new Set([
  'check_dependencies',
  'ask_user',
  'learn_from_answer',
]);

export const CLI_TO_ARCH_PKG: Record<string, string> = {
  node: 'nodejs', nodejs: 'nodejs', npm: 'npm', npx: 'npm',
  rg: 'ripgrep', ripgrep: 'ripgrep', fd: 'fd',
  'g++': 'gcc', cc: 'gcc', 'c++': 'gcc', 'clang++': 'clang',
  adb: 'android-tools', fastboot: 'android-tools',
  magick: 'imagemagick', convert: 'imagemagick',
  '7z': 'p7zip', '7za': 'p7zip',
  dig: 'bind', nslookup: 'bind', ping: 'iputils',
  nc: 'openbsd-netcat', netcat: 'openbsd-netcat',
  java: 'jdk-openjdk', javac: 'jdk-openjdk',
  rustc: 'rust', cargo: 'rust',
  go: 'go', golang: 'go',
  ruby: 'ruby', gem: 'ruby',
  git: 'git', sox: 'sox', jq: 'jq', sqlite3: 'sqlite',
  ffmpeg: 'ffmpeg', ffprobe: 'ffmpeg',
  tesseract: 'tesseract', 'yt-dlp': 'yt-dlp', aria2c: 'aria2',
  tmux: 'tmux', vim: 'vim', nano: 'nano',
  ssh: 'openssh', scp: 'openssh', rsync: 'rsync',
  htop: 'htop', tree: 'tree', cmake: 'cmake', make: 'make',
  'pkg-config': 'pkgconf',
  python: 'python', python3: 'python', pip: 'python-pip',
  chromium: 'chromium',
};

export const PY_IMPORT_TO_PIP: Record<string, string> = {
  pil: 'pillow',
  cv2: 'opencv-python',
  bs4: 'beautifulsoup4',
  yaml: 'pyyaml',
  sklearn: 'scikit-learn',
  dotenv: 'python-dotenv',
  dateutil: 'python-dateutil',
  jwt: 'pyjwt',
  crypto: 'pycryptodome',
  serial: 'pyserial',
  magic: 'python-magic',
  fitz: 'pymupdf',
  docx: 'python-docx',
  pptx: 'python-pptx',
  google: 'google-api-python-client',
  telegram: 'python-telegram-bot',
  discord: 'discord.py',
  websocket: 'websocket-client',
};

export const LARGE_DOWNLOAD_PACKAGES = new Set([
  'rust', 'rustc', 'cargo', 'jdk-openjdk', 'java', 'chromium', 'firefox',
  'libreoffice', 'texlive-core', 'texlive', 'blender', 'opencv', 'opencv-python',
  'torch', 'pytorch', 'tensorflow', 'qt6-base', 'gcc', 'clang', 'go',
]);

const MAX_REQUESTS = 20;

function requestsFile(workspaceDir: string): string {
  const dir = path.join(workspaceDir, '.agents');
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, 'prerequisite_requests.json');
}

function loadState(workspaceDir: string): JSONObject {
  const f = requestsFile(workspaceDir);
  if (!fs.existsSync(f)) return { requests: [] };
  try {
    const obj = JSON.parse(fs.readFileSync(f, 'utf8')) as JSONObject;
    if (!Array.isArray(obj.requests)) obj.requests = [];
    return obj;
  } catch {
    return { requests: [] };
  }
}

function saveState(workspaceDir: string, state: JSONObject): void {
  const arr = optJSONArray(state, 'requests') ?? [];
  while (arr.length > MAX_REQUESTS) arr.shift();
  state.requests = arr;
  try {
    fs.writeFileSync(requestsFile(workspaceDir), JSON.stringify(state, null, 2) + '\n', 'utf8');
  } catch { /* ignore */ }
}

function splitPackageSpecs(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const tok of raw.split(/[\s,;]+/)) {
    const t = tok.trim();
    if (t && !t.startsWith('-') && !seen.has(t)) {
      seen.add(t);
      out.push(t);
    }
  }
  return out;
}

function parseStringOrArray(args: JSONObject, key: string): string[] {
  const raw = args[key];
  if (raw === undefined || raw === null) return [];
  if (Array.isArray(raw)) {
    return raw.map((x) => String(x ?? '').trim()).filter(Boolean);
  }
  if (typeof raw === 'string') return splitPackageSpecs(raw);
  return [];
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export const DependencyAndLearningHarness = {
  TOOL_NAMES: DEPENDENCY_TOOL_NAMES,
  CLI_TO_ARCH_PKG,
  PY_IMPORT_TO_PIP,
  LARGE_DOWNLOAD_PACKAGES,

  resolveArchPackageName(raw: string): string {
    const key = raw.trim().toLowerCase();
    return CLI_TO_ARCH_PKG[key] ?? key;
  },

  resolvePipPackageName(raw: string): string {
    const clean = raw.trim();
    return PY_IMPORT_TO_PIP[clean.toLowerCase()] ?? clean;
  },

  isLargeDownload(raw: string): boolean {
    const low = raw.trim().toLowerCase();
    return LARGE_DOWNLOAD_PACKAGES.has(low) || LARGE_DOWNLOAD_PACKAGES.has(DependencyAndLearningHarness.resolveArchPackageName(low));
  },

  splitPackageSpecs,

  canonicalAlias(cleaned: string): string | null {
    switch (cleaned) {
      case 'check_dependencies':
      case 'check_deps':
      case 'check_requirements':
      case 'check_prerequisites':
      case 'inspect_deps':
      case 'probe_env':
        return 'check_dependencies';
      case 'ask_user':
      case 'ask_question':
      case 'ask_for_help':
      case 'request_prerequisite':
      case 'request_dependency':
      case 'request_tool':
      case 'request_permission':
        return 'ask_user';
      case 'learn_from_answer':
      case 'record_learning':
      case 'resolve_request':
      case 'apply_answer':
      case 'learn_prerequisite':
        return 'learn_from_answer';
      default:
        return null;
    }
  },

  actionLabel(name: string, _args: JSONObject): string {
    switch (name) {
      case 'check_dependencies': return 'Checking project prerequisites…';
      case 'ask_user': return 'Asking user a question…';
      case 'learn_from_answer': return 'Recording learned takeaway…';
      default: return `Running ${name}…`;
    }
  },

  createOrUpdateRequest(
    workspaceDir: string,
    goal: string,
    question: string,
    kind = 'clarification',
    missingItems: string[] = [],
    options: string[] = [],
    why = '',
    installAfterApproval: string[] = [],
    conversationId = '',
    nowMs: number = Date.now(),
  ): JSONObject {
    const state = loadState(workspaceDir);
    const arr = optJSONArray(state, 'requests') ?? [];
    const normQ = question.trim().toLowerCase();
    for (let i = 0; i < arr.length; i++) {
      const item = optJSONObject(arr, i);
      if (
        item &&
        optString(item, 'status') === 'pending' &&
        optString(item, 'question').trim().toLowerCase() === normQ
      ) {
        item.askedAgainAtMs = nowMs;
        saveState(workspaceDir, state);
        return item;
      }
    }
    const req: JSONObject = {
      id: `req_${crypto.randomUUID().slice(0, 8)}`,
      goal: goal.trim().slice(0, 160),
      question: question.trim().slice(0, 1000),
      kind: kind.trim().toLowerCase() || 'clarification',
      missingItems: Array.from(new Set(missingItems.filter((s) => s.trim()))),
      options: Array.from(new Set(options.filter((s) => s.trim()))),
      why: why.trim().slice(0, 400),
      installAfterApproval: Array.from(new Set(installAfterApproval.filter((s) => s.trim()))),
      conversationId,
      status: 'pending',
      answer: '',
      learned: '',
      createdAtMs: nowMs,
      answeredAtMs: 0,
    };
    arr.push(req);
    state.requests = arr;
    saveState(workspaceDir, state);
    return req;
  },

  formatQuestionForUser(req: JSONObject): string {
    const question = optString(req, 'question').trim();
    const why = optString(req, 'why').trim();
    const missingArr = optJSONArray(req, 'missingItems');
    const optionsArr = optJSONArray(req, 'options');
    const goal = optString(req, 'goal').trim();

    let out = question;
    if (why && !question.toLowerCase().includes(why.toLowerCase())) {
      out += `\n\n${goal ? `Why (for ${goal}): ` : 'Why: '}${why}`;
    }
    if (missingArr && missingArr.length > 0) {
      const list = missingArr.map((x) => String(x ?? '').trim()).filter(Boolean);
      if (list.length > 0) out += `\nMissing prerequisites: ${list.join(', ')}`;
    }
    if (optionsArr && optionsArr.length > 0) {
      out += '\nOptions:';
      for (const x of optionsArr) {
        const opt = String(x ?? '').trim();
        if (opt) out += `\n- ${opt}`;
      }
    }
    return out.trim();
  },

  getPendingRequests(workspaceDir: string): JSONObject[] {
    const arr = optJSONArray(loadState(workspaceDir), 'requests') ?? [];
    return arr.filter((x): x is JSONObject => !!x && typeof x === 'object' && optString(x, 'status') === 'pending');
  },

  getAnsweredUnresolvedRequests(workspaceDir: string): JSONObject[] {
    const arr = optJSONArray(loadState(workspaceDir), 'requests') ?? [];
    return arr.filter((x): x is JSONObject => !!x && typeof x === 'object' && optString(x, 'status') === 'answered');
  },

  captureUserReplyIfPending(
    workspaceDir: string,
    userMessage: string,
    conversationId = '',
    nowMs: number = Date.now(),
  ): JSONObject[] {
    const clean = userMessage.trim();
    if (!clean || clean.startsWith('/')) return [];
    const state = loadState(workspaceDir);
    const arr = optJSONArray(state, 'requests') ?? [];
    const cutoff = nowMs - 48 * 60 * 60 * 1000;
    const pendingIndices: number[] = [];
    for (let i = 0; i < arr.length; i++) {
      const it = optJSONObject(arr, i);
      if (it && optString(it, 'status') === 'pending' && optInt(it, 'createdAtMs', nowMs) >= cutoff) {
        pendingIndices.push(i);
      }
    }
    if (pendingIndices.length === 0) return [];

    let targetIdx: number;
    if (pendingIndices.length === 1) {
      targetIdx = pendingIndices[0];
    } else {
      const sameConv = pendingIndices.filter((idx) => {
        const rcid = optString(optJSONObject(arr, idx), 'conversationId');
        return conversationId.trim() && rcid === conversationId;
      });
      const pool = sameConv.length > 0 ? sameConv : pendingIndices;
      const words = new Set(clean.toLowerCase().split(/[^a-z0-9]+/).filter((w) => w.length >= 3));
      let bestIdx = pool[pool.length - 1];
      let bestHits = 0;
      for (const idx of pool) {
        const obj = optJSONObject(arr, idx)!;
        const hay = `${optString(obj, 'goal')} ${optString(obj, 'question')} ${JSON.stringify(optJSONArray(obj, 'missingItems') ?? [])}`.toLowerCase();
        let hits = 0;
        for (const w of words) {
          if (hay.includes(w)) hits++;
        }
        if (hits > bestHits) {
          bestHits = hits;
          bestIdx = idx;
        }
      }
      targetIdx = bestIdx;
    }

    const target = optJSONObject(arr, targetIdx);
    if (!target) return [];
    target.status = 'answered';
    target.answer = clean.slice(0, 1500);
    target.answeredAtMs = nowMs;
    const snapshot = JSON.parse(JSON.stringify(target)) as JSONObject;
    saveState(workspaceDir, state);
    return [snapshot];
  },

  recordLearnedAnswer(
    workspaceDir: string,
    memoryStore: MemoryStoreLike,
    requestId: string,
    takeaway: string,
    category = 'Learned',
    markResolved = true,
    nowMs: number = Date.now(),
  ): [boolean, string] {
    const cleanTakeaway = takeaway.trim();
    if (!cleanTakeaway) {
      return [false, "Provide `takeaway` describing what you learned from the user's answer or research."];
    }
    const state = loadState(workspaceDir);
    const arr = optJSONArray(state, 'requests') ?? [];
    let target: JSONObject | null = null;
    for (let i = arr.length - 1; i >= 0; i--) {
      const item = optJSONObject(arr, i);
      if (!item) continue;
      if (requestId.trim() && optString(item, 'id') === requestId) {
        target = item;
        break;
      }
      if (!requestId.trim() && (optString(item, 'status') === 'answered' || optString(item, 'status') === 'pending')) {
        target = item;
        break;
      }
    }
    let goalNote = '';
    if (target) {
      if (markResolved) target.status = 'resolved';
      target.learned = cleanTakeaway.slice(0, 800);
      target.resolvedAtMs = nowMs;
      saveState(workspaceDir, state);
      goalNote = optString(target, 'goal').trim();
    }

    const formattedMemory = goalNote ? `[${goalNote}] ${cleanTakeaway}` : cleanTakeaway;
    memoryStore.rememberMemory(category.trim() || 'Learned', formattedMemory);
    const stamp = new Date(nowMs).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
    memoryStore.appendDiary('LEARNED', `${goalNote ? `(${goalNote}) ` : ''}${cleanTakeaway} [${stamp}]`);

    let msg = 'Saved learned takeaway to long-term memory';
    if (target) msg += ` and marked request \`${optString(target, 'id')}\` as ${optString(target, 'status')}`;
    msg += `: "${cleanTakeaway.slice(0, 180)}". Now use what you learned to proceed and complete the goal!`;
    return [true, msg];
  },

  buildPendingRequestsContextBlock(workspaceDir: string): string {
    const answered = DependencyAndLearningHarness.getAnsweredUnresolvedRequests(workspaceDir);
    const pending = DependencyAndLearningHarness.getPendingRequests(workspaceDir);
    if (answered.length === 0 && pending.length === 0) return '';
    let out = '[Open Questions & Learned Prerequisites]\n';
    if (answered.length > 0) {
      out += 'User JUST answered your previous question(s) — learn from this and move forward to complete the goal:\n';
      for (const r of answered.slice(-3)) {
        const goal = optString(r, 'goal') || 'current project';
        out += `- [${optString(r, 'id')} | Goal: ${goal}] You asked: "${optString(r, 'question').slice(0, 140)}" -> User answered: "${optString(r, 'answer').slice(0, 260)}"`;
        const toInstall = optJSONArray(r, 'installAfterApproval');
        if (toInstall && toInstall.length > 0) {
          const pkgs = toInstall.map((x) => String(x ?? '').trim()).filter(Boolean);
          if (pkgs.length > 0) out += ` (ready to install if approved: ${pkgs.join(', ')})`;
        }
        out += `\n  Action: Call \`learn_from_answer(request_id="${optString(r, 'id')}", takeaway="...")\` to remember what you learned, install any approved tool via \`install_tool\`, and complete the goal!\n`;
      }
    }
    if (pending.length > 0) {
      out += 'Still awaiting user reply (do NOT re-ask these same questions yet; work on other unblocked steps or wait politely):\n';
      for (const r of pending.slice(-3)) {
        out += `- [${optString(r, 'id')} | ${optString(r, 'kind')}] ${optString(r, 'question').slice(0, 140)}\n`;
      }
    }
    return out.trimEnd();
  },

  analyzeDependencies(
    workspaceDir: string,
    args: JSONObject,
    shellStatus: JSONObject,
    browserRelayConnected: boolean,
    minecraftConnected: boolean,
    runCmd: (cmd: string[], timeoutSec: number) => [boolean, string],
  ): [boolean, string] {
    const goal = optString(args, 'goal', optString(args, 'project', '')).trim();
    const reqPackages = [
      ...parseStringOrArray(args, 'packages'),
      ...parseStringOrArray(args, 'tools'),
      ...parseStringOrArray(args, 'clis'),
    ];
    const reqPyMods = [
      ...parseStringOrArray(args, 'python_modules'),
      ...parseStringOrArray(args, 'pip'),
    ];
    const reqEnvVars = [
      ...parseStringOrArray(args, 'env_vars'),
      ...parseStringOrArray(args, 'api_keys'),
    ];
    const reqPerms = parseStringOrArray(args, 'permissions');
    const scanPath = optString(args, 'manifest', optString(args, 'path', '')).trim();

    const allClis = new Set<string>();
    const allPy = new Set<string>();
    for (const p of reqPackages) {
      if (p.startsWith('pip:')) allPy.add(p.slice(4).trim());
      else allClis.add(p.trim());
    }
    for (const p of reqPyMods) allPy.add(p);

    if (scanPath) {
      const f = path.isAbsolute(scanPath) ? scanPath : path.join(workspaceDir, scanPath);
      if (fs.existsSync(f) && fs.statSync(f).isFile()) {
        if (path.basename(f).toLowerCase() === 'package.json') {
          allClis.add('node');
          allClis.add('npm');
        } else {
          for (const ln of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
            const t = ln.split('#')[0].trim();
            if (t && !t.startsWith('-')) {
              const pkg = t.split(/[=<>!~[]/, 2)[0].trim();
              if (pkg) allPy.add(pkg);
            }
          }
        }
      }
    }

    const ready: string[] = [];
    const autoInstallPkg: string[] = [];
    const autoInstallPip: string[] = [];
    const needsApprovalLarge: string[] = [];
    const needsUserInput: string[] = [];

    if (allClis.size > 0) {
      const checkCmd = Array.from(allClis)
        .map((c) => {
          const safe = c.replace(/[^A-Za-z0-9_.+-]/g, '');
          return `if command -v '${safe}' >/dev/null 2>&1; then echo "OK:${safe}"; else echo "MISS:${safe}"; fi`;
        })
        .join('; ');
      const [, out] = runCmd(['sh', '-c', checkCmd], 15);
      const lines = out.split(/\r?\n/).map((l) => l.trim());
      for (const c of allClis) {
        const safe = c.replace(/[^A-Za-z0-9_.+-]/g, '');
        if (lines.includes(`OK:${safe}`)) {
          ready.push(`cli:${safe}`);
        } else {
          const archPkg = DependencyAndLearningHarness.resolveArchPackageName(safe);
          if (DependencyAndLearningHarness.isLargeDownload(safe) || DependencyAndLearningHarness.isLargeDownload(archPkg)) {
            needsApprovalLarge.push(`${safe} (package: ${archPkg} — large runtime download)`);
          } else {
            autoInstallPkg.push(archPkg);
          }
        }
      }
    }

    if (allPy.size > 0) {
      const pyList = Array.from(allPy).map((m) => `"${m.replace(/["']/g, '')}"`).join(',');
      const probeCode =
        `import importlib.util\n` +
        `for name in [${pyList}]:\n` +
        `    mod = name.replace("-", "_")\n` +
        `    found = importlib.util.find_spec(mod) is not None or importlib.util.find_spec(name.lower().replace("-", "_")) is not None\n` +
        `    print(("OK:" if found else "MISS:") + name)`;
      const [, out] = runCmd(['python3', '-B', '-c', probeCode], 20);
      const lines = out.split(/\r?\n/).map((l) => l.trim());
      for (const m of allPy) {
        if (lines.includes(`OK:${m}`)) {
          ready.push(`pip:${m}`);
        } else {
          const pipName = DependencyAndLearningHarness.resolvePipPackageName(m);
          if (DependencyAndLearningHarness.isLargeDownload(m) || DependencyAndLearningHarness.isLargeDownload(pipName)) {
            needsApprovalLarge.push(`${m} (pip package: ${pipName} — large download)`);
          } else {
            autoInstallPip.push(pipName);
          }
        }
      }
    }

    const envFile = path.join(workspaceDir, '.agents', 'env');
    const envFileText = fs.existsSync(envFile) ? fs.readFileSync(envFile, 'utf8') : '';
    for (const ev of reqEnvVars) {
      const clean = ev.trim();
      const inProc = !!process.env[clean]?.trim();
      const inFile = new RegExp(`^(?:export\\s+)?${escapeRegExp(clean)}=.+`, 'm').test(envFileText);
      if (inProc || inFile) ready.push(`env:${clean} (configured)`);
      else needsUserInput.push(`API key / env var \`${clean}\` is missing — ask the user with \`ask_user\``);
    }

    for (const perm of reqPerms) {
      switch (perm.trim().toLowerCase()) {
        case 'shizuku':
        case 'adb':
        case 'shell':
          if (optBoolean(shellStatus, 'ready')) ready.push('permission:shell (READY)');
          else needsUserInput.push('Host shell permission is not active — ask the user to authorize it');
          break;
        case 'browser':
        case 'browser_relay':
        case 'slideout':
          if (browserRelayConnected) ready.push('bridge:browser_relay (CONNECTED)');
          else needsUserInput.push('Browser Slideout extension is not connected — ask the user if browser access is needed');
          break;
        case 'minecraft':
        case 'mc':
          if (minecraftConnected) ready.push('bridge:minecraft (CONNECTED)');
          else needsUserInput.push('Minecraft suit bridge is not connected — ask the user to pair via `/atm pair <code>`');
          break;
        default:
          needsUserInput.push(`Permission/capability \`${perm}\` — confirm with the user via \`ask_user\``);
      }
    }

    let report = `=== Dependency & Prerequisite Check${goal ? `: ${goal}` : ''} ===\n`;
    if (ready.length > 0) report += `✓ Already ready: ${ready.join(', ')}\n`;
    if (autoInstallPkg.length > 0) {
      const uniq = Array.from(new Set(autoInstallPkg));
      report += `• Auto-installable CLI/system packages: ${uniq.join(', ')}\n  -> Call \`install_tool(name="${uniq[0]}", kind="pkg", source="${uniq.join(' ')}")\`\n`;
    }
    if (autoInstallPip.length > 0) {
      const uniq = Array.from(new Set(autoInstallPip));
      report += `• Auto-installable Python packages: ${uniq.join(', ')}\n  -> Call \`install_tool(name="${uniq[0]}", kind="pip", source="${uniq.join(' ')}")\`\n`;
    }
    if (needsApprovalLarge.length > 0) {
      report += `? Large downloads / runtimes (recommend asking user first via \`ask_user\`): ${needsApprovalLarge.join('; ')}\n`;
    }
    if (needsUserInput.length > 0) {
      report += `? Needs user input / permission / credentials (call \`ask_user\`): ${needsUserInput.join('; ')}\n`;
    }
    if (
      autoInstallPkg.length === 0 &&
      autoInstallPip.length === 0 &&
      needsApprovalLarge.length === 0 &&
      needsUserInput.length === 0
    ) {
      report += '✓ All checked prerequisites are satisfied! Proceed directly with your goal.';
    }
    return [true, report.trim()];
  },

  toolDefinitions(): JSONArray {
    const fn = (name: string, description: string, properties: JSONObject, required: string[] = []): JSONObject => ({
      type: 'function',
      function: { name, description, parameters: { type: 'object', properties, required } },
    });
    return [
      fn(
        'check_dependencies',
        'Analyze whether a project or goal has all required CLI tools, Python packages, API keys/env vars, or permissions before starting.',
        {
          goal: { type: 'string', description: 'Short name of the project or goal' },
          packages: { type: 'array', description: 'CLI tools or packages needed', items: { type: 'string' } },
          python_modules: { type: 'array', description: 'Python modules needed', items: { type: 'string' } },
          env_vars: { type: 'array', description: 'Required environment variables or API key names', items: { type: 'string' } },
          permissions: { type: 'array', description: "Host permissions/bridges: 'shell', 'browser', 'minecraft'", items: { type: 'string' } },
          manifest: { type: 'string', description: 'Optional path to requirements.txt or package.json to scan' },
        },
      ),
      fn(
        'ask_user',
        'Ask the user a clear question or request a missing prerequisite/tool/permission/API key/approval.',
        {
          question: { type: 'string', description: 'Clear, natural question(s) for the user' },
          goal: { type: 'string', description: 'The project or goal this question unblocks' },
          kind: { type: 'string', description: 'tool | package | api_key | permission | approval | clarification | preference | hardware' },
          why: { type: 'string', description: 'Brief explanation of why this is needed' },
          missing_items: { type: 'array', description: 'Optional list of missing items', items: { type: 'string' } },
          options: { type: 'array', description: 'Optional suggested choices', items: { type: 'string' } },
          install_after_approval: { type: 'array', description: 'Optional packages to install after approval', items: { type: 'string' } },
        },
        ['question'],
      ),
      fn(
        'learn_from_answer',
        "Record what you learned from the user's answer into persistent long-term memory (.agents/memory.md).",
        {
          takeaway: { type: 'string', description: 'Concise durable fact, preference, workflow, or decision' },
          request_id: { type: 'string', description: 'Optional request ID from open questions' },
          category: { type: 'string', description: "Optional memory category (default 'Learned')" },
        },
        ['takeaway'],
      ),
    ];
  },
};

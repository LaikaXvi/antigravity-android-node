#!/usr/bin/env python3
"""
atmosphere — Full Agentic Computing Shell for Linux (x86_64)  [v0.5.0]

100% schema-compatible with Atmosphere Android & Windows `.agents/` folders!
Copy or `/export-agents` / `/import-agents` your `.agents/` directory between
Android, Windows, and Arch Linux to keep the exact same:
  - system_prompt.txt, memory.md, diary.md, intentions.md, mind_state.json
  - learned_memory.json, conv_summaries/, checklist.json, logic_chain.json
  - skills/<name>/SKILL.md, rules/<name>.md, proposals/<name>.md
  - tools/<name>/tool.json, man/<name>.md, bin/, env

Features:
  - Doubles as a live bash shell AND a multi-step tool-calling AI assistant
  - Live Antigravity / Claude Code-style reasoning checklists (`✓ ◐ ○ ✗`)
  - Compact collapsed tool output accordions (no raw stdout spam; `/expand [n]`)
  - Full extensible agentic toolkit (23 tools) + guaranteed English prose summaries

Usage:
  atmosphere                  Interactive agentic shell (also aliased as `atm`)
  atmosphere "your prompt"    Single-shot agentic prompt
  atmosphere -c "command"     Run a direct shell command
"""

import json
import os
import re
import readline  # noqa: F401 - enables history & arrow keys
import shlex
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "atmosphere"
CONFIG_FILE = CONFIG_DIR / "shell.json"

def resolve_workspace_dir() -> Path:
    env_ws = os.environ.get("ATMOSPHERE_WORKSPACE") or os.environ.get("ATMOSPHERE_HOME")
    if env_ws:
        return Path(os.path.expanduser(env_ws)).resolve()
    cwd_agents = Path.cwd() / ".agents"
    if cwd_agents.is_dir():
        return Path.cwd().resolve()
    return (Path.home() / ".local/share/atmosphere").resolve()

WORKSPACE_DIR = resolve_workspace_dir()
AGENTS_DIR = WORKSPACE_DIR / ".agents"
SYSTEM_PROMPT_FILE = AGENTS_DIR / "system_prompt.txt"
MEMORY_FILE = AGENTS_DIR / "memory.md"
DIARY_FILE = AGENTS_DIR / "diary.md"
INTENTIONS_FILE = AGENTS_DIR / "intentions.md"
MIND_STATE_FILE = AGENTS_DIR / "mind_state.json"
LEARNED_MEMORY_FILE = AGENTS_DIR / "learned_memory.json"
CHECKLIST_FILE = AGENTS_DIR / "checklist.json"
LOGIC_CHAIN_FILE = AGENTS_DIR / "logic_chain.json"
ENV_FILE = AGENTS_DIR / "env"
SKILLS_DIR = AGENTS_DIR / "skills"
RULES_DIR = AGENTS_DIR / "rules"
PROPOSALS_DIR = AGENTS_DIR / "proposals"
TOOLS_DIR = AGENTS_DIR / "tools"
MAN_DIR = AGENTS_DIR / "man"
BIN_DIR = AGENTS_DIR / "bin"
SUMMARIES_DIR = AGENTS_DIR / "conv_summaries"
HISTORY_FILE = WORKSPACE_DIR / "shell_history"

DEFAULT_URL = os.environ.get("ATMOSPHERE_API_URL", "http://127.0.0.1:8767/v1").rstrip("/")
DEFAULT_KEY = os.environ.get("ATMOSPHERE_API_KEY", os.environ.get("AGY_API_KEY", ""))
DEFAULT_MODEL = os.environ.get("ATMOSPHERE_MODEL", "local")

# ANSI palette
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
RED = "\033[31m"

DEFAULT_SYSTEM_PROMPT = (
    "You are Atmosphere, a continuous autonomous agentic computing companion living inside this machine.\n"
    "Your portable state lives in `.agents/` (system_prompt.txt, memory.md, diary.md, intentions.md, "
    "mind_state.json, learned_memory.json, skills/, rules/, tools/, man/, bin/, conv_summaries/).\n"
    "Work methodically, use tools directly instead of guessing, track multi-step work with `update_checklist`, "
    "and ALWAYS end with a clear, concise plain-English prose answer (never dump raw command logs)."
)

DEFAULT_MIND_STATE = {
    "enabled": True,
    "phase": "IDLE",
    "boredom": 0.0,
    "energy": 1.0,
    "mood": "ready",
    "currentFocus": "",
    "curiosityQueue": [],
    "lastUserActivityMs": 0,
    "lastPulseMs": 0,
    "lastReflectionUserMs": 0,
    "pulseCount": 0,
    "consecutivePulsesSinceSleep": 0,
    "lastExperiment": "",
    "lastActiveModel": "",
    "lastConversationId": "linux_cli",
    "sleepStartedAtMs": 0,
    "sleepUntilMs": 0,
    "sleepReason": "",
    "lastWakeMs": 0,
    "lastSleepDurationMin": 0,
    "sleepCount": 0,
    "quietHoursEnabled": False,
    "sleepStartHour": 23,
    "sleepEndHour": 7,
    "outreachEnabled": True,
    "lastOutreachMs": 0,
    "outreachCount": 0,
    "unansweredOutreachCount": 0,
    "lastOutreachText": "",
    "nextWakeAtMs": 0,
    "nextWakeReason": "",
    "sleepStartEnergy": -1.0,
    "lastReplyText": "",
    "lastReplyMs": 0,
    "warmth": 1.0,
    "wakingUpUntilMs": 0,
    "lastInnerWeight": "",
    "connectionDepth": 0.5,
    "lastEnergyUpdateMs": 0,
    "previousUserActivityMs": 0,
}

KNOWN_CMDS = {
    "ls", "ll", "la", "cd", "pwd", "cat", "head", "tail", "less", "more", "grep", "rg",
    "find", "fd", "echo", "printf", "env", "export", "which", "whereis", "whoami", "id",
    "uname", "uptime", "free", "df", "du", "ps", "top", "htop", "btop", "kill", "pkill",
    "mkdir", "rmdir", "rm", "cp", "mv", "ln", "touch", "chmod", "chown", "stat", "file",
    "tar", "unzip", "zip", "xz", "gzip", "zstd", "curl", "wget", "ping", "ip", "ss",
    "git", "gh", "python", "python3", "pip", "pip3", "node", "npm", "cargo", "go", "gcc",
    "g++", "clang", "cmake", "ninja", "make", "makepkg", "pacman", "yay", "paru", "sudo",
    "systemctl", "journalctl", "docker", "podman", "lsblk", "mount", "umount", "dmesg",
    "nvidia-smi", "clinfo", "lscpu", "lspci", "lsusb", "neofetch", "fastfetch", "clear",
    "atmosphere-engine", "atmosphere-py3", "atmosphere-pty", "vim", "nvim", "nano", "awk", "sed",
}

def _fn(name: str, desc: str, props: dict | None = None, req: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {},
                "required": req or [],
            },
        },
    }

TOOLS_SCHEMA = [
    _fn("update_checklist", "Show/update a live multi-step reasoning checklist with completion checkmarks.", {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "failed", "skipped"]},
                },
                "required": ["title", "status"],
            },
        }
    }, ["steps"]),
    _fn("logic_chain", "Decompose multi-step reasoning into an ordered chain ({id, thought, action, status}).", {
        "goal": {"type": "string"},
        "chain": {"type": "array", "items": {"type": "object"}},
        "complete_id": {"type": "string"},
    }),
    _fn("run_shell", "Execute a bash command in the current working directory (.agents/env & .agents/bin auto-loaded).", {
        "command": {"type": "string"},
        "timeout": {"type": "integer"},
    }, ["command"]),
    _fn("read_file", "Read a UTF-8 file from anywhere on the filesystem.", {"path": {"type": "string"}}, ["path"]),
    _fn("write_file", "Create or overwrite a UTF-8 file anywhere on the filesystem.", {
        "path": {"type": "string"}, "content": {"type": "string"}
    }, ["path", "content"]),
    _fn("edit_file", "Replace an exact target string inside a UTF-8 file.", {
        "path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}
    }, ["path", "target", "replacement"]),
    _fn("list_dir", "List files and directories inside a path.", {"path": {"type": "string"}}),
    _fn("search_files", "Search files by name or content substring.", {
        "path": {"type": "string"}, "query": {"type": "string"}, "content": {"type": "boolean"}
    }, ["query"]),
    _fn("fetch_url", "Fetch plain text/JSON from an HTTP/HTTPS URL.", {"url": {"type": "string"}}, ["url"]),
    _fn("get_time", "Get current local date, time, and Unix timestamp."),
    _fn("remember_memory", "Persist a durable cross-session fact into .agents/memory.md.", {
        "category": {"type": "string"}, "content": {"type": "string"}
    }, ["content"]),
    _fn("recall_memory", "Search .agents/memory.md and .agents/diary.md.", {"query": {"type": "string"}}),
    _fn("append_diary", "Append a timestamped reflection/log entry to .agents/diary.md.", {
        "note": {"type": "string"}, "phase": {"type": "string"}
    }, ["note"]),
    _fn("update_intentions", "Write or update ongoing goals in .agents/intentions.md.", {
        "intentions": {"type": "string"}
    }, ["intentions"]),
    _fn("get_mind_state", "Read .agents/mind_state.json (energy, mood, phase, focus, sleep, warmth)."),
    _fn("set_system_prompt", "Update the portable persona/system prompt in .agents/system_prompt.txt.", {
        "prompt": {"type": "string"}
    }, ["prompt"]),
    _fn("set_next_wakeup", "Schedule next wakeup delay in .agents/mind_state.json.", {
        "seconds": {"type": "integer"}, "minutes": {"type": "integer"}, "reason": {"type": "string"}
    }),
    _fn("go_to_sleep", "Enter sleep state in .agents/mind_state.json.", {
        "minutes": {"type": "integer"}, "reason": {"type": "string"}
    }),
    _fn("send_followup", "Display an intermediate English prose update while continuing tool execution.", {
        "message": {"type": "string"}
    }, ["message"]),
    _fn("read_skill", "Read an installed skill (.agents/skills/<name>/SKILL.md).", {"name": {"type": "string"}}, ["name"]),
    _fn("write_skill", "Create/update a reusable skill (.agents/skills/<name>/SKILL.md).", {
        "name": {"type": "string"}, "description": {"type": "string"}, "instructions": {"type": "string"}
    }, ["name", "description", "instructions"]),
    _fn("read_rule", "Read an always-on rule (.agents/rules/<name>.md).", {"name": {"type": "string"}}, ["name"]),
    _fn("write_rule", "Create/update an always-on rule (.agents/rules/<name>.md).", {
        "name": {"type": "string"}, "content": {"type": "string"}
    }, ["name", "content"]),
    _fn("read_man", "Read a man page from .agents/man/<name>.md (or fallback to --help).", {"name": {"type": "string"}}, ["name"]),
    _fn("install_tool", "Register an extensible tool in .agents/tools/<name>/tool.json (+ .agents/bin/ & .agents/man/).", {
        "name": {"type": "string"}, "kind": {"type": "string"}, "source": {"type": "string"},
        "code": {"type": "string"}, "description": {"type": "string"}, "usage": {"type": "string"}
    }, ["name"]),
    _fn("run_tool", "Run a tool registered in .agents/tools/<name>/tool.json.", {
        "name": {"type": "string"}, "args": {"type": "string"}
    }, ["name"]),
    _fn("propose_learning", "Save a learning proposal in .agents/proposals/ for review.", {
        "title": {"type": "string"}, "kind": {"type": "string"},
        "rationale": {"type": "string"}, "content": {"type": "string"}
    }, ["title", "kind", "rationale", "content"]),
]

LAST_TOOL_OUTPUTS: list[tuple[str, str]] = []
LAST_CHECKLIST: list[dict] = []


def ensure_agents_dir():
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    for d in (AGENTS_DIR, SKILLS_DIR, RULES_DIR, PROPOSALS_DIR, TOOLS_DIR, MAN_DIR, BIN_DIR, SUMMARIES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if not SYSTEM_PROMPT_FILE.exists():
        SYSTEM_PROMPT_FILE.write_text(DEFAULT_SYSTEM_PROMPT + "\n", "utf-8")
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text("# Atmosphere Long-Term Memory\n", "utf-8")
    if not DIARY_FILE.exists():
        DIARY_FILE.write_text("# Atmosphere Diary\n", "utf-8")
    if not INTENTIONS_FILE.exists():
        INTENTIONS_FILE.write_text("# Atmosphere Intentions\n", "utf-8")
    if not MIND_STATE_FILE.exists():
        MIND_STATE_FILE.write_text(json.dumps(DEFAULT_MIND_STATE, indent=2) + "\n", "utf-8")
    if not LEARNED_MEMORY_FILE.exists():
        LEARNED_MEMORY_FILE.write_text("[]\n", "utf-8")
    if not CHECKLIST_FILE.exists():
        CHECKLIST_FILE.write_text("[]\n", "utf-8")
    if not LOGIC_CHAIN_FILE.exists():
        LOGIC_CHAIN_FILE.write_text('{"goal":"","chain":[]}\n', "utf-8")
    if not ENV_FILE.exists():
        ENV_FILE.write_text(f'export PATH="{BIN_DIR}:$PATH"\n', "utf-8")


def load_mind_state() -> dict:
    st = dict(DEFAULT_MIND_STATE)
    if MIND_STATE_FILE.is_file():
        try:
            loaded = json.loads(MIND_STATE_FILE.read_text("utf-8"))
            if isinstance(loaded, dict):
                st.update(loaded)
        except Exception:
            pass
    return st


def save_mind_state(st: dict):
    MIND_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    MIND_STATE_FILE.write_text(json.dumps(st, indent=2) + "\n", "utf-8")


def load_config() -> dict:
    cfg = {
        "api_url": DEFAULT_URL,
        "api_key": DEFAULT_KEY,
        "model": DEFAULT_MODEL,
        "auto_exec": True,
        "verbose": False,
        "max_steps": 24,
    }
    if CONFIG_FILE.is_file():
        try:
            data = json.loads(CONFIG_FILE.read_text("utf-8"))
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if v is not None})
        except Exception:
            pass
    return cfg


def save_config(cfg: dict):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2) + "\n", "utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except Exception:
        pass


def parse_skill_frontmatter(md: str) -> tuple[str, str]:
    name, desc = "", ""
    if md.startswith("---"):
        end = md.find("---", 3)
        if end > 3:
            fm = md[3:end]
            for ln in fm.splitlines():
                if ln.startswith("name:"):
                    name = ln.split(":", 1)[1].strip()
                elif ln.startswith("description:"):
                    desc = ln.split(":", 1)[1].strip().strip(">-").strip()
    return name, desc


def build_system_message() -> dict:
    persona = SYSTEM_PROMPT_FILE.read_text("utf-8", errors="replace").strip() if SYSTEM_PROMPT_FILE.is_file() else DEFAULT_SYSTEM_PROMPT
    st = load_mind_state()
    parts = [persona]
    parts.append(f"\n[Portable Environment]\nWorkspace: {WORKSPACE_DIR}\n.agents dir: {AGENTS_DIR}\nCWD: {os.getcwd()}\nOS: {os.uname().sysname} {os.uname().machine}")
    parts.append(f"MindState: phase={st.get('phase')} mood={st.get('mood')} energy={st.get('energy')} warmth={st.get('warmth')}")

    # Always-on rules (.agents/rules/*.md)
    if RULES_DIR.is_dir():
        rule_texts = []
        for rf in sorted(RULES_DIR.glob("*.md"))[:12]:
            txt = rf.read_text("utf-8", errors="replace").strip()
            if txt:
                rule_texts.append(f"### Rule: {rf.stem}\n{txt[:1200]}")
        if rule_texts:
            parts.append("\n[Active Rules (.agents/rules/)]\n" + "\n\n".join(rule_texts))

    # Installed skills inventory (.agents/skills/*/SKILL.md)
    if SKILLS_DIR.is_dir():
        skill_lines = []
        for sf in sorted(SKILLS_DIR.glob("*/SKILL.md"))[:25]:
            nm, ds = parse_skill_frontmatter(sf.read_text("utf-8", errors="replace"))
            skill_lines.append(f"- {nm or sf.parent.name}: {ds or '(no description)'}")
        if skill_lines:
            parts.append("\n[Installed Skills (call read_skill)]\n" + "\n".join(skill_lines))

    # Registered extensible tools (.agents/tools/*/tool.json)
    if TOOLS_DIR.is_dir():
        tool_lines = []
        for tf in sorted(TOOLS_DIR.glob("*/tool.json"))[:25]:
            try:
                td = json.loads(tf.read_text("utf-8"))
                tool_lines.append(f"- {td.get('name', tf.parent.name)}: {td.get('description', '')}")
            except Exception:
                pass
        if tool_lines:
            parts.append("\n[Registered Extensible Tools (call run_tool)]\n" + "\n".join(tool_lines))

    # Memory & Intentions
    if MEMORY_FILE.is_file():
        mem = MEMORY_FILE.read_text("utf-8", errors="replace").strip()
        if mem and mem != "# Atmosphere Long-Term Memory":
            parts.append(f"\n[Long-Term Memory (.agents/memory.md)]\n{mem[-3000:]}")
    if INTENTIONS_FILE.is_file():
        intent = INTENTIONS_FILE.read_text("utf-8", errors="replace").strip()
        if intent and intent != "# Atmosphere Intentions":
            parts.append(f"\n[Ongoing Intentions (.agents/intentions.md)]\n{intent[:1500]}")

    parts.append(
        "\n[Response Style]\n"
        "- For multi-step work, call `update_checklist` first and update step statuses as you go.\n"
        "- Never dump raw command output in your final reply—always respond in crisp, natural English prose grounded in actual tool output.\n"
        "- If your endpoint does not emit native tool calls, write JSON inside `<tool_call>{...}</tool_call>`."
    )
    return {"role": "system", "content": "\n".join(parts)}


def looks_like_shell(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    if s.startswith("!") or s.startswith("./") or s.startswith("/") or s.startswith("~/"):
        return True
    if any(op in s for op in (" | ", " && ", " || ", " > ", " >> ", " 2>&1")):
        return True
    first = s.split()[0]
    if "=" in first and first.split("=")[0].isidentifier():
        return True
    return first in KNOWN_CMDS


def run_shell_cmd(cmd: str, timeout: int = 60, stream: bool = False):
    clean = cmd.lstrip("!").strip()
    if not clean:
        return 0, "", ""
    parts = clean.split(None, 1)
    if parts[0] == "cd" and not any(op in clean for op in ("&&", "||", ";", "|")):
        target = parts[1].strip() if len(parts) > 1 else str(Path.home())
        try:
            expanded = os.path.expanduser(os.path.expandvars(shlex.split(target)[0] if target else str(Path.home())))
            os.chdir(expanded)
            return 0, "", ""
        except Exception as e:
            msg = f"cd: {e}\n"
            if stream:
                sys.stderr.write(msg)
            return 1, "", msg
    env = os.environ.copy()
    env["ATMOSPHERE_WORKSPACE"] = str(WORKSPACE_DIR)
    env["ATMOSPHERE_AGENTS_DIR"] = str(AGENTS_DIR)
    env["PATH"] = f"{BIN_DIR}:{env.get('PATH', '')}"
    wrapped = f'[ -f "{ENV_FILE}" ] && . "{ENV_FILE}"; {clean}'
    if stream:
        proc = subprocess.run(["/bin/bash", "-c", wrapped], env=env)
        return proc.returncode, "", ""
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", wrapped],
            capture_output=True,
            text=True,
            env=env,
            timeout=max(1, min(300, int(timeout))),
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"Timed out after {timeout}s\n"
    except Exception as e:
        return 1, "", f"{e}\n"


def format_markdown_ansi(text: str) -> str:
    out_lines = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            out_lines.append(f"{DIM}{line}{RESET}")
            continue
        if in_code:
            out_lines.append(f"{DIM}{line}{RESET}")
            continue
        if line.startswith("#"):
            out_lines.append(f"{BOLD}{CYAN}{line.lstrip('#').strip()}{RESET}")
            continue
        line = re.sub(r"\*\*(.+?)\*\*", rf"{BOLD}\1{RESET}", line)
        line = re.sub(r"`([^`]+)`", rf"{CYAN}\1{RESET}", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def render_checklist(steps: list[dict]):
    if not steps:
        return
    print(f"\n{BOLD}● Plan{RESET}")
    icons = {
        "done": f"{GREEN}✓{RESET}",
        "in_progress": f"{CYAN}◐{RESET}",
        "pending": f"{DIM}○{RESET}",
        "failed": f"{RED}✗{RESET}",
        "skipped": f"{DIM}–{RESET}",
    }
    for s in steps:
        title = str(s.get("title", "")).strip()
        status = str(s.get("status", "pending")).strip().lower()
        icon = icons.get(status, icons["pending"])
        if status == "done":
            print(f"  {icon} {DIM}{title}{RESET}")
        elif status == "in_progress":
            print(f"  {icon} {BOLD}{title}{RESET}")
        else:
            print(f"  {icon} {title}")


def _short(s: str, n: int = 68) -> str:
    one = " ".join(s.strip().split())
    return one if len(one) <= n else one[: n - 1] + "…"


def _accordion(label: str, raw_output: str, ok: bool, verbose: bool):
    LAST_TOOL_OUTPUTS.append((label, raw_output))
    if len(LAST_TOOL_OUTPUTS) > 40:
        LAST_TOOL_OUTPUTS.pop(0)
    idx = len(LAST_TOOL_OUTPUTS)
    lines = raw_output.splitlines()
    n = len(lines)
    icon = f"{CYAN}▸{RESET}" if ok else f"{RED}▸{RESET}"
    print(f"  {icon} {DIM}{label}{RESET} {DIM}({n} line{'s' if n != 1 else ''} · #{idx}){RESET}")
    if verbose and raw_output.strip():
        for ln in lines[:120]:
            print(f"    {DIM}{ln}{RESET}")
        if n > 120:
            print(f"    {DIM}… ({n - 120} more — /expand {idx}){RESET}")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", s.strip().lower()).strip("-") or "item"


def exec_tool(name: str, args: dict, cfg: dict) -> str:
    global LAST_CHECKLIST
    auto_exec = bool(cfg.get("auto_exec", True))
    verbose = bool(cfg.get("verbose", False))

    if name == "update_checklist":
        steps = args.get("steps") or []
        if isinstance(steps, list):
            LAST_CHECKLIST = [
                {"title": str(s.get("title", "")).strip(), "status": str(s.get("status", "pending")).strip().lower()}
                for s in steps if isinstance(s, dict) and str(s.get("title", "")).strip()
            ]
            CHECKLIST_FILE.write_text(json.dumps(LAST_CHECKLIST, indent=2) + "\n", "utf-8")
            render_checklist(LAST_CHECKLIST)
            return f"checklist updated ({len(LAST_CHECKLIST)} step(s))"
        return "error: steps must be a list"

    if name == "logic_chain":
        state = {"goal": "", "chain": []}
        if LOGIC_CHAIN_FILE.is_file():
            try:
                state = json.loads(LOGIC_CHAIN_FILE.read_text("utf-8"))
            except Exception:
                pass
        if args.get("goal"):
            state["goal"] = str(args["goal"])
        if isinstance(args.get("chain"), list):
            state["chain"] = args["chain"]
        cid = str(args.get("complete_id") or "").strip()
        if cid:
            for item in state.get("chain", []):
                if str(item.get("id")) == cid:
                    item["status"] = "done"
        LOGIC_CHAIN_FILE.write_text(json.dumps(state, indent=2) + "\n", "utf-8")
        lines = [f"Goal: {state.get('goal', '')}"]
        for it in state.get("chain", []):
            st = it.get("status", "pending")
            mark = "[x]" if st == "done" else ("[>]" if st == "in_progress" else "[ ]")
            lines.append(f"  {mark} {it.get('id', '?')}: {it.get('thought', '')} -> {it.get('action', '')}")
        out = "\n".join(lines)
        _accordion("Updated logic chain", out, ok=True, verbose=False)
        return out

    if name in ("run_shell", "run_command"):
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return "error: empty command"
        if not auto_exec:
            ans = input(f"{YELLOW}[run_shell]{RESET} {cmd}\nExecute? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        code, out, err = run_shell_cmd(cmd, int(args.get("timeout", 60)), stream=False)
        combined = out + (("\n" if out and not out.endswith("\n") else "") + f"stderr:\n{err}" if err else "")
        _accordion(f"Ran `{_short(cmd, 60)}` [exit {code}]", combined or "(no output)", ok=(code == 0), verbose=verbose)
        res = f"exit={code}\n"
        if out:
            res += out[:12000] + ("" if out.endswith("\n") else "\n")
        if err:
            res += f"stderr:\n{err[:6000]}"
        return res.strip()

    if name == "read_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        try:
            txt = p.read_text("utf-8", errors="replace")
            _accordion(f"Read {p}", txt, ok=True, verbose=verbose)
            return txt[:24000] + ("\n…[truncated]" if len(txt) > 24000 else "")
        except Exception as e:
            _accordion(f"Read {p} [failed]", str(e), ok=False, verbose=verbose)
            return f"error: {e}"

    if name == "write_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        content = str(args.get("content", ""))
        if not auto_exec:
            ans = input(f"{YELLOW}[write_file]{RESET} {p} ({len(content)} bytes)\nWrite? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, "utf-8")
            _accordion(f"Wrote {p} ({len(content)} B)", content, ok=True, verbose=verbose)
            return f"wrote {len(content)} bytes to {p}"
        except Exception as e:
            _accordion(f"Wrote {p} [failed]", str(e), ok=False, verbose=verbose)
            return f"error: {e}"

    if name == "edit_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        target = str(args.get("target", ""))
        repl = str(args.get("replacement", ""))
        try:
            src = p.read_text("utf-8")
            if target not in src:
                _accordion(f"Edit {p} [not found]", "target string not found", ok=False, verbose=False)
                return "error: target string not found in file"
            p.write_text(src.replace(target, repl, 1), "utf-8")
            _accordion(f"Edited {p}", f"- {target[:200]}\n+ {repl[:200]}", ok=True, verbose=verbose)
            return f"edited {p}"
        except Exception as e:
            _accordion(f"Edit {p} [failed]", str(e), ok=False, verbose=False)
            return f"error: {e}"

    if name == "list_dir":
        p = Path(os.path.expanduser(str(args.get("path") or os.getcwd())))
        try:
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            out = "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries[:200]) or "(empty)"
            _accordion(f"Listed {p}", out, ok=True, verbose=verbose)
            return out
        except Exception as e:
            _accordion(f"Listed {p} [failed]", str(e), ok=False, verbose=verbose)
            return f"error: {e}"

    if name == "search_files":
        root = Path(os.path.expanduser(str(args.get("path") or os.getcwd())))
        query = str(args.get("query", "")).lower()
        search_content = bool(args.get("content", False))
        hits = []
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", "__pycache__")]
                for fn in filenames:
                    full = Path(dirpath) / fn
                    if not search_content and query in fn.lower():
                        hits.append(str(full))
                    elif search_content:
                        try:
                            if query in full.read_text("utf-8", errors="ignore").lower():
                                hits.append(str(full))
                        except Exception:
                            pass
                    if len(hits) >= 80:
                        break
                if len(hits) >= 80:
                    break
            out = "\n".join(hits) or "(no matches)"
            _accordion(f"Searched `{query}` in {root}", out, ok=True, verbose=verbose)
            return out
        except Exception as e:
            return f"error: {e}"

    if name == "fetch_url":
        url = str(args.get("url", "")).strip()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Atmosphere/0.5"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            clean = re.sub(r"(?is)<(script|style).*?>.*?</\1>", "", raw)
            clean = re.sub(r"<[^>]+>", " ", clean)
            clean = re.sub(r"\s+", " ", clean).strip()[:16000]
            _accordion(f"Fetched {_short(url, 56)}", clean, ok=True, verbose=verbose)
            return clean
        except Exception as e:
            _accordion(f"Fetch {url} [failed]", str(e), ok=False, verbose=False)
            return f"error: {e}"

    if name == "get_time":
        now = datetime.now().astimezone()
        return f"{now.strftime('%Y-%m-%d %H:%M:%S %Z')} (epoch={int(time.time())})"

    if name == "remember_memory":
        cat = str(args.get("category", "General")).strip()
        content = str(args.get("content", "")).strip()
        if not content:
            return "error: empty memory"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        with MEMORY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"- [{ts}] [{cat}] {content}\n")
        _accordion(f"Remembered [{cat}]", content, ok=True, verbose=False)
        return f"saved to {MEMORY_FILE}"

    if name == "recall_memory":
        q = str(args.get("query", "")).strip().lower()
        chunks = []
        for mf in (MEMORY_FILE, DIARY_FILE):
            if mf.is_file():
                for ln in mf.read_text("utf-8", errors="replace").splitlines():
                    if not q or q in ln.lower():
                        chunks.append(f"{mf.name}: {ln}")
        out = "\n".join(chunks[-80:]) or "(no matching memories)"
        _accordion(f"Recalled `{q or 'all'}`", out, ok=True, verbose=verbose)
        return out

    if name == "append_diary":
        note = str(args.get("note", "")).strip()
        phase = str(args.get("phase", "NOTE")).strip().upper()
        if not note:
            return "error: empty note"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        with DIARY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"\n### [{ts}] {phase}\n{note}\n")
        _accordion(f"Diary [{phase}]", note, ok=True, verbose=False)
        return f"appended to {DIARY_FILE}"

    if name == "update_intentions":
        text = str(args.get("intentions", ""))
        INTENTIONS_FILE.write_text(text + ("\n" if not text.endswith("\n") else ""), "utf-8")
        _accordion("Updated intentions.md", text, ok=True, verbose=False)
        return f"updated {INTENTIONS_FILE}"

    if name == "get_mind_state":
        return json.dumps(load_mind_state(), indent=2)

    if name == "set_system_prompt":
        p = str(args.get("prompt", "")).strip()
        SYSTEM_PROMPT_FILE.write_text(p + "\n", "utf-8")
        _accordion("Updated system_prompt.txt", p, ok=True, verbose=False)
        return f"updated {SYSTEM_PROMPT_FILE}"

    if name == "set_next_wakeup":
        st = load_mind_state()
        secs = int(args["seconds"]) if "seconds" in args else int(args.get("minutes", 0)) * 60
        st["nextWakeAtMs"] = int(time.time() * 1000) + max(0, secs) * 1000
        st["nextWakeReason"] = str(args.get("reason", ""))
        save_mind_state(st)
        return f"scheduled next wakeup in {secs}s"

    if name == "go_to_sleep":
        st = load_mind_state()
        mins = max(1, int(args.get("minutes", 30)))
        now_ms = int(time.time() * 1000)
        st["phase"] = "SLEEPING"
        st["sleepStartedAtMs"] = now_ms
        st["sleepUntilMs"] = now_ms + mins * 60_000
        st["sleepReason"] = str(args.get("reason", "Resting"))
        st["sleepCount"] = int(st.get("sleepCount", 0)) + 1
        save_mind_state(st)
        return f"sleeping for {mins}m ({st['sleepReason']})"

    if name in ("send_followup", "send_message_to_user"):
        msg = str(args.get("message", "")).strip()
        if msg:
            print(f"\n{format_markdown_ansi(msg)}")
        return "sent follow-up message"

    if name == "read_skill":
        slug = _slug(str(args.get("name", "")))
        sf = SKILLS_DIR / slug / "SKILL.md"
        if not sf.is_file():
            return f"error: skill '{slug}' not found in {SKILLS_DIR}"
        txt = sf.read_text("utf-8", errors="replace")
        _accordion(f"Read skill `{slug}`", txt, ok=True, verbose=False)
        return txt

    if name == "write_skill":
        slug = _slug(str(args.get("name", "")))
        desc = str(args.get("description", "")).strip()
        instr = str(args.get("instructions", "")).strip()
        sdir = SKILLS_DIR / slug
        sdir.mkdir(parents=True, exist_ok=True)
        body = f"---\nname: {slug}\ndescription: {desc}\n---\n\n{instr}\n"
        (sdir / "SKILL.md").write_text(body, "utf-8")
        _accordion(f"Wrote skill `{slug}`", body, ok=True, verbose=False)
        return f"saved skill {sdir / 'SKILL.md'}"

    if name == "read_rule":
        slug = _slug(str(args.get("name", "")))
        rf = RULES_DIR / f"{slug}.md"
        if not rf.is_file():
            return f"error: rule '{slug}' not found"
        return rf.read_text("utf-8", errors="replace")

    if name == "write_rule":
        slug = _slug(str(args.get("name", "")))
        rf = RULES_DIR / f"{slug}.md"
        rf.write_text(str(args.get("content", "")).strip() + "\n", "utf-8")
        _accordion(f"Wrote rule `{slug}`", str(args.get("content", "")), ok=True, verbose=False)
        return f"saved rule {rf}"

    if name == "read_man":
        nm = _slug(str(args.get("name", "")))
        mf = MAN_DIR / f"{nm}.md"
        if mf.is_file():
            return mf.read_text("utf-8", errors="replace")
        code, out, err = run_shell_cmd(f"{shlex.quote(nm)} --help", timeout=10)
        txt = (out or err or f"no man page found for {nm}").strip()
        _accordion(f"Man `{nm}`", txt, ok=(code == 0), verbose=verbose)
        return txt[:8000]

    if name == "install_tool":
        nm = _slug(str(args.get("name", "")))
        kind = str(args.get("kind", "script")).strip().lower()
        source = str(args.get("source", "")).strip()
        code_body = str(args.get("code", "")).strip()
        desc = str(args.get("description", "")).strip()
        usage = str(args.get("usage", "")).strip()
        tdir = TOOLS_DIR / nm
        tdir.mkdir(parents=True, exist_ok=True)
        entry_bin = BIN_DIR / nm
        if kind == "script" and code_body:
            entry_bin.write_text(code_body + ("\n" if not code_body.endswith("\n") else ""), "utf-8")
            os.chmod(entry_bin, os.stat(entry_bin).st_mode | stat.S_IEXEC)
        meta = {
            "name": nm,
            "kind": kind,
            "source": source or str(entry_bin),
            "description": desc,
            "usage": usage,
            "installedAtMs": int(time.time() * 1000),
        }
        (tdir / "tool.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        if desc or usage:
            (MAN_DIR / f"{nm}.md").write_text(f"# {nm}\n\n{desc}\n\n## Usage\n```\n{usage}\n```\n", "utf-8")
        _accordion(f"Registered tool `{nm}` ({kind})", json.dumps(meta, indent=2), ok=True, verbose=False)
        return f"registered tool '{nm}' in {tdir / 'tool.json'}"

    if name == "run_tool":
        nm = _slug(str(args.get("name", "")))
        targs = str(args.get("args", "")).strip()
        tj = TOOLS_DIR / nm / "tool.json"
        if not tj.is_file():
            return f"error: tool '{nm}' not registered"
        meta = json.loads(tj.read_text("utf-8"))
        cmd = f"{meta.get('source', nm)} {targs}".strip()
        code, out, err = run_shell_cmd(cmd, timeout=60)
        combined = out + (f"\nstderr:\n{err}" if err else "")
        _accordion(f"Ran tool `{nm}` [exit {code}]", combined or "(no output)", ok=(code == 0), verbose=verbose)
        return f"exit={code}\n{combined[:12000]}".strip()

    if name == "propose_learning":
        title = str(args.get("title", "proposal")).strip()
        slug = _slug(title)
        pf = PROPOSALS_DIR / f"{slug}.md"
        body = (
            f"# {title}\n"
            f"- Kind: {args.get('kind', 'skill')}\n"
            f"- Rationale: {args.get('rationale', '')}\n\n"
            f"{args.get('content', '')}\n"
        )
        pf.write_text(body, "utf-8")
        _accordion(f"Proposed learning `{slug}`", body, ok=True, verbose=False)
        return f"saved proposal to {pf}"

    return f"error: unknown tool {name}"


def parse_xml_tool_calls(text: str):
    calls = []
    pos = 0
    while True:
        s = text.find("<tool_call>", pos)
        if s < 0:
            break
        e = text.find("</tool_call>", s + 11)
        if e < 0:
            break
        raw = text[s + 11:e].strip()
        pos = e + 12
        try:
            obj = json.loads(raw)
            name = str(obj.get("name", "")).strip()
            args = obj.get("arguments") or obj.get("args") or {}
            if name and isinstance(args, dict):
                calls.append((name, args))
        except Exception:
            pass
    return calls


def call_llm(cfg: dict, messages: list, use_tools: bool = True):
    url = cfg["api_url"].rstrip("/") + "/chat/completions"
    payload = {"model": cfg["model"], "messages": messages, "stream": False}
    if use_tools:
        payload["tools"] = TOOLS_SCHEMA
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_health(cfg: dict) -> str:
    base = cfg["api_url"].rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    if "abliteration.ai" in base or "openai.com" in base:
        return f"remote ({base})"
    try:
        with urllib.request.urlopen(root + "/health", timeout=2.5) as resp:
            return f"online (HTTP {resp.status}) at {root}"
    except Exception as e:
        return f"unreachable at {root} ({e})"


def handle_agent_prompt(cfg: dict, history: list, prompt: str):
    st = load_mind_state()
    st["previousUserActivityMs"] = st.get("lastUserActivityMs", 0)
    st["lastUserActivityMs"] = int(time.time() * 1000)
    st["phase"] = "THINKING"
    save_mind_state(st)

    history.append({"role": "user", "content": prompt})
    steps = max(1, int(cfg.get("max_steps", 24)))
    tool_used = False

    try:
        for step in range(steps):
            try:
                resp = call_llm(cfg, history, use_tools=True)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:400]
                print(f"{RED}[LLM HTTP {e.code}]{RESET} {body}")
                history.pop()
                return
            except Exception as e:
                print(f"{RED}[LLM error]{RESET} {e}")
                print("Hint: start `atmosphere-engine` or set `/url <endpoint>` and `/key <token>`.")
                history.pop()
                return

            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            content = msg.get("content") or ""
            native_calls = msg.get("tool_calls") or []

            parsed_calls = []
            for tc in native_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args = {}
                if name:
                    parsed_calls.append((tc.get("id", f"call_{step}"), name, args))

            if not parsed_calls and "<tool_call>" in content:
                for idx, (name, args) in enumerate(parse_xml_tool_calls(content)):
                    parsed_calls.append((f"xml_{step}_{idx}", name, args))

            if not parsed_calls:
                cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()
                if cleaned:
                    print(f"\n{format_markdown_ansi(cleaned)}\n")
                history.append({"role": "assistant", "content": cleaned or content})
                st["lastReplyText"] = cleaned[:2000]
                st["lastReplyMs"] = int(time.time() * 1000)
                return

            tool_used = True
            history.append(
                {"role": "assistant", "content": content, "tool_calls": native_calls}
                if native_calls
                else {"role": "assistant", "content": content}
            )
            for call_id, name, args in parsed_calls:
                out = exec_tool(name, args, cfg)
                if native_calls:
                    history.append({"role": "tool", "tool_call_id": call_id, "content": out})
                else:
                    history.append({"role": "user", "content": f"[Tool result: {name}]\n{out}"})

        if tool_used:
            try:
                history.append({
                    "role": "user",
                    "content": "Summarize what you found and did clearly in plain English prose. Do not run more tools.",
                })
                resp = call_llm(cfg, history, use_tools=False)
                final_text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
                if final_text:
                    print(f"\n{format_markdown_ansi(final_text)}\n")
                    history.append({"role": "assistant", "content": final_text})
                    st["lastReplyText"] = final_text[:2000]
                    st["lastReplyMs"] = int(time.time() * 1000)
            except Exception as e:
                print(f"{RED}[summary error]{RESET} {e}")
    finally:
        st["phase"] = "IDLE"
        st["lastActiveModel"] = cfg.get("model", "")
        save_mind_state(st)


def export_agents(out_path: str):
    dest = Path(os.path.expanduser(out_path or str(Path.home() / "atmosphere-agents.tar.gz")))
    with tarfile.open(dest, "w:gz") as tf:
        tf.add(AGENTS_DIR, arcname=".agents")
    print(f"{GREEN}Exported{RESET} {AGENTS_DIR} -> {dest}")


def import_agents(in_path: str):
    src = Path(os.path.expanduser(in_path))
    if not src.is_file():
        print(f"{RED}Not found:{RESET} {src}")
        return
    with tarfile.open(src, "r:*") as tf:
        tf.extractall(WORKSPACE_DIR)
    ensure_agents_dir()
    print(f"{GREEN}Imported{RESET} {src} -> {AGENTS_DIR}")


def print_help():
    print(f"""{BOLD}Atmosphere Agentic Shell v0.5.0{RESET} — portable `.agents/` + bash + multi-step agent
  !<cmd> / /sh <cmd>        Force direct bash execution
  /expand [n]               Expand raw output of tool accordion #n (default: latest)
  /plan                     Show current multi-step checklist
  /agents                   Show `.agents/` path, contents, and mind state
  /prompt [new text]        View or replace `.agents/system_prompt.txt`
  /memory | /diary | /intentions  View portable memory/diary/intentions
  /skills | /tools          List installed skills / registered tools
  /export-agents [file]     Export `.agents/` to a portable `.tar.gz`
  /import-agents <file>     Import `.agents/` from Android/Windows/Linux archive
  /verbose on|off           Toggle live raw tool output (default: off = accordions)
  /auto on|off              Toggle auto-execution of agent tool calls
  /url / /key / /model      Configure API endpoint (saved chmod 600)
  /status                   Show health, config, and workspace info
  /reset | /exit            Reset conversation / quit""")


def main():
    ensure_agents_dir()
    cfg = load_config()
    history = [build_system_message()]

    if len(sys.argv) >= 2:
        if sys.argv[1] in ("-h", "--help"):
            print_help()
            return
        if sys.argv[1] == "-c" and len(sys.argv) >= 3:
            code, _, _ = run_shell_cmd(" ".join(sys.argv[2:]), stream=True)
            sys.exit(code)
        handle_agent_prompt(cfg, history, " ".join(sys.argv[1:]))
        return

    try:
        if HISTORY_FILE.is_file():
            readline.read_history_file(str(HISTORY_FILE))
    except Exception:
        pass

    print(f"{CYAN}{BOLD}Atmosphere Agentic Shell v0.5.0{RESET}  {DIM}(.agents: {AGENTS_DIR}){RESET}")
    print(f"{DIM}Endpoint: {cfg['api_url']} · Model: {cfg['model']} · {len(TOOLS_SCHEMA)} tools · Accordions: on{RESET}")
    print("Type any bash command OR talk naturally. `/help` for commands.")

    try:
        while True:
            cwd_label = os.getcwd().replace(str(Path.home()), "~")
            try:
                line = input(f"{GREEN}atm{RESET} {BLUE}{cwd_label}{RESET} > ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            if not line:
                continue

            if line in ("/exit", "/quit", "exit", "quit"):
                break
            if line == "/help":
                print_help()
                continue
            if line == "/plan":
                render_checklist(LAST_CHECKLIST) if LAST_CHECKLIST else print(f"{DIM}No active checklist.{RESET}")
                continue
            if line == "/agents":
                st = load_mind_state()
                print(f".agents dir: {AGENTS_DIR}")
                print(f"MindState  : phase={st.get('phase')} mood={st.get('mood')} energy={st.get('energy')}")
                for e in sorted(AGENTS_DIR.iterdir()):
                    print(f"  - {e.name}{'/' if e.is_dir() else ''}")
                continue
            if line == "/prompt":
                print(SYSTEM_PROMPT_FILE.read_text("utf-8", errors="replace"))
                continue
            if line.startswith("/prompt "):
                SYSTEM_PROMPT_FILE.write_text(line[8:].strip() + "\n", "utf-8")
                history[0] = build_system_message()
                print(f"Updated {SYSTEM_PROMPT_FILE}.")
                continue
            if line == "/memory":
                print(MEMORY_FILE.read_text("utf-8", errors="replace"))
                continue
            if line == "/diary":
                print(DIARY_FILE.read_text("utf-8", errors="replace")[-3000:])
                continue
            if line == "/intentions":
                print(INTENTIONS_FILE.read_text("utf-8", errors="replace"))
                continue
            if line == "/skills":
                sfs = sorted(SKILLS_DIR.glob("*/SKILL.md"))
                if not sfs:
                    print(f"{DIM}No skills installed in {SKILLS_DIR}.{RESET}")
                for sf in sfs:
                    nm, ds = parse_skill_frontmatter(sf.read_text("utf-8", errors="replace"))
                    print(f"  - {nm or sf.parent.name}: {ds}")
                continue
            if line == "/tools":
                print(f"Built-in ({len(TOOLS_SCHEMA)}): " + ", ".join(t["function"]["name"] for t in TOOLS_SCHEMA))
                tfs = sorted(TOOLS_DIR.glob("*/tool.json"))
                if tfs:
                    print(f"Registered ({len(tfs)}): " + ", ".join(tf.parent.name for tf in tfs))
                continue
            if line.startswith("/export-agents"):
                arg = line[len("/export-agents"):].strip()
                export_agents(arg)
                continue
            if line.startswith("/import-agents "):
                import_agents(line[len("/import-agents "):].strip())
                history = [build_system_message()]
                continue
            if line.startswith("/expand"):
                if not LAST_TOOL_OUTPUTS:
                    print(f"{DIM}No tool outputs yet.{RESET}")
                    continue
                parts = line.split()
                idx = len(LAST_TOOL_OUTPUTS)
                if len(parts) >= 2 and parts[1].isdigit():
                    idx = max(1, min(len(LAST_TOOL_OUTPUTS), int(parts[1])))
                label, raw = LAST_TOOL_OUTPUTS[idx - 1]
                print(f"\n{BOLD}▾ {label} (#{idx}){RESET}\n{raw.rstrip()}\n")
                continue
            if line == "/status":
                print(f"API URL  : {cfg['api_url']}  ({check_health(cfg)})")
                print(f"Model    : {cfg['model']}")
                print(f"API Key  : {'set' if cfg.get('api_key') else 'none'}")
                print(f"Workspace: {WORKSPACE_DIR}")
                print(f".agents  : {AGENTS_DIR}")
                print(f"Tools    : {len(TOOLS_SCHEMA)} built-in")
                print(f"Auto-exec: {'on' if cfg.get('auto_exec', True) else 'off'}")
                print(f"Verbose  : {'on' if cfg.get('verbose', False) else 'off'}")
                print(f"CWD      : {os.getcwd()}")
                continue
            if line == "/reset":
                history = [build_system_message()]
                print("Conversation reset.")
                continue
            if line.startswith("/url "):
                cfg["api_url"] = line[5:].strip().rstrip("/")
                save_config(cfg)
                print(f"Saved api_url = {cfg['api_url']}")
                continue
            if line.startswith("/key "):
                cfg["api_key"] = line[5:].strip()
                save_config(cfg)
                print(f"Saved api_key to {CONFIG_FILE} (mode 600).")
                continue
            if line.startswith("/model "):
                cfg["model"] = line[7:].strip()
                save_config(cfg)
                print(f"Saved model = {cfg['model']}")
                continue
            if line.startswith("/auto "):
                cfg["auto_exec"] = line[6:].strip().lower() in ("on", "true", "1", "yes")
                save_config(cfg)
                print(f"auto_exec = {'on' if cfg['auto_exec'] else 'off'}")
                continue
            if line.startswith("/verbose "):
                cfg["verbose"] = line[9:].strip().lower() in ("on", "true", "1", "yes")
                save_config(cfg)
                print(f"verbose = {'on' if cfg['verbose'] else 'off'}")
                continue
            if line.startswith("/sh "):
                run_shell_cmd(line[4:], stream=True)
                continue

            if looks_like_shell(line):
                run_shell_cmd(line, stream=True)
            else:
                handle_agent_prompt(cfg, history, line)
    finally:
        try:
            readline.write_history_file(str(HISTORY_FILE))
        except Exception:
            pass


if __name__ == "__main__":
    main()

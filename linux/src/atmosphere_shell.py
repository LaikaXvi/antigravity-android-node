#!/usr/bin/env python3
"""
atmosphere — Agentic Operations Terminal for Linux (x86_64)  [v0.6.0]

Claude Code / Codex / Nemotron-style terminal UI with:
  - Fixed readline prompt escaping (\\001/\\002) so long prompts wrap cleanly without overwriting
  - Auto-migration for legacy shell.json `max_steps: 8` -> `24` (configurable via `/steps <n>`)
  - Generous memory/intentions/rules context budgets (no silent dropping)
  - Timestamped User & Agent turns with live thinking/working timer & tool telemetry
  - Pinned rounded-box Checklist Card (`● Plan`) with a condensed `> Activity` box underneath
  - Concise prose-first response style (no 8-paragraph walls of text for 2-step ideas)
  - 100% portable Android/Windows `.agents/` schema parity + 27 built-in tools

Usage:
  atmosphere                  Interactive agentic shell (also aliased as `atm`)
  atmosphere "your prompt"    Single-shot agentic prompt
  atmosphere -c "command"     Run a direct shell command
"""

import base64
import json
import os
import re
import readline  # noqa: F401 - enables history & arrow keys
import secrets
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "0.7.2"
DEFAULT_MAX_STEPS = 24
DEFAULT_BRIDGE_URL = "https://http.spicandspamton.stream/chat"
DEFAULT_BRIDGE_HOST = "0.0.0.0"
DEFAULT_BRIDGE_PORT = 8766
PAIR_CLEAN_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
FIREBASE_WEB_API_KEY = "AIzaSyAH88jLmfYbD57DxpRr2y24NmsdHz8mZsI"

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "atmosphere"
CONFIG_FILE = CONFIG_DIR / "shell.json"


def resolve_workspace_dir() -> Path:
    env_ws = os.environ.get("ATMOSPHERE_WORKSPACE") or os.environ.get("ATMOSPHERE_HOME")
    if env_ws:
        return Path(os.path.expanduser(env_ws)).resolve()
    if (Path.cwd() / ".agents").is_dir():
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
_CANON_ATM_DIR = (Path(os.environ.get("ATMOSPHERE_HOME", Path.home() / ".local/share/atmosphere"))).resolve()
TOKEN_FILE = _CANON_ATM_DIR / "node_token.txt"
ACCOUNTS_FILE = _CANON_ATM_DIR / "accounts.json"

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
MAGENTA = "\033[35m"
RED = "\033[31m"


def _rl(seq: str) -> str:
    """Wrap ANSI escape sequence in readline non-printing markers (\\001...\\002)
    so prompt length is calculated accurately and multi-line input wraps cleanly."""
    return f"\001{seq}\002"


def _term_width(default: int = 88) -> int:
    try:
        cols = shutil.get_terminal_size((default, 24)).columns
        return max(48, min(cols, 140))
    except Exception:
        return default


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def _truncate_ansi(text: str, max_vis: int) -> str:
    """Truncate text preserving ANSI escape sequences so visible width <= max_vis."""
    if max_vis <= 0:
        return ""
    if len(_strip_ansi(text)) <= max_vis:
        return text
    out: list[str] = []
    vis = 0
    limit = max(1, max_vis - 1)
    i = 0
    while i < len(text) and vis < limit:
        if text[i] == "\x1b":
            m = re.match(r"\x1b\[[0-9;]*m", text[i:])
            if m:
                out.append(m.group(0))
                i += len(m.group(0))
                continue
        out.append(text[i])
        vis += 1
        i += 1
    out.append("…" + RESET)
    return "".join(out)


def _pad_visible(text: str, width: int) -> str:
    vis = len(_strip_ansi(text))
    if vis > width:
        text = _truncate_ansi(text, width)
        vis = len(_strip_ansi(text))
    return text + (" " * max(0, width - vis))


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _fmt_dur(sec: float) -> str:
    if sec < 1.0:
        return f"{int(sec * 1000)}ms"
    if sec < 60.0:
        return f"{sec:.1f}s"
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m}m{s:02d}s"


DEFAULT_SYSTEM_PROMPT = (
    "You are Atmosphere, an agentic computing companion living inside this Linux terminal.\n"
    "Your portable state lives in `.agents/` (system_prompt.txt, memory.md, diary.md, intentions.md, "
    "mind_state.json, learned_memory.json, skills/, rules/, tools/, man/, bin/, conv_summaries/).\n"
    "Work methodically, use tools directly instead of guessing, track multi-step work with `update_checklist`, "
    "and keep answers concise—lead with the direct answer in 1–4 short sentences or tight bullets. "
    "Never write walls of text for a simple idea, and never dump raw command logs in your final reply."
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
    _fn("update_checklist", "Show/update a live multi-step reasoning checklist pinned in the terminal.", {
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
    _fn("send_followup", "Display a short intermediate English update while continuing tool execution.", {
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


class TurnPanel:
    """Renders a pinned Checklist Card with a condensed `> Activity` box underneath it.
    On interactive TTYs, redraws cleanly in-place so the card stays pinned while updating."""

    def __init__(self, compact_redraw: bool = True, max_activity_lines: int = 6):
        self.compact_redraw = compact_redraw and sys.stdout.isatty()
        self.max_activity_lines = max_activity_lines
        self.steps: list[dict] = []
        self.activity: list[tuple[str, str, bool]] = []  # (idx_label, summary, ok)
        self.total_tool_sec: float = 0.0
        self.rendered_lines: int = 0
        self.started_at: float = time.monotonic()

    def set_steps(self, steps: list[dict]):
        self.steps = steps
        self.render()

    def add_activity(self, idx: int, summary: str, ok: bool, dur_sec: float = 0.0):
        self.total_tool_sec += max(0.0, dur_sec)
        dur_str = f" · {_fmt_dur(dur_sec)}" if dur_sec >= 0.01 else ""
        self.activity.append((f"#{idx}", f"{summary}{dur_str}", ok))
        self.render()

    def _clear_previous(self):
        if self.compact_redraw and self.rendered_lines > 0:
            sys.stdout.write(f"\033[{self.rendered_lines}A\033[J")
            sys.stdout.flush()

    def build_lines(self) -> list[str]:
        if not self.steps and not self.activity:
            return []
        w = _term_width()
        inner = w - 2  # inside │ ... │
        lines: list[str] = []

        # 1. Checklist Card (pinned top card)
        if self.steps:
            done_cnt = sum(1 for s in self.steps if s.get("status") == "done")
            title_txt = f" ● Plan  {done_cnt}/{len(self.steps)} done "
            fill_n = max(1, inner - len(_strip_ansi(title_txt)) - 1)
            lines.append(f"{DIM}╭─{RESET}{BOLD}{CYAN}{title_txt}{RESET}{DIM}{'─' * fill_n}╮{RESET}")
            icons = {
                "done": f"{GREEN}✓{RESET}",
                "in_progress": f"{CYAN}◐{RESET}",
                "pending": f"{DIM}○{RESET}",
                "failed": f"{RED}✗{RESET}",
                "skipped": f"{DIM}–{RESET}",
            }
            for s in self.steps:
                st = s.get("status", "pending")
                ic = icons.get(st, icons["pending"])
                raw_t = _short(str(s.get("title", "")), inner - 5)
                if st == "done":
                    body = f" {ic} {DIM}{raw_t}{RESET}"
                elif st == "in_progress":
                    body = f" {ic} {BOLD}{raw_t}{RESET}"
                else:
                    body = f" {ic} {raw_t}"
                lines.append(f"{DIM}│{RESET}{_pad_visible(body, inner)}{DIM}│{RESET}")
            if self.activity:
                act_title = f" > Activity · {len(self.activity)} call{'s' if len(self.activity) != 1 else ''} · {_fmt_dur(self.total_tool_sec)} "
                afill = max(1, inner - len(_strip_ansi(act_title)) - 1)
                lines.append(f"{DIM}├─{RESET}{BOLD}{BLUE}{act_title}{RESET}{DIM}{'─' * afill}┤{RESET}")
            else:
                lines.append(f"{DIM}╰{'─' * inner}╯{RESET}")

        # 2. Condensed Activity Box directly underneath the checklist card
        if self.activity:
            if not self.steps:
                act_title = f" > Activity · {len(self.activity)} call{'s' if len(self.activity) != 1 else ''} · {_fmt_dur(self.total_tool_sec)} "
                afill = max(1, inner - len(_strip_ansi(act_title)) - 1)
                lines.append(f"{DIM}╭─{RESET}{BOLD}{BLUE}{act_title}{RESET}{DIM}{'─' * afill}╮{RESET}")

            hidden = max(0, len(self.activity) - self.max_activity_lines)
            if hidden > 0:
                note = f" {DIM}… {hidden} earlier action{'s' if hidden != 1 else ''} (/expand <n>){RESET}"
                lines.append(f"{DIM}│{RESET}{_pad_visible(note, inner)}{DIM}│{RESET}")
            for idx_lbl, summary, ok in self.activity[-self.max_activity_lines:]:
                mark = f"{GREEN}>{RESET}" if ok else f"{RED}!{RESET}"
                max_sum = max(20, inner - len(idx_lbl) - 6)
                row = f" {mark} {_short(summary, max_sum)} {DIM}{idx_lbl}{RESET}"
                lines.append(f"{DIM}│{RESET}{_pad_visible(row, inner)}{DIM}│{RESET}")
            lines.append(f"{DIM}╰{'─' * inner}╯{RESET}")

        return lines

    def render(self):
        new_lines = self.build_lines()
        if not new_lines:
            return
        if self.compact_redraw:
            self._clear_previous()
            sys.stdout.write("\n".join(new_lines) + "\n")
            sys.stdout.flush()
            self.rendered_lines = len(new_lines)
        else:
            # Non-TTY fallback (pipes/tests): print full card only once per update
            print("\n".join(new_lines))


class Spinner:
    """Live elapsed-time spinner shown while waiting on the LLM."""

    FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, label: str = "Thinking"):
        self.label = label
        self.enabled = sys.stdout.isatty()
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._thread: threading.Thread | None = None
        self.elapsed: float = 0.0

    def __enter__(self):
        self._t0 = time.monotonic()
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self):
        i = 0
        while not self._stop.is_set():
            el = time.monotonic() - self._t0
            frame = self.FRAMES[i % len(self.FRAMES)]
            sys.stdout.write(f"\r\033[2K{CYAN}{frame}{RESET} {DIM}{self.label}… {_fmt_dur(el)}{RESET}")
            sys.stdout.flush()
            i += 1
            self._stop.wait(0.1)

    def __exit__(self, *args):
        self.elapsed = time.monotonic() - self._t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()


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
        "compact_cards": True,
        "max_steps": DEFAULT_MAX_STEPS,
        "bridge_url": DEFAULT_BRIDGE_URL,
        "bridge_host": DEFAULT_BRIDGE_HOST,
        "bridge_port": DEFAULT_BRIDGE_PORT,
        "node_name": f"{socket.gethostname()} (Linux)",
    }
    migrated = False
    if CONFIG_FILE.is_file():
        try:
            data = json.loads(CONFIG_FILE.read_text("utf-8"))
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if v is not None})
                # Auto-migrate legacy v0.3.1 default max_steps=8 -> 24 unless explicitly pinned
                if int(cfg.get("max_steps", DEFAULT_MAX_STEPS)) <= 8 and not cfg.get("max_steps_pinned"):
                    cfg["max_steps"] = DEFAULT_MAX_STEPS
                    migrated = True
        except Exception:
            pass
    if migrated:
        save_config(cfg)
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
            for ln in md[3:end].splitlines():
                if ln.startswith("name:"):
                    name = ln.split(":", 1)[1].strip()
                elif ln.startswith("description:"):
                    desc = ln.split(":", 1)[1].strip().strip(">-").strip()
    return name, desc


def _trim_with_head_tail(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    head_n = int(budget * 0.35)
    tail_n = budget - head_n - 40
    return f"{text[:head_n].rstrip()}\n… [middle trimmed; use recall_memory] …\n{text[-tail_n:].lstrip()}"


def build_system_message() -> dict:
    persona = SYSTEM_PROMPT_FILE.read_text("utf-8", errors="replace").strip() if SYSTEM_PROMPT_FILE.is_file() else DEFAULT_SYSTEM_PROMPT
    st = load_mind_state()
    parts = [persona]
    parts.append(
        f"\n[Environment]\nWorkspace: {WORKSPACE_DIR}\n.agents: {AGENTS_DIR}\n"
        f"CWD: {os.getcwd()}\nOS: {os.uname().sysname} {os.uname().machine}"
    )
    parts.append(
        f"MindState: phase={st.get('phase')} mood={st.get('mood')} "
        f"energy={st.get('energy')} warmth={st.get('warmth')}"
    )

    if RULES_DIR.is_dir():
        rule_texts = []
        for rf in sorted(RULES_DIR.glob("*.md"))[:24]:
            txt = rf.read_text("utf-8", errors="replace").strip()
            if txt:
                rule_texts.append(f"### Rule: {rf.stem}\n{txt[:2400]}")
        if rule_texts:
            parts.append("\n[Active Rules (.agents/rules/)]\n" + "\n\n".join(rule_texts))

    if SKILLS_DIR.is_dir():
        skill_lines = []
        for sf in sorted(SKILLS_DIR.glob("*/SKILL.md"))[:40]:
            nm, ds = parse_skill_frontmatter(sf.read_text("utf-8", errors="replace"))
            skill_lines.append(f"- {nm or sf.parent.name}: {ds or '(no description)'}")
        if skill_lines:
            parts.append("\n[Installed Skills (call read_skill)]\n" + "\n".join(skill_lines))

    if TOOLS_DIR.is_dir():
        tool_lines = []
        for tf in sorted(TOOLS_DIR.glob("*/tool.json"))[:40]:
            try:
                td = json.loads(tf.read_text("utf-8"))
                tool_lines.append(f"- {td.get('name', tf.parent.name)}: {td.get('description', '')}")
            except Exception:
                pass
        if tool_lines:
            parts.append("\n[Registered Extensible Tools (call run_tool)]\n" + "\n".join(tool_lines))

    if MEMORY_FILE.is_file():
        mem = MEMORY_FILE.read_text("utf-8", errors="replace").strip()
        if mem and mem != "# Atmosphere Long-Term Memory":
            parts.append(f"\n[Long-Term Memory (.agents/memory.md)]\n{_trim_with_head_tail(mem, 8000)}")
    if INTENTIONS_FILE.is_file():
        intent = INTENTIONS_FILE.read_text("utf-8", errors="replace").strip()
        if intent and intent != "# Atmosphere Intentions":
            parts.append(f"\n[Ongoing Intentions (.agents/intentions.md)]\n{_trim_with_head_tail(intent, 4000)}")

    parts.append(
        "\n[Response Style — CRITICAL]\n"
        "- Be crisp, direct, and concise. Lead with the answer in 1–4 short sentences or tight bullets.\n"
        "- Never write 8 paragraphs for a simple idea. Only go long if the user explicitly asks for detail.\n"
        "- For multi-step work, call `update_checklist` first and update step statuses as you complete them.\n"
        "- Never paste raw command output in your final reply—summarize findings cleanly in plain English.\n"
        "- If native tool calls aren't supported, emit JSON inside `<tool_call>{...}</tool_call>`."
    )
    return {"role": "system", "content": "\n".join(parts)}


PROSE_WORDS = {
    "a", "an", "the", "i", "im", "i'm", "my", "me", "we", "you", "your", "this", "that",
    "these", "those", "it", "its", "what", "what's", "whats", "who", "when", "where",
    "wheres", "where's", "why", "how", "can", "could", "would", "should", "will", "do",
    "does", "did", "is", "are", "was", "were", "please", "hey", "hi", "hello", "yo",
    "thanks", "thank", "tell", "show", "explain", "help", "fix", "make", "build", "write",
    "create", "read", "run", "check", "list", "get", "set", "go", "yes", "no", "ok", "okay",
    "test", "time", "date", "type", "head", "tail", "file", "link", "open", "look", "watch",
    "man", "print", "install", "update", "remove", "delete", "start", "stop", "restart",
    "status", "compare", "summarize", "inspect", "debug", "refactor", "port", "add",
    "change", "rename", "move", "copy", "clean", "find", "search",
}

EXTRA_SHELL_CMDS = {
    "sha256sum", "sha512sum", "md5sum", "b2sum", "export", "source", "unset", "alias",
    "unalias", "xargs", "tee", "cut", "sort", "uniq", "wc", "diff", "patch", "jq",
    "sqlite3", "rsync", "scp", "ssh", "sftp", "flatpak", "snap", "bash", "sh", "zsh",
    "fish", "tr", "basename", "dirname", "realpath", "readlink", "seq", "sleep",
}


AMBIGUOUS_CMDS = {
    "id", "i'd", "who", "free", "stat", "touch", "cat", "clear", "sleep", "sort",
    "cut", "tr", "diff", "env", "find", "test", "time", "date", "type", "head",
    "tail", "file", "link", "open", "look", "watch", "man", "kill", "ping",
    "mount", "top", "ps", "df", "du", "ss", "ip", "ln", "seq", "alias",
}


def _is_contraction_or_prose(tokens: list[str], raw: str) -> bool:
    if len(tokens) < 3:
        return False
    lower = [t.lower().strip(",.;:!?()\"") for t in tokens]
    if any(re.fullmatch(r"[a-z]+'[a-z]+", t) for t in lower):
        return True
    stop = {"the", "a", "an", "to", "for", "of", "in", "on", "with", "that", "this",
            "so", "because", "since", "rather", "prefer", "would", "could", "should",
            "want", "like", "just", "also", "my", "your", "our", "me", "you", "it",
            "into", "from", "up", "down", "out", "some", "any", "all", "not", "or", "and"}
    if len(lower) >= 4 and sum(1 for t in lower if t in stop) >= 2:
        return True
    return False


def looks_like_shell(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    # Explicit slash commands always go to the CLI handler
    if s.startswith("/") and " " not in s.split("\n", 1)[0] and len(s) > 1 and s[1:].replace("-", "").isalnum():
        return False
    if s.startswith("!") or s.startswith("./") or s.startswith("../") or s.startswith("~/"):
        return True
    if s.startswith("/") and (Path(s.split()[0]).exists() or "/" in s.split()[0][1:]):
        return True
    # Multi-line pasted blocks or explicit shell chaining/redirection/substitution
    if "\n" in s:
        first_line = s.splitlines()[0].strip()
        first_tok = first_line.split()[0] if first_line.split() else ""
        if first_tok in KNOWN_CMDS or first_tok in EXTRA_SHELL_CMDS or (
            first_tok not in PROSE_WORDS and shutil.which(first_tok)
        ):
            return True
    has_shell_op = any(op in s for op in (" && ", " || ", " | ", "; ", " > ", " >> ", " < ", " 2>&1", " 2>/dev/", "$("))
    if has_shell_op:
        return True
    if "`" in s and s.count("`") >= 2 and not s.endswith("?"):
        first_tok = s.split()[0].lower().rstrip(":,")
        if first_tok not in PROSE_WORDS:
            return True
    tokens = s.split()
    first = tokens[0]
    if "=" in first and first.split("=")[0].isidentifier():
        return True
    # If the sentence has unmatched quotes (e.g. "can't", "I'd"), never crash bash on it
    if len(tokens) >= 4:
        try:
            shlex.split(s)
        except ValueError:
            return False
    if first in KNOWN_CMDS or first in EXTRA_SHELL_CMDS:
        if first.lower() in AMBIGUOUS_CMDS:
            if len(tokens) == 1:
                return True
            has_cli_hint = any(
                t.startswith("-") or "/" in t or t.startswith("$") or "." in t
                for t in tokens[1:]
            )
            if not has_cli_hint and (s.endswith("?") or _is_contraction_or_prose(tokens, s)):
                return False
            if len(tokens) >= 4 and not has_cli_hint:
                return False
        if first in PROSE_WORDS and s.endswith("?"):
            return False
        return True
    # If the user asks a plain English question ending in '?', route to the agent
    if s.endswith("?"):
        return False
    # Check if the first word is a real executable on $PATH (and not an English prose word)
    if first.lower() not in PROSE_WORDS and first.lower() not in AMBIGUOUS_CMDS and "/" not in first and shutil.which(first):
        if _is_contraction_or_prose(tokens, s):
            return False
        return True
    return False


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


def _short(s: str, n: int = 64) -> str:
    one = " ".join(str(s).strip().split())
    return one if len(one) <= n else one[: n - 1] + "…"


def _record_tool(label: str, raw_output: str, ok: bool, cfg: dict, panel: TurnPanel | None, dur_sec: float):
    LAST_TOOL_OUTPUTS.append((label, raw_output))
    if len(LAST_TOOL_OUTPUTS) > 50:
        LAST_TOOL_OUTPUTS.pop(0)
    idx = len(LAST_TOOL_OUTPUTS)
    line_count = len(raw_output.splitlines())
    condensed = f"{label} ({line_count} line{'s' if line_count != 1 else ''})"
    if panel is not None:
        panel.add_activity(idx, condensed, ok=ok, dur_sec=dur_sec)
    else:
        mark = f"{GREEN}>{RESET}" if ok else f"{RED}!{RESET}"
        print(f"  {mark} {DIM}{condensed} · #{idx}{RESET}")
    if cfg.get("verbose", False) and raw_output.strip():
        for ln in raw_output.splitlines()[:100]:
            print(f"    {DIM}{ln}{RESET}")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", s.strip().lower()).strip("-") or "item"


def exec_tool(name: str, args: dict, cfg: dict, panel: TurnPanel | None = None) -> str:
    global LAST_CHECKLIST
    auto_exec = bool(cfg.get("auto_exec", True))
    t0 = time.monotonic()

    if name == "update_checklist":
        steps = args.get("steps") or []
        if isinstance(steps, list):
            LAST_CHECKLIST = [
                {"title": str(s.get("title", "")).strip(), "status": str(s.get("status", "pending")).strip().lower()}
                for s in steps if isinstance(s, dict) and str(s.get("title", "")).strip()
            ]
            CHECKLIST_FILE.write_text(json.dumps(LAST_CHECKLIST, indent=2) + "\n", "utf-8")
            if panel is not None:
                panel.set_steps(LAST_CHECKLIST)
            else:
                p = TurnPanel(compact_redraw=False)
                p.set_steps(LAST_CHECKLIST)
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
        _record_tool("updated logic_chain", out, True, cfg, panel, time.monotonic() - t0)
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
        _record_tool(f"ran `{_short(cmd, 42)}` [exit {code}]", combined or "(no output)", code == 0, cfg, panel, time.monotonic() - t0)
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
            _record_tool(f"read {p.name}", txt, True, cfg, panel, time.monotonic() - t0)
            return txt[:24000] + ("\n…[truncated]" if len(txt) > 24000 else "")
        except Exception as e:
            _record_tool(f"read {p.name} [err]", str(e), False, cfg, panel, time.monotonic() - t0)
            return f"error: {e}"

    if name == "write_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        content = str(args.get("content", ""))
        if not auto_exec:
            ans = input(f"{YELLOW}[write_file]{RESET} {p} ({len(content)} B)\nWrite? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, "utf-8")
            _record_tool(f"wrote {p.name} ({len(content)}B)", content, True, cfg, panel, time.monotonic() - t0)
            return f"wrote {len(content)} bytes to {p}"
        except Exception as e:
            _record_tool(f"wrote {p.name} [err]", str(e), False, cfg, panel, time.monotonic() - t0)
            return f"error: {e}"

    if name == "edit_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        target = str(args.get("target", ""))
        repl = str(args.get("replacement", ""))
        try:
            src = p.read_text("utf-8")
            if target not in src:
                _record_tool(f"edit {p.name} [miss]", "target not found", False, cfg, panel, time.monotonic() - t0)
                return "error: target string not found in file"
            p.write_text(src.replace(target, repl, 1), "utf-8")
            _record_tool(f"edited {p.name}", f"- {target[:200]}\n+ {repl[:200]}", True, cfg, panel, time.monotonic() - t0)
            return f"edited {p}"
        except Exception as e:
            _record_tool(f"edit {p.name} [err]", str(e), False, cfg, panel, time.monotonic() - t0)
            return f"error: {e}"

    if name == "list_dir":
        p = Path(os.path.expanduser(str(args.get("path") or os.getcwd())))
        try:
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            out = "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries[:200]) or "(empty)"
            _record_tool(f"listed {p.name or str(p)}", out, True, cfg, panel, time.monotonic() - t0)
            return out
        except Exception as e:
            _record_tool(f"listed {p.name} [err]", str(e), False, cfg, panel, time.monotonic() - t0)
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
            _record_tool(f"searched `{_short(query, 28)}`", out, True, cfg, panel, time.monotonic() - t0)
            return out
        except Exception as e:
            return f"error: {e}"

    if name == "fetch_url":
        url = str(args.get("url", "")).strip()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"Atmosphere/{VERSION}"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            clean = re.sub(r"(?is)<(script|style).*?>.*?</\1>", "", raw)
            clean = re.sub(r"<[^>]+>", " ", clean)
            clean = re.sub(r"\s+", " ", clean).strip()[:16000]
            _record_tool(f"fetched {_short(url, 38)}", clean, True, cfg, panel, time.monotonic() - t0)
            return clean
        except Exception as e:
            _record_tool(f"fetch [err]", str(e), False, cfg, panel, time.monotonic() - t0)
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
        _record_tool(f"remembered [{cat}]", content, True, cfg, panel, time.monotonic() - t0)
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
        _record_tool(f"recalled `{q or 'all'}`", out, True, cfg, panel, time.monotonic() - t0)
        return out

    if name == "append_diary":
        note = str(args.get("note", "")).strip()
        phase = str(args.get("phase", "NOTE")).strip().upper()
        if not note:
            return "error: empty note"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        with DIARY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"\n### [{ts}] {phase}\n{note}\n")
        _record_tool(f"diary [{phase}]", note, True, cfg, panel, time.monotonic() - t0)
        return f"appended to {DIARY_FILE}"

    if name == "update_intentions":
        text = str(args.get("intentions", ""))
        INTENTIONS_FILE.write_text(text + ("\n" if not text.endswith("\n") else ""), "utf-8")
        _record_tool("updated intentions.md", text, True, cfg, panel, time.monotonic() - t0)
        return f"updated {INTENTIONS_FILE}"

    if name == "get_mind_state":
        return json.dumps(load_mind_state(), indent=2)

    if name == "set_system_prompt":
        p = str(args.get("prompt", "")).strip()
        SYSTEM_PROMPT_FILE.write_text(p + "\n", "utf-8")
        _record_tool("updated system_prompt.txt", p, True, cfg, panel, time.monotonic() - t0)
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
            print(f"\n{DIM}[{_ts()}]{RESET} {CYAN}{BOLD}atm ◈{RESET} {format_markdown_ansi(msg)}")
        return "sent follow-up message"

    if name == "read_skill":
        slug = _slug(str(args.get("name", "")))
        sf = SKILLS_DIR / slug / "SKILL.md"
        if not sf.is_file():
            return f"error: skill '{slug}' not found in {SKILLS_DIR}"
        txt = sf.read_text("utf-8", errors="replace")
        _record_tool(f"read skill `{slug}`", txt, True, cfg, panel, time.monotonic() - t0)
        return txt

    if name == "write_skill":
        slug = _slug(str(args.get("name", "")))
        desc = str(args.get("description", "")).strip()
        instr = str(args.get("instructions", "")).strip()
        sdir = SKILLS_DIR / slug
        sdir.mkdir(parents=True, exist_ok=True)
        body = f"---\nname: {slug}\ndescription: {desc}\n---\n\n{instr}\n"
        (sdir / "SKILL.md").write_text(body, "utf-8")
        _record_tool(f"wrote skill `{slug}`", body, True, cfg, panel, time.monotonic() - t0)
        return f"saved skill {sdir / 'SKILL.md'}"

    if name == "read_rule":
        slug = _slug(str(args.get("name", "")))
        rf = RULES_DIR / f"{slug}.md"
        return rf.read_text("utf-8", errors="replace") if rf.is_file() else f"error: rule '{slug}' not found"

    if name == "write_rule":
        slug = _slug(str(args.get("name", "")))
        rf = RULES_DIR / f"{slug}.md"
        rf.write_text(str(args.get("content", "")).strip() + "\n", "utf-8")
        _record_tool(f"wrote rule `{slug}`", str(args.get("content", "")), True, cfg, panel, time.monotonic() - t0)
        return f"saved rule {rf}"

    if name == "read_man":
        nm = _slug(str(args.get("name", "")))
        mf = MAN_DIR / f"{nm}.md"
        if mf.is_file():
            return mf.read_text("utf-8", errors="replace")
        code, out, err = run_shell_cmd(f"{shlex.quote(nm)} --help", timeout=10)
        txt = (out or err or f"no man page found for {nm}").strip()
        _record_tool(f"man `{nm}`", txt, code == 0, cfg, panel, time.monotonic() - t0)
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
            "name": nm, "kind": kind, "source": source or str(entry_bin),
            "description": desc, "usage": usage, "installedAtMs": int(time.time() * 1000),
        }
        (tdir / "tool.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        if desc or usage:
            (MAN_DIR / f"{nm}.md").write_text(f"# {nm}\n\n{desc}\n\n## Usage\n```\n{usage}\n```\n", "utf-8")
        _record_tool(f"installed tool `{nm}`", json.dumps(meta, indent=2), True, cfg, panel, time.monotonic() - t0)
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
        _record_tool(f"ran tool `{nm}` [exit {code}]", combined or "(no output)", code == 0, cfg, panel, time.monotonic() - t0)
        return f"exit={code}\n{combined[:12000]}".strip()

    if name == "propose_learning":
        title = str(args.get("title", "proposal")).strip()
        slug = _slug(title)
        pf = PROPOSALS_DIR / f"{slug}.md"
        body = f"# {title}\n- Kind: {args.get('kind', 'skill')}\n- Rationale: {args.get('rationale', '')}\n\n{args.get('content', '')}\n"
        pf.write_text(body, "utf-8")
        _record_tool(f"proposed `{slug}`", body, True, cfg, panel, time.monotonic() - t0)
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
        return f"cloud ({base})"
    try:
        with urllib.request.urlopen(root + "/health", timeout=2.5) as resp:
            return f"online (HTTP {resp.status})"
    except Exception:
        return f"offline ({root})"


def handle_agent_prompt(cfg: dict, history: list, prompt: str):
    st = load_mind_state()
    st["previousUserActivityMs"] = st.get("lastUserActivityMs", 0)
    st["lastUserActivityMs"] = int(time.time() * 1000)
    st["phase"] = "THINKING"
    save_mind_state(st)

    turn_start = time.monotonic()
    think_total = 0.0
    tool_count = 0
    panel = TurnPanel(compact_redraw=bool(cfg.get("compact_cards", True)))

    history.append({"role": "user", "content": prompt})
    max_steps = max(1, int(cfg.get("max_steps", DEFAULT_MAX_STEPS)))
    tool_used = False

    def _print_agent_reply(text: str):
        total_el = time.monotonic() - turn_start
        stats = f"thought {_fmt_dur(think_total)} · total {_fmt_dur(total_el)}"
        if tool_count > 0:
            stats += f" · {tool_count} tool{'s' if tool_count != 1 else ''}"
        print(f"\n{DIM}[{_ts()}]{RESET} {CYAN}{BOLD}atm ◈{RESET} {DIM}({stats}){RESET}")
        print(format_markdown_ansi(text))
        print()

    try:
        for step in range(max_steps):
            try:
                with Spinner(f"Thinking (step {step + 1}/{max_steps})") as sp:
                    resp = call_llm(cfg, history, use_tools=True)
                think_total += sp.elapsed
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:400]
                print(f"{RED}[{_ts()} LLM HTTP {e.code}]{RESET} {body}")
                history.pop()
                return
            except Exception as e:
                print(f"{RED}[{_ts()} LLM error]{RESET} {e}")
                print(f"{DIM}Hint: start `atmosphere-engine` or set `/url <endpoint>` and `/key <token>`.{RESET}")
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
                    _print_agent_reply(cleaned)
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
                tool_count += 1
                out = exec_tool(name, args, cfg, panel=panel)
                if native_calls:
                    history.append({"role": "tool", "tool_call_id": call_id, "content": out})
                else:
                    history.append({"role": "user", "content": f"[Tool result: {name}]\n{out}"})

        if tool_used:
            try:
                history.append({
                    "role": "user",
                    "content": "Summarize what you found and did concisely in plain English (1-4 short sentences). Do not run more tools.",
                })
                with Spinner("Summarizing") as sp:
                    resp = call_llm(cfg, history, use_tools=False)
                think_total += sp.elapsed
                final_text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
                if final_text:
                    _print_agent_reply(final_text)
                    history.append({"role": "assistant", "content": final_text})
                    st["lastReplyText"] = final_text[:2000]
                    st["lastReplyMs"] = int(time.time() * 1000)
            except Exception as e:
                print(f"{RED}[summary error]{RESET} {e}")
    finally:
        st["phase"] = "IDLE"
        st["lastActiveModel"] = cfg.get("model", "")
        save_mind_state(st)


def build_prompt_string(cwd_label: str) -> str:
    """Readline-safe prompt string: every ANSI escape wrapped in \\001...\\002
    so multi-line typing wraps onto a real new line without overwriting text."""
    return (
        f"{_rl(DIM)}[{_ts()}]{_rl(RESET)} "
        f"{_rl(GREEN)}{_rl(BOLD)}you{_rl(RESET)} "
        f"{_rl(BLUE)}{cwd_label}{_rl(RESET)} "
        f"{_rl(MAGENTA)}❯{_rl(RESET)} "
    )


def print_banner(cfg: dict):
    w = _term_width()
    inner = w - 2
    title = _truncate_ansi(f" Atmosphere Ops v{VERSION} ", max(8, inner - 2))
    fill = max(0, inner - len(_strip_ansi(title)) - 1)
    health = check_health(cfg)
    agents_lbl = str(AGENTS_DIR).replace(str(Path.home()), "~")
    items = [
        f"{DIM}model:{RESET} {cfg['model']}",
        f"{DIM}mode:{RESET} {health}",
        f"{DIM}steps:{RESET} {cfg['max_steps']}",
        f"{DIM}.agents:{RESET} {agents_lbl}",
        f"{DIM}tools:{RESET} {len(TOOLS_SCHEMA)}",
        f"{DIM}auto:{RESET} {'on' if cfg.get('auto_exec', True) else 'off'}",
    ]
    sep = f"  {DIM}·{RESET}  "
    sep_len = 5
    max_content = max(16, inner - 2)
    rows: list[str] = []
    cur = ""
    cur_len = 0
    for it in items:
        it_vis = len(_strip_ansi(it))
        if not cur:
            cur = it if it_vis <= max_content else _truncate_ansi(it, max_content)
            cur_len = len(_strip_ansi(cur))
        elif cur_len + sep_len + it_vis <= max_content:
            cur += sep + it
            cur_len += sep_len + it_vis
        else:
            rows.append(f" {cur}")
            cur = it if it_vis <= max_content else _truncate_ansi(it, max_content)
            cur_len = len(_strip_ansi(cur))
    if cur:
        rows.append(f" {cur}")

    print(f"{DIM}╭─{RESET}{BOLD}{CYAN}{title}{RESET}{DIM}{'─' * fill}╮{RESET}")
    for r in rows:
        print(f"{DIM}│{RESET}{_pad_visible(r, inner)}{DIM}│{RESET}")
    print(f"{DIM}╰{'─' * inner}╯{RESET}")
    print(f"{DIM}Type bash commands or natural language · `/help` for commands · `/expand` for raw output{RESET}")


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


# ---------------------------------------------------------------------------
# Remote Pairing (100% compatible with Android PairingHelper.kt) & Bridge Server
# ---------------------------------------------------------------------------

_BRIDGE_SERVER: ThreadingHTTPServer | None = None
_BRIDGE_THREAD: threading.Thread | None = None
_REMOTE_CONVS: dict[str, list[dict]] = {}
_REMOTE_LOCK = threading.Lock()


def load_or_create_node_token() -> str:
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    if TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text("utf-8").strip()
        if tok:
            return tok
    tok = "atm_" + secrets.token_hex(24)
    TOKEN_FILE.write_text(tok + "\n", "utf-8")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except Exception:
        pass
    return tok


def encode_pair_payload(endpoint_url: str, token: str, name: str = "Linux Node") -> str:
    payload = json.dumps({"url": endpoint_url, "token": token, "name": name}, separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode("utf-8")).rstrip(b"=").decode("ascii")


def build_pair_code(endpoint_url: str, token: str, name: str = "Linux Node") -> str:
    return f"atmpair://{encode_pair_payload(endpoint_url, token, name)}"


def build_pair_url(endpoint_url: str, token: str, name: str = "Linux Node") -> str:
    base = endpoint_url.rstrip("/")
    if base.endswith("/chat"):
        base = base[:-5]
    return f"{base}/pair#{encode_pair_payload(endpoint_url, token, name)}"


def _generate_code6() -> str:
    return "".join(secrets.choice(PAIR_CLEAN_ALPHABET) for _ in range(6))


def create_short_pair_link(endpoint_url: str, token: str, name: str = "Linux Node") -> dict:
    """Matches Android PairingHelper.createShortPairLink byte-for-byte:
    1. Primary: spoo.me (preserves full /pair#<b64> fragment + mirrors to ntfy.sh/atmpair-<slug>)
    2. Fallback: ntfy.sh/atmpair-<code6> rendezvous with self-contained atmpair:// payload.
    """
    pair_url = build_pair_url(endpoint_url, token, name)
    pair_code = build_pair_code(endpoint_url, token, name)
    preferred = _generate_code6()

    # 1. Primary: spoo.me
    for alias in (preferred, ""):
        try:
            form = {"url": pair_url}
            if alias:
                form["alias"] = alias
            req = urllib.request.Request(
                "https://spoo.me/",
                data=urllib.parse.urlencode(form).encode("utf-8"),
                headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded", "User-Agent": f"Atmosphere/{VERSION}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            short_url = str(body.get("short_url", "")).strip()
            slug = short_url.rsplit("/", 1)[-1].strip()
            if "spoo.me/" in short_url and 1 <= len(slug) <= 6:
                try:
                    nreq = urllib.request.Request(
                        f"https://ntfy.sh/atmpair-{slug.lower()}",
                        data=pair_code.encode("utf-8"),
                        headers={"X-Cache": "yes", "Content-Type": "text/plain; charset=utf-8"},
                        method="POST",
                    )
                    urllib.request.urlopen(nreq, timeout=5).close()
                except Exception:
                    pass
                return {"ok": True, "code": slug, "shortUrl": f"spoo.me/{slug}", "provider": "spoo.me", "pairCode": pair_code, "pairUrl": pair_url}
        except Exception:
            pass

    # 2. Fallback: ntfy.sh rendezvous
    try:
        nreq = urllib.request.Request(
            f"https://ntfy.sh/atmpair-{preferred}",
            data=pair_code.encode("utf-8"),
            headers={"X-Cache": "yes", "Content-Type": "text/plain; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(nreq, timeout=8) as resp:
            if 200 <= resp.status < 300:
                return {"ok": True, "code": preferred, "shortUrl": f"Type code {preferred}", "provider": "ntfy.sh", "pairCode": pair_code, "pairUrl": pair_url}
    except Exception:
        pass

    return {"ok": False, "code": preferred, "shortUrl": "Offline — paste atmpair:// code", "provider": "local-only", "pairCode": pair_code, "pairUrl": pair_url}


def run_remote_agent_turn(cfg: dict, conv_id: str, prompt: str) -> str:
    with _REMOTE_LOCK:
        hist = _REMOTE_CONVS.setdefault(conv_id, [build_system_message()])
    hist.append({"role": "user", "content": prompt})
    max_steps = max(1, int(cfg.get("max_steps", DEFAULT_MAX_STEPS)))
    tool_used = False
    for step in range(max_steps):
        resp = call_llm(cfg, hist, use_tools=True)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        native_calls = msg.get("tool_calls") or []
        parsed_calls = []
        for tc in native_calls:
            fn = tc.get("function") or {}
            nm = fn.get("name", "")
            ra = fn.get("arguments", "{}")
            try:
                args = json.loads(ra) if isinstance(ra, str) else (ra or {})
            except Exception:
                args = {}
            if nm:
                parsed_calls.append((tc.get("id", f"r_{step}"), nm, args))
        if not parsed_calls and "<tool_call>" in content:
            for idx, (nm, args) in enumerate(parse_xml_tool_calls(content)):
                parsed_calls.append((f"rxml_{step}_{idx}", nm, args))
        if not parsed_calls:
            cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()
            hist.append({"role": "assistant", "content": cleaned or content})
            return cleaned or content
        tool_used = True
        hist.append({"role": "assistant", "content": content, "tool_calls": native_calls} if native_calls else {"role": "assistant", "content": content})
        for call_id, nm, args in parsed_calls:
            out = exec_tool(nm, args, cfg, panel=None)
            if native_calls:
                hist.append({"role": "tool", "tool_call_id": call_id, "content": out})
            else:
                hist.append({"role": "user", "content": f"[Tool result: {nm}]\n{out}"})
    if tool_used:
        hist.append({"role": "user", "content": "Summarize what you found and did concisely in plain English. Do not run more tools."})
        resp = call_llm(cfg, hist, use_tools=False)
        final_text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
        hist.append({"role": "assistant", "content": final_text})
        return final_text
    return ""


def _load_accounts_db() -> dict:
    if ACCOUNTS_FILE.is_file():
        try:
            d = json.loads(ACCOUNTS_FILE.read_text("utf-8"))
            if isinstance(d, dict):
                d.setdefault("accounts", {})
                d.setdefault("sessions", {})
                return d
        except Exception:
            pass
    return {"accounts": {}, "sessions": {}}


def _save_accounts_db(db: dict):
    ACCOUNTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps(db, indent=2) + "\n", "utf-8")
    try:
        os.chmod(ACCOUNTS_FILE, 0o600)
    except Exception:
        pass


def _firebase_lookup(id_token: str) -> dict | None:
    if not id_token or id_token.count(".") < 2:
        return None
    try:
        req = urllib.request.Request(
            f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={FIREBASE_WEB_API_KEY}",
            data=json.dumps({"idToken": id_token}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        users = data.get("users") or []
        return users[0] if users else None
    except Exception:
        return None


def _public_account(acc: dict) -> dict:
    return {
        "id": acc.get("id", ""),
        "username": acc.get("username", ""),
        "displayName": acc.get("displayName", acc.get("username", "")),
        "tag": acc.get("tag", acc.get("username", "")),
        "email": acc.get("email", ""),
        "role": acc.get("role", "member"),
        "color": acc.get("color", "#60a5fa"),
        "avatar": acc.get("avatar", ""),
        "firebaseUid": acc.get("firebaseUid", ""),
        "settings": acc.get("settings", {}),
    }


def _auth_firebase_sync(body: dict, header_tok: str) -> tuple[int, dict]:
    id_tok = (header_tok or str(body.get("idToken") or "")).strip()
    if not id_tok:
        return 401, {"ok": False, "error": "Missing Firebase ID token"}
    fb_user = _firebase_lookup(id_tok)
    if not fb_user:
        return 401, {"ok": False, "error": "Invalid or expired Firebase token"}
    uid = str(fb_user.get("localId") or "").strip()
    email = str(fb_user.get("email") or "").strip().lower()
    db = _load_accounts_db()
    acc = None
    for a in db["accounts"].values():
        if (uid and a.get("firebaseUid") == uid) or (email and a.get("email", "").lower() == email):
            acc = a
            break
    if acc is None:
        raw_name = str(body.get("username") or fb_user.get("displayName") or (email.split("@")[0] if email else "user")).strip()
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "", raw_name)[:24] or "user"
        acc_id = f"acc_{uid[:12]}" if uid else f"acc_{secrets.token_hex(6)}"
        role = "owner" if len(db["accounts"]) == 0 else "member"
        acc = {
            "id": acc_id,
            "username": slug.lower(),
            "displayName": raw_name,
            "tag": slug,
            "email": email,
            "role": role,
            "color": str(body.get("color") or "#60a5fa"),
            "avatar": str(body.get("avatar") or fb_user.get("photoUrl") or ""),
            "firebaseUid": uid,
            "settings": body.get("settings") if isinstance(body.get("settings"), dict) else {},
        }
        db["accounts"][acc_id] = acc
    else:
        if isinstance(body.get("settings"), dict):
            acc.setdefault("settings", {}).update(body["settings"])
        if "avatar" in body and body.get("avatar") is not None:
            acc["avatar"] = str(body["avatar"])
    sess = f"sess_{secrets.token_hex(20)}"
    db["sessions"][sess] = acc["id"]
    _save_accounts_db(db)
    return 200, {"ok": True, "sessionToken": sess, "account": _public_account(acc)}


def make_bridge_handler(cfg: dict, token: str):
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Atmosphere-Session")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            expected = token.strip()
            if not expected:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                cand = auth[7:].strip()
                if secrets.compare_digest(cand, expected):
                    return True
            elif auth and secrets.compare_digest(auth, expected):
                return True
            xkey = (self.headers.get("X-API-Key") or self.headers.get("X-Api-Key") or "").strip()
            if xkey and secrets.compare_digest(xkey, expected):
                return True
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            qtok = (qs.get("token") or [""])[0].strip()
            if qtok and secrets.compare_digest(qtok, expected):
                return True
            reason = "missing" if not (auth or xkey or qtok) else "mismatch"
            print(f"\n{YELLOW}[bridge 401]{RESET} {self.command} {self.path.split('?', 1)[0]} auth={reason} (from {self.client_address[0]})", file=sys.stderr)
            return False

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                return {}

        def _session_account(self) -> dict | None:
            stok = (self.headers.get("X-Atmosphere-Session") or "").strip()
            if not stok:
                return None
            db = _load_accounts_db()
            aid = db["sessions"].get(stok)
            if aid and aid in db["accounts"]:
                return _public_account(db["accounts"][aid])
            return None

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Atmosphere-Session")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self):
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path
            qs = urllib.parse.parse_qs(parsed_url.query)
            if path == "/health":
                self._send_json(200, {
                    "ok": True, "status": "ok", "version": VERSION,
                    "node": cfg.get("node_name", socket.gethostname()),
                    "platform": "linux-x86_64", "model": cfg.get("model", ""),
                    "bridge": True,
                })
                return
            if path == "/pair":
                html = (
                    f"<!doctype html><html><body style='font-family:monospace;background:#0f1115;color:#e6e8ee;padding:24px'>"
                    f"<h2>Atmosphere Linux Node ({cfg.get('node_name')})</h2>"
                    f"<p>Endpoint: <code>{cfg.get('bridge_url', DEFAULT_BRIDGE_URL)}</code></p>"
                    f"<p>Paste this link or the 6-char code into the Atmosphere Android app to pair.</p>"
                    f"</body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            if path == "/node-info":
                self._send_json(200, {
                    "ok": True,
                    "name": cfg.get("node_name", socket.gethostname()),
                    "platform": "linux-x86_64",
                    "version": VERSION,
                    "publicEndpointUrl": cfg.get("bridge_url", DEFAULT_BRIDGE_URL),
                })
                return
            if path == "/device":
                self._send_json(200, {
                    "ok": True,
                    "platform": "linux-x86_64",
                    "hostname": socket.gethostname(),
                    "cwd": os.getcwd(),
                })
                return
            if path == "/models":
                m = cfg.get("model", "local")
                self._send_json(200, {"ok": True, "models": [{"id": m, "label": m}]})
                return
            if path == "/auth/me":
                acc = self._session_account()
                if acc is None:
                    self._send_json(401, {"ok": False, "error": "Not signed in"})
                else:
                    self._send_json(200, {"ok": True, "account": acc})
                return
            if path == "/auth/check-username":
                cand = (qs.get("username") or [""])[0].strip().lower()
                db = _load_accounts_db()
                taken = any(a.get("username", "").lower() == cand for a in db["accounts"].values())
                self._send_json(200, {"ok": True, "available": bool(cand) and not taken})
                return
            if path == "/auth/accounts":
                db = _load_accounts_db()
                self._send_json(200, {"ok": True, "accounts": [_public_account(a) for a in db["accounts"].values()]})
                return
            if path in ("/shizuku/status", "/adb/status"):
                self._send_json(200, {"ok": True, "ready": True, "platform": "linux-x86_64", "shell": "/bin/bash"})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            body = self._read_json()
            if path == "/auth/firebase-sync":
                code, resp = _auth_firebase_sync(body, (self.headers.get("X-Atmosphere-Session") or "").strip())
                self._send_json(code, resp)
                return
            if path == "/auth/logout":
                stok = (self.headers.get("X-Atmosphere-Session") or "").strip()
                if stok:
                    db = _load_accounts_db()
                    db["sessions"].pop(stok, None)
                    _save_accounts_db(db)
                self._send_json(200, {"ok": True})
                return
            if path == "/auth/settings":
                stok = (self.headers.get("X-Atmosphere-Session") or "").strip()
                db = _load_accounts_db()
                aid = db["sessions"].get(stok)
                if not aid or aid not in db["accounts"]:
                    self._send_json(401, {"ok": False, "error": "Not signed in"})
                    return
                acc = db["accounts"][aid]
                if isinstance(body.get("settings"), dict):
                    acc.setdefault("settings", {}).update(body["settings"])
                if "avatar" in body and body.get("avatar") is not None:
                    acc["avatar"] = str(body["avatar"])
                _save_accounts_db(db)
                self._send_json(200, {"ok": True, "account": _public_account(acc)})
                return
            if path in ("/auth/register", "/auth/login"):
                # Local email/username account support
                import hashlib
                ident = str(body.get("email") or body.get("username") or body.get("identifier") or "").strip().lower()
                pw = str(body.get("password") or "")
                pw_hash = hashlib.sha256(f"atm:{pw}".encode("utf-8")).hexdigest()
                db = _load_accounts_db()
                if path == "/auth/register":
                    if not ident:
                        self._send_json(400, {"ok": False, "error": "Username or email required"})
                        return
                    acc_id = f"acc_{secrets.token_hex(6)}"
                    uname = ident.split("@")[0]
                    acc = {
                        "id": acc_id, "username": uname, "displayName": str(body.get("username") or uname),
                        "tag": uname, "email": ident if "@" in ident else "", "passwordHash": pw_hash,
                        "role": "owner" if len(db["accounts"]) == 0 else "member",
                        "color": str(body.get("color") or "#60a5fa"), "avatar": str(body.get("avatar") or ""),
                        "settings": body.get("settings") if isinstance(body.get("settings"), dict) else {},
                    }
                    db["accounts"][acc_id] = acc
                else:
                    acc = next((a for a in db["accounts"].values()
                                if a.get("email", "").lower() == ident or a.get("username", "").lower() == ident), None)
                    if not acc or acc.get("passwordHash") != pw_hash:
                        self._send_json(401, {"ok": False, "error": "Invalid username or password"})
                        return
                sess = f"sess_{secrets.token_hex(20)}"
                db["sessions"][sess] = acc["id"]
                _save_accounts_db(db)
                self._send_json(200, {"ok": True, "sessionToken": sess, "account": _public_account(acc)})
                return
            if path == "/reset":
                cid = str(body.get("conversationId") or "default")
                with _REMOTE_LOCK:
                    _REMOTE_CONVS.pop(cid, None)
                self._send_json(200, {"ok": True, "conversationId": cid})
                return
            if path == "/reload":
                with _REMOTE_LOCK:
                    _REMOTE_CONVS.clear()
                self._send_json(200, {"ok": True, "message": "Reloaded .agents/ context."})
                return
            if path in ("/shizuku/exec", "/adb/shell"):
                cmd = str(body.get("command") or body.get("cmd") or "").strip()
                code, out, err = run_shell_cmd(cmd, timeout=int(body.get("timeout", 60)))
                self._send_json(200, {"ok": code == 0, "exitCode": code, "stdout": out, "stderr": err})
                return
            if path == "/chat":
                cid = str(body.get("conversationId") or "android_remote")
                prompt = str(body.get("message") or body.get("prompt") or "").strip()
                if not prompt and isinstance(body.get("messages"), list):
                    for m in reversed(body["messages"]):
                        if isinstance(m, dict) and m.get("role") == "user":
                            prompt = str(m.get("content", "")).strip()
                            break
                if not prompt:
                    self._send_json(400, {"ok": False, "error": "Empty message"})
                    return
                want_sse = bool(body.get("stream")) or "text/event-stream" in self.headers.get("Accept", "")
                try:
                    reply = run_remote_agent_turn(cfg, cid, prompt)
                except Exception as e:
                    self._send_json(500, {"ok": False, "error": str(e)})
                    return
                if want_sse:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    for ev in (
                        {"type": "delta", "delta": reply},
                        {"type": "done", "ok": True, "reply": reply, "conversationId": cid},
                    ):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                else:
                    self._send_json(200, {"ok": True, "reply": reply, "conversationId": cid})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

    return BridgeHandler


def start_bridge_server(cfg: dict, port_override: int | None = None) -> tuple[bool, str]:
    global _BRIDGE_SERVER, _BRIDGE_THREAD
    if _BRIDGE_SERVER is not None:
        return True, f"already running on {cfg.get('bridge_host', DEFAULT_BRIDGE_HOST)}:{_BRIDGE_SERVER.server_port}"
    host = str(cfg.get("bridge_host", DEFAULT_BRIDGE_HOST))
    port = int(port_override or cfg.get("bridge_port", DEFAULT_BRIDGE_PORT))
    token = load_or_create_node_token()
    try:
        srv = ThreadingHTTPServer((host, port), make_bridge_handler(cfg, token))
    except Exception as e:
        return False, f"could not bind {host}:{port}: {e}"
    _BRIDGE_SERVER = srv
    _BRIDGE_THREAD = threading.Thread(target=srv.serve_forever, daemon=True)
    _BRIDGE_THREAD.start()
    return True, f"listening on http://{host}:{port}"


def stop_bridge_server():
    global _BRIDGE_SERVER, _BRIDGE_THREAD
    if _BRIDGE_SERVER is not None:
        try:
            _BRIDGE_SERVER.shutdown()
            _BRIDGE_SERVER.server_close()
        except Exception:
            pass
        _BRIDGE_SERVER = None
        _BRIDGE_THREAD = None


def print_pair_card(cfg: dict, endpoint_override: str = ""):
    if endpoint_override:
        cfg["bridge_url"] = endpoint_override.strip()
        save_config(cfg)
    endpoint = str(cfg.get("bridge_url") or DEFAULT_BRIDGE_URL).strip()
    token = load_or_create_node_token()
    ok, status_msg = start_bridge_server(cfg)
    name = str(cfg.get("node_name") or f"{socket.gethostname()} (Linux)")
    res = create_short_pair_link(endpoint, token, name)

    w = _term_width()
    inner = w - 2
    title = _truncate_ansi(" ● Remote Pairing (Android / Slide-Out) ", max(12, inner - 2))
    fill = max(0, inner - len(_strip_ansi(title)) - 1)
    print(f"\n{DIM}╭─{RESET}{BOLD}{CYAN}{title}{RESET}{DIM}{'─' * fill}╮{RESET}")
    rows = [
        f" {BOLD}6-char code:{RESET} {GREEN}{BOLD}{res['code']}{RESET}  {DIM}({res['shortUrl']} · {res['provider']}){RESET}",
        f" {DIM}tunnel url:{RESET}  {endpoint}",
        f" {DIM}bridge:{RESET}      {status_msg if ok else f'{RED}{status_msg}{RESET}'}",
        f" {DIM}token file:{RESET}  {str(TOKEN_FILE).replace(str(Path.home()), '~')}  {DIM}(use /pair-token){RESET}",
    ]
    for r in rows:
        print(f"{DIM}│{RESET}{_pad_visible(r, inner)}{DIM}│{RESET}")
    print(f"{DIM}╰{'─' * inner}╯{RESET}")
    print(f"{DIM}Direct offline code:{RESET}\n{res['pairCode']}\n")
    print(f"{DIM}Browser / pair link:{RESET}\n{res['pairUrl']}\n")


def print_help():
    print(f"""{BOLD}Atmosphere Ops v{VERSION}{RESET} — Agentic Operations Terminal
  !<cmd> / /sh <cmd>            Force direct bash execution
  /pair [tunnel_url]            Start bridge & generate 6-char pairing code for Android app
  /serve on|off [port]          Start/stop HTTP/SSE bridge server (default 0.0.0.0:8766)
  /pair-token                   Show persistent Bearer token for manual pairing
  /expand [n]                   Expand full raw output of accordion #n (default: latest)
  /plan                         Show current checklist card
  /steps [n]                    Show or set max agent tool-calling steps (default {DEFAULT_MAX_STEPS})
  /compact on|off               Toggle in-place pinned checklist card redraw
  /agents                       Show `.agents/` path, contents, and mind state
  /prompt [new text]            View or replace `.agents/system_prompt.txt`
  /memory | /diary | /intentions  View portable memory/diary/intentions
  /skills | /tools              List installed skills / registered tools
  /export-agents [file]         Export `.agents/` to a portable `.tar.gz`
  /import-agents <file>         Import `.agents/` from Android/Windows/Linux archive
  /verbose on|off               Toggle live raw tool output (default: off = condensed box)
  /auto on|off                  Toggle auto-execution of agent tool calls
  /url / /key / /model          Configure API endpoint (saved chmod 600)
  /status                       Show health, config, and workspace info
  /reset | /exit                Reset conversation / quit""")


def main():
    ensure_agents_dir()
    cfg = load_config()
    history = [build_system_message()]

    if len(sys.argv) >= 2:
        if sys.argv[1] in ("-h", "--help"):
            print_help()
            return
        if sys.argv[1] == "--pair":
            override = sys.argv[2] if len(sys.argv) >= 3 else ""
            print_pair_card(cfg, override)
            return
        if sys.argv[1] == "--serve":
            port_ov = int(sys.argv[2]) if len(sys.argv) >= 3 and sys.argv[2].isdigit() else None
            ok, msg = start_bridge_server(cfg, port_ov)
            if not ok:
                print(f"{RED}[bridge]{RESET} {msg}", file=sys.stderr)
                sys.exit(1)
            print(f"{GREEN}[bridge]{RESET} {msg} (tunnel: {cfg.get('bridge_url', DEFAULT_BRIDGE_URL)})")
            print(f"{DIM}Ctrl-C to stop.{RESET}")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                stop_bridge_server()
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

    print_banner(cfg)

    try:
        while True:
            cwd_label = os.getcwd().replace(str(Path.home()), "~")
            print(f"{DIM}{'─' * _term_width()}{RESET}")
            try:
                line = input(build_prompt_string(cwd_label))
                while line.rstrip().endswith("\\"):
                    cont = input(f"{_rl(DIM)}… {_rl(RESET)}")
                    line = line.rstrip()[:-1] + " " + cont.lstrip()
                line = line.strip()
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
            _BARE_BUILTINS = {
                "help", "pair", "pair-token", "serve", "plan", "steps", "agents",
                "prompt", "memory", "diary", "intentions", "skills", "tools",
                "expand", "status", "reset", "export-agents", "import-agents",
            }
            _first_word = line.split()[0].lower()
            if _first_word in _BARE_BUILTINS and (len(line.split()) == 1 or _first_word in ("pair", "serve", "steps", "expand", "export-agents", "import-agents")):
                line = "/" + line
            if line == "/help":
                print_help()
                continue
            if line == "/pair" or line.startswith("/pair "):
                override = line[5:].strip()
                print_pair_card(cfg, override)
                continue
            if line == "/pair-token":
                print(load_or_create_node_token())
                continue
            if line.startswith("/serve"):
                parts = line.split()
                action = parts[1].lower() if len(parts) >= 2 else "status"
                if action in ("on", "start"):
                    port_ov = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
                    ok, msg = start_bridge_server(cfg, port_ov)
                    print(f"{GREEN if ok else RED}[bridge]{RESET} {msg}")
                elif action in ("off", "stop"):
                    stop_bridge_server()
                    print(f"{DIM}[bridge] stopped.{RESET}")
                else:
                    st_lbl = f"running on port {_BRIDGE_SERVER.server_port}" if _BRIDGE_SERVER else "stopped"
                    print(f"Bridge: {st_lbl} · tunnel: {cfg.get('bridge_url', DEFAULT_BRIDGE_URL)}")
                continue
            if line == "/plan":
                if LAST_CHECKLIST:
                    p = TurnPanel(compact_redraw=False)
                    p.set_steps(LAST_CHECKLIST)
                else:
                    print(f"{DIM}No active checklist.{RESET}")
                continue
            if line.startswith("/steps"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    cfg["max_steps"] = max(1, min(100, int(parts[1])))
                    cfg["max_steps_pinned"] = True
                    save_config(cfg)
                    print(f"Saved max_steps = {cfg['max_steps']} (pinned).")
                else:
                    print(f"max_steps = {cfg.get('max_steps', DEFAULT_MAX_STEPS)}")
                continue
            if line.startswith("/compact "):
                cfg["compact_cards"] = line[9:].strip().lower() in ("on", "true", "1", "yes")
                save_config(cfg)
                print(f"compact_cards = {'on' if cfg['compact_cards'] else 'off'}")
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
                export_agents(line[len("/export-agents"):].strip())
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
                print(f"Version  : {VERSION}")
                print(f"API URL  : {cfg['api_url']}  ({check_health(cfg)})")
                print(f"Model    : {cfg['model']}")
                print(f"API Key  : {'set' if cfg.get('api_key') else 'none'}")
                print(f"MaxSteps : {cfg.get('max_steps', DEFAULT_MAX_STEPS)}")
                print(f"Workspace: {WORKSPACE_DIR}")
                print(f".agents  : {AGENTS_DIR}")
                print(f"Tools    : {len(TOOLS_SCHEMA)} built-in")
                print(f"Auto-exec: {'on' if cfg.get('auto_exec', True) else 'off'}")
                print(f"Compact  : {'on' if cfg.get('compact_cards', True) else 'off'}")
                print(f"Verbose  : {'on' if cfg.get('verbose', False) else 'off'}")
                print(f"CWD      : {os.getcwd()}")
                continue
            if line == "/reset":
                history = [build_system_message()]
                LAST_CHECKLIST.clear()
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

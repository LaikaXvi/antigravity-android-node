#!/usr/bin/env python3
"""
atmosphere — Agentic Computing Shell for Linux (x86_64)

Doubles as a real system-wide terminal shell AND a multi-step agentic assistant
with:
  - Persistent `.agents/` workspace (`memory.md`, `diary.md`, `intentions.md`, `checklist.json`, `skills/`)
  - Multi-step reasoning checklists (`✓` done, `◐` in progress, `○` pending, `✗` failed)
  - Compact collapsed tool-output accordions (no raw command output spam; `/expand` to view raw)
  - Guaranteed final English prose summary (even if max steps is reached)
  - Direct bash execution for shell commands, `!cmd`, and `/sh cmd`

Usage:
  atmosphere                  Interactive agentic shell (also aliased as `atm`)
  atmosphere "your prompt"    Single-shot agentic prompt
  atmosphere -c "command"     Run a direct shell command
"""

import json
import os
import re
import readline  # noqa: F401 - enables history & arrow keys in input()
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "atmosphere"
DATA_DIR = Path(os.environ.get("ATMOSPHERE_HOME", Path.home() / ".local/share/atmosphere"))
AGENTS_DIR = DATA_DIR / ".agents"
MEMORY_FILE = AGENTS_DIR / "memory.md"
DIARY_FILE = AGENTS_DIR / "diary.md"
INTENTIONS_FILE = AGENTS_DIR / "intentions.md"
CHECKLIST_FILE = AGENTS_DIR / "checklist.json"
SKILLS_DIR = AGENTS_DIR / "skills"
HISTORY_FILE = DATA_DIR / "shell_history"
CONFIG_FILE = CONFIG_DIR / "shell.json"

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

SYSTEM_PROMPT = """You are Atmosphere, an agentic computing system living inside this Linux machine's terminal shell.
Your persistent state folder is located at: {agents_dir}
  - memory.md       (long-term facts remembered across sessions)
  - diary.md        (timestamped reflections/notes)
  - intentions.md   (ongoing goals)
  - checklist.json  (active multi-step task checklist)
  - skills/         (custom user skills)

Tools available:
- update_checklist(steps): track multi-step work as a checklist of {{title, status}} where status is "pending", "in_progress", "done", or "failed".
- run_shell(command, timeout): execute a bash command in the current working directory.
- read_file(path): read a UTF-8 file from anywhere on the filesystem.
- write_file(path, content): create or overwrite a file anywhere on the filesystem.
- list_dir(path): list directory entries.
- remember_memory(category, content): append a durable fact to .agents/memory.md.
- append_diary(note): append a reflection/log note to .agents/diary.md.

How to work:
1. For any multi-step task or investigation, call `update_checklist` first (marking the active step `in_progress`), and update it as steps finish (`done`).
2. Inspect and modify the system using tools directly—never guess.
3. ALWAYS finish by responding in clear, concise, direct English prose summarizing what you found or did. Do NOT dump raw command logs in your final reply.
4. If native tool calls aren't supported by the endpoint, emit JSON inside `<tool_call>{{...}}</tool_call>` tags.
"""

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

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "update_checklist",
            "description": "Show/update a live multi-step reasoning checklist with completion checkmarks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "description": "Full ordered list of steps.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "failed", "skipped"],
                                },
                            },
                            "required": ["title", "status"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command on this Linux machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run"},
                    "timeout": {"type": "integer", "description": "Timeout seconds (default 60)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file from the filesystem.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file on the filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_memory",
            "description": "Persist a durable cross-session fact into .agents/memory.md.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_diary",
            "description": "Append a note/reflection to .agents/diary.md.",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
            },
        },
    },
]

# Stores recent collapsed tool outputs for `/expand [n]`
LAST_TOOL_OUTPUTS: list[tuple[str, str]] = []
LAST_CHECKLIST: list[dict] = []


def ensure_agents_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AGENTS_DIR.mkdir(parents=True, exist_ok=True)
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    if not MEMORY_FILE.exists():
        MEMORY_FILE.write_text("# Atmosphere Long-Term Memory\n", "utf-8")
    if not DIARY_FILE.exists():
        DIARY_FILE.write_text("# Atmosphere Diary\n", "utf-8")
    if not INTENTIONS_FILE.exists():
        INTENTIONS_FILE.write_text("# Atmosphere Intentions\n", "utf-8")
    if not CHECKLIST_FILE.exists():
        CHECKLIST_FILE.write_text("[]\n", "utf-8")


def load_config():
    cfg = {
        "api_url": DEFAULT_URL,
        "api_key": DEFAULT_KEY,
        "model": DEFAULT_MODEL,
        "auto_exec": True,
        "verbose": False,
        "max_steps": 20,
    }
    if CONFIG_FILE.is_file():
        try:
            data = json.loads(CONFIG_FILE.read_text("utf-8"))
            if isinstance(data, dict):
                cfg.update({k: v for k, v in data.items() if v is not None})
        except Exception:
            pass
    return cfg


def save_config(cfg):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2) + "\n", "utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except Exception:
        pass


def build_system_message() -> dict:
    parts = [SYSTEM_PROMPT.format(agents_dir=AGENTS_DIR)]
    parts.append(f"Current working directory: {os.getcwd()}")
    if MEMORY_FILE.is_file():
        mem = MEMORY_FILE.read_text("utf-8", errors="replace").strip()
        if len(mem) > 32:
            parts.append(f"\n[Long-Term Memory]\n{mem[:2500]}")
    if INTENTIONS_FILE.is_file():
        intent = INTENTIONS_FILE.read_text("utf-8", errors="replace").strip()
        if len(intent) > 25:
            parts.append(f"\n[Ongoing Intentions]\n{intent[:1000]}")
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
    if stream:
        proc = subprocess.run(["/bin/bash", "-c", clean])
        return proc.returncode, "", ""
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c", clean],
            capture_output=True,
            text=True,
            timeout=max(1, min(300, int(timeout))),
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"Timed out after {timeout}s\n"
    except Exception as e:
        return 1, "", f"{e}\n"


def format_markdown_ansi(text: str) -> str:
    """Lightweight terminal formatting for **bold**, `code`, and markdown headings."""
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
            stripped = line.lstrip("#").strip()
            out_lines.append(f"{BOLD}{CYAN}{stripped}{RESET}")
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


def _record_and_print_accordion(label: str, raw_output: str, ok: bool, verbose: bool):
    LAST_TOOL_OUTPUTS.append((label, raw_output))
    if len(LAST_TOOL_OUTPUTS) > 30:
        LAST_TOOL_OUTPUTS.pop(0)
    idx = len(LAST_TOOL_OUTPUTS)
    lines = [ln for ln in raw_output.splitlines()]
    line_count = len(lines)
    icon = f"{CYAN}▸{RESET}" if ok else f"{RED}▸{RESET}"
    print(f"  {icon} {DIM}{label}{RESET} {DIM}({line_count} line{'s' if line_count != 1 else ''} · #{idx}){RESET}")
    if verbose and raw_output.strip():
        for ln in lines[:120]:
            print(f"    {DIM}{ln}{RESET}")
        if line_count > 120:
            print(f"    {DIM}… ({line_count - 120} more lines — /expand {idx}){RESET}")


def _short(s: str, n: int = 72) -> str:
    one = " ".join(s.strip().split())
    return one if len(one) <= n else one[: n - 1] + "…"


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
            try:
                CHECKLIST_FILE.write_text(json.dumps(LAST_CHECKLIST, indent=2) + "\n", "utf-8")
            except Exception:
                pass
            render_checklist(LAST_CHECKLIST)
            return f"checklist updated ({len(LAST_CHECKLIST)} step(s))"
        return "error: steps must be a list"

    if name == "run_shell":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return "error: empty command"
        if not auto_exec:
            ans = input(f"{YELLOW}[run_shell]{RESET} {cmd}\nExecute? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        code, out, err = run_shell_cmd(cmd, int(args.get("timeout", 60)), stream=False)
        combined = ""
        if out:
            combined += out
        if err:
            combined += ("" if not combined or combined.endswith("\n") else "\n") + f"stderr:\n{err}"
        label = f"Ran `{_short(cmd, 64)}` [exit {code}]"
        _record_and_print_accordion(label, combined or "(no output)", ok=(code == 0), verbose=verbose)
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
            _record_and_print_accordion(f"Read {p}", txt, ok=True, verbose=verbose)
            return txt[:20000] + ("\n…[truncated]" if len(txt) > 20000 else "")
        except Exception as e:
            _record_and_print_accordion(f"Read {p} [failed]", str(e), ok=False, verbose=verbose)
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
            _record_and_print_accordion(f"Wrote {p} ({len(content)} B)", content, ok=True, verbose=verbose)
            return f"wrote {len(content)} bytes to {p}"
        except Exception as e:
            _record_and_print_accordion(f"Wrote {p} [failed]", str(e), ok=False, verbose=verbose)
            return f"error: {e}"

    if name == "list_dir":
        p = Path(os.path.expanduser(str(args.get("path") or os.getcwd())))
        try:
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:150]]
            out = "\n".join(lines) if lines else "(empty)"
            _record_and_print_accordion(f"Listed {p}", out, ok=True, verbose=verbose)
            return out
        except Exception as e:
            _record_and_print_accordion(f"Listed {p} [failed]", str(e), ok=False, verbose=verbose)
            return f"error: {e}"

    if name == "remember_memory":
        cat = str(args.get("category", "General")).strip()
        content = str(args.get("content", "")).strip()
        if not content:
            return "error: empty memory"
        with MEMORY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"- [{cat}] {content}\n")
        _record_and_print_accordion(f"Remembered [{cat}]", content, ok=True, verbose=False)
        return f"saved to {MEMORY_FILE}"

    if name == "append_diary":
        note = str(args.get("note", "")).strip()
        if not note:
            return "error: empty note"
        with DIARY_FILE.open("a", encoding="utf-8") as f:
            f.write(f"\n- {note}\n")
        _record_and_print_accordion("Logged diary note", note, ok=True, verbose=False)
        return f"appended to {DIARY_FILE}"

    return f"error: unknown tool {name}"


def parse_xml_tool_calls(text: str):
    calls = []
    start_tag = "<tool_call>"
    end_tag = "</tool_call>"
    pos = 0
    while True:
        s = text.find(start_tag, pos)
        if s < 0:
            break
        e = text.find(end_tag, s + len(start_tag))
        if e < 0:
            break
        raw = text[s + len(start_tag):e].strip()
        pos = e + len(end_tag)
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
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "stream": False,
    }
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
    history.append({"role": "user", "content": prompt})
    steps = max(1, int(cfg.get("max_steps", 20)))
    tool_used = False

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
            print("Hint: start `atmosphere-engine` or set endpoint with `/url <http://host:port/v1>` and `/key <token>`.")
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

    # Always synthesize a final prose reply if max_steps was reached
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
        except Exception as e:
            print(f"{RED}[summary error]{RESET} {e}")


def print_help():
    print(f"""{BOLD}Atmosphere Agentic Shell{RESET} — type bash commands OR natural language!
  !<cmd> / /sh <cmd>   Force direct bash execution
  /expand [n]          Expand full raw output of tool accordion #n (default: latest)
  /plan                Show the current multi-step checklist
  /agents              Show path & contents of the .agents folder
  /verbose on|off      Toggle live raw tool output (default: off = compact accordions)
  /status              Check engine health & current config
  /url <endpoint>      Set OpenAI-compatible API base URL (saved)
  /key <api_key>       Set Bearer API key (saved chmod 600)
  /model <name>        Set model ID (saved)
  /auto on|off         Toggle auto-execution of agent tool calls
  /reset               Clear conversation memory
  /exit                Quit""")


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

    print(f"{CYAN}{BOLD}Atmosphere Agentic Shell{RESET}  {DIM}(.agents: {AGENTS_DIR}){RESET}")
    print(f"{DIM}Endpoint: {cfg['api_url']} · Model: {cfg['model']} · Accordions: on (`/expand` to inspect){RESET}")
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
                if LAST_CHECKLIST:
                    render_checklist(LAST_CHECKLIST)
                else:
                    print(f"{DIM}No active checklist.{RESET}")
                continue
            if line == "/agents":
                print(f".agents dir: {AGENTS_DIR}")
                for e in sorted(AGENTS_DIR.iterdir()):
                    print(f"  - {e.name}{'/' if e.is_dir() else ''}")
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
                print(f"\n{BOLD}▾ {label} (#{idx}){RESET}")
                print(raw.rstrip())
                print()
                continue
            if line == "/status":
                print(f"API URL  : {cfg['api_url']}  ({check_health(cfg)})")
                print(f"Model    : {cfg['model']}")
                print(f"API Key  : {'set' if cfg.get('api_key') else 'none'}")
                print(f".agents  : {AGENTS_DIR}")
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
                val = line[6:].strip().lower()
                cfg["auto_exec"] = val in ("on", "true", "1", "yes")
                save_config(cfg)
                print(f"auto_exec = {'on' if cfg['auto_exec'] else 'off'}")
                continue
            if line.startswith("/verbose "):
                val = line[9:].strip().lower()
                cfg["verbose"] = val in ("on", "true", "1", "yes")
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

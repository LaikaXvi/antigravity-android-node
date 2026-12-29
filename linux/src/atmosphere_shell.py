#!/usr/bin/env python3
"""
atmosphere — Agentic Computing Shell for Linux (x86_64)

Doubles as a real system-wide terminal shell AND a tool-calling AI prompt backed
by `atmosphere-engine` (http://127.0.0.1:8767) or any OpenAI-compatible endpoint
(e.g. Abliteration.ai, Ollama, vLLM).

Usage:
  atmosphere                  Interactive agentic shell (also aliased as `atm`)
  atmosphere "your prompt"    Single-shot agentic prompt
  atmosphere -c "command"     Run a direct shell command
"""

import json
import os
import readline  # noqa: F401 - enables history & arrow keys in input()
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "atmosphere"
DATA_DIR = Path(os.environ.get("ATMOSPHERE_HOME", Path.home() / ".local/share/atmosphere"))
HISTORY_FILE = DATA_DIR / "shell_history"
CONFIG_FILE = CONFIG_DIR / "shell.json"

DEFAULT_URL = os.environ.get("ATMOSPHERE_API_URL", "http://127.0.0.1:8767/v1").rstrip("/")
DEFAULT_KEY = os.environ.get("ATMOSPHERE_API_KEY", os.environ.get("AGY_API_KEY", ""))
DEFAULT_MODEL = os.environ.get("ATMOSPHERE_MODEL", "local")

SYSTEM_PROMPT = """You are Atmosphere, an agentic computing system living inside this Linux machine's terminal shell.
You have system-wide access through your tools:
- run_shell(command, timeout): execute any bash command in the current working directory.
- read_file(path): read a UTF-8 file from anywhere on the filesystem.
- write_file(path, content): create or overwrite a file anywhere on the filesystem.
- list_dir(path): list directory entries.

Be concise, direct, and grounded in actual tool output. When you need to inspect or change the system, call the appropriate tool immediately using JSON inside <tool_call>...</tool_call> tags:
<tool_call>{"name": "run_shell", "arguments": {"command": "uname -a"}}</tool_call>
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
]


def load_config():
    cfg = {
        "api_url": DEFAULT_URL,
        "api_key": DEFAULT_KEY,
        "model": DEFAULT_MODEL,
        "auto_exec": True,
        "max_steps": 8,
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
    if first in KNOWN_CMDS:
        return True
    return False


def run_shell_cmd(cmd: str, timeout: int = 60, stream: bool = False):
    clean = cmd.lstrip("!").strip()
    if not clean:
        return 0, "", ""
    # Handle bare cd inside the persistent shell process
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


def exec_tool(name: str, args: dict, auto_exec: bool = True) -> str:
    if name == "run_shell":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return "error: empty command"
        if not auto_exec:
            ans = input(f"\033[33m[run_shell]\033[0m {cmd}\nExecute? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        else:
            print(f"\033[36m$ {cmd}\033[0m")
        code, out, err = run_shell_cmd(cmd, int(args.get("timeout", 60)), stream=False)
        res = f"exit={code}\n"
        if out:
            res += out[:12000]
            if not out.endswith("\n"):
                res += "\n"
        if err:
            res += f"stderr:\n{err[:6000]}"
        if out:
            print(out.rstrip()[:2000])
        if err:
            print(f"\033[31m{err.rstrip()[:1000]}\033[0m")
        return res.strip()

    if name == "read_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        try:
            txt = p.read_text("utf-8", errors="replace")
            return txt[:20000] + ("\n…[truncated]" if len(txt) > 20000 else "")
        except Exception as e:
            return f"error: {e}"

    if name == "write_file":
        p = Path(os.path.expanduser(str(args.get("path", ""))))
        content = str(args.get("content", ""))
        if not auto_exec:
            ans = input(f"\033[33m[write_file]\033[0m {p} ({len(content)} bytes)\nWrite? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                return "declined by user"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, "utf-8")
            print(f"\033[32m[wrote]\033[0m {p} ({len(content)} bytes)")
            return f"wrote {len(content)} bytes to {p}"
        except Exception as e:
            return f"error: {e}"

    if name == "list_dir":
        p = Path(os.path.expanduser(str(args.get("path") or os.getcwd())))
        try:
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:150]]
            return "\n".join(lines) if lines else "(empty)"
        except Exception as e:
            return f"error: {e}"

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


def call_llm(cfg: dict, messages: list):
    url = cfg["api_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "tools": TOOLS_SCHEMA,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_health(cfg: dict) -> str:
    base = cfg["api_url"].rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    try:
        with urllib.request.urlopen(root + "/health", timeout=2.5) as resp:
            return f"online (HTTP {resp.status}) at {root}"
    except Exception as e:
        return f"unreachable at {root} ({e})"


def handle_agent_prompt(cfg: dict, history: list, prompt: str):
    history.append({"role": "user", "content": prompt})
    steps = max(1, int(cfg.get("max_steps", 8)))
    for _ in range(steps):
        try:
            resp = call_llm(cfg, history)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:400]
            print(f"\033[31m[LLM HTTP {e.code}]\033[0m {body}")
            history.pop()
            return
        except Exception as e:
            print(f"\033[31m[LLM error]\033[0m {e}")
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
                parsed_calls.append((tc.get("id", "call"), name, args))

        if not parsed_calls and "<tool_call>" in content:
            for idx, (name, args) in enumerate(parse_xml_tool_calls(content)):
                parsed_calls.append((f"xml_{idx}", name, args))

        if not parsed_calls:
            if content.strip():
                print(content.strip())
            history.append({"role": "assistant", "content": content})
            return

        history.append({"role": "assistant", "content": content, "tool_calls": native_calls} if native_calls else {"role": "assistant", "content": content})
        for call_id, name, args in parsed_calls:
            out = exec_tool(name, args, auto_exec=bool(cfg.get("auto_exec", True)))
            if native_calls:
                history.append({"role": "tool", "tool_call_id": call_id, "content": out})
            else:
                history.append({"role": "user", "content": f"[Tool result: {name}]\n{out}"})


def print_help():
    print("""\033[1mAtmosphere Agentic Shell\033[0m — type shell commands OR natural language!
  !<cmd> / /sh <cmd>   Force direct bash execution
  /status              Check engine health & current config
  /url <endpoint>      Set OpenAI-compatible API base URL (saved)
  /key <api_key>       Set Bearer API key (saved)
  /model <name>        Set model ID (saved)
  /auto on|off         Toggle auto-execution of agent tool calls
  /reset               Clear conversation memory
  /exit                Quit""")


def main():
    cfg = load_config()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    history = [{"role": "system", "content": SYSTEM_PROMPT + f"\nCurrent working directory: {os.getcwd()}\n"}]

    # CLI flags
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

    print(f"\033[36mAtmosphere Agentic Shell\033[0m  (engine: {check_health(cfg)})")
    print("Type any bash command OR talk naturally. `/help` for commands.")

    try:
        while True:
            cwd_label = os.getcwd().replace(str(Path.home()), "~")
            try:
                line = input(f"\033[32matm\033[0m \033[34m{cwd_label}\033[0m > ").strip()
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
            if line == "/status":
                print(f"API URL  : {cfg['api_url']}  ({check_health(cfg)})")
                print(f"Model    : {cfg['model']}")
                print(f"API Key  : {'set' if cfg.get('api_key') else 'none'}")
                print(f"Auto-exec: {'on' if cfg.get('auto_exec', True) else 'off'}")
                print(f"CWD      : {os.getcwd()}")
                continue
            if line == "/reset":
                history = [{"role": "system", "content": SYSTEM_PROMPT + f"\nCurrent working directory: {os.getcwd()}\n"}]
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
                print("Saved api_key.")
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

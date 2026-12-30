# Atmosphere Anywhere — Handoff Summary

**Repository:** `LaikaXvi/antigravity-android-node`
**Active Branch:** `windows-port`
**Latest Code Commit:** `27291f8` (`v0.7.2-1`)
**Antigravity Project:** `atmosphere-anywhere`

---

## Current State

### 1. Linux x86_64 Package (`atmosphere-node-0.7.2-1-x86_64.pkg.tar.xz`)
- Built and verified in `linux/dist/atmosphere-node-0.7.2-1-x86_64.pkg.tar.xz` (312 KB).
- SHA-256: `3c56eef93336e9b283176fea38913d3e694a8118fa26a37684db080223f93aa2`
- Public Google Drive file (updated in place on every release):
  - **File ID:** `1uoeDP-y2XTiTHMSXUMvhgFw7RiTk--bp`
  - **URL:** `https://drive.google.com/uc?export=download&id=1uoeDP-y2XTiTHMSXUMvhgFw7RiTk--bp`
- Prebuilt native binaries in `linux/build/`:
  - `linux/build/engine/atmosphere-engine`
  - `linux/build/atmosphere-pty`
  - `linux/build/atmosphere-py3`
  - `linux/build/libptyhelper.so`

### 2. Recent Fixes & Features (`linux/src/atmosphere_shell.py`)
- **`v0.7.2` (`27291f8`):**
  - Bare single-word built-ins (`help`, `pair`, `pair-token`, `serve`, `plan`, `steps`, `agents`, `prompt`, `memory`, `diary`, `intentions`, `skills`, `tools`, `expand`, `status`, `reset`, `export-agents`, `import-agents`) auto-prefix `/` inside the `atm` REPL instead of routing to the LLM.
  - `KeyboardInterrupt` handling inside `handle_agent_prompt()` so **Ctrl-C** aborts a running turn, resets `mind_state.phase = "IDLE"`, and returns to the prompt.
  - Added Android-compatible bridge endpoints:
    - `GET /node-info`, `GET /device`
    - `POST /auth/firebase-sync`, `POST /auth/login`, `POST /auth/register`, `POST /auth/logout`, `POST /auth/settings`
    - `GET /auth/me`, `GET /auth/check-username`, `GET /auth/accounts`
  - CORS `Allow-Headers` includes `X-API-Key, X-Atmosphere-Session`.
  - Persistent local accounts/sessions stored at `~/.local/share/atmosphere/accounts.json` (mode `0600`).
- **`v0.7.1` (`f089c16`):** Case-insensitive `Bearer`, `?token=`, `X-API-Key`, canonical `~/.local/share/atmosphere/node_token.txt`, 401 stderr log.
- **`v0.7.0` (`5c6acf0`):** 6-char remote pairing (`spoo.me`/`ntfy.sh`) and HTTP/SSE bridge for `https://http.spicandspamton.stream/chat` → `http://127.0.0.1:8766`.
- **`v0.6.x`:** Atmosphere Ops TUI (`TurnPanel` pinned checklist + `> Activity` box), readline ANSI wrap fix, auto-migration `max_steps=8` → `24`, overflow-safe header banner, bare shell/multi-line command detection, ambiguous-word + contraction guard.
- **`v0.5.0` (`50b8de6`):** Portable `.agents/` parity with Android/Windows, 27 tools, export/import.

### 3. Windows x64 Port
- Implemented on `windows-port` (through `c935591`: fixed backend entry path `src/index.js`, API method names, startup error dialog).
- Portable `.exe` uploaded to Google Drive ID: `1PIspdJe8YsosoPXdpfkTHyxilB-d17OS`.

### 4. Other Related Repo (separate)
- `LaikaXvi/atmosphere-minecraft` (Fabric 1.21.1): built JAR uploaded to Google Drive ID `1Kt8jKn7BV0rDThNxRSjpxIu9kPWTgogY`.

---

## Upgrade Command (Arch Linux)

```bash
curl -L -o ~/atmosphere-node-0.7.2-1-x86_64.pkg.tar.xz \
  "https://drive.google.com/uc?export=download&id=1uoeDP-y2XTiTHMSXUMvhgFw7RiTk--bp"
echo "3c56eef93336e9b283176fea38913d3e694a8118fa26a37684db080223f93aa2  $HOME/atmosphere-node-0.7.2-1-x86_64.pkg.tar.xz" | sha256sum -c
sudo pacman -U ~/atmosphere-node-0.7.2-1-x86_64.pkg.tar.xz
```

---

## Suggested Next Steps in Local IDE
1. Pull `windows-port` (`git fetch origin && git checkout windows-port && git pull`).
2. Test `atm` `v0.7.2-1` on the Arch Linux host:
   - Verify bare `pair`, `help`, `status` execute directly without hitting the LLM.
   - Verify Ctrl-C aborts an in-flight turn cleanly.
   - Re-pair / reconnect the Android app against `https://http.spicandspamton.stream/chat` and confirm `/node-info`, `/device`, and `/auth/firebase-sync` (or `/auth/login`) succeed.
3. Never commit or echo API keys/tokens (keep `~/.local/share/atmosphere/node_token.txt` and `accounts.json` at mode `0600`).

# Atmosphere for Windows x64 (16:9) — Port Contract

Source of truth for behavior: the Android app in `app/` and `native/atmosphere-engine/`.
Goal: same design language, same mechanics, same HTTP/SSE bridge (port 8766, Bearer auth),
same engine upgrades (Qwen4-RAM-Spec self-speculative drafting, hard max_cold budget,
batch-amortized verify, draft/verify ms telemetry, tokenizer indentation fixes, TQ kernels, etc).

## Stack
- Shell/UI: Electron + TypeScript. Single BrowserWindow, **locked 16:9** (`setAspectRatio(16/9)`,
  default 1280x720, min 960x540, resizable only proportionally), landscape desktop layout that keeps
  the Android app's palette, typography (Fira Code), components, animations and flows.
- Backend: Node (TypeScript) in the Electron main process / utility process. Ports Kotlin logic 1:1.
- Engine: native C++ `atmosphere-engine.exe` for Windows x64, spawned by backend, same CLI/JSON protocol as Android.
- Shell access: **Shizuku/proot/PTY replaced** by direct Windows execution: PowerShell (`pwsh`/`powershell.exe`)
  and cmd via `child_process`, interactive sessions via ConPTY (node-pty). Keep the same tool names
  (`run_command`, `adb_shell` -> alias to powershell, `/shizuku/exec` & `/shizuku/session/*` kept as
  compatible endpoints backed by ConPTY sessions). No root/ADB concept; no proot; python runs natively.
- Android-only pieces become Windows equivalents: ForegroundService -> tray + background main process,
  BootReceiver -> Windows login item (`app.setLoginItemSettings`), wake locks -> `powerSaveBlocker`,
  DocumentsProvider -> normal filesystem workspace under `%USERPROFILE%\Atmosphere\workspace`,
  data dir -> `%APPDATA%\Atmosphere`.

## Layout (all new code under `windows/`)
- `windows/engine/`  — Windows port of the C++ engine (CMake, mingw-w64 cross-build + MSVC-compatible).
- `windows/backend/` — TypeScript backend modules (1:1 file mapping from Kotlin, same names in camelCase files).
- `windows/ui/`      — renderer (HTML/CSS/TS) ported from `app.html` + `NativeChatController.kt`.
- `windows/shell/`   — Electron main/preload, window, tray, packaging (electron-builder NSIS), CI workflow.

## Rules
- Do NOT modify files outside `windows/` (except adding `.github/workflows/build-windows.yml`).
- Port ALL features and tests (use vitest for backend tests mirroring `app/src/test`).
- Keep protocol/JSON shapes identical so Atmosphere Slide-Out still works against the Windows node.
- Commit to the working tree only; no pushing. Write progress notes to `windows/PORT_STATUS.md` (your own section).

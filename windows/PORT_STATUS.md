# Atmosphere for Windows x64 — Port Status

## Shell, UI (16:9) & CI Workflow — Completed

### Summary
Finished wiring the 16:9 landscape desktop UI under `windows/ui/`, created the Electron desktop shell and IPC specification under `windows/shell/`, and added the Windows CI packaging workflow at `.github/workflows/build-windows.yml`. No files under `app/` or `windows/backend/` were modified.

### Files Created / Updated
- `windows/ui/index.html` — moved `desktop.css` link after the inline Android `<style>` block so desktop overrides cascade cleanly; fixed `@font-face` fallback to `FiraCode-Regular.ttf`.
- `windows/ui/desktop.css` — completed 16:9 landscape desktop layout: permanently docked `#convDrawer` sidebar (`296px`, compacting to `248px` at `<=1080px`), drag-region topbar, centered reading column (`#chat` + `.composer-wrap`), desktop `#setupSheet` overlay, centered `#authGateOverlay` card, hover/pointer polish, refined scrollbars, `#desktopToast`, and hidden Android-only controls (`#batteryOptBtn`, `#nativeUiRow`).
- `windows/ui/bridge-shim.js` — completed standalone mock `window.AndroidNode` mirroring all 26 methods from `MainActivity.kt`, full `applyNativeState` shape, mock console commands (`/models`, `/reload`, `/reset`, `/agy`), and toast feedback.
- `windows/shell/IPC.md` — documented full renderer→main IPC contract mirroring `MainActivity.kt`, main→renderer push events, and `NativeState` / `ShortPairState` / `PendingAttachment` schemas.
- `windows/shell/package.json` & `windows/shell/tsconfig.json` — Electron shell project config (TypeScript strict mode, `electron` ^34, `electron-builder` ^25).
- `windows/shell/electron-builder.yml` — NSIS x64 installer packaging config bundling `dist/`, `../ui`, `../backend/dist`, and `../engine/build/atmosphere-engine.exe`.
- `windows/shell/src/ipc.ts` — shared TypeScript types and IPC channel constants.
- `windows/shell/src/mockBackend.ts` — standalone mock backend with telemetry, node toggle, pairing code/URL helpers, short pair cache, attachment staging, and console handling.
- `windows/shell/src/preload.ts` — `contextBridge.exposeInMainWorld("AndroidNode", ...)` with synchronous `sendSync` for `consumePendingAttachment(id)` and event forwarding for `applyNativeState`, `appendConsoleLine`, `onShortPairState`, and `onNativeAttachmentReady`.
- `windows/shell/src/main.ts` — Electron main process with single-instance lock, `BrowserWindow` locked to 16:9 (`setAspectRatio(16/9)`, default `1280x720`, min `960x540`), programmatic system tray icon & menu, login item autostart (`app.setLoginItemSettings`), dynamic `powerSaveBlocker` (`prevent-app-suspension`), safe external URL handling, and full IPC handlers.
- `.github/workflows/build-windows.yml` — `windows-latest` CI workflow building `windows/engine` via CMake (`atmosphere-engine.exe`), building/testing `windows/backend`, building/packaging `windows/shell` NSIS x64 installer, and uploading the installer artifact.

### Verification
- `node --check windows/ui/bridge-shim.js && node --check windows/ui/emoji-map.js` — **passed** (`JS syntax OK`).
- `npm install --no-audit --no-fund --ignore-scripts` in `windows/shell/` — **passed** (406 packages installed).
- `npx tsc --noEmit && npm run build` in `windows/shell/` — **passed** cleanly with zero errors.
- Playwright 1280×720 headless Chromium check on `windows/ui/index.html`:
  - `Fira Code:loaded`, `bridgeOk: true`, `bridgeMethods: 26`, `drawerRect: 296×720`, `topbarRect: 984×52`, `bodyPaddingLeft: 296px`.
  - `PAGE_ERRORS: []`.
  - Visual screenshots verified clean for both auth gate and main 16:9 workspace (only console errors were expected `net::ERR_CONNECTION_REFUSED` from probing `http://127.0.0.1:8766` while offline).

### Next Step for Integration
- Swap `MockBackend` in `windows/shell/src/main.ts` for the live backend exported from `windows/backend/dist/` once backend integration is ready, and wire real QR PNG generation/decoding (`downloadQr` / `uploadNodeQr`).

---

## Native C++ Engine (`windows/engine/`) — Completed

### Summary
Finished porting `atmosphere-engine` (v0.3.0) to Windows x64 under `windows/engine/` without modifying `native/atmosphere-engine/`. All engine features from `CHANGELOG.md` are preserved intact (Qwen4-RAM-Spec self-speculative drafting, hard `max_cold` budget, batch-amortized verification, draft/verify ms telemetry, tokenizer indentation fixes, TQ kernels, sampler, request parsing, and agentic FSM).

### Files Created / Modified
- `windows/engine/src/gguf.hpp` & `windows/engine/src/gguf.cpp` — Win32 file mapping (`CreateFileW` UTF-8 wide path + `GetFileSizeEx` + `CreateFileMappingW` + `MapViewOfFile` / `UnmapViewOfFile` + `CloseHandle`), dynamic `PrefetchVirtualMemory` warmup, `QueryWorkingSetEx` page residency checks, and thread-safe positional `ReadFile` with `OVERLAPPED` (replacing `pread`). POSIX code retained under `#else` for Linux host tests.
- `windows/engine/src/opencl_backend.cpp` — dynamic OpenCL loader using `LoadLibraryA("OpenCL.dll")` + `GetProcAddress` on Windows with clean CPU fallback when unavailable.
- `windows/engine/src/simd_x86.hpp` & `windows/engine/src/simd_x86.cpp` — x86_64 AVX2/FMA/F16C SIMD kernels (`rms_norm_avx2`, `dot_f32_q8_0_blocks_avx2`, `mad_f32_q8_0_blocks_avx2`, `add_inplace_avx2`, `scale_inplace_avx2`, `dot_f32_avx2`, `f16_to_f32_batch_f16c`) with runtime `CPUID` + `OSXSAVE`/`XCR0` detection and per-function `__attribute__((target("avx2,fma,f16c")))` (GCC/mingw-w64) / per-file `/arch:AVX2` (MSVC).
- `windows/engine/src/kernels.cpp` — Win32 `GetProcessAffinityMask` / `SetThreadAffinityMask`, `YieldProcessor()`, and runtime dispatch into `simd_x86` kernels with scalar fallback.
- `windows/engine/src/model.cpp` — `GlobalMemoryStatusEx` for `avail_ram_mb()` (replacing `/proc/meminfo`) and `SetThreadPriority` for background warmup and KV snapshot writer threads.
- `windows/engine/src/main.cpp` — full Winsock2 port (`WSAStartup`/`WSACleanup`, `SOCKET`/`closesocket`, `DWORD` socket timeouts, `WSAPoll` for accept loop and `client_gone`, `SetPriorityClass`, `SetProcessAffinityMask`). `AF_UNIX` (`--uds`) is guarded out on Windows with a notice that HTTP/SSE TCP is used.
- `windows/engine/CMakeLists.txt` — C++20 build supporting mingw-w64 cross-compile (`-static -static-libgcc -static-libstdc++`, links `ws2_32 psapi kernel32`), MSVC (`/O2 /fp:fast`, per-file `/arch:AVX2` for `simd_x86.cpp`), and Linux host unit tests (`AGY_BUILD_TESTS`).

### Verification
- **Linux host build & unit tests:**
  ```
  cmake -S windows/engine -B windows/engine/build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DAGY_BUILD_TESTS=ON
  cmake --build windows/engine/build-host -j$(nproc)
  ctest --test-dir windows/engine/build-host --output-on-failure
  ```
  Result: **4/4 tests passed** (`request_parse_test`, `tokenizer_test`, `tq_kernel_test`, `sampler_test`, 0.04s total), zero errors/warnings.
- **Windows x64 mingw-w64 cross-compile:**
  ```
  cmake -S windows/engine -B windows/engine/build-win64 -G Ninja -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release -DAGY_BUILD_TESTS=ON
  cmake --build windows/engine/build-win64 -j$(nproc)
  ```
  Result: **zero compile/link errors**. Produced standalone 3.5 MB `PE32+ executable (console) x86-64, for MS Windows` (`atmosphere-engine.exe`) importing only `KERNEL32.dll`, `msvcrt.dll`, and `WS2_32.dll`, plus all 4 `.exe` test binaries.

### Known Gaps / Notes
- `build-win64` executables were cross-compiled on Linux and not executed under Wine/native Windows.
- MSVC build configuration is written into `CMakeLists.txt` (including per-file `/arch:AVX2` for `simd_x86.cpp`) and will be exercised on `windows-latest` CI.
- `AF_UNIX` binary IPC (`--uds`) is intentionally omitted on Windows in favor of HTTP/SSE over loopback TCP.
- Additional quantized dot-product kernels (e.g. `Q4_K`/`Q6_K`/`TQ*`) currently use their clean scalar paths on x86_64; adding dedicated AVX2 intrinsics for those is a straightforward future perf win.

---

## Backend Infrastructure (`windows/backend/`) — Completed

### Summary
Finished porting the infrastructure/backend Kotlin modules to strict TypeScript under `windows/backend/src/` without touching `app/` or the existing agent-logic files (`conversationalHarness.ts`, `executionChecklist.ts`, `mindJson.ts`, `mindStatusFormatter.ts`, `ports/windowsShell.ts`).

### Files Created
- `windows/backend/src/nodeLog.ts` — ring-buffer logger with listeners and decoupled console sink.
- `windows/backend/src/agyConsoleHandler.ts` — ANSI SGR-to-HTML formatter, noise filtering, deduplication, and event listeners.
- `windows/backend/src/nodeAccountStore.ts` — persistent accounts/sessions (`agy_accounts.json`, `agy_sessions.json`), RBAC, Firebase token lookup/sync, and strict unique username/tag enforcement.
- `windows/backend/src/nodeConversationStore.ts` — persistent group conversations, user roster with poisoned-duplicate scrubbing, typing indicators, and live in-progress turns.
- `windows/backend/src/agentMemoryStore.ts` — `MindState`, sleep/wake/passive recharge, `.agents/memory.md`, `.agents/diary.md`, `.agents/intentions.md`, rolling summaries, and transcript compaction.
- `windows/backend/src/pairingHelper.ts` — offline `atmpair://` / `/pair#` encoding/decoding, HMAC-SHA256 signed tunnel beacon payloads, and `spoo.me` / `ntfy.sh` / `dpaste.org` short-link relay.
- `windows/backend/src/cloudflareTunnelManager.ts` — `cloudflared.exe` / `cloudflared` manager for Quick and Named tunnels with backoff reconnects.
- `windows/backend/src/browserRelayClient.ts` — AES-256-GCM encrypted `ntfy.sh` browser DOM relay client.
- `windows/backend/src/ptyProcess.ts` — ConPTY/PTY wrapper using optional `node-pty` with safe `child_process.spawn` pipe fallback.
- `windows/backend/src/windowsShellManager.ts` — `WindowsShell` implementation (PowerShell / `cmd.exe` / POSIX fallback), `normalizeAdbInvocation`, and Shizuku-compatible stateless/session JSON APIs.
- `windows/backend/src/pythonRuntimeManager.ts` — native host Python 3 discovery, env setup (`PYTHON_SITE`, `PIP_TARGET`, `PYTHONUTF8`), and `ensureStdlibSiteLink`.
- `windows/backend/src/agyProcessManager.ts` — warm `agy` / `agy.exe` `--input-format stream-json --output-format stream-json` manager, direct CLI runner, and PTY OAuth auth flow.
- `windows/backend/src/localGgufManager.ts` — `.gguf` discovery, `atmosphere-engine.exe` / `llama-server.exe` spawning on `127.0.0.1:8767`, perf profiles, and Abliteration.ai config.
- `windows/backend/src/bridgeHttpServer.ts` — zero-dependency Node `http` + SSE bridge server (port `8766`, Bearer auth) with all core endpoints and `/shizuku/*`, `/adb/*`, `/proot/*` compatible aliases.
- `windows/backend/src/index.ts` — barrel exports and `createAtmosphereBackend()` orchestrator wiring all managers together.

### Tests Created (`windows/backend/test/`)
- `accountIsolationAndUniqueness.test.ts` (3 tests)
- `updateReconnect.test.ts` (4 tests)
- `windowsShell.test.ts` (2 tests)
- `pythonRuntime.test.ts` (2 tests)

### Verification
- `npx tsc --noEmit` in `windows/backend`: **0 errors in all 15 new source files and 4 new test files.** (Pre-existing errors remain only in the other owner's agent-logic files: `conversationalHarness.ts`, `dependencyAndLearningHarness.ts`, `minecraftWorldBridge.ts`, `thoughtChainFramework.ts`.)
- `npx vitest run test/accountIsolationAndUniqueness.test.ts test/updateReconnect.test.ts test/windowsShell.test.ts test/pythonRuntime.test.ts`: **4/4 test files passed, 11/11 tests passed (1.69s).**

---

## Agent & Intelligence Modules (`windows/backend/`) — Completed

### Summary
Finished porting all agent/intelligence Kotlin modules to strict TypeScript under `windows/backend/src/` and all 9 matching vitest suites under `windows/backend/test/` without touching `app/` or any Backend Core infrastructure files.

### Files Created / Updated (`windows/backend/src/`)
- `mindTypes.ts` — shared `MindState`, `createDefaultMindState`, `isMindSleeping`, `formatHumanDuration`, and `partOfDayLabel`.
- `mindJson.ts` — updated `optJSONObject` to support both string keys and numeric array indices.
- `conversationalHarness.ts` — added missing `extractPrefetchUrl` and appended `SolveDepth` + `classifySolveDepth`.
- `thoughtChainFramework.ts` — logic-chain scratchpad tool (`logic_chain`), multi-thought clause decomposition, saturated motif detection, proportional turn pacing, and anti-spiral paragraph compaction.
- `interpretationEngine.ts` — emotional weight, tone, mood, connection delta, and memory echo interpretation engine.
- `workspaceFileSearch.ts` — symlink-safe, bounded, binary-skipping BFS directory listing and file/content search (skips `node_modules`, `.git`, `.agents/pkg`).
- `extensibleToolManager.ts` — Windows-native `.agents/tools/`, `.agents/man/`, `.agents/bin/` manager with built-in man pages and `pip`/`npm`/`winget`/`script`/`mcp` installs (no proot/pacman).
- `dependencyAndLearningHarness.ts` — `check_dependencies`, `ask_user`, `learn_from_answer`, alias resolution, persistent request matching, and reply capture.
- `ablAgent.ts` — OpenAI-compatible remote agent loop with tool calls, fallback XML parsing, `ExecutionChecklist`, and anti-spiral compaction.
- `autonomousMindLoop.ts` — `CognitivePhase`, `PulseDecision`, logarithmic interval slider mapping, `computeBoredom`, `pickSubconsciousMinecraftTic`, and `decideNextPulse` (sleep recharge + thermal/battery guardrails).
- `agenticToolkit.ts` — shared Windows tool registry & executor using `ports/windowsShell.ts` (PowerShell alias for `adb_shell`, Python/bash auto-repair, and PowerShell `.ps1` syntax validation via `Parser::ParseFile`).
- `localGgufAgent.ts` — local `atmosphere-engine` agent loop mirroring `ablAgent.ts`.
- `sensesToolkit.ts` — `inspect_image`, `edit_image`, `speak`, `transcribe_audio`, `train_voice` tool adapter and canonical aliases.
- `imageProcessor.ts` — pure-TS RGB color naming and pixel/composition stats (`classifyColorName`, `analyzePixels`) plus desktop adapter hooks.
- `multimodalGenerator.ts` — `generate_image` / `generate_audio` (including pure-TS WAV synth fallback) with safe workspace output paths.
- `voiceProfile.ts` — `ClipTraits`, `VoiceProfile`, `VoiceAcoustics` (RMS, autocorrelation F0, syllable rate, WAV encoding, `speakableText`, `chunkForSpeech`).
- `voiceEngine.ts` — desktop voice settings, profile persistence, training, and optional platform playback/decoding hooks.
- `onnxVoiceEngine.ts` — `PiperVoiceConfig`, `PiperCodec`, radio FX DSP, and optional dynamic `import('onnxruntime-node')` so Linux tests run without native deps.
- `minecraftWorldBridge.ts` — reverse-RPC `/mc/sync`, `/mc/result`, `/mc/event` bridge, persistent `mc_goal` play goals, and full tool definitions.

### Tests Created (`windows/backend/test/`)
- `conversationalHarness.test.ts` (8 tests)
- `dependencyAndLearningHarness.test.ts` (3 tests)
- `groupChatAndRuntime.test.ts` (3 tests)
- `mindAgency.test.ts` (6 tests)
- `onnxVoiceEngine.test.ts` (4 tests)
- `senses.test.ts` (4 tests)
- `temporalAndTurnPacing.test.ts` (4 tests)
- `thoughtChainAndMinecraftBridge.test.ts` (3 tests)
- `workspaceFileSearch.test.ts` (3 tests)
- Verified existing `executionChecklist.test.ts` (3 tests)

### Verification
- `npx tsc --noEmit` in `windows/backend`: **0 errors across the entire project.**
- `npx vitest run` in `windows/backend`: **14/14 test files passed, 52/52 tests passed (3.11s).**


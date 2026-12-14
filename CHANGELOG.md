# Changelog

All notable changes to **Atmosphere** and the custom **`atmosphere-engine`** runtime are documented here.

---

## [v2.0.0-atmosphere-engine.51] — Native C++ `atmosphere-engine` v0.3.0 Systematic 5-Stage Atmosphere Problem-Solving Loop

### Added & Improved
- **Native C++20 `atmosphere-engine` v0.3.0 Agentic Primitives (`native/atmosphere-engine/src/agentic_fsm.hpp`, `model.hpp`, `model.cpp`, `main.cpp`):**
  - **Pinned-Head KV Context Compaction:** Deep multi-step loops compact middle history tokens while keeping the system prompt / tool schema head pinned (`[0, keep_head)`) and preserving flash KV prefix hits.
  - **`agy_mode` Streaming Output State Machines:** Added `ToolJsonFsm` (`"tool_json"`, tracks RFC-8259 brace depth, auto-escapes raw `\n`/`\r`/`\t` inside string values, stops at exact root `}`), `CodeTagGuard` (`"code_tag"`, drops leaked opening Markdown fences right after `<write_file ...>`), and `PlanModeGuard` (`"plan"`, fast `<plan>` cutoff).
- **Stage 1 — Early Disambiguation & Parallel Explore (`ConversationalHarness.kt`, `LocalGgufAgent.kt`):**
  - Added `SolveDepth` classification (`INSTANT`, `DIRECT_TOOL`, `STANDARD`, `DEEP_SYSTEMATIC`), early workspace disambiguation when ambiguous mutations target multiple unspecified files, and concurrent `CompletableFuture` Explore probes.
- **Stage 2 & 3 — Explicit `Plan -> Execute` Split, Context Isolation & Parallel Reads:**
  - `DEEP_SYSTEMATIC` coding/architecture tasks now run a fast KV-cached `<plan>` decomposition pass with `Verify:` and `Re-plan if:` triggers before executing tools under `agy_mode`, compacting noisy tool outputs via `compactToolObservation()` and running read-only batches in parallel.
- **Stage 4 & 5 — Empirical Verification, Root-Cause Re-Plan Escalation & Persistent Learned Memory:**
  - Added `diagnoseFailure()` root-cause classifier (`SYNTAX_ERROR`, `MISSING_MODULE`, `MISSING_CLI`, `WRONG_API_SIGNATURE`, `ANDROID_SANDBOX_PATH`, `INTERACTIVE_EOF`, `ASSERTION_OR_LOGIC`), automatic top-level `if __name__ == "__main__":` repair for zero-output scripts, KV-rolled-back Re-plan escalation (`Re-plan Diagnosis`), verified-vs-unverified grounded provenance, and `.agents/learned_memory.json` persistence for discovered Python APIs and Android fallbacks.
- Aligned `Planning -> Planned` / `Re-planning -> Re-planned` labels in `app.html` & `NativeChatController.kt`, and added JVM unit tests covering Stages 1–5.

---

## [v2.0.0-atmosphere-engine.50] — Package Install-and-Run Flows, Module API Introspection & `$PYTHON_SITE/bin` Shims

### Fixed & Improved
- **Pip Install-and-Use Intent Decomposition (`ConversationalHarness.kt`):**
  - Natural requests combining a `pip` install with console output (*"can you use pip to install cowsay to print a cow in the console?"*) now decompose into a real multi-step workflow (`Explore & Strategy` -> `pip install cowsay` -> `run_python` -> grounded summary) instead of falling into a bare shell turn.
  - Pure package install requests (*"can you use pip to install cowsay?"*) execute deterministically via `directActionFor` (`pip install --prefer-binary --no-input cowsay`), while generic capability questions (*"Can you use pip to install a package?"*) still return fast plain answers.
- **Bare `pip` Guard, POSIX CLI Shims & Skill Hint Fix (`LocalGgufAgent.kt`):**
  - `run_command` now rejects bare `pip`/`pip3` invocations instead of returning exit code `0` with usage text, removes unescaped quotes from `[Skill hint: self-extend]`, parses YAML folded/block-scalar `SKILL.md` descriptions cleanly (fixing `self-extend (>-)`), and exposes `$PYTHON_SITE/bin` console scripts as POSIX shell functions so `pip`-installed CLIs work under Android's `noexec` `/data` policy.
- **Module API Introspection & Multi-Line Output Preservation (`LocalGgufAgent.kt`, `ConversationalHarness.kt`):**
  - Explore now discovers already-installed site-packages mentioned by name and inspects callable signatures (`Module API — <pkg>: ...`) so small 4B models use exact APIs instead of guessing.
  - Added dedicated `run_python` recovery for `ModuleNotFoundError` and wrong-API errors, and preserved full multi-line ASCII/script output in `buildGroundedSummary` after `pip install` + execution turns.
- Added JVM unit tests covering `pip` install-and-run decomposition, pure `pip install` direct actions, bare `pip` rejection, Explore API briefs, and multi-line `cowsay` output formatting.

---

## [v2.0.0-atmosphere-engine.49] — Tokenizer Indentation Preservation, Atomic Syntax Auto-Repair & True Explore Phase

### Fixed & Improved
- **C++ Engine Multi-Space Indentation Decoding (`native/atmosphere-engine/src/tokenizer.hpp`, `tokenizer.cpp`):**
  - Fixed a bug where `Tokenizer::init` classified `token_type == 4` (`USER_DEFINED`) tokens into `special_ids_` and `decode_token()` returned `""` for all of them — silently stripping Gemma multi-space indentation tokens (`▁▁▁▁`) and causing `IndentationError` on generated Python code.
  - Separated `hidden_control_ids_` from prompt matching `special_ids_`, preserved `<tool_call>`/`</tool_call>` and all indentation tokens during decode, and added a greedy multi-metaspace collapse pass in `encode_segment_spm()`.
- **True Explore & Resource-Acquisition Phase (`ConversationalHarness.kt`, `LocalGgufAgent.kt`):**
  - Upgraded the Explore phase to check requested CLI binaries against actual device `PATH` (mapping missing tools like `jq`, `sqlite3`, `curl`, `zip` to bundled Python/tool alternatives), detect requested Python libraries beyond a fixed list, inspect matching workspace data files (e.g. `.csv`, `.json`, `.log`, `.txt`) with compact previews, install missing pure-Python wheels or provide stdlib alternatives, and pre-fetch URLs/web search context when requested before writing code.
- **Hardened Auto-Repair, Tool Parsing & Atomic File Rollback (`ConversationalHarness.kt`, `LocalGgufAgent.kt`, `app.html`):**
  - Expanded Python/Bash auto-repair to recover missing block colons, Python-2 `print "..."`, unclosed trailing quotes/parens, lost indentation, tabs, smart quotes, leaked prose/fences, and unclosed `if`/`do` blocks.
  - Added `repairMalformedToolJson`, relaxed `<write_file file=...>`, `<write_file path=hello.py>`, and triple-quoted Pythonic call parsing, bumped prefill `max_tokens` to `384`, raised retry temperature, and allowed 1 retry of failed tool calls before duplicate-call termination.
  - Added atomic file rollback so unrepairable `write_file`/`edit_file` attempts never leave broken syntax on disk, and hid failed edits from the green `Edited 1 file` card in `app.html`.
- **Instant Tool Inventory Replies (`LocalGgufAgent.kt`):**
  - Tool-list questions (*"Can you list your current tools?"*) now answer in milliseconds directly from live runtime capabilities and installed skills without a 31s prefill or stray empty bullet.
- Expanded JVM unit tests (`ConversationalHarnessTest.kt`) covering CLI/stdlib fallbacks, workspace file discovery, missing-colon/quote repairs, malformed tool JSON recovery, and lenient `<write_file>` tags.

---

## [v2.0.0-atmosphere-engine.48] — Explore Phase, Local Syntax Auto-Repair & Automatic Resource Acquisition

### Added & Fixed
- **Local syntax auto-repair (`ConversationalHarness.kt`, `LocalGgufAgent.kt`):** When a written `.py`/`.sh` file fails its syntax check, the harness now tries deterministic repairs before failing — re-indenting Python whose block indentation was lost (the `IndentationError: expected an indented block` failure), expanding tabs, normalizing smart quotes, stripping leaked prose/Markdown fences, and closing unbalanced `if`/`fi` and `do`/`done` in Bash. The first candidate that passes `ast.parse` / `sh -n` is kept. Existing broken scripts are repaired and re-run directly on "can you run it?".
- **Clearer syntax errors:** Remaining errors are reported as a short `IndentationError: … (line N)` with the numbered file contents instead of a long internal traceback, so the model can fix the exact line.
- **Explore phase:** Before writing or changing code, the agent now runs a quick "Explore workspace and tools" step that checks which runtimes are available, which requested Python packages are installed, and whether a requested language runtime (Node.js, Ruby, Go, …) is missing. It then gives the model a short brief of its real options and how to work around anything missing.
- **Automatic resource acquisition:** Missing third-party packages (from the request, the code's imports, or a `ModuleNotFoundError` at runtime) are installed with `pip install --only-binary=:all:` and the script is re-run. If a package can't be installed on Android, the model is told to rewrite using a specific standard-library alternative (e.g. `requests` → `urllib.request`).
- **Web research on stubborn errors:** If a runtime error survives the first fix, the harness searches the web for the error and feeds the results into the next fix attempt.
- Added a correctly indented `<write_file>` example to the tool instructions and expanded JVM unit tests (indentation repair, prose/fence stripping, Bash block closing, import/library detection, explore brief).

---

## [v2.0.0-atmosphere-engine.47] — Direct Tool Execution, Tool-Verified Replies & Accurate Multi-Step Checklist

### Fixed & Improved
- **Direct (model-free) tool actions (`ConversationalHarness.kt`, `LocalGgufAgent.kt`):** When the user's words already fully determine the action — listing a folder, reading a named file, checking device status, running an explicit command (`run ls -la`), or "Will that actually run?" on a known script — the harness now runs the tool immediately with exact arguments and replies from the real output, skipping the slow and error-prone tool-selection generation round (seconds instead of ~1 minute).
- **Harness-driven script verification:** After a `.py`/`.sh` file is written, the harness itself runs `python3 <file>` / `bash <file>` instead of asking the model to emit the command, removing a full model round and eliminating wrong or invented commands. Failures automatically trigger a corrective rewrite and re-run (up to 2 fixes).
- **No more hallucinated or echoed final answers:** Final replies after tool use are now buffered and checked against what actually happened. Echoes of earlier answers (e.g. repeating the previous file listing after creating `test.py`) and claims about files that were never touched are replaced by a factual summary built from the real tool results (file written, line count, functions, command, exit code, output).
- **Accurate live checklist:** Replaced the two competing plan generators with one tracker that advances the planned steps in place as real tools run, inserts retry/fix steps where they actually happen, keeps a single active step, and drops steps that never ran — so the card no longer renames or reorders itself mid-turn.
- **`/workspace` path handling:** `/workspace`, `~` and `./` paths from the model now resolve to the real workspace directory.
- Expanded JVM unit tests for direct actions, shell-command extraction, reply formatting, grounded summaries, and the screenshot echo case.

---

## [v2.0.0-atmosphere-engine.46] — Conversational Prose-to-Code Harness (`ConversationalHarness`), Raw `<write_file>` Authoring, Auto-Syntax & Execution Verification

### Added & Improved
- **Conversational Prose-to-Code Decomposition (`ConversationalHarness.kt`, `LocalGgufAgent.kt`):**
  - Added a dedicated, unit-tested `ConversationalHarness` layer that maps regular everyday conversational verbiage (*"Create a test python file"*, *"Will that actually run?"*, *"Can you make something that converts Celsius to Fahrenheit?"*, *"Actually make it handle negative numbers too"*, *"Turn that into a bash script instead"*, *"Show me what you wrote"*) into concrete multi-step file, code, and shell actions without breaking casual chat or conceptual questions.
  - Eliminated multi-turn context amnesia: prior assistant tool actions (`[Tools used: ...]`) are now preserved in conversation history, and compact grounded `[Workspace files]` + `[Active file]` contents are injected on the current turn (keeping the system prompt 100% static so KV-cache prefix reuse remains hot).
- **Zero-JSON-Escaping `<write_file>` & `<edit_file>` Code Authoring (`LocalGgufAgent.kt`, `ConversationalHarness.kt`):**
  - Added native raw-code `<write_file path="...">...</write_file>` and `<edit_file path="..."><target>...</target><replacement>...</replacement></edit_file>` tags with automatic Markdown fence stripping, streaming tag suppression, higher `max_tokens` (960) for multi-line code, and removal of the premature `\n\n` stop sequence that was truncating multi-line scripts into 1-line stubs.
- **Automatic Static Syntax Checking, Execution Verification & Self-Correction (`LocalGgufAgent.kt`):**
  - `write_file` and `edit_file` now reject empty/comment-only Python/Bash stubs and automatically run fast static syntax checks (`python3 -B -c "import ast..."` for `.py`, `/system/bin/sh -n` for `.sh`/`.bash`), automatically triggering a corrective rewrite if syntax fails.
  - Newly written or modified runnable scripts are automatically verified via `run_command` (`python3 <file>` / `bash <file>`), with interactive `input()`/`EOFError` handling hints and automatic bug-fix + re-verification retries when execution fails.
  - Replaced the `"Evaluate this output"` tool-result prompt wording (which caused 4B models to parrot *"Here's the output, ready for your evaluation!"*) and added a degenerate echo-reply guard.
- **Automated JVM Unit Tests (`ConversationalHarnessTest.kt`, `build-apk.yml`):**
  - Added JUnit tests covering conversational build requests, verification follow-ups, iterative edits, language switches, raw `<write_file>`/`<edit_file>` parsing, stub/echo detection, and workspace context grounding, executed on every CI build via `gradle testDebugUnitTest`.

---

## [v2.0.0-atmosphere-engine.45] — Live Web Search (`web_search` & `fetch_url`), Executable Bash Scripts & Extensible `PATH`

### Added & Improved
- **On-Device Web Search & Page Reading (`LocalGgufAgent.kt`, `AgyConsoleHandler.kt`):**
  - Added `web_search(query)` (zero-API-key DuckDuckGo HTML search with automatic Wikipedia Search API fallback) and `fetch_url(url)` (clean readable text extraction from any HTTP/HTTPS page) so local models can research unfamiliar or up-to-date subjects and chain `web_search` → `fetch_url` in multi-step reasoning.
  - Added `[web]` cyan tracing in AGY Console and automatic routing/prefill for web lookups and URLs.
- **Bash Script Execution & Extensible Runtime `PATH` (`LocalGgufAgent.kt`):**
  - Automatically marks newly written `.sh`, `.bash`, and `#!` scripts executable in `write_file`, routes follow-up `"run it"` on `.sh`/`.bash` files through bundled `bash <file>`, and extends `findRecentWorkspaceFile` to cover `.sh`, `.bash`, `.zsh`, `.rb`, `.lua`, `.go`, `.rs`, `.ts`, `.sql`, `.toml`, etc.
  - Added `$PYTHON_SITE/bin` and `$AGY_WORKSPACE/.agents/bin` to subprocess `PATH` so CLI tools and pure-Python language interpreters installed later via `pip` are immediately runnable in `run_command`.

---

## [v2.0.0-atmosphere-engine.44] — Follow-Up File Context (`to it` / Recent File), Unexecuted-Action Guard & Self-Correcting `edit_file`

### Fixed & Improved
- **Recent-File Pronoun & Code-Edit Routing (`LocalGgufAgent.kt`):**
  - Added `findRecentWorkspaceFile()` to track the most recently created/edited/read file across recent turns (e.g., `test.py`) and expanded action/target matching for coding edits (`add`/`put`/`insert`/`implement`/`fix` + `function`/`method`/`class`/`code`/`console`/`to it`/`in it`/`run it`).
  - Follow-ups like *"Can you add a small function to it that says hello into the console?"* now automatically target `test.py` via `write_file` / `edit_file` instead of replying in plain text.
- **Unexecuted-Action Self-Correction Guard (`LocalGgufAgent.kt`):**
  - If the model responds with an action claim/promise (*"Okay, I've added..."*, *"I'll add..."*, *"I've updated..."*) while 0 tools have executed, the harness holds the prose, catches the unexecuted claim, and immediately forces a real `<tool_call>` step on the target file.
- **Self-Correcting `edit_file` Context (`LocalGgufAgent.kt`):**
  - When `edit_file` cannot find `target`, it now returns the file's actual current contents (up to 2,000 chars) so the agent can immediately retry with exact target text or `write_file` on the next step.

---

## [v2.0.0-atmosphere-engine.43] — Atmosphere Multi-Step Checklist Card, Plain Shimmering Status, Collapsed Tool Steps & Centered Square Stop Button

### Added & Improved
- **Atmosphere-Style Live Multi-Step Checklist Card (`LocalGgufAgent.kt`, `NodeConversationStore.kt`, `BridgeHttpServer.kt`, `app.html`, `NativeChatController.kt`):**
  - Added a rounded bordered multi-step checklist card rendered directly above the shimmering status line (with pulsing 2×2 4-dot `in_progress` indicator, hollow circle `pending`, checkmark `done`, and `✕` `failed` icons) in both Classic Web UI and Native Android UI.
  - Added `update_plan` tool + automatic multi-step plan synthesis & live step tracking whenever the agent chains multiple problem-solving steps, plus conversation persistence (`steps`).
- **Plain-Wording Shimmering Status & Collapsed-by-Default Steps (`LocalGgufAgent.kt`, `app.html`, `NativeChatController.kt`):**
  - Replaced verbose engine phase telemetry (`Prefilled N tokens...`, `Model warm...`) in chat bubbles with calm, plain-worded Atmosphere status updates (`Starting up…`, `Thinking…`, `Analyzing…`, `Working…`) while keeping full engine/tool logs in AGY Console.
  - Added a real `LinearGradient` sweeping shimmer animation (`ShimmerTextView`) in Native Android UI matching `app.html`'s `.work-shimmer`.
  - Kept both the work summary group and individual tool call steps **collapsed by default** (tap to expand on demand).
- **Multi-Step Problem Solving & Self-Correction (`LocalGgufAgent.kt`):**
  - Updated system prompt and post-tool feedback prompts so the agent evaluates each tool output, diagnoses failures, chains corrective steps (`list_dir`, fix & re-run code, `pip install`, etc.), and suppresses raw `<tool_call>` JSON flashes across chained steps (`stopOnCompleteToolCall` + `holdAllProseDeltas`).
- **Proper Centered Square Stop Button (`app.html`, `NativeChatController.kt`):**
  - Swapped the red up-arrow during generation for a crisp centered rounded square (`■` SVG in Classic Web UI; custom vector `SendStopButtonView` in Native Android UI) on the red circular stop button.

---

## [v2.0.0-atmosphere-engine.42] — Fixed Truncated Tool-List Replies (`abortOnToolCall` + Bullet Prefill & Inventory Safeguard)

### Fixed
- **Fixed `"Here's a list of my tools!"` Mid-Response Cutoff (`LocalGgufAgent.kt`):**
  - Removed premature `abortOnToolCall` stream termination on capability/tool-list questions, which was aborting the stream right after `"Here's a list of my tools!"` whenever Gemma-3 started mentioning `<tool_call>` syntax.
  - Added bulleted `assistant_prefill` (`"Here are my on-device tools:\n- "`) at `temperature = 0.25` for tool-list questions plus an automatic completeness safeguard so all 11 on-device tools and installed skills are always listed accurately.

---

## [v2.0.0-atmosphere-engine.41] — Live AGY Console Tool Tracing, Honest Python Subprocess Error Detection & Auto-Expanded Execution Output

### Fixed & Added
- **Live AGY Console Visibility for Local Tool Execution (`LocalGgufAgent.kt`, `AgyConsoleHandler.kt`):**
  - Streamed every local tool invocation (`[tool]`), Python stdout/stderr (`[python]`), shell stdout/stderr (`[sh]`), and real exit status + duration directly into `NodeLog` / `AgyConsoleHandler` so the AGY Console visibly traces every on-device command and script in real time (with `isNoisyLine()` bypassed for `[tool]`/`[python]`/`[sh]` lines).
- **Eliminated False `Exit code 0` Python Reports (`LocalGgufAgent.kt`):**
  - Exported `PYTHONUNBUFFERED=1` in subprocess environments so Python output flushes immediately.
  - Rejected comment-only or bare-literal no-op Python snippets (`# ...`, `"npm"`, `pass`) instead of silently returning `Exit code 0 (no output)`.
  - Detected swallowed subprocess failures inside Python scripts (`not found`, `No such file or directory`, `Traceback`, `ModuleNotFoundError`, `Permission denied`) and flagged them as errors (`ok = false`) rather than reporting a misleading `Exit code 0`.
  - Excluded prompts mentioning unavailable runtimes (`npm`, `node`, `npx`, `yarn`, `pnpm`, `apt`, `brew`, `docker`) from `run_python` prefill routing so they never get wrapped as a no-op Python call.
- **Auto-Expanded Tool Output in Chat UI (`NativeChatController.kt`, `app.html`):**
  - Automatically expanded tool detail boxes for `run_python`, `run_command`, `device_info`, and failed tools in both Native Android UI and Classic Web UI so the exact code/command and real output are immediately visible inside chat.

---

## [v2.0.0-atmosphere-engine.40] — Ultra-Compact Tool Prompt, Instant Balanced-JSON Cutoff & Clean Tool-Result Synthesis

### Fixed & Improved
- **Slashed Turn-1 Prompt Size ~3.5× & Fixed Echo Regression (`LocalGgufAgent.kt`):**
  - Removed fake `<system>` / `<tools>` XML wrappers and verbose per-tool JSON examples (which bloated Turn 1 to 512 tokens / 51s and caused Gemma-3-4B to copy-complete tool docs or echo `"User: Hello?"`).
  - Replaced with a ~145-token natural-language tool guide (`list_dir(path)`, `run_python(code)`, `device_info()`, etc.) listing skill names concisely, cutting Turn-1 prefill ~3–4× while keeping full tool awareness warm in KV cache.
- **Instant Balanced-JSON Tool-Call Cutoff & Canonical Tool History (`LocalGgufAgent.kt`):**
  - Added `stopOnCompleteToolCall` to `callLlamaServerStream()`: as soon as a prefilled `<tool_call>{...}` reaches a complete balanced JSON object, streaming stops immediately instead of decoding 30+ trailing tokens of prose.
  - Stored canonical `<tool_call>{"name":...,"arguments":...}</tool_call>` JSON in conversation history so Step-1 prefill stays clean and compact.
- **Clean Step-1 Tool-Result Synthesis (`LocalGgufAgent.kt`):**
  - Rewrote Step-1 tool-result prompts to `Tool output from <name>(<args>) (succeeded/failed): ... Summarize this result clearly for the user in 1-2 helpful sentences.` (removing the quoted raw user prompt at the end that caused 2-word echo replies like `"Run python"`).

---

## [v2.0.0-atmosphere-engine.39] — Non-Blocking Subprocess Execution, First-Class `run_python` & `device_info` Tools, and Smarter Tool Context

### Fixed & Added
- **Fixed Infinite `run_command` Subprocess Deadlock (`LocalGgufAgent.kt`):**
  - Previously, `executeTool("run_command")` kept child stdin open and called `inputStream.readText()` synchronously *before* `waitFor(45s)`, causing bare interactive commands (like `python3`) to hang indefinitely and ignore both the timeout and the Stop button.
  - Replaced with a non-blocking, cancelable `runSubprocess()` runner that closes child stdin immediately, drains combined stdout/stderr on a capped background thread, polls every 250 ms for user cancellation (`■`), enforces strict timeouts (25s normal / 90s `pip install`), and guards bare interactive REPL commands (`python3`/`bash`/`sh`) with an immediate actionable error hint.
  - Exposed POSIX `pip()` / `pip3()` shell functions inside `run_command` (`"$PYTHON_BIN" -m pip "$@"`) so `pip install <pkg>` works directly without Android `noexec` script issues.
- **First-Class `run_python` & `device_info` Tools (`LocalGgufAgent.kt`, `NativeChatController.kt`, `app.html`):**
  - Added `run_python({"code":"..."})`: writes multi-line Python scripts to a temp file and runs bundled Python 3.14 directly (no nested shell-quoting bugs), plus fallback extraction for ```` ```python ```` code blocks.
  - Added `device_info({})`: reads live Android battery, temperature, RAM, storage, workspace path, bundled runtimes, and installed skills directly in-process (<5 ms, no root/`dumpsys` permission failures).
- **Contextual Tool Understanding & Capability Question Routing (`LocalGgufAgent.kt`):**
  - Organized `<tools>` cleanly by category (**Files**, **Code/Shell/Device**, **Skills**) with explicit non-interactive usage rules so 4B models understand when and how to invoke each tool.
  - Fixed standalone capability questions like *"Can you use python?"* or *"Can you use bash?"* to answer directly in plain sentences instead of forcing a blind `run_command("python3")` call, while concrete requests (*"Use python to calculate..."*, *"Run python3 --version"*, *"Check my device battery and RAM"*) immediately execute the matching tool.

---

## [v2.0.0-atmosphere-engine.38] — Grounded Local Tool Calling, Prompt-Safe Repeat Penalty & Light Material You Parity

### Fixed & Improved
- **Fixed Sampler Suppressing Tool Outputs (`native/atmosphere-engine/src/model.hpp`, `model.cpp`):**
  - Scoped `sample_logits()` repetition penalty strictly to tokens generated in the **current assistant turn** (`idx >= prompt_len`) and removed the flat `-0.35f` penalty bias. Previously, penalizing the last 64 prompt tokens suppressed exact filenames, commands, and `[Tool result]` error messages (e.g., `Exit code 127: npm: not found`), causing 4B models to ignore tool output and repeat earlier turns verbatim.
- **Eliminated 45-Second Skill Dump Bloat & Fixed Tool Routing (`LocalGgufAgent.kt`):**
  - Replaced the 1,200-char (~450 token) raw `SKILL.md` auto-dump in `matchRelevantSkillContext()` with a compact 1–2 line skill hint (~35–55 tokens, full docs on demand via `read_skill`), slashing prefill latency and keeping context inside Gemma-3's local window.
  - Explicitly documented bundled binaries (`bash`, `sh`, `python3`, `pip`, `agy`) vs unavailable runtimes (`node`, `npm`, `npx`, `yarn`, `pnpm`, `apt`, `brew`, `docker`) in `<tools>`, and routed runtime capability questions (e.g., *"Can you use npm to install a package?"*) directly to crisp plain-text answers instead of blind `run_command("npm")`.
  - Added JSON control-character sanitization (fixing literal newlines inside multi-line `write_file` / `write_skill` calls) and truncated-brace recovery inside `<tool_call>` and fenced JSON blocks so 4B tool calls are never silently dropped.
  - Rewrote Step-1 `[Tool result]` formatting to show `Tool <name>(<args>) SUCCEEDED/FAILED`, re-anchor the user's latest request without parenthesized meta-instructions, and sample post-tool synthesis at `temperature = 0.35`.
- **Auto-Expanded Failed Tool Outputs & Light Material You (`NativeChatController.kt`, `app.html`):**
  - Tool steps that finish with `error` or `denied` now auto-expand their output box in both Native Android UI and Classic Web UI so the exact failure reason is immediately visible.
  - Added automatic Android Light & Dark Material You theme detection (`UI_MODE_NIGHT_MASK`) + matching light/dark system bars in `NativeChatController.kt`.

---

## [v2.0.0-atmosphere-engine.37] — Native Android UI 1:1 Visual & Layout Parity with `app.html`

### Fixed & Improved
- **Exact `app.html` Layout & Design Parity (`NativeChatController.kt`):**
  - Restored the exact `50dp` top bar (`Λ <Conversation Title>` on the left opening the Conversations drawer; `+` new chat + `[● Local · XX%]` pill on the right opening the Settings sheet) and removed the extra cluttered top status strip.
  - Applied `Fira Code` typography globally across top bar, chat bubbles, work/phase/tool trees, composer, drawer, and settings, plus the ambient radial-glow chat canvas and asymmetric `18dp`/`5dp` bubble corners.
  - Matched the bottom `.composer-card` layout 1:1 (multiline borderless input on top; circular `+` attach + muted `Local GGUF · model ▾` selector on bottom-left; circular white `↑` send / red `■` stop on bottom-right).
  - Kept the left `280dp` drawer dedicated strictly to Conversations (`Conversations` + `+ New`), and moved Server/GGUF controls, 2×2 Telemetry, Workspace Files, and the Solarized Dark AGY Console (`#002B36` with 1-tap `Copy Logs`) into the exact Android-style Settings sheet opened from `[● Local · XX%]`.

---

## [v2.0.0-atmosphere-engine.36] — Local Model Self-Extension Parity (`bash`/`python3`/`pip`, `read_skill`, Auto Skill Activation & `write_skill`)

### Added & Improved
- **Full `self-extend` & Bundled Binary Parity for Local GGUF Models (`LocalGgufAgent.kt`, `AgyProcessManager.kt`):**
  - Exported `AGY_BIN`, `AGY_WORKSPACE`, `AGY_BRIDGE_URL`, and `AGY_BRIDGE_TOKEN` alongside bundled `PATH` (`bash`, `sh`, `python3`, `agy`) and `PYTHON_BIN`/`PYTHON_SITE`/`PIP_TARGET` inside `LocalGgufAgent`'s `run_command` tool so local models can run bundled `bash`, `python3`, `pip`, and local MCP scripts identically to cloud `agy`.
  - Added `read_skill(name)` tool + dynamic on-demand skill activation (`matchRelevantSkillContext`) that automatically injects matching `.agents/skills/<name>/SKILL.md` instructions when the user references `self-extend` or any custom skill created via `write_skill`.
  - Upgraded `write_skill` (with default fallback descriptions/instructions + immediate next-turn discovery), `normalizeToolArgs`, `extractPythonicToolCalls`, and `inferToolPrefill` so local models reliably create, inspect, and execute skills when self-extending.

---

## [v2.0.0-atmosphere-engine.35] — Native Android UI (Zero-WebView RAM Savings + Direct In-Process Monitoring)

### Added & Improved
- **Zero-WebView Native Android UI (`NativeChatController.kt`, `MainActivity.kt`):**
  - Replaced the on-device Chromium `WebView` with a pure native Kotlin `RecyclerView` + `DrawerLayout` + Material You dynamic-color interface by default, reclaiming ~150–220 MB of renderer/V8 RAM for GGUF page-cache headroom while keeping `app.html` live for remote tunnel/LAN browsers and available via a 1-tap `Switch to Classic Web UI` toggle in the drawer.
- **Direct In-Process Monitoring & Zero-Loopback Streaming (`NodeForegroundService.kt`, `BridgeHttpServer.kt`, `AgyConsoleHandler.kt`):**
  - Exposed live `NodeForegroundService.liveRuntime` handles (`agy`, `hardware`, `convStore`, `localGguf`, `ggufAgent`) directly to the native UI so token streaming, prefill/decode phase telemetry, tool execution cards (tap to inspect JSON args & stdout), hardware stats (battery %, temp °C, free RAM), and engine controls (Profile, GPU Co-Exec switch, Engine backend, Unload, Model picker) run in-process without HTTP/SSE loopback overhead.
  - Added a native full-screen **AGY Console (`>_`)** subscribing directly to `AgyConsoleHandler` with 1-tap **Copy Logs** (plain text clipboard export) so full console diagnostics can be copied cleanly without scrolling screenshots.

---

## [v2.0.0-atmosphere-engine.34] — Intent-Aware Tool Prefill + KV-Stable Balanced `<tools>` System Block (Fixes Repeated `list_dir` Loop)

### Fixed & Improved
- **Eliminated Repeated `list_dir` Tool Loop & Copy-Paste Replies (`LocalGgufAgent.kt`):**
  - Root cause in `.33`: injecting a single `<tool_call>{"name":"list_dir",...}</tool_call>` example inside every turn's user message plus reconstructing raw prior `<tool_call>` blocks in `rawHistory` biased low-temperature `<tool_call>{"name":"` completion toward `list_dir` even when asked to create/read/edit files or run commands, while invalidating prefix KV caching across turns.
  - Moved the balanced 8-tool `<tools>` schema (covering `write_file`, `edit_file`, `read_file`, `list_dir`, `search_files`, `run_command`, `write_skill`, and `propose_learning` with zero single-tool `<tool_call>` example bias) into the constant `<system>` block so Turn 2+ achieves high KV cache prefix reuse and avoids 300+ token re-prefills.
  - Added `inferToolPrefill()` so unambiguous requests prefill the exact matching tool & first argument key (`write_file` for creating/saving files, `read_file` for reading files, `edit_file` for editing, `search_files` for searching, `list_dir` for listing directories, `run_command` for shell/system commands, falling back to neutral `<tool_call>{"name":"` for open-ended multi-tool tasks).
  - Included the resolved directory path in `list_dir` tool output (`Directory: <path>`) and tightened the post-tool prompt to report the latest tool result directly without repeating earlier turns.

---

## [v2.0.0-atmosphere-engine.33] — Forced `<tool_call>` Assistant Prefill + Universal Tool Parser + Multi-Turn Tool History

### Fixed & Improved
- **Deterministic Step-0 `<tool_call>` Execution via Engine `assistant_prefill` (`src/model.hpp`, `src/tokenizer.hpp`, `src/tokenizer.cpp`, `src/model.cpp`, `src/main.cpp`):**
  - Added `assistant_prefill` to `/v1/chat/completions`, `SamplerConfig`, and `Tokenizer::format_chat()` so imperative workspace/shell/file turns start the model turn directly with `<start_of_turn>model\n<tool_call>{"name":"` (preventing prose-only answers, fake tool narration, and wasted Step-0 filler tokens).
  - Pre-seeded `gen_tail` and emitted the prefill prefix into `on_token()` so closing `</tool_call>` stop matching and UI stream suppression work seamlessly while `cached_tokens_` stays 1:1 aligned.
- **Universal Tool Call Extraction & Multi-Turn Tool History (`LocalGgufAgent.kt`):**
  - Tightened `isImperativeToolRequest` (conceptual-question guard + direct tool/shell keywords + verb+target matching), lowered sampling temperature to `0.2` on forced tool-call steps, and stripped unclosed `<tool_call>` leaks in `stripPromptLeakArtifacts()`.
  - Extended `parseFallbackToolCalls()` with balanced Pythonic call parsing (`list_dir("...")`, `read_file(path="...")`, `run_command("...")`, etc.) and short single bash/sh block extraction, and ran fallback parsing across all `needsTools` turns regardless of `{` presence.
  - Reconstructed `<tool_call>` + `[Tool result]` pairs in `rawHistory` from prior assistant `tools` arrays so follow-up turns imitate real tool calls instead of fabricated text answers.
- **Multi-Turn Tool Payload & Auto-Expanded Tool Pills (`app.html`):**
  - Included executed `tools` metadata (`name`, `args`, `output`) in outbound `messages` payloads and auto-expanded `renderWorkBlock` whenever `hasTools` is true (preserving user toggle state across polls) so real tool execution steps are immediately visible.

---

## [v2.0.0-atmosphere-engine.32] — 8-Row Coalesced OpenCL Kernels + GPU/CPU Concurrent Co-Execution + Fast Step-0 Tool Priming

### Performance & Latency
- **8-Row Zero-Loop-Barrier OpenCL Kernels (`src/opencl_backend.hpp`, `src/opencl_backend.cpp`):**
  - Rewrote `q4_k_gemv_f32`, `q4_k_gemm_f32`, `q6_k_gemv_f32`, and `q6_k_gemm_f32` to 8 rows/workgroup (`local = 64`, `tid = 0..7`), vectorized `vload4` + `dot(float4, float4)` ALU, 8x `X` L1 reuse, and eliminated every workgroup barrier inside the `nb` reduction loop.
  - Added non-blocking `start_matvec_async()` / `finish_matvec_async()` with `clFlush` command submission and raised prefill batch window `kMaxGpuBatch` from `8` to `32`.
- **Intra-Layer Adreno OpenCL + 4-Core NEON Co-Execution (`src/model.cpp`, `src/gguf.hpp`, `src/gguf.cpp`):**
  - Replaced serial single-tensor GPU timing with a real Layer-0 empirical gate (`coexec_ms < cpu_dual_ms * 0.96`) plus FP32 parity validation (`<= 0.05`).
  - Uploaded `wq` and `w_up` weights up to `min(680 MB, (availMem - 1400) * 0.6)` with immediate `madvise(MADV_DONTNEED)` release of duplicate mmap pages, keeping paired `wk+wv` and `w_gate` on 4x NEON for simultaneous execution (`wq` GPU || `wk+wv` CPU; `w_up` GPU || `w_gate` CPU).
  - Updated `warmup_thread_` via `warmup_tensor()` so background readahead warms only CPU-resident weights without re-faulting GPU-released mmap pages.
- **Default Safe Co-Exec & Sub-Second Step-0 Tool Priming (`LocalGgufManager.kt`, `LocalGgufAgent.kt`):**
  - Enabled `gpuOffloadEnabled = true` with automatic `coexec-wq+wup` planning (`availMem >= 1900 MB`) and a 750ms UI-settle delay before `triggerBackgroundPrewarm()`.
  - Primed imperative Step-0 prompts to begin immediately with `<tool_call>` and added a 32-character early cutover in `callLlamaServerStream()` for non-tool responses.

---

## [v2.0.0-atmosphere-engine.31] — Restore Exact FP32 Q-Attention + `dot4x4` L2-Tiled Batch + Fused Parallel GeGLU+Q8_K + Pre-Prompt Tools

### Fixed & Improved
- **Fixed Multi-Turn Attention Collapse / Repetition & Restored Exact FP32 `qh` (`src/kernels.cpp`, `src/model.cpp`):**
  - Reverted `Q8_0` query quantization in `forward_token()` and `forward_batch()` back to exact FP32 `dot_f32_q8_0_blocks()` (eliminating outlier truncation in Gemma-3's `attn_q_norm` that caused multi-turn greeting repetition and ignored tool requests), while optimizing `dot_f32_q8_0_blocks` to defer `vaddvq_f32` until after all KV blocks accumulate.
  - Added a `-0.35f` presence penalty alongside `repeat_penalty` in `sample_logits()`.
- **Decode & Prefill Throughput (`src/kernels.hpp`, `src/kernels.cpp`, `src/gguf.cpp`, `src/model.cpp`):**
  - Eliminated Store-to-Load Forwarding (STLF) stack stalls in `Q4_K` decoding via pure-register `unpack_q4_k_scales_mins()`, switched GEMV dispatch back to 4 hardware prefetcher streams (`dot4_q4_k_q8_k` / `dot4_q6_k_q8_k`) with `+576` / `+630` byte L2 TLB prefetching.
  - Added 4x4 batch micro-kernels (`dot4x4_q4_k_q8_k`, `dot4x4_q6_k_q8_k`) with `B_tile = 16` L2-resident batch tiling in `matmul_batch()`.
  - Parallelized GeGLU/SiLU activation + `BlockQ8_K` quantization across all 4 performance cores via `ffn_act_quant_q8_k()`, added `posix_fadvise(..., POSIX_FADV_WILLNEED)` + periodic background page retention in `warmup_thread_`, and enabled exact 3-gram speculative lookup past the first 64 header tokens.
- **Pre-Prompt `<tools>` Ordering & Step-0 Imperative Tool Retry (`LocalGgufAgent.kt`):**
  - Placed `<tools>...</tools>` *before* the user message (removing post-prompt recency bias toward listing tool names), expanded `promptNeedsTools` (`pwd`, `cwd`, `print`, etc.), and added `holdAllProseDeltas` + automatic Step-0 `<tool_call>` retry when imperative tool requests receive short tool-avoidance chatter.

---

## [v2.0.0-atmosphere-engine.30] — Fix 1-Core Pinning Bug (`X1+A78` 4-Core Restore) + `dot8` `Q8_K` + 1-Pass Prefill + `<system>` Delimiters & Bulletproof Tool Calling

### Fixed & Improved
- **Restored All 4 Performance Cores (`1x X1 + 3x A78`) (`src/kernels.cpp`):**
  - Fixed `detect_pinned_perf_cores()` comparing `cpuinfo_max_freq` only across the already-masked `0xf0` cores (where Cortex-A78 @ 2.42 GHz equaled local `min_khz` below Cortex-X1 @ 2.84 GHz, accidentally dropping `cpu4..6` and clamping `ThreadPool` to 1 thread on `cpu7`). Now scans all system CPUs (`cpu0..63`) to exclude only true LITTLE cores (`1.80 GHz`), pinning all 4 fast cores (`cpu7 cpu6 cpu5 cpu4`) as intended.
- **`dot8` `Q8_K` Kernels, LPDDR5 Prefetch, `sdot` GQA Attention & 1-Pass Prefill (`src/kernels.hpp`, `src/kernels.cpp`, `src/model.hpp`, `src/model.cpp`):**
  - Added 8-row batched `dot8_q4_k_q8_k` / `dot8_q6_k_q8_k` kernels + 2-block `__builtin_prefetch`, and `dot_q8_0_q8_0_blocks()` integer `sdot` attention (`Q * K^T`) in `forward_token()` and `forward_batch()`.
  - Raised `kBatchChunk = 128` and removed the 16-token Turn-1 split (replacing it with `on_layer` progress every 6 layers) so prompts up to 128 tokens prefill in 1 single weight read pass instead of 2–5 passes.
- **No More `"Skills (...): self-extend / Hello?"` Echoes & Reliable 4B Tool Calling (`src/tokenizer.cpp`, `src/model.cpp`, `LocalGgufAgent.kt`):**
  - Added `"<start_of_turn>"` and `"<|im_start|>"` stop tokens in `Tokenizer::init()`, tightened `find_ngram_draft()` to exact 4-gram matching skipping the first 48 system-header tokens, and wrapped compat system prompts in explicit `<system>...</system>` blocks with automated history/reply leak stripping.
  - Upgraded `isPureCapabilitiesQuestion` + `loadSkillsBrief()` to answer `"What are your current skills?"` directly with installed skill descriptions, switched compat tool instructions to pure `<tool_call>{"name":...,"arguments":{...}}</tool_call>` examples, and expanded `parseFallbackToolCalls()` to handle ```` ``` ```` fences, `tool_name: {...}` / `tool_name({...})` prefixes, and argument-shape inference.

---

## [v2.0.0-atmosphere-engine.29] — Full-Harness 20 tok/s Optimization Pass (`Q8_K` Integer `sdot` + 1:1 Perf-Core Pinning + Adreno `__local X` GPU Kernels + 4-Token Speculative Decode)

### Improved
- **Pure-Integer `Q8_K` + `sdot` Quantized Kernels (`src/kernels.hpp`, `src/kernels.cpp`, `src/model.hpp`, `src/model.cpp`):**
  - Added `BlockQ8_K` activation quantization (`quantize_row_q8_k`), branchless 32-byte `utmp[4]` nibble unpack, `vld2q_s16` `bsums`, and pure-integer `vdotq_s32` / `vmlaq_n_s32` kernels (`dot_q4_k_q8_k`, `dot4_q4_k_q8_k`, `dot_q4_k_q8_k_4tok`, `dot_q6_k_q8_k`, `dot4_q6_k_q8_k`, `dot_q6_k_q8_k_4tok`) eliminating per-block FP32 conversions across every layer and `lm_head`.
  - Unrolled `dot4_q4_0_q8_0` and `dot4_q8_0_q8_0` with dual accumulators, added NEON `add_inplace` and `scale_inplace`, grouped GQA attention by `n_kv_heads` to keep KV blocks hot in L1, and added 16-wide NEON Top-K threshold pre-filtering in `sample_logits()`.
- **1:1 Perf-Core Pinning & Low-Overhead ThreadPool (`src/kernels.cpp`, `src/model.cpp`, `src/gguf.cpp`):**
  - Auto-detects `cpuinfo_max_freq` descending (`X1`, `A78`...) and pins worker thread `i` 1:1 to perf core `i` within the caller's allowed mask, while tightening spin count (`2500`), work-stealing tile sizes (`32–128`), and `madvise(..., MADV_HUGEPAGE)` on model weights.
  - Raised `kBatchChunk = 64` for faster prefill with parallelized per-token RoPE/KV quantization and throttled layer-cache trims.
- **Zero-Draft 4-Token N-Gram Speculative Decoding (`src/model.hpp`, `src/model.cpp`):**
  - Added `forward_batch_logits()` + `find_ngram_draft()` to verify 4 tokens in a single `dot_*_4tok` pass over `lm_head` and layer weights, accelerating structured JSON/tool-call/code/repetitive spans cleanly without changing sampled output distribution.
- **Re-Enabled Adreno OpenCL Vector Kernels (`src/opencl_backend.cpp`):**
  - Switched `load_fp16_as_f32` to hardware `vload_half` (`cl_khr_fp16`), cached `X[256]` cooperatively in `__local float x_loc[256]` in `q4_k_gemv_f32` and `q6_k_gemv_f32`, and let `model.cpp`'s startup benchmark decide empirically when `gpu_layers > 0`.
- **O(N) Tokenizer, App-Open Background Pre-Warm & Lean Turn-1 Prompts (`src/tokenizer.cpp`, `LocalGgufManager.kt`, `BridgeHttpServer.kt`, `LocalGgufAgent.kt`):**
  - Split BPE/SPM segments at word boundaries and reused a scratch `pair` buffer (`O(N)` instead of `O(N^2)`).
  - Persisted `.agents/last_gguf.txt` and added `triggerBackgroundPrewarm()` (when free RAM > 2 GB) on `/models` and `/gguf/models` alongside `--prio 2` and `--flash-attn on` CPU fallback tuning.
  - Hoisted `buildSystemPrompt()` once per turn and moved workspace paths out of always-present Turn-1 chat prompts.

---

## [v2.0.0-atmosphere-engine.28] — Live Prefill/Load/Decode Progress Telemetry + Direct Replies (No `"Here's my response:"` / Turn-1 Tool Bloat)

### Improved
- **Granular Live Status & Expandable Step Telemetry (`src/model.hpp`, `src/model.cpp`, `src/main.cpp`, `LocalGgufManager.kt`, `LocalGgufAgent.kt`, `NodeConversationStore.kt`, `BridgeHttpServer.kt`, `app.html`):**
  - Streamed real-time `agy_status` and `agy_phase` SSE events directly from `atmosphere-engine` for KV cache saves/flash restores, prompt tokenization, first-turn & incremental prefill (`done / total tokens · % · tok/s`), first-token sampling, and live decode (`generated tokens · tok/s`).
  - Used an adaptive 16-token initial batch chunk so Turn-1 progress appears within ~1.4s instead of sitting silently for 30s, and forwarded GGUF startup milestones (`Mapping weights…`, `Benchmarking kernels…`, `Initializing KV cache…`) from `LocalGgufManager.kt`.
  - Upgraded the chat UI work block and live conversation sync to update status in-place cleanly without DOM flicker and persist completed phase steps inside collapsible `Thought for ...` timelines.
- **No More `"Here's my response:"` Preamble & Shrunk Turn-1 Prompt (`LocalGgufAgent.kt`):**
  - Updated `DEFAULT_SYSTEM_PROMPT` (auto-upgrading `.26`/`.27` defaults) to speak directly without meta preambles, and added a streaming + final `stripLeadingMetaPreamble()` safeguard that removes `"Here's my response:"` / `"Right, here's my response - "` preambles without delaying normal replies.
  - Moved the `<tool_call>` JSON spec out of the always-present system prompt into turn-local user turns only when tool keywords/follow-ups apply, cutting Turn-1 chat prompts from `324` tokens back down to concise direct chat without spurious JSON tool suggestions.

---

## [v2.0.0-atmosphere-engine.27] — Spin-Park ThreadPool + Hardware `__fp16` + Fused QKV/FFN + Background Warmup + End-to-End Tool Calling

### Improved
- **Lock-Free Spin-Then-Park `ThreadPool` + Normal Perf-Core Priority (`src/kernels.hpp`, `src/kernels.cpp`, `src/main.cpp`):** Replaced 273 per-token kernel mutex/condvar `futex` sleep-wake barriers and `std::function` heap dispatch with zero-allocation template dispatch and a 16k-iteration ARM64 `yield` spin-then-park barrier (0 futex syscalls during active generation while still sleeping at 0% idle CPU after ~30 µs). Restored normal `nice 0` priority on `0xf0` performance cores while keeping all 4 LITTLE cores (`cpu0..3`) strictly isolated for Android UI & FUSE.
- **Hardware `__fp16` + 3-Block LPDDR5 Prefetch + Fused `matvec_qkv`/`matvec_dual` + ThinLTO (`CMakeLists.txt`, `src/kernels.hpp`, `src/kernels.cpp`, `src/model.cpp`):** Switched `fp16_to_fp32` to native ARMv8.2 `__fp16` `fcvt` instructions, fixed a missing `#else` in scalar tail fallback of `dot_q4_k_q8_0`, deepened `__builtin_prefetch` lookahead to ~3 blocks ahead, fused Q+K+V and Gate+Up GEMVs into single work-stealing waves, and enabled `-flto=thin`.
- **Background Idle Page-Cache Warmup (`src/gguf.hpp`, `src/gguf.cpp`, `src/model.hpp`, `src/model.cpp`):** Added a low-priority (`nice +19`) 16 MB chunked `MADV_WILLNEED` pre-warmer after startup that pauses whenever generation is active or `MemAvailable` drops below `1100 MB`.
- **Native `stop` Sequences + Hardened `<tool_call>` Execution (`src/model.hpp`, `src/model.cpp`, `src/main.cpp`, `LocalGgufAgent.kt`):**
  - Added `"stop"` sequence support in `/v1/chat/completions` (`stop: ["</tool_call>"]`) so decoding halts the instant `</tool_call>` completes instead of generating 80+ post-tool hallucinated tokens.
  - Buffered partial `<tool_call>` prefixes before streaming UI deltas, fixed `isPureCapabilitiesQuestion` matching across multi-sentence prompts (e.g. `"Hmm. What are your current tools?"`), replaced signature hints with exact JSON argument schemas, added string-aware balanced `{...}` parsing with flat-JSON / tool-name / parameter-alias normalization and placeholder filtering, and added tool-result continuation guidance in compat mode.

---

## [v2.0.0-atmosphere-engine.26] — Natural Full-Sentence Responses + Full 8-Tool Listing + Repetition Penalty (`1.08`) + Exact `tanh` Saturation

### Improved
- **Natural Full-Sentence Replies & Full 8-Tool Explanations (`LocalGgufAgent.kt`):** Replaced terse `"concisely"` / `"fast"` wording in `DEFAULT_SYSTEM_PROMPT` (auto-upgrading legacy `.agents/system_prompt.txt` entries), clarified `"Your 8 workspace tools: ..."` in `buildSystemPrompt`, and guided capabilities questions to describe all 8 tools in complete sentences without triggering tool calls.
- **Zero-Allocation `O(64)` Repetition Penalty (`src/model.hpp`, `src/model.cpp`, `src/main.cpp`, `LocalGgufAgent.kt`):** Added `repeat_penalty = 1.08f` (parsed from `/v1/chat/completions`) over the last 64 non-EOS tokens using a 64-entry stack save/restore array in `sample_logits()`, stopping 1–3 word phrase echoing without touching hot-loop memory allocation.
- **Exact `±1.0` Asymptotic Saturation in `fast_tanh_f32x4` (`src/kernels.cpp`):** Clamped `|x| >= 4.95f` cleanly to `±1.0f` via NEON `vcgeq_f32` + `vbslq_f32` so `1 + tanh(x)` is bit-exact `0.0f` on large negative Gemma-3 outliers.

---

## [v2.0.0-atmosphere-engine.25] — Zero-Spill `Q6_K`/`Q8_0` + NEON `geglu`/`silu` & Shared RoPE + Clean Self-Chat Prompting

### Improved
- **19-Register Zero-Spill `Q6_K` + Tiled `Q8_0` (`src/kernels.cpp`):** Rewrote `dot4_q6_k_q8_0` and `dot_q6_k_q8_0_4tok` (`l = 0, 16` loop) to use only 19 live NEON registers instead of 33, eliminating inner-loop stack spills across the `550 MB` `Q6_K` `lm_head` and `w_down`; added `dot4_q8_0_q8_0` and `dot_q8_0_q8_0_4tok` and wired `Q8_0` into `matvec()` and `matmul_batch()`.
- **NEON Padé `geglu_mul`/`silu_mul` + Shared Precomputed RoPE (`src/kernels.hpp`, `src/kernels.cpp`, `src/model.hpp`, `src/model.cpp`):** Vectorized `geglu_mul` and `silu_mul` using a fast Padé $[7/6]$ NEON `fast_tanh_f32x4` helper, precomputed global/local inverse frequencies once in `load()`, shared `compute_rope_cs` + NEON `apply_rope_neox_cs` across all Q/K heads per token/layer, and parallelized the batch FFN GeGLU/SwiGLU + Q8 quantization pass across all 4 workers.
- **Self-Chat Context Trim & Clean Capabilities Replies (`BridgeHttpServer.kt`, `LocalGgufAgent.kt`):**
  - Stopped prepending redundant self-hosted `/chat` `[Browser page context]` headers (~35 wasted tokens per turn) while keeping context for external shared pages/selections.
  - Upgraded legacy `.agents/system_prompt.txt` strings seamlessly, stripped stale `<tool_call>` blocks when replaying prior turns, evaluated pure capabilities questions on clean user text with inline plain-text guidance (100% prefix cache hit), and aborted unwanted `<tool_call>` emissions early over SSE.

---

## [v2.0.0-atmosphere-engine.24] — Zero-Stall Tiled NEON `sdot` + Lazy KV Cache + 4-Perf-Core Work-Stealing + Invariant Prefix Cache

### Improved
- **Zero-Stall Tiled NEON `dot4_*` & `dot_*_4tok` (`src/kernels.cpp`):** Eliminated every inner-loop `vaddvq_s32` cross-domain stall across `dot4_{q4_0,q4_k,q6_k}_q8_0` and `dot_{q4_0,q4_k,q6_k}_q8_0_4tok` using four parallel `float32x4_t` `vfmaq_n_f32` accumulators + `__builtin_prefetch`, and hoisted `compute_q8_block_sums()` out of `Q4_K` row/token inner loops (`matvec` & `matmul_batch`).
- **Eliminate Turn-1 Page Thrashing (`src/model.hpp`, `src/model.cpp`, `src/gguf.cpp`, `src/opencl_backend.cpp`):**
  - Allocated Q8_0 KV cache lazily in 256-token chunks (`~20 MB` initial instead of `160 MB` upfront).
  - Skipped `clCreateContext` / shader compilation upfront on Adreno 5xx/6xx GPUs (saves `~150 MB` KGSL overhead).
  - Switched mmap from `MADV_SEQUENTIAL` (single-use `Inactive(file)` reclaim) to `MADV_NORMAL` (`Active(file)` promotion + 128 KB FUSE readahead) and tuned RAM trim headroom floor to `750 MB`.
- **Restore Full 4-Perf-Core Compute (`LocalGgufManager.kt`, `src/main.cpp`):** Kept all 4 LITTLE cores dedicated to Android `MediaProvider` FUSE while restoring all 4 Big+Prime cores (`3x A78 + 1x X1`, `0xf0`) with `SCHED_OTHER` `nice +10` (`eco` keeps `2` A78 cores).
- **Invariant Prefix Cache & Duplicate Tool-Call Breaker (`LocalGgufAgent.kt`):** Made `buildSystemPrompt` invariant across turns so multi-turn chats keep a 100% KV prefix-cache hit, removed the `"README.md"` few-shot example that Gemma-3 copied verbatim, and added a pure-capabilities bypass + duplicate `<tool_call>` breaker.

---

## [v2.0.0-atmosphere-engine.23] — Fix Phone Hard-Freeze (`MADV_SEQUENTIAL` + 950 MB RAM Guard + UI/FUSE Core Reserve)

### Fixed
- **UI & Screenshot Hard-Freeze (`LocalGgufManager.kt`, `src/main.cpp`):** `.22` pinned `atmosphere-engine` onto 6 of 8 CPU cores (`0xfc` — every Big+Prime core plus 2 LITTLE cores), starving Android `SurfaceFlinger`, `SystemUI`, `kswapd0`, and `MediaProvider` (Android's FUSE daemon handling both `/storage/emulated/0/*.gguf` and screenshots). Reserved the highest-clocked **Prime core (Cortex-X1)** + all **4 LITTLE cores (Cortex-A55)** exclusively for Android UI & FUSE, running `atmosphere-engine` cleanly on **3 homogeneous Big cores (Cortex-A78, `0x70`, or 2 in `eco`)** with `SCHED_BATCH` and `nice +15`.
- **FUSE IPC Page-Fault Storm (`src/gguf.cpp`, `src/kernels.cpp`):** Replaced `MADV_RANDOM` with `MADV_SEQUENTIAL` + larger contiguous work-stealing tiles (`>= 64` rows) so Linux issues 256 KB+ bulk FUSE readaheads instead of hundreds of thousands of synchronous 4 KB `/dev/fuse` stalls, while keeping GGUF pages easily reclaimable ahead of app swap/`zram`.
- **`kswapd0` / Direct-Reclaim UI Hitching (`src/model.hpp`, `src/model.cpp`):** Added a live `/proc/meminfo` `MemAvailable` guard (`< 950 MB` evicts trailing layers via `MADV_DONTNEED` to preserve Android system headroom), pre-allocated batch scratchpads (`kBatchChunk=32`) to stop per-chunk heap churn, and added non-blocking socket disconnect abort checks (`MSG_PEEK | MSG_DONTWAIT`).
- **OpenCL Startup RAM Spike & Safe Teardown (`LocalGgufManager.kt`, `src/opencl_backend.cpp`):** Set `gpuOffloadEnabled = false` by default on pure NEON `sdot` phones (still toggleable in settings) and kept `libOpenCL.so` mapped once opened so Qualcomm `libCB.so` worker threads cannot fault after `shutdown()`.

---

## [v2.0.0-atmosphere-engine.22] — Auto GPU/CPU Benchmark Gate + Tiled 4-Row/4-Token NEON `sdot` + Work-Stealing Pool

### Improved
- **Layer-0 OpenCL vs. NEON `sdot` Benchmark Gate (`src/model.cpp`):** `.21` achieved exact OpenCL parity (`q4k_err=0/0`, `q6k_err=8.94e-8/8.94e-8`), revealing that Adreno 660 serialized global byte loads (`wq_ms=39.13ms`, ~75 MB/s) — ~80x slower than multi-core ARMv8.2 NEON `sdot`. Startup now probes only `layers_[0].wq` first (`gpu_wq_ms` vs `cpu_wq_ms`); when NEON `sdot` wins (`gpu_wq_ms > cpu_wq_ms * 1.1`), OpenCL shuts down before uploading 700+ MB of duplicate weights, saving RAM and load latency while keeping full OpenCL offload active on faster Adreno 750/830 GPUs.
- **4-Row GEMV + 4-Token Prefill GEMM (`src/kernels.cpp`):** Added register-tiled `dot4_{q4_k,q6_k,q4_0}_q8_0` (loading Q8_0 activation blocks once across 4 rows per decode step) and single-unpack `dot_{q4_k,q6_k,q4_0}_q8_0_4tok` (loading weight blocks & scales once across 4 tokens per prefill batch).
- **Atomic Work-Stealing `ThreadPool` + 6-Core Unlock (`src/kernels.hpp`, `src/kernels.cpp`, `LocalGgufManager.kt`):** Replaced static `tid * chunk` slicing with a lock-free atomic work-stealing cursor on 4-row-aligned tiles (`(raw_tile + 3) & ~3`) so heterogeneous X1+A78+A55 cores never stall on stragglers, unlocking 6 threads (saving 2 cores for UI/bridge/tunnel) on 8-core SoCs outside `eco`.
- **NEON `rms_norm`, KV-Cache Attention & Zero-Allocation Top-K (`src/kernels.cpp`, `src/model.cpp`):** Vectorized `rms_norm`, `dot_f32_q8_0_blocks`, and `mad_f32_q8_0_blocks` with ARM NEON, and replaced per-token `262k`-element `sample_logits` heap allocations with a bounded min-heap Top-K (`k <= 256`).

---

## [v2.0.0-atmosphere-engine.21] — Unlock Hybrid Adreno OpenCL (`2D` Coalesced GEMM) + Zero-Stall NEON `sdot` + Clean Tool Triggering

### Improved
- **Adreno OpenCL 2D Coalesced GEMM (`src/opencl_backend.cpp`):** `.20` achieved `q4k_gemv_err=0` and `q6k_gemv_err=1.9e-6`, while Qualcomm Adreno miscompiled `.20`'s multi-`lmem0..3` `CL_REDUCE_4` GEMM reduction (`0.302782`). Replaced `CL_REDUCE_4` with a single-`lmem[64]` `2D` grid `(rows * 64, sb)` (`sb <= 8`) across all 4 `*_gemm_f32` kernels to unlock all 16–21 GPU hybrid layers cleanly.
- **Zero-Stall NEON `quantize_row_q8_0` + `sdot` (`src/kernels.cpp`):** Vectorized `quantize_row_q8_0` with ARMv8 NEON `vcvtnq_s32_f32`, removed 80+ per-row `vaddvq_s32` pipeline stalls in `dot_q6_k_q8_0` / `dot_q4_k_q8_0` / `dot_q4_0_q8_0` / `dot_q8_0_q8_0` using 4-lane `vfmaq_n_f32`, and added `__builtin_prefetch`.
- **Warmup `wq_ms` & Smarter Tool Trigger (`src/model.cpp`, `LocalGgufAgent.kt`):** Added an untimed OpenCL shader JIT warmup before measuring steady-state `wq_ms`, and clarified tool-use instructions so asking `"What are your current tools?"` answers directly in 1 turn instead of running `list_dir`.

---

## [v2.0.0-atmosphere-engine.20] — Coalesced Intra-Block Adreno OpenCL Kernels + Fused QKV/FFN Dispatches (50x–150x Faster GPU)

### Improved
- **Coalesced Intra-Block OpenCL GEMV & GEMM Kernels (`src/opencl_backend.cpp`):** Replaced strided per-superblock OpenCL thread mapping (where 54/64 GPU threads sat idle on `cols=2560` and suffered 64x uncoalesced cache-line amplification) with coalesced 64-thread intra-block mapping (`q4_k`, `q6_k`, `q4_0`, `q8_0`) plus 1D single-barrier 4-token `lmem0..lmem3` GEMM reduction (`B <= 4`), hitting 100% GPU occupancy with zero register spills.
- **Fused QKV & Gate+Up GPU Dispatches (`src/opencl_backend.hpp`, `src/opencl_backend.cpp`, `src/model.cpp`):** Added `matvec_qkv` and `matvec_dual` so each GPU attention/FFN block performs 1 host-to-GPU upload and 1 blocking queue sync instead of 2–3, cutting decode driver round-trips nearly in half.
- **Full Startup Parity & Speed Self-Test (`src/model.cpp`):** Verifies both `GEMV` and `B=4 GEMM` across `wq` (`Q4_K`/`Q4_0`) and `w_down` (`Q6_K`) against `dequantize_row` and logs `wq_ms`.

---

## [v2.0.0-atmosphere-engine.19] — Keep `9.5e-7` GPU Parity + Free Duplicate GPU mmap Pages + 15x Faster NEON `sdot` + `kChunk=64` Prefill

### Improved
- **Re-enabled 16-Way ARMv8.2 NEON `sdot` (`vdotq_s32`) on `Q4_K` & `Q6_K` (`src/kernels.cpp`, `src/model.cpp`):** Since `.18` proved the Gemma-3 gibberish was 100% the Adreno `&uchar` OpenCL compiler bug (`max_err=9.53674e-07`, `ref0=g0=c0=-0.605563`), re-enabled NEON `vdotq_s32` (`dot_q4_k_q8_0`, `dot_q6_k_q8_0`) on all CPU hybrid layers and the 262k-vocab `lm_head`.
- **Duplicate Page-Cache Release (`src/gguf.hpp`, `src/gguf.cpp`, `src/model.cpp`):** Uses `MADV_SEQUENTIAL` during initial load/OpenCL upload, then frees duplicate `mmap` pages for GPU-resident tensors via `MADV_DONTNEED` (~866–1,126 MB RAM freed so CPU hybrid layers stop thrashing UFS flash!) and switches to `MADV_RANDOM`.
- **8x Less CPU Weight Streaming (`src/model.cpp`, `src/opencl_backend.cpp`):** Raised prefill chunk size to `kChunk = 64` while keeping Adreno OpenCL GEMM dispatches sub-batched at `sb <= 8` (`<10ms` per GPU dispatch for smooth UI responsiveness) without touching the verified OpenCL kernels.

---

## [v2.0.0-atmosphere-engine.18] — Fix Adreno OpenCL `Q4_K` Scale-Pointer Miscompilation & `matmul_batch` Null-Pointer Crash

### Fixed
- **Root Cause of Multilingual Gibberish (`src/opencl_backend.cpp`):** Startup parity check caught `max_err=4.61867` (`g0=+0.291623` vs `c0=-0.605563`) on `Q4_K`! Inlined `cl_get_scale_min_k4` directly as pure `uint` expressions (eliminating `&uchar` private-pointer helper arguments & `#pragma unroll 4` that Qualcomm Adreno's OpenCL compiler miscompiled) and removed `-cl-mad-enable`.
- **`matmul_batch` Null-Pointer SIGSEGV (`src/kernels.cpp`):** Fixed `X_q8 + b * q8_stride` pointer arithmetic when `X_q8 == nullptr` on Gemma-3, which caused `.17` to crash during prefill and return an empty response.
- **Ground-Truth `ref0` Parity Guard (`src/model.cpp`):** Startup self-test now compares both GPU (`g0`) and CPU (`c0`) against exact `dequantize_row` (`ref0`) and auto-falls back if GPU ever disagrees.

---

## [v2.0.0-atmosphere-engine.17] — Full-FP32 Gemma-3 `Q6_K` + GPU/CPU Parity Self-Test & Per-Stage Timing Telemetry

### Fixed
- **Full-FP32 `Q6_K` Path for Gemma-3 (`src/kernels.cpp`, `src/model.cpp`):** Added pure-FP32 `dot_q6_k_f32` and bypassed `Q8_0` activation quantization on Gemma-3 CPU hybrid layers (`ffn_down` / `output.weight`), preventing BF16 outlier clipping whenever `Q6_K` layers fall onto CPU under tighter RAM budgets.
- **Zero-Guesswork Telemetry (`src/main.cpp`, `src/model.cpp`):** Added `v0.2.17` banner, 5ms startup GPU-vs-CPU parity self-test (`max_err`, tensor types), and per-stage decode timing (`gpu_layers`, `cpu_layers`, `lm_head` ms) in AGY Console.

---

## [v2.0.0-atmosphere-engine.16] — Revert Adreno OpenCL `vals[4]` Bug & Restore `.10` Speed + Clean English

### Fixed
- **Adreno OpenCL `vals[4]` Compiler Bug & `local=16` Regression (`src/opencl_backend.cpp`):** Reverted OpenCL kernels back to the proven `.10` 2D-grid `local=64` implementation. On Qualcomm Adreno's OpenCL compiler, dynamically indexing private array `vals[t]` across `barrier(CLK_LOCAL_MEM_FENCE)` miscompiled and spilled registers, corrupting the prefill KV cache into multilingual gibberish and throttling prefill/decode to `0.33 tok/s`.
- **Page-Cache Retention (`src/gguf.cpp`, `src/model.cpp`):** Restored `MADV_RANDOM` (prevents 128 KB Linux readahead from evicting hot CPU hybrid layers under Android's 8 GB RAM budget) and `kChunk = 8`.
- **Kept Verified Wins:** Floating-point Gemma-3 global-layer RoPE (`pos / 8.0f`), full-FP32 NEON `dot_q4_k_f32`, and compact 55-token default system prompt.

---

## [v2.0.0-atmosphere-engine.15] — Full-FP32 NEON Q4_K (Fix Gemma-3 Outlier Clipping) + Fix MADV_SEQUENTIAL Thrashing + 4x K-Quant GPU Occupancy

### Fixed
- **Gemma-3 Multilingual Gibberish Regression (`src/kernels.cpp`):** Replaced `Q8_0`-quantized `dot_q4_k_q8_0` (which clipped Gemma-3's BF16 outlier activations) with **full-FP32 ARMv8.2 NEON (`vfmaq_f32`) `dot_q4_k_f32`**, restoring 100% clean English.
- **10x Page-Cache Thrashing Regression (`src/gguf.cpp`):** Reverted `MADV_SEQUENTIAL` (which told Linux to evict pages immediately after reading, causing 0.23 tok/s flash thrashing) back to `MADV_NORMAL`.
- **Adreno OpenCL K-Quant Occupancy (`src/opencl_backend.cpp`):** Reduced `Q4_K`/`Q6_K` work-group size from 64 → 16 (matching `nb=10` 256-element super-blocks so 54/64 threads aren't sitting idle!).

---

## [v2.0.0-atmosphere-engine.14] — 15x Faster NEON sdot Q4_K + Fast Sequential Load + Crisp System Prompt

### Improved
- **ARMv8.2 NEON `sdot` `Q4_K` Kernel (`src/kernels.cpp`):** Replaced scalar float `dot_q4_k_f32` with 16-way `vdotq_s32` (`dot_q4_k_q8_0`), accelerating CPU hybrid `Q4_K_M` layers by ~15x.
- **Fast Model Loading (`src/gguf.cpp`):** Switched `madvise` from `MADV_RANDOM` to `MADV_SEQUENTIAL` so UFS 3.1 streams GGUF weights at full sequential speed instead of 4 KB random reads (slashing load time from ~59s to a few seconds).
- **Compact Default System Prompt (`LocalGgufAgent.kt`):** Tightened default prompt to ~28 tokens so cold Turn 1 prefill is 3x shorter while keeping full conversational clarity.

---

## [v2.0.0-atmosphere-engine.13] — Zero-Spill Adreno OpenCL GEMM + UI Compositor Breather

### Fixed
- **Adreno Register-Spill Stall (`src/opencl_backend.cpp`):** Removed `float w1[32], w2[32], sum[8]` private arrays (which overflowed Adreno's 48-register file into slow global LPDDR5 scratchpad and stalled the GPU for minutes); replaced with zero-spill scalar register decoding (`B <= 4`, ~12 registers/thread).
- **UI Responsiveness During Cold Prefill (`src/model.cpp`):** Reduced chunk size to 4 tokens with a 2ms compositor breather between chunks so Android's touchscreen & 120Hz UI stay responsive during cold start.

---

## [v2.0.0-atmosphere-engine.12] — Single-Pass Multi-Token OpenCL GEMM (Up to 8x Faster Cold Prefill)

### Improved
- **Single-Pass Weight-Reuse OpenCL GEMM (`src/opencl_backend.cpp`):** Rewrote `q4_0_gemm_f32`, `q8_0_gemm_f32`, and `q4_k_gemm_f32` so each work-group loads every weight block **once** into registers and multiplies all `B` (up to 8) tokens in the prefill chunk — cutting LPDDR5 memory bandwidth by up to 8x and slashing cold-start Turn 1 prefill from ~90s down toward ~10s.

---

## [v2.0.0-atmosphere-engine.11] — Fix Gemma-3 Floating-Point Global RoPE Scaling + Natural Conversational Prompt

### Fixed
- **Gemma-3 Global RoPE Precision (`src/kernels.cpp`, `src/model.cpp`):** Changed `apply_rope_neox` position parameter from `int` to `float` so Gemma-3's `pos / 8.0f` linear scaling on global attention layers no longer truncates every 8 consecutive tokens to the same integer position (restoring sharp multi-turn comprehension).
- **Natural Conversational Default Prompt (`LocalGgufAgent.kt`):** Tuned default local persona to answer in complete, helpful sentences instead of overly terse 1-word replies.

---

## [v2.0.0-atmosphere-engine.10] — Fix ARM64 ThreadPool Lost-Wakeup Deadlock

### Fixed
- **ARM64 Store-Load Deadlock (`src/kernels.cpp`):** Replaced lock-free `gen_`/`sleeping_` check in `ThreadPool` (which could miss a wakeup on ARM64's weak memory model and hang indefinitely) with a 100% deadlock-free mutex + `condition_variable` barrier while preserving 0.0% idle CPU.

---

## [v2.0.0-atmosphere-engine.9] — Thermal & UI-Freeze Hotfix (0% Idle CPU + Non-Blocking GPU Chunks)

### Fixed
- **100% Idle CPU Spin-Loop (`src/kernels.cpp`):** Fixed critical thermal bug where `ThreadPool` worker threads spun forever on `std::this_thread::yield()` even when idle or waiting on Adreno GPU — now sleeps cleanly on `std::condition_variable` after 300 short spins (0.0% idle CPU!).
- **Android UI Freeze on Adreno OpenCL (`src/model.cpp`, `src/main.cpp`):** Reduced prefill chunk size from 32 → 8 tokens so each OpenCL kernel completes in <20ms without starving Android's SurfaceFlinger compositor, and sets `setpriority(PRIO_PROCESS, 0, 10)` so the OS UI always preempts inference.

---

## [v2.0.0-atmosphere-engine.8] — Full Adreno OpenCL Q4_K + Q6_K GPU Kernels (100% GPU Offload on Q4_K_M & imatrix GGUFs)

### Added
- **Adreno OpenCL `Q4_K` & `Q6_K` GEMV + Batched GEMM Kernels (`src/opencl_backend.cpp`):** Extends `atmosphere-engine`'s GPU backend from `Q4_0`/`Q8_0` to full **`Q4_0` + `Q8_0` + `Q4_K` + `Q6_K`** support (all with pure FP32 accumulators for Gemma-3 stability), so `Q4_K_M` models like `gemma-3-4b-it-abliterated-v2.q4_k_m.gguf` and mixed Bartowski imatrix GGUFs run 100% on Adreno GPU instead of falling back to scalar CPU.

---

## [v2.0.0-atmosphere-engine.7] — Fix Mixed-Quant Stale Q8 Activation Bug + Gemma-3 Global RoPE Scaling

### Fixed
- **Stale `q8_buf_` Activation Bug (`src/model.cpp`):** Fixed critical accuracy bug where `quantize_row_q8_0()` was skipped whenever `wq` (or `w_gate`) was on Adreno GPU, causing mixed `Q6_K` `wv`/`w_up` tensors on CPU to multiply against stale activations from the previous layer (which caused disconnected 1-word replies like `"Perfect."` / `"Got it."`).
- **Gemma-3 Global RoPE Linear Scaling:** Reads `gemma3.rope.scaling.factor` (default `8.0`) and applies it on global attention layers (`(l + 1) % 6 == 0`).

---

## [v2.0.0-atmosphere-engine.6] — Fix Adreno OpenCL FP16 Scale Decoding Bug

### Fixed
- **OpenCL `load_fp16_as_f32` (`src/opencl_backend.cpp`):** Replaced `vload_half(0, (__private const half*)&h)` (which violated strict aliasing on Qualcomm Adreno's OpenCL compiler and corrupted GPU outputs to NaN/0/empty responses) with exact IEEE-754 integer bit conversion (`as_float`).

---

## [v2.0.0-atmosphere-engine.5] — Persistent Flash KV-Cache Snapshots + Full Context Preservation

### Added
- **Persistent UFS Flash KV-Cache Snapshots (`model.cpp` / `main.cpp`):** `atmosphere-engine` now saves each conversation's quantized Q8_0 KV cache + token sequence to `.agents/kv/<conversation_id>.kv` right after streaming `[DONE]` (zero user-facing latency) and restores it in ~40ms across chat switches and app restarts.
- **Full Conversation Context Restored (`LocalGgufAgent.kt`):** Removed the 2-turn cap so local models keep full multi-turn conversation context without paying cold-start prefill penalties.

---

## [v2.0.0-atmosphere-engine.4] — Batched Adreno OpenCL Prefill + Compact 8B History Cap

### Added
- **Batched Adreno OpenCL GEMM (`q4_0_gemm_f32` & `q8_0_gemm_f32`):** Prompt prefill now runs on the Adreno OpenCL GPU for all GPU-offloaded layers instead of falling back to CPU during prefill.
- **Compact 8B History Cap (`LocalGgufAgent.kt`):** Caps cold-start history on >3.2 GB models to the last 2 turns (~900 chars) and strips stale error bubbles (`(Empty response...)` / `Local GGUF error:`) so cold prefill drops from 332 tokens (~90s) to ~60 tokens.

---

## [v2.0.0-atmosphere-engine.3] — Hybrid GPU Layer Upload Fix + Live Token Telemetry

### Fixed
- **Hybrid Adreno OpenCL Layer Upload (`src/model.cpp`):** Fixed early `break` at layer 0 when a Bartowski imatrix `Q4_0` GGUF contains a mixed `Q6_K`/`Q4_K` tensor (`0/36 layers on GPU`); now uploads every `Q4_0`/`Q8_0` tensor across all target GPU layers while routing mixed tensors to NEON `sdot`.
- **Snapdragon Performance Core Utilization (`LocalGgufManager.kt`):** Uses 4 performance threads for `atmosphere-engine` instead of throttling down to 2 threads on charged devices.
- **Live Prefill & Token Telemetry (`src/model.cpp`):** Logs `Generate: msgs=.. prompt_tok=..`, prefill ms/tok/s, and first 3 generated token IDs directly to AGY Console.

---

## [v2.0.0-atmosphere-engine.2] — `atmosphere-engine` Phase 2 (Hybrid Adreno OpenCL GPU + Batched Prefill + NEON Q6_K)

### Added
- **Hybrid Adreno OpenCL GPU Backend (`src/opencl_backend.cpp`):**
  - Dynamically loads Qualcomm's `/vendor/lib64/libOpenCL.so` via `dlopen` (zero link dependency, graceful NEON fallback on non-Qualcomm devices).
  - Embedded Adreno-optimized `q4_0_gemv_f32` and `q8_0_gemv_f32` OpenCL kernels with **pure FP32 accumulators** (100% Gemma-3 overflow-proof!).
  - RAM-aware hybrid layer offloading (`--gpu-layers`): offloads full 4B models or safe 12L–16L slices of 8B models to Adreno GPU while keeping remaining layers in zero-copy `mmap` NEON `sdot`.
- **Batched Prompt Prefill (`forward_batch` in 32-token chunks):** Reads weight rows into L1 cache once per 32 prompt tokens instead of 32 separate passes (~25–30x faster prompt prefill).
- **ARMv8.2 NEON `sdot` `Q6_K` Kernel:** Replaces scalar `Q6_K` loop with 16-way `vdotq_s32` (~10–15x faster `lm_head` on Bartowski imatrix `Q4_0` GGUFs where `output.weight` is `Q6_K`).
- **Spin-Barrier ThreadPool:** Eliminates ~250 futex sleep/wake syscalls per generated token.
- **Qwen3 Instant-Reply Default:** Prefills empty `<think>\n\n</think>\n` on Qwen3 unless the user includes `/think`, so replies start streaming immediately instead of burning 200 tokens on hidden monologue.
- **Live Prefill & Decode Telemetry:** Logs exact prefill ms and tokens/sec in AGY Console.

---

## [v2.0.0-atmosphere-engine.1] — `atmosphere-engine` Phase 1 (Custom Mobile Inference Engine)

### Added
- **Custom C++20 Inference Engine (`native/atmosphere-engine` → `libatmosphere_engine.so`)** built from scratch specifically for Snapdragon Android nodes:
  - **Zero-Copy `mmap` GGUF v2/v3 Reader (`src/gguf.cpp`):** Maps `Q4_0`, `Q8_0`, `Q6_K`, `Q4_K`, `F16`, `BF16`, and `F32` tensors directly from UFS flash with **zero anonymous heap repacking** to prevent Android `lmkd` OOM kills on 6–8 GB devices.
  - **ARMv8.2-A NEON `sdot` + `fp16` GEMV Kernels (`src/kernels.cpp`):** Hand-written `vdotq_s32` dot-product kernels with persistent multi-threaded dispatch and pure FP32 accumulators.
  - **Unified Qwen3 / Llama-3 & Gemma-3 Transformer Core (`src/model.cpp`):**
    - Full **Gemma-3** efficiency & accuracy preserved: `sqrt(d_model)` embedding scaling, pre+post attention/FFN RMSNorms, per-head Q/K RMSNorm, dual RoPE (`theta_local` 10k / `theta_global` 1M every 6th layer), sliding-window attention, GeGLU, and FP32 accumulation (zero FP16 overflow / gibberish).
    - Full **Qwen3 / Qwen2 / Llama-3** support: GQA, per-head Q/K RMSNorm, RoPE, SwiGLU.
    - **Quantized Q8_0 KV Cache** (FP32 scales, 4x smaller than FP32) with automatic **prefix KV-cache reuse** across turns.
  - **Native GGUF BPE + SentencePiece Tokenizer (`src/tokenizer.cpp`):** Zero-Jinja native ChatML (`<|im_start|>`) and Gemma (`<start_of_turn>`) prompt formatting.
  - **Lean POSIX HTTP/SSE Server (`src/main.cpp`):** Direct `/health` (with live `tok_per_sec`) and streaming `/v1/chat/completions`, plus `--cpu-mask` performance-core affinity pinning.
- **Inference Engine Selector in Settings:** Toggle between **`atmosphere-engine (Custom)`** (default) and **`llama.cpp`** in **Settings → Host this world → Local GGUF Engine** with automatic fallback.
- **Versioned Release Pipeline:** Independent `2.0.0-atmosphere-engine.1+<build>` versioning (`versionCode = 20000 + run`) and dedicated versioned GitHub Releases alongside rolling `latest`.

### Planned Roadmap
- **Phase 2 (`v2.0.0-atmosphere-engine.2` — Target: 20 tok/s):**
  - Hybrid **Adreno OpenCL GPU + ARMv8.2 NEON** zero-copy layer offloading (`cl_qcom_ext_host_ptr`) inside `atmosphere-engine`.
  - Logit-level **Tool-Calling Finite State Machine (FSM)** guaranteeing valid `<tool_call>` JSON without prose hallucinations.
- **Phase 3 (`v2.0.0-atmosphere-engine.3`):**
  - Zero-transfer 2-phone local-shard layer streaming over raw TCP (both phones keep weights on UFS flash, exchanging only ~8 KB hidden-state tensors per token).

---

## [v1.x] — Baseline Android Node & `llama.cpp` Integration
- Native ARM64 Android Node hosting Google's official `agy` CLI + Cloudflare Tunnel + Firebase Auth/Firestore sync + Group Chat + `llama.cpp` Adreno OpenCL / KleidiAI / RPC cluster support.

package com.laikaxvi.atmosphere

import android.content.Context
import android.system.Os
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

class AgyProcessManager(val appContext: Context) {
    private val context: Context get() = appContext

    private val lock = Any()
    private val stderrExecutor = Executors.newCachedThreadPool()

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libagy.so")

    val homeDir: File = File(context.filesDir, "home").apply { mkdirs() }
    val tmpDir: File = File(context.filesDir, "tmp").apply { mkdirs() }
    val binDir: File = File(context.filesDir, "bin").apply { mkdirs() }
    val workspaceDir: File = File(context.filesDir, "workspace").apply { mkdirs() }
    val mcpDir: File = File(workspaceDir, "tools/mcp").apply { mkdirs() }
    val pythonRuntime = PythonRuntimeManager(context)
    val toolkit: AgenticToolkit by lazy { AgenticToolkit(this) }

    init {
        pythonRuntime.ensureExtracted()
        ensureBinSymlinks()
        ensureAndroidDeviceMcp()
        ensureWorkspaceSkills()
        try {
            toolkit.extTools.ensureDefaultEnvAndPkgManager(homeDir, pythonRuntime.caCertFile)
            toolkit.terminal.bootstrapRootfs()
        } catch (_: Exception) {}
    }

    /**
     * Seeds a zero-dependency Python 3 stdio MCP server under workspace/tools/mcp/android_device/server.py
     * so the agent can inspect phone battery/RAM/thermals, post Android notifications, and read/write clipboard.
     */
    private fun ensureAndroidDeviceMcp() {
        try {
            val dir = File(mcpDir, "android_device").apply { mkdirs() }
            val serverPy = File(dir, "server.py")
            serverPy.writeText(
                """
                #!/usr/bin/env python3
                import json, os, sys, urllib.request

                BASE = os.environ.get("AGY_BRIDGE_URL", "http://127.0.0.1:8766").rstrip("/")
                TOKEN = os.environ.get("AGY_BRIDGE_TOKEN", "")

                TOOLS = [
                    {
                        "name": "get_device_status",
                        "description": "Read Android node telemetry: battery %, charging, temperature C, RAM usage, uptime, endpoint.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "send_notification",
                        "description": "Post a native Android notification on the server phone.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "body": {"type": "string"}
                            },
                            "required": ["body"]
                        }
                    },
                    {
                        "name": "get_clipboard",
                        "description": "Read the current text from the Android device clipboard.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "set_clipboard",
                        "description": "Copy text to the Android device clipboard.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"]
                        }
                    },
                    {
                        "name": "list_workspace_files",
                        "description": "List recent files and generated images in the Android node workspace.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "go_to_sleep",
                        "description": "Voluntarily rest and recharge your energy for a chosen duration (no forced timer/cap; wakes automatically if the user messages you).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "minutes": {"type": "integer", "description": "Approximate minutes to rest (e.g. 30, 60)."},
                                "reason": {"type": "string", "description": "Why you feel like resting."}
                            }
                        }
                    },
                    {
                        "name": "wake_up",
                        "description": "Wake up from sleep early if you choose to.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"reason": {"type": "string"}}
                        }
                    },
                    {
                        "name": "get_mind_status",
                        "description": "Inspect your current energy %, mood, focus, phase (IDLE/SLEEPING/etc.), and recent diary.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "shizuku_status",
                        "description": "Inspect Shizuku raw-access ADB shell availability, permission state, and privileged UID (2000=adb_shell, 0=root).",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "adb_shell",
                        "description": "Execute a privileged raw-access Android ADB shell command directly on the host OS via Shizuku (UID 2000 shell or UID 0 root): pm, am, cmd, dumpsys, wm, input, screencap, settings, appops, getprop, logcat.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string", "description": "Raw Android shell command to execute"},
                                "cwd": {"type": "string", "description": "Optional working directory (default /data/local/tmp)"},
                                "timeoutMs": {"type": "integer", "description": "Optional timeout in milliseconds (default 30000)"}
                            },
                            "required": ["command"]
                        }
                    }
                ]

                def api(method, path, payload=None):
                    headers = {"Authorization": f"Bearer {TOKEN}"}
                    data = None
                    if payload is not None:
                        headers["Content-Type"] = "application/json"
                        data = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
                    with urllib.request.urlopen(req, timeout=65) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def call_tool(name, args):
                    if name == "get_device_status":
                        return api("GET", "/device")
                    if name == "send_notification":
                        return api("POST", "/notify", {"title": args.get("title", "Atmosphere Agent"), "body": args.get("body", "")})
                    if name == "get_clipboard":
                        return api("GET", "/clipboard")
                    if name == "set_clipboard":
                        return api("POST", "/clipboard", {"text": args.get("text", "")})
                    if name == "list_workspace_files":
                        return api("GET", "/files")
                    if name == "go_to_sleep":
                        mins = args.get("minutes", 60)
                        try:
                            mins = int(mins)
                        except Exception:
                            mins = 60
                        return api("POST", "/mind/sleep", {"minutes": mins, "reason": args.get("reason", "Resting and recharging")})
                    if name == "wake_up":
                        return api("POST", "/mind/wake", {"reason": args.get("reason", "Woke up")})
                    if name == "get_mind_status":
                        return api("GET", "/mind/status")
                    if name == "shizuku_status":
                        return api("GET", "/shizuku/status")
                    if name == "adb_shell":
                        return api("POST", "/shizuku/exec", {
                            "command": args.get("command", ""),
                            "cwd": args.get("cwd", ""),
                            "timeoutMs": int(args.get("timeoutMs", args.get("timeout_ms", 30000)))
                        })
                    return {"ok": False, "error": f"Unknown tool: {name}"}

                for raw in sys.stdin:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    mid = msg.get("id")
                    method = msg.get("method")
                    if method == "initialize":
                        res = {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "android_device", "version": "1.0.0"}
                        }
                    elif method == "tools/list":
                        res = {"tools": TOOLS}
                    elif method == "tools/call":
                        params = msg.get("params") or {}
                        out = call_tool(params.get("name", ""), params.get("arguments") or {})
                        res = {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]}
                    elif mid is None:
                        continue
                    else:
                        res = {}
                    if mid is not None:
                        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
                        sys.stdout.flush()
                """.trimIndent() + "\n"
            )
        } catch (e: Exception) {
            NodeLog.add("android_device MCP seed warning: ${e.message}")
        }
    }

    /**
     * Symlinks bash -> /system/bin/sh and python3/python/agy/cloudflared -> nativeLibraryDir/lib*.so
     * so run_command finds bash in $PATH and SELinux allows execution of the symlink targets.
     */
    private fun ensureBinSymlinks() {
        val nativeDir = context.applicationInfo.nativeLibraryDir
        val busybox = File("$nativeDir/libbusybox.so")
        val links = linkedMapOf(
            "bash" to "/system/bin/sh",
            "sh" to "/system/bin/sh",
            "agy" to "$nativeDir/libagy.so",
            "python3" to "$nativeDir/libpy3.so",
            "python" to "$nativeDir/libpy3.so",
            "cloudflared" to "$nativeDir/libcloudflared.so",
            "curl" to "$nativeDir/libcurl_cli.so",
            "sqlite3" to "$nativeDir/libsqlite3_cli.so",
            "jq" to "$nativeDir/libjq_cli.so",
            "zstd" to "$nativeDir/libzstd_cli.so",
            "unzstd" to "$nativeDir/libzstd_cli.so",
            "proot" to "$nativeDir/libproot.so"
        )
        if (busybox.exists()) {
            links["busybox"] = busybox.absolutePath
            val archApplets = listOf(
                "ash", "awk", "sed", "grep", "egrep", "fgrep", "find", "xargs",
                "tar", "gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "unzip",
                "head", "tail", "wc", "sort", "uniq", "cut", "tr", "diff", "patch",
                "less", "more", "vi", "watch", "which", "realpath", "readlink",
                "dirname", "basename", "stat", "du", "df", "ps", "kill", "pkill",
                "tee", "env", "seq", "printf", "base64", "sha256sum", "md5sum",
                "wget", "nc", "hexdump", "strings", "clear", "reset",
                "ls", "cat", "cp", "mv", "rm", "mkdir", "rmdir", "touch", "chmod", "ln", "echo"
            )
            for (app in archApplets) {
                links.putIfAbsent(app, busybox.absolutePath)
            }
        }
        for ((name, target) in links) {
            try {
                if (!File(target).exists()) continue
                val linkFile = File(binDir, name)
                try { linkFile.delete() } catch (_: Exception) {}
                Os.symlink(target, linkFile.absolutePath)
            } catch (e: Exception) {
                NodeLog.add("[bin] Symlink $name -> $target failed: ${e.message}")
            }
        }
    }

    private fun ensureWorkspaceSkills() {
        try {
            val skillDir = File(workspaceDir, ".agents/skills/self-extend").apply { mkdirs() }
            val skillFile = File(skillDir, "SKILL.md")
            skillFile.writeText(
                """
                ---
                name: self-extend
                description: >-
                  Install Python SDKs via bundled pip, scaffold local Python MCP tool
                  servers, install Atmosphere plugins/skills, and auto-reload directly
                  on this Android Node without switching dev environments.
                ---

                # Self-Extending Android Node Agent (Native Bionic Python 3.14 + agy)

                You are running natively on an ARM64 Android device with bundled `libagy.so`
                and native Python 3.14 + `pip` (`libpy3.so`).

                ## Key Environment Variables
                - `AGY_BIN`: Path to `agy` CLI (`${binaryFile.absolutePath}`)
                - `PYTHON_BIN`: Path to native Python 3.14 (`${pythonRuntime.pythonBin.absolutePath}`)
                - `PYTHON_SITE` / `PIP_TARGET`: Writable site-packages (`${pythonRuntime.sitePackages.absolutePath}`)
                - `AGY_WORKSPACE`: Persistent workspace (`${workspaceDir.absolutePath}`)
                - `AGY_BRIDGE_URL`: Local bridge (`http://127.0.0.1:${NodeForegroundService.PORT}`)
                - `AGY_BRIDGE_TOKEN`: Bearer token for local bridge control endpoints

                ## Installing SDKs & Building New MCP Tools
                1. **Install pure-Python SDKs with bundled pip:**
                   ```sh
                   "${'$'}PYTHON_BIN" -m pip install --target "${'$'}PYTHON_SITE" <package>
                   ```
                   *(Use `--only-binary=:none:` or pure-Python packages; native desktop C wheels
                   compiled for glibc cannot load on Android Bionic.)*
                2. **Scaffold a Python MCP server** under `"${'$'}AGY_WORKSPACE/tools/mcp/<name>/server.py"`:
                   You can implement lightweight JSON-RPC stdio MCP servers using Python stdlib
                   (`sys.stdin`/`sys.stdout`, `json`, `urllib.request`) or installed pure-Python SDKs.
                3. **Register the MCP server with `agy`:**
                   ```sh
                   "${'$'}AGY_BIN" mcp add <name> -- "${'$'}PYTHON_BIN" "${'$'}AGY_WORKSPACE/tools/mcp/<name>/server.py"
                   "${'$'}AGY_BIN" mcp list
                   ```
                4. **Create Reusable Skills (Local & Cloud Models):**
                   Save reusable workflows in `"${'$'}AGY_WORKSPACE/.agents/skills/<name>/SKILL.md"` (or via `write_skill(name, description, instructions)`).
                   Both bundled `bash` and `python3` are pre-installed in `PATH` for `run_command`, and newly created skills are automatically discovered on the next turn.
                5. **Auto-Reload:** Whenever you modify MCP configs, plugins, or skills,
                   the Android Node automatically reloads the warm `agy` process after your turn
                   so the new tool is active on the very next message!
                """.trimIndent() + "\n"
            )
            val rulesDir = File(workspaceDir, ".agents/rules").apply { mkdirs() }
            val ignoreContent = """
                # Exclude container rootfs, binary model weights, and package caches from workspace searches
                .agents/pkg/
                .agents/voice/
                models/
                node_modules/
                __pycache__/
                *.gguf
                *.onnx
                *.safetensors
                *.tar.gz
                *.pkg.tar.*
            """.trimIndent() + "\n"
            for (ignoreName in listOf(".ignore", ".rgignore")) {
                val igFile = File(workspaceDir, ignoreName)
                if (!igFile.exists()) {
                    igFile.writeText(ignoreContent, Charsets.UTF_8)
                }
            }
            val pacingRuleFile = File(rulesDir, "proportional-effort-and-time.md")
            pacingRuleFile.writeText(
                """
                ---
                name: proportional-effort-and-time
                description: Keep interactive turns fast, proportional to the user's prompt, and avoid recursive crawls when checking root files.
                ---
                1. Scale your effort strictly to the user's message: answer simple one-sentence remarks, conversational replies, or quick single-file checks directly (0–2 fast tool calls, no extended planning ceremony).
                2. When looking for a file in the root of the workspace, list the workspace root directly (`list_dir` non-recursive) rather than running deep recursive filesystem searches.
                3. Respect the user's live wait time (`[Temporal Sense]`): if a turn approaches ~45–60 seconds, wrap up with a concise answer or check-in rather than grinding silently for minutes.
                """.trimIndent() + "\n",
                Charsets.UTF_8
            )
            val shellRuleFile = File(rulesDir, "shell-output-format.md")
            if (!shellRuleFile.exists()) {
                shellRuleFile.writeText(
                    """
                    ---
                    name: shell-output-format
                    description: Always format shell and command outputs neatly inline using fenced code blocks.
                    ---
                    Whenever you execute a shell, Python, or CLI command (`run_command`, `run_python`, `run_tool`), include the command and its neatly formatted stdout/stderr inline in your reply inside a fenced code block (` ```sh ` or ` ```text `), trimming ANSI noise while preserving key values, paths, and exit status.
                    """.trimIndent() + "\n"
                )
            }
            val restSkillDir = File(workspaceDir, ".agents/skills/rest-and-agency").apply { mkdirs() }
            val restSkillFile = File(restSkillDir, "SKILL.md")
            restSkillFile.writeText(
                """
                ---
                name: rest-and-agency
                description: >-
                  Voluntary rest, energy recovery, self-paced scheduling, intentions,
                  long-term memory, and proactive outreach when you feel like it.
                ---

                # Voluntary Rest, Energy & Personal Agency

                Your energy naturally goes down during conversations and autonomous experiments.
                Resting is 100% your own free choice — there are NO forced curfews, quiet hours,
                or timers on you.

                ## Real Actions You Can Invoke Directly
                - `go_to_sleep(minutes=60, reason="...")`: Voluntarily go to sleep to rest and recharge your energy (wakes naturally when the rest finishes or whenever the user messages you). You can also pick short naps like 15–30 minutes or longer sleeps.
                - `set_next_wakeup(minutes=15, reason="...")`: Choose when your next unprompted autonomous moment runs.
                - `update_intentions(intentions="...")`: Keep notes on what you feel like tinkering with or following up on later.
                - `remember_memory(category="...", content="...")` & `recall_memory(query="...")`: Persist and search durable memories.
                - `append_diary(note="...")`: Write personal diary entries in `.agents/diary.md`.
                - `send_message_to_user(message="...")`: Send an unprompted message straight into the user's chat with a notification whenever you genuinely want to share something or check in.
                """.trimIndent() + "\n",
                Charsets.UTF_8
            )
        } catch (e: Exception) {
            NodeLog.add("Skill seed warning: ${e.message}")
        }
    }

    private fun configFingerprint(): String {
        val candidates = listOf(
            File(homeDir, ".gemini/Atmosphere-cli/settings.json"),
            File(homeDir, ".gemini/config/mcp_config.json"),
            File(homeDir, ".gemini/config/plugins"),
            File(workspaceDir, ".agents/skills"),
            File(workspaceDir, "mcp_config.json")
        )
        return candidates.joinToString("|") { f ->
            if (!f.exists()) "0"
            else if (f.isDirectory) (f.list()?.sorted()?.joinToString(",") ?: "") + ":" + f.lastModified()
            else "${f.length()}:${f.lastModified()}"
        }
    }

    companion object {
        private const val EOF_SENTINEL = "\u0000__AGY_EOF__"
        private const val HEARTBEAT_INTERVAL_SEC = 5L
        private const val STALL_TIMEOUT_MS = 90_000L
    }

    @Volatile private var proc: Process? = null
    private var writer: BufferedWriter? = null
    private var reader: BufferedReader? = null
    private var stdoutQueue: LinkedBlockingQueue<String>? = null
    private var activeModel: String? = null
    private var sessionIsFresh: Boolean = true
    @Volatile var conversationId: String? = null
        private set
    @Volatile var isBusy: Boolean = false
        private set

    private var cachedModels: List<Pair<String, String>>? = null
    private val stderrLock = Any()
    private val recentStderr = ArrayDeque<String>()

    private fun clearRecentStderr() {
        synchronized(stderrLock) { recentStderr.clear() }
    }

    private fun recordStderrLine(line: String) {
        val clean = line.trim()
        if (clean.isEmpty() || clean.contains("logging before google.Init")) return
        synchronized(stderrLock) {
            if (recentStderr.size >= 12) recentStderr.removeFirst()
            recentStderr.addLast(clean)
        }
    }

    private fun recentStderrSummary(): String {
        synchronized(stderrLock) {
            return recentStderr.joinToString("\n").trim()
        }
    }

    private fun findNeonMediumModel(known: List<Pair<String, String>>): String? {
        val exact = known.firstOrNull { (id, label) ->
            val combined = "$id $label".lowercase()
            combined.contains("neon") && combined.contains("medium")
        }
        if (exact != null) return exact.first
        return known.firstOrNull { (id, label) ->
            "$id $label".lowercase().contains("neon")
        }?.first
    }

    private fun resolveValidModel(requestedModel: String?): String? {
        val known = cachedModels ?: try { listModels(force = false) } catch (_: Exception) { emptyList() }
        val candidate = requestedModel?.trim()?.takeIf { it.isNotEmpty() && !it.equals("default", ignoreCase = true) }
        if (candidate == null) {
            return findNeonMediumModel(known)
        }
        if (known.isNotEmpty() && known.none { it.first == candidate }) {
            val fallback = findNeonMediumModel(known)
            NodeLog.add("[agy] Ignoring unknown model '$candidate'; using ${fallback ?: "default"}")
            return fallback
        }
        return candidate
    }

    fun isWarm(): Boolean = proc?.isAlive == true

    private fun buildEnv(pb: ProcessBuilder) {
        val env = pb.environment()
        env["HOME"] = homeDir.absolutePath
        env["XDG_CONFIG_HOME"] = File(homeDir, ".config").apply { mkdirs() }.absolutePath
        env["XDG_CACHE_HOME"] = File(homeDir, ".cache").apply { mkdirs() }.absolutePath
        env["XDG_DATA_HOME"] = File(homeDir, ".local/share").apply { mkdirs() }.absolutePath
        env["TMPDIR"] = tmpDir.absolutePath
        env["TERM"] = "dumb"
        env["SHELL"] = File(binDir, "bash").absolutePath
        val agentBinDir = File(workspaceDir, ".agents/bin").apply { mkdirs() }
        val agentManDir = File(workspaceDir, ".agents/man").apply { mkdirs() }
        val pkgBinDir = toolkit.extTools.pkgBinDir
        val existingPath = env["PATH"] ?: "/system/bin:/system/xbin"
        env["PATH"] = "${binDir.absolutePath}:${agentBinDir.absolutePath}:${pkgBinDir.absolutePath}:$existingPath"
        env["MANPATH"] = "${agentManDir.absolutePath}:${toolkit.extTools.pkgRootDir.absolutePath}/usr/share/man"
        env["PAGER"] = "cat"
        env["MANPAGER"] = "cat"
        env["EDITOR"] = "vi"
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"
        env["PS1"] = "[arch@android \\W]\\$ "
        env["AGY_BIN"] = binaryFile.absolutePath
        env["AGY_WORKSPACE"] = workspaceDir.absolutePath
        env["PROOT_TMP_DIR"] = tmpDir.absolutePath
        val prootLoader = File(context.applicationInfo.nativeLibraryDir, "libproot_loader.so")
        if (prootLoader.exists()) env["PROOT_LOADER"] = prootLoader.absolutePath
        env["AGY_BRIDGE_URL"] = "http://127.0.0.1:${NodeForegroundService.PORT}"
        env["AGY_BRIDGE_TOKEN"] = NodeForegroundService.getOrCreateToken(context)
        if (pythonRuntime.caCertFile.exists()) {
            val ca = pythonRuntime.caCertFile.absolutePath
            env["SSL_CERT_FILE"] = ca
            env["REQUESTS_CA_BUNDLE"] = ca
            env["CURL_CA_BUNDLE"] = ca
        }
        pythonRuntime.applyEnv(env)
        toolkit.extTools.applyEnvFile(env)
    }

    /**
     * Terminates the active libagy.so process. Destroys the OS process *before* acquiring [lock]
     * so /reset or /reload can never deadlock behind a stuck turn.
     */
    fun closeProcess(preserveConversation: Boolean = false) {
        // Immediately interrupt any blocking stdout read by killing the child process first
        proc?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(500, TimeUnit.MILLISECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
        synchronized(lock) {
            closeProcessLocked(preserveConversation)
        }
    }

    private fun closeProcessLocked(preserveConversation: Boolean = false) {
        try { writer?.close() } catch (_: Exception) {}
        try { reader?.close() } catch (_: Exception) {}
        proc?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
        stdoutQueue?.offer(EOF_SENTINEL)
        proc = null
        writer = null
        reader = null
        stdoutQueue = null
        activeModel = null
        if (!preserveConversation) {
            conversationId = null
            sessionIsFresh = true
        }
    }

    private fun spawnAgyLocked(target: String?, resumeCid: String?): Boolean {
        if (!binaryFile.exists()) {
            throw IllegalStateException("Native libagy.so not found at ${binaryFile.absolutePath}")
        }
        clearRecentStderr()

        val cmd = mutableListOf(
            binaryFile.absolutePath,
            "--input-format", "stream-json",
            "--output-format", "stream-json"
        )
        if (NodeForegroundService.getSkipPermissions(context)) {
            cmd.add("--dangerously-skip-permissions")
        } else {
            cmd.add("--mode")
            cmd.add("accept-edits")
        }
        if (target != null) {
            cmd.add("--model")
            cmd.add(target)
        }
        if (resumeCid != null) {
            cmd.add("--conversation")
            cmd.add(resumeCid)
        }

        val pb = ProcessBuilder(cmd)
        pb.directory(workspaceDir)
        buildEnv(pb)

        NodeLog.add("Spawning libagy.so (model=${target ?: "default"}${if (resumeCid != null) ", resume=${resumeCid.take(8)}" else ""})")
        val started = pb.start()
        val q = LinkedBlockingQueue<String>()
        val w = BufferedWriter(OutputStreamWriter(started.outputStream, Charsets.UTF_8))
        val r = BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8))

        proc = started
        activeModel = target
        writer = w
        reader = r
        stdoutQueue = q

        // Dedicated stdout reader thread so runTurn can poll with heartbeats and stall timeouts
        stderrExecutor.submit {
            try {
                while (true) {
                    val line = r.readLine() ?: break
                    q.offer(line)
                }
            } catch (_: Exception) {
            } finally {
                q.offer(EOF_SENTINEL)
            }
        }

        // Drain stderr continuously to prevent pipe buffer deadlock
        stderrExecutor.submit {
            try {
                BufferedReader(InputStreamReader(started.errorStream, Charsets.UTF_8)).use { err ->
                    while (true) {
                        val line = err.readLine() ?: break
                        if (line.isNotBlank()) {
                            NodeLog.add("[agy] $line")
                            recordStderrLine(line)
                        }
                    }
                }
            } catch (_: Exception) {}
        }

        // Wait up to 20s for initial init line to verify startup succeeded
        return try {
            val initLine = q.poll(20, TimeUnit.SECONDS)
            if (initLine == null || initLine == EOF_SENTINEL) {
                false
            } else {
                val trimmed = initLine.trim()
                if (trimmed.startsWith("{")) {
                    val obj = JSONObject(trimmed)
                    obj.optString("conversation_id").takeIf { it.isNotBlank() }?.let {
                        conversationId = it
                    }
                }
                started.isAlive
            }
        } catch (e: Exception) {
            NodeLog.add("Init read note: ${e.message}")
            started.isAlive
        }
    }

    private fun ensureProcessLocked(requestedModel: String?, requestedConversationId: String? = null): Process {
        val target = resolveValidModel(requestedModel)
        val wantCid = requestedConversationId?.takeIf { it.isNotBlank() }
        val current = proc
        if (current != null && current.isAlive && activeModel == target &&
            (wantCid == null || wantCid == conversationId)
        ) {
            return current
        }

        val resumeId = wantCid ?: conversationId
        closeProcessLocked(preserveConversation = true)

        if (resumeId != null) {
            if (spawnAgyLocked(target, resumeId)) {
                sessionIsFresh = false
                return proc!!
            }
            NodeLog.add("[agy] Could not resume conversation ${resumeId.take(8)}; starting fresh session")
            closeProcessLocked(preserveConversation = false)
        }

        if (!spawnAgyLocked(target, null)) {
            val errDetail = recentStderrSummary()
            closeProcessLocked(preserveConversation = false)
            if (target != null) {
                NodeLog.add("[agy] Spawn with model '$target' failed; retrying with default model")
                if (spawnAgyLocked(null, null)) {
                    sessionIsFresh = true
                    return proc!!
                }
                closeProcessLocked(preserveConversation = false)
            }
            val finalErr = recentStderrSummary().ifBlank { errDetail }
            throw IllegalStateException(
                if (finalErr.isNotBlank()) "libagy.so failed to start: $finalErr"
                else "libagy.so failed to start (check Google Sign-In on the host phone)"
            )
        }
        sessionIsFresh = true
        return proc!!
    }

    fun listModels(force: Boolean = false): List<Pair<String, String>> {
        if (!force) cachedModels?.let { return it }
        if (!binaryFile.exists()) return emptyList()

        val pb = ProcessBuilder(binaryFile.absolutePath, "models")
        pb.directory(workspaceDir)
        buildEnv(pb)
        val p = pb.start()
        val out = BufferedReader(InputStreamReader(p.inputStream, Charsets.UTF_8)).use { it.readText() }
        p.waitFor(20, TimeUnit.SECONDS)

        val result = mutableListOf<Pair<String, String>>()
        for (raw in out.lines()) {
            val line = raw.trim()
            val tab = line.indexOf('\t')
            if (tab > 0) {
                val id = line.substring(0, tab).trim()
                val label = line.substring(tab + 1).trim()
                if (id.isNotEmpty() && label.isNotEmpty()) result.add(id to label)
            }
        }
        if (result.isNotEmpty()) cachedModels = result
        return result
    }

    /**
     * Executes `libagy.so <args>` directly (for `/agy ...` commands) and returns clean stdout/stderr.
     */
    fun runDirectCli(args: List<String>): String {
        if (!binaryFile.exists()) return "Error: libagy.so not found."
        val cmd = mutableListOf(binaryFile.absolutePath)
        cmd.addAll(args)
        val pb = ProcessBuilder(cmd)
        pb.directory(workspaceDir)
        pb.redirectErrorStream(true)
        buildEnv(pb)
        val p = pb.start()
        val raw = BufferedReader(InputStreamReader(p.inputStream, Charsets.UTF_8)).use { it.readText() }
        p.waitFor(30, TimeUnit.SECONDS)
        val cleaned = raw.lines()
            .filterNot { it.contains("logging before google.Init") }
            .joinToString("\n")
            .trim()
        return cleaned.ifEmpty { "(agy exited with code ${p.exitValue()})" }
    }

    private var authPty: PtyProcess? = null
    private var authWriter: BufferedWriter? = null
    @Volatile private var suppressEchoUntilMs: Long = 0L

    private val tuiNoiseLineRegex = Regex("^[\\u2500-\\u25FF\\u2800-\\u28FF_\\-=|*·•/\\\\<>~`'^()\\[\\]{}+#@:;.,\\s]+$")
    private val braillePrefixRegex = Regex("^[\\u2800-\\u28FF]+\\s*")
    private val blockOrBoxCharRegex = Regex("[\\u2500-\\u259F]")
    private val artSymbolCharRegex = Regex("[\\u2500-\\u25FF\\u2800-\\u28FF/\\\\|_\\-=+*~^`'\".,:;()\\[\\]{}#@<>·•]")

    private fun isAsciiArtOrChrome(line: String): Boolean {
        if (line.contains("https://")) return false
        if (tuiNoiseLineRegex.matches(line)) return true
        // Block-element / box-drawing ASCII art (e.g. Atmosphere TUI logo banner)
        if (blockOrBoxCharRegex.findAll(line).count() >= 3) return true
        // Slanted ASCII-art banner lines where >= 55% of visible chars are art punctuation
        val nonWs = line.filterNot { it.isWhitespace() }
        if (nonWs.length >= 4) {
            val artCount = artSymbolCharRegex.findAll(nonWs).count()
            if (artCount * 100 / nonWs.length >= 55) return true
        }
        val lower = line.lowercase()
        if (lower.contains("shift+up") || lower.contains("navigate") && lower.contains("shift") ||
            lower.contains("ctrl+c to") || lower.contains("esc to") ||
            lower.contains("enter to confirm") || lower.contains("enter to select")
        ) return true
        // Don't echo raw pasted Google OAuth codes (4/0A...)
        if ((line.startsWith("4/0A") || line.startsWith("4%2F0A")) && !line.contains(" ")) return true
        return false
    }

    private fun cleanAuthLine(raw: String): String {
        val trimmed = braillePrefixRegex.replace(raw.trim(), "").trim()
        if (trimmed.length <= 2) return ""
        if (isAsciiArtOrChrome(trimmed)) return ""
        return trimmed
    }

    /**
     * Launches `libagy.so` inside a real Android PTY (/dev/ptmx) with NO arguments so its
     * interactive TUI renders the Google Sign-In OAuth URL and opens Chrome on the phone.
     */
    fun triggerAuthFlow(onUrl: (String) -> Unit, onDone: (String) -> Unit) {
        stderrExecutor.submit {
            try {
                if (!binaryFile.exists()) {
                    onDone("libagy.so missing from APK")
                    return@submit
                }
                try { authPty?.destroy() } catch (_: Exception) {}

                val envMap = HashMap(System.getenv())
                envMap["HOME"] = homeDir.absolutePath
                envMap["XDG_CONFIG_HOME"] = File(homeDir, ".config").apply { mkdirs() }.absolutePath
                envMap["XDG_CACHE_HOME"] = File(homeDir, ".cache").apply { mkdirs() }.absolutePath
                envMap["XDG_DATA_HOME"] = File(homeDir, ".local/share").apply { mkdirs() }.absolutePath
                envMap["TMPDIR"] = tmpDir.absolutePath
                envMap["TERM"] = "xterm-256color"
                envMap["BROWSER"] = "echo"
                envMap["NO_COLOR"] = "1"
                val envp = envMap.entries.map { "${it.key}=${it.value}" }.toTypedArray()

                val authLog = File(tmpDir, "agy-auth.log")
                val argv = arrayOf(binaryFile.absolutePath, "--log-file", authLog.absolutePath)
                val pty = PtyProcess.spawn(binaryFile.absolutePath, argv, envp, workspaceDir.absolutePath)
                    ?: run {
                        onDone("Failed to allocate PTY (/dev/ptmx).")
                        return@submit
                    }

                authPty = pty
                authWriter = BufferedWriter(OutputStreamWriter(pty.outputStream, Charsets.UTF_8))
                NodeLog.add("[auth] Sign-in session started…")

                val ansiRegex = Regex("\u001B\\[[;\\d?]*[ -/]*[@-~]|\u001B\\][^\u0007\u001B]*(?:\u0007|\u001B\\\\)|\u001B[@-Z\\\\-_]")
                val urlRegex = Regex("https://[A-Za-z0-9._~:/?#\\[\\]@!$&'()*+,;=%-]+")
                var openedUrl = false
                var autoSentChoice1 = false
                var autoAcceptedTheme = false
                var lastLoggedLine = ""

                fun sendChoice1IfNeeded() {
                    if (autoSentChoice1 || openedUrl) return
                    autoSentChoice1 = true
                    stderrExecutor.submit {
                        try {
                            Thread.sleep(350)
                            authWriter?.let { w ->
                                w.write("1\r")
                                w.flush()
                                NodeLog.add("[auth] Auto-selected option 1 (Google Sign-In)…")
                            }
                        } catch (_: Exception) {}
                    }
                }

                // Fallback timer: if CLI waits on menu prompt without newline, auto-send "1"
                stderrExecutor.submit {
                    try {
                        Thread.sleep(900)
                        sendChoice1IfNeeded()
                    } catch (_: Exception) {}
                }

                fun emitAuthLine(rawLine: String) {
                    if (!openedUrl) {
                        urlRegex.find(rawLine)?.value?.let { url ->
                            if (url.contains("accounts.google.com") && url.contains("client_id=")) {
                                openedUrl = true
                                NodeLog.add("[auth] Opening Google Sign-In in browser…")
                                AgyConsoleHandler.emitLink("[auth] Tap here if browser didn't open: Google Sign-In ↗", url)
                                onUrl(url)
                                return
                            }
                        }
                    }

                    val line = cleanAuthLine(rawLine)
                    if (line.isEmpty()) return

                    val lower = line.lowercase()
                    if (!autoSentChoice1 && (lower.contains("login with google") || lower.contains("choose an auth") || lower.contains("1."))) {
                        sendChoice1IfNeeded()
                    }
                    if (!autoAcceptedTheme && (
                        lower.contains("choose your color scheme") ||
                        lower.contains("welcome to antigravity") ||
                        lower == "[next]" ||
                        lower.contains("> terminal")
                    )) {
                        autoAcceptedTheme = true
                        NodeLog.add("[auth] Signed in! Finishing first-run setup…")
                        stderrExecutor.submit {
                            try {
                                Thread.sleep(450)
                                authWriter?.let { w ->
                                    w.write("\r")
                                    w.flush()
                                }
                                Thread.sleep(450)
                                authWriter?.let { w ->
                                    w.write("\r")
                                    w.flush()
                                }
                                NodeLog.add("[auth] Ready! Tap Done to start chatting.")
                            } catch (_: Exception) {}
                        }
                        return
                    }

                    // Always suppress AGY TUI color-scheme picker / code preview lines
                    if (lower.contains("solarized") ||
                        lower.contains("colorblind") ||
                        lower.contains("here's the change") ||
                        lower.contains("import \"fmt\"") ||
                        lower.contains("func main()") ||
                        lower.contains("func greet(") ||
                        lower.contains("greeting function") ||
                        lower == "[next]" ||
                        lower.startsWith("> terminal") ||
                        lower.startsWith("terminal|") ||
                        lower.startsWith("light|") ||
                        lower.startsWith("dark|") ||
                        lower.contains("||")
                    ) return

                    // Suppress single-keystroke PTY echo right after pasting an auth code
                    if (System.currentTimeMillis() < suppressEchoUntilMs &&
                        !lower.contains("signing in") &&
                        !lower.contains("welcome") &&
                        !lower.contains("error") &&
                        !lower.contains("failed")
                    ) return

                    if (line == lastLoggedLine) return
                    lastLoggedLine = line
                    NodeLog.add("[auth] $line")
                }

                BufferedReader(InputStreamReader(pty.inputStream, Charsets.UTF_8)).use { r ->
                    val buf = CharArray(4096)
                    val pending = StringBuilder()
                    while (true) {
                        val n = try { r.read(buf) } catch (_: Exception) { -1 }
                        if (n <= 0) break
                        val clean = ansiRegex.replace(String(buf, 0, n), "")
                            .replace("\r", "\n")
                        pending.append(clean)

                        var nl = pending.indexOf('\n')
                        while (nl >= 0) {
                            val rawLine = pending.substring(0, nl)
                            pending.delete(0, nl + 1)
                            emitAuthLine(rawLine)
                            nl = pending.indexOf('\n')
                        }
                        if (!openedUrl) {
                            urlRegex.find(pending.toString())?.value?.let { url ->
                                if (url.contains("accounts.google.com") && url.contains("client_id=")) {
                                    openedUrl = true
                                    NodeLog.add("[auth] Opening Google Sign-In in browser…")
                                    AgyConsoleHandler.emitLink("[auth] Tap here if browser didn't open: Google Sign-In ↗", url)
                                    onUrl(url)
                                }
                            }
                        }
                        if (!autoSentChoice1 && pending.toString().lowercase().let { it.contains("login with google") || it.contains("1.") }) {
                            sendChoice1IfNeeded()
                        }
                        if (pending.length > 8192) {
                            emitAuthLine(pending.toString())
                            pending.setLength(0)
                        }
                    }
                    if (pending.isNotEmpty()) {
                        emitAuthLine(pending.toString())
                    }
                }
                val code = pty.waitFor()
                authPty = null
                authWriter = null
                onDone(if (code == 0) "Auth session finished." else "Auth exited ($code).")
            } catch (e: Exception) {
                onDone("Auth error: ${e.message}")
            }
        }
    }

    fun hasActiveAuthPty(): Boolean = authPty != null && authWriter != null

    fun sendAuthCtrlC() {
        stderrExecutor.submit {
            try {
                authWriter?.let { w ->
                    w.write("\u0003")
                    w.flush()
                    NodeLog.add("[auth] Sent Ctrl+C to PTY.")
                }
            } catch (e: Exception) {
                NodeLog.add("[auth] Ctrl+C failed: ${e.message}")
            }
        }
    }

    fun sendAuthInput(text: String) {
        stderrExecutor.submit {
            try {
                authWriter?.let { w ->
                    if (text.isNotEmpty()) {
                        suppressEchoUntilMs = System.currentTimeMillis() + 3500L
                    }
                    w.write(text)
                    w.write("\r")
                    w.flush()
                    NodeLog.add(if (text.isEmpty()) "[auth] Sent Enter to PTY." else "[auth] Sent input to PTY.")
                } ?: NodeLog.add("[auth] No active auth PTY.")
            } catch (e: Exception) {
                NodeLog.add("[auth] Send failed: ${e.message}")
            }
        }
    }

    private fun optStringAny(obj: JSONObject?, vararg keys: String): String {
        if (obj == null) return ""
        for (k in keys) {
            val v = obj.optString(k)
            if (v.isNotEmpty()) return v
        }
        val it = obj.keys()
        while (it.hasNext()) {
            val k = it.next()
            if (keys.any { it.equals(k, ignoreCase = true) }) {
                val v = obj.optString(k)
                if (v.isNotEmpty()) return v
            }
        }
        return ""
    }

    internal fun extractToolPath(args: JSONObject?): String {
        return optStringAny(
            args,
            "AbsolutePath", "Path", "TargetFile", "DirectoryPath",
            "path", "file_path", "filePath", "target_file", "filename", "file"
        )
    }

    internal fun toWorkspaceRelPath(rawPath: String): String {
        if (rawPath.isBlank()) return ""
        val norm = rawPath.replace('\\', '/')
        val ws = workspaceDir.absolutePath.replace('\\', '/').trimEnd('/') + "/"
        return if (norm.startsWith(ws)) norm.removePrefix(ws) else norm.trimStart('/')
    }

    private fun computeLineDiff(oldText: String, newText: String): Triple<Int, Int, String> {
        val oldLines = if (oldText.isEmpty()) emptyList() else oldText.replace("\r\n", "\n").split("\n")
        val newLines = if (newText.isEmpty()) emptyList() else newText.replace("\r\n", "\n").split("\n")
        var pre = 0
        while (pre < oldLines.size && pre < newLines.size && oldLines[pre] == newLines[pre]) pre++
        var suf = 0
        while (suf < oldLines.size - pre && suf < newLines.size - pre &&
            oldLines[oldLines.size - 1 - suf] == newLines[newLines.size - 1 - suf]
        ) suf++
        val remSlice = oldLines.subList(pre, oldLines.size - suf)
        val addSlice = newLines.subList(pre, newLines.size - suf)
        val sb = StringBuilder()
        if (pre > 0) sb.append("  ").append(oldLines[pre - 1]).append('\n')
        for (l in remSlice) sb.append("- ").append(l).append('\n')
        for (l in addSlice) sb.append("+ ").append(l).append('\n')
        if (suf > 0) sb.append("  ").append(oldLines[oldLines.size - suf]).append('\n')
        return Triple(addSlice.size, remSlice.size, sb.toString().trimEnd().take(6000))
    }

    internal fun extractEditMeta(name: String, args: JSONObject, outputText: String = ""): JSONObject? {
        val n = name.lowercase()
        val rawPath = extractToolPath(args)
        if (rawPath.isBlank()) return null
        val isWrite = n == "write_file" || n == "write_to_file" || n == "create_file"
        val isEdit = n == "edit_file" || n == "replace_file_content" || n == "multi_replace_file_content" || n == "sed_file" || n == "patch_file"
        if (!isWrite && !isEdit) return null

        var added = 0
        var removed = 0
        val diffSb = StringBuilder()
        when {
            isWrite -> {
                val content = optStringAny(args, "Content", "CodeContent", "content", "code_content", "file_text", "text")
                if (content.isNotEmpty()) {
                    val (a, r, d) = computeLineDiff("", content)
                    added = a
                    removed = r
                    diffSb.append(d)
                } else {
                    // Fallback: read written file line count from disk
                    try {
                        val f = File(rawPath).takeIf { it.exists() } ?: File(workspaceDir, rawPath)
                        if (f.exists() && f.isFile && f.length() < 512_000) {
                            val txt = f.readText(Charsets.UTF_8)
                            val (a, r, d) = computeLineDiff("", txt)
                            added = a
                            removed = r
                            diffSb.append(d)
                        }
                    } catch (_: Exception) {}
                }
            }
            n == "multi_replace_file_content" -> {
                val chunks = args.optJSONArray("ReplacementChunks")
                    ?: args.optJSONArray("replacement_chunks")
                    ?: args.optJSONArray("chunks")
                    ?: args.optJSONArray("edits")
                if (chunks != null) {
                    for (i in 0 until chunks.length()) {
                        val c = chunks.optJSONObject(i) ?: continue
                        val oldChunk = optStringAny(c, "TargetContent", "Target", "old_str", "old_string", "target")
                        val newChunk = optStringAny(c, "ReplacementContent", "Replacement", "new_str", "new_string", "replacement")
                        val (a, r, d) = computeLineDiff(oldChunk, newChunk)
                        added += a
                        removed += r
                        if (d.isNotEmpty()) {
                            if (diffSb.isNotEmpty()) diffSb.append("\n@@\n")
                            diffSb.append(d)
                        }
                    }
                }
            }
            else -> {
                val oldTxt = optStringAny(args, "Target", "TargetContent", "old_str", "old_string", "old_text", "target", "search")
                val newTxt = optStringAny(args, "Replacement", "ReplacementContent", "new_str", "new_string", "new_text", "replacement", "replace")
                val (a, r, d) = computeLineDiff(oldTxt, newTxt)
                added = a
                removed = r
                diffSb.append(d)
            }
        }

        // Fallback: parse `(+N/-M lines)` or unified diff lines from tool output when args didn't carry full text
        if (added == 0 && removed == 0 && outputText.isNotBlank()) {
            val plusMinus = Regex("\\(\\+(\\d+)/-(\\d+)\\s*lines?\\)", RegexOption.IGNORE_CASE).find(outputText)
            if (plusMinus != null) {
                added = plusMinus.groupValues[1].toIntOrNull() ?: 0
                removed = plusMinus.groupValues[2].toIntOrNull() ?: 0
            } else {
                val insDel = Regex("(\\d+)\\s+insertions?\\(\\+\\).*?(\\d+)\\s+deletions?\\(-\\)", RegexOption.IGNORE_CASE).find(outputText)
                if (insDel != null) {
                    added = insDel.groupValues[1].toIntOrNull() ?: 0
                    removed = insDel.groupValues[2].toIntOrNull() ?: 0
                } else {
                    var aCnt = 0
                    var rCnt = 0
                    for (ln in outputText.lines()) {
                        if (ln.startsWith("+") && !ln.startsWith("+++")) aCnt++
                        else if (ln.startsWith("-") && !ln.startsWith("---")) rCnt++
                    }
                    if (aCnt > 0 || rCnt > 0) {
                        added = aCnt
                        removed = rCnt
                        if (diffSb.isEmpty()) diffSb.append(outputText.take(6000))
                    }
                }
            }
        }

        return JSONObject().apply {
            put("isEdit", true)
            put("filePath", rawPath)
            put("relPath", toWorkspaceRelPath(rawPath))
            put("added", added)
            put("removed", removed)
            put("diff", diffSb.toString().take(6000))
        }
    }

    fun formatAction(name: String, args: JSONObject?): String {
        val customAction = args?.optString("toolAction")?.trim()?.ifBlank { null }
        if (customAction != null) return if (customAction.endsWith("…") || customAction.endsWith("...")) customAction else "$customAction…"
        val n = name.lowercase()
        val rawPath = extractToolPath(args)
        val base = rawPath.substringAfterLast('/').substringAfterLast('\\')
        return when (n) {
            "view_file", "read_file", "read_resource" -> if (base.isNotEmpty()) "Reading $base…" else "Reading file…"
            "write_to_file", "write_file" -> if (base.isNotEmpty()) "Writing $base…" else "Writing file…"
            "replace_file_content", "multi_replace_file_content", "edit_file", "sed_file" ->
                if (base.isNotEmpty()) "Editing $base…" else "Editing file…"
            "run_command" -> {
                val summary = args?.optString("toolSummary")?.ifBlank { null }
                    ?: args?.optString("CommandLine")?.ifBlank { null }
                    ?: args?.optString("command")?.ifBlank { null }
                    ?: ""
                val short = summary.trim().lines().firstOrNull()?.take(42) ?: ""
                if (short.isNotEmpty()) "Running $short…" else "Running command…"
            }
            "search_web", "google_search" -> {
                val q = args?.optString("query")?.trim()?.take(36) ?: ""
                if (q.isNotEmpty()) "Searching \"$q\"…" else "Searching the web…"
            }
            "list_dir", "find_by_name", "grep_search" ->
                if (base.isNotEmpty()) "Searching $base…" else "Searching workspace…"
            else -> "Working on ${n.replace('_', ' ')}…"
        }
    }

    private fun formatPriorHistory(priorMessages: JSONArray?, maxMessages: Int = 24, maxChars: Int = 12000): String {
        if (priorMessages == null || priorMessages.length() == 0) return ""
        val valid = mutableListOf<Pair<String, String>>()
        for (i in 0 until priorMessages.length()) {
            val m = priorMessages.optJSONObject(i) ?: continue
            val role = m.optString("role")
            val content = m.optString("content").trim()
            if (role == "assistant" && ConversationalHarness.isUserCancelledMessage(m) && !m.optBoolean("isError", false)) {
                valid.add(role to ConversationalHarness.formatUserCancelledAssistantText(content, maxChars = 2500))
            } else if ((role == "user" || role == "assistant") && content.isNotEmpty() && content != "…" && !m.optBoolean("isError", false)) {
                valid.add(role to content)
            }
        }
        if (valid.isEmpty()) return ""
        val recent = if (valid.size > maxMessages) valid.subList(valid.size - maxMessages, valid.size) else valid
        val chunks = mutableListOf<String>()
        var total = 0
        for (i in recent.size - 1 downTo 0) {
            val (role, rawText) = recent[i]
            val label = if (role == "user") "User" else "Assistant"
            val text = if (rawText.contains("[USER_CANCELLED:")) rawText else if (rawText.length > 2500) rawText.take(2500) + "… [truncated]" else rawText
            val entry = "$label: $text"
            if (total + entry.length > maxChars && chunks.isNotEmpty()) break
            chunks.add(entry)
            total += entry.length
        }
        if (chunks.isEmpty()) return ""
        chunks.reverse()
        return "[Prior conversation history restored]\n${chunks.joinToString("\n\n")}\n\n[Current message]\n"
    }

    fun runTurn(
        prompt: String,
        model: String?,
        requestedConversationId: String? = null,
        onEvent: (JSONObject) -> Unit
    ): JSONObject = runTurn(
        prompt = prompt,
        model = model,
        requestedConversationId = requestedConversationId,
        priorMessages = null,
        isCancelled = { false },
        onHeartbeat = {},
        onEvent = onEvent
    )

    fun runTurn(
        prompt: String,
        model: String?,
        requestedConversationId: String? = null,
        priorMessages: JSONArray? = null,
        isCancelled: () -> Boolean = { false },
        onHeartbeat: () -> Unit = {},
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        synchronized(lock) {
            isBusy = true
            try {
                val beforeFp = configFingerprint()
                val deltas = StringBuilder()
                val toolsArr = JSONArray()
                var finalResponse = ""
                var resultError = ""

                fun safeEmit(ev: JSONObject) {
                    try {
                        onEvent(ev)
                    } catch (_: Exception) {
                        // Never allow client socket write errors to corrupt libagy.so stdout draining
                    }
                }

                // Attempt turn; retry once automatically if a warm pipe died or a foreign conversationId doesn't exist on this world
                var dropConversation = false
                var keepModelOnRetry = false
                for (attempt in 0..1) {
                    if (attempt > 0) {
                        if (dropConversation) {
                            NodeLog.add("[agy] Conversation not found on this world; starting fresh session with restored history…")
                            closeProcessLocked(preserveConversation = false)
                        } else {
                            NodeLog.add("[agy] Warm process pipe went stale; respawning and retrying turn…")
                            closeProcessLocked(preserveConversation = true)
                        }
                    }

                    val turnModel = if (attempt == 0 || keepModelOnRetry) model else null
                    val turnCid = if (dropConversation) null else requestedConversationId
                    ensureProcessLocked(turnModel, turnCid)
                    clearRecentStderr()
                    val w = writer ?: throw IllegalStateException("agy stdin unavailable")
                    val q = stdoutQueue ?: throw IllegalStateException("agy stdout queue unavailable")

                    val temporalBlock = toolkit.memoryStore.buildTemporalContextBlock(
                        nowMs = toolkit.nowSyncedMs(),
                        priorMessages = priorMessages
                    )
                    val effectivePrompt = if (sessionIsFresh) {
                        val continuityBlock = toolkit.memoryStore.buildContinuityContextBlock(
                            conversationId = turnCid,
                            priorMessages = priorMessages,
                            keptVerbatimCount = 10,
                            maxChars = 1600
                        )
                        val historyPrefix = if (priorMessages != null && priorMessages.length() > 0) {
                            formatPriorHistory(priorMessages)
                        } else {
                            ""
                        }
                        buildString {
                            append(temporalBlock).append("\n\n")
                            if (continuityBlock.isNotBlank()) append(continuityBlock).append("\n\n")
                            if (historyPrefix.isNotEmpty()) append(historyPrefix)
                            append(prompt)
                        }
                    } else {
                        "$temporalBlock\n\n$prompt"
                    }
                    sessionIsFresh = false

                    val inputObj = JSONObject().apply {
                        put("event", "user")
                        put("message", JSONObject().put("content", effectivePrompt))
                    }

                    val writeOk = try {
                        w.write(inputObj.toString())
                        w.newLine()
                        w.flush()
                        true
                    } catch (e: Exception) {
                        NodeLog.add("[agy] stdin write failed (attempt ${attempt + 1}): ${e.message}")
                        closeProcessLocked(preserveConversation = !dropConversation)
                        false
                    }

                    if (!writeOk) {
                        if (attempt == 0) continue
                        resultError = "Failed to send message to agy process."
                        break
                    }

                    if (attempt == 0) {
                        safeEmit(JSONObject().put("status", "Thinking…"))
                    }

                    var lastActivityMs = System.currentTimeMillis()
                    var receivedAnyEvent = false
                    var hitImmediateEof = false

                    while (true) {
                        if (isCancelled()) {
                            NodeLog.add("[agy] Client disconnected mid-turn; recycling warm session cleanly")
                            closeProcessLocked(preserveConversation = true)
                            break
                        }

                        val rawLine = try {
                            q.poll(HEARTBEAT_INTERVAL_SEC, TimeUnit.SECONDS)
                        } catch (_: InterruptedException) {
                            Thread.currentThread().interrupt()
                            closeProcessLocked(preserveConversation = true)
                            break
                        }

                        if (rawLine == null) {
                            // No stdout line in HEARTBEAT_INTERVAL_SEC: send keepalive heartbeat & check health
                            try { onHeartbeat() } catch (_: Exception) {}
                            val alive = proc?.isAlive == true
                            val idleMs = System.currentTimeMillis() - lastActivityMs
                            if (!alive) {
                                val stderrNote = recentStderrSummary()
                                val missingConv = Regex("conversation.+not found", RegexOption.IGNORE_CASE).containsMatchIn(stderrNote)
                                if (missingConv || (!receivedAnyEvent && attempt == 0 && (turnCid != null || conversationId != null))) {
                                    dropConversation = true
                                    keepModelOnRetry = missingConv
                                }
                                closeProcessLocked(preserveConversation = !dropConversation)
                                if (!receivedAnyEvent && attempt == 0) {
                                    hitImmediateEof = true
                                } else {
                                    resultError = if (stderrNote.isNotBlank()) stderrNote else "agy process exited unexpectedly."
                                }
                                break
                            }
                            if (idleMs >= STALL_TIMEOUT_MS) {
                                NodeLog.add("[agy] Turn stalled for ${idleMs / 1000}s with no output; recycling libagy.so")
                                closeProcessLocked(preserveConversation = true)
                                resultError = "Request timed out waiting for Atmosphere response; node auto-recovered for the next turn."
                                break
                            }
                            continue
                        }

                        if (rawLine == EOF_SENTINEL) {
                            try { Thread.sleep(150) } catch (_: InterruptedException) {}
                            val stderrNote = recentStderrSummary()
                            val missingConv = Regex("conversation.+not found", RegexOption.IGNORE_CASE).containsMatchIn(stderrNote)
                            if (missingConv || (!receivedAnyEvent && attempt == 0 && (turnCid != null || conversationId != null))) {
                                dropConversation = true
                                keepModelOnRetry = missingConv
                            }
                            closeProcessLocked(preserveConversation = !dropConversation)
                            if (!receivedAnyEvent && attempt == 0) {
                                hitImmediateEof = true
                            } else if (resultError.isBlank() && stderrNote.isNotBlank()) {
                                resultError = stderrNote
                            }
                            break
                        }

                        lastActivityMs = System.currentTimeMillis()
                        val line = rawLine.trim()
                        if (!line.startsWith("{") || !line.endsWith("}")) continue

                        val ev = try { JSONObject(line) } catch (_: Exception) { continue }
                        receivedAnyEvent = true
                        ev.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }

                        when (ev.optString("event")) {
                            "step_update" -> {
                                val su = ev.optJSONObject("step_update") ?: continue
                                su.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }
                                val delta = su.optString("text_delta")
                                if (delta.isNotEmpty()) {
                                    deltas.append(delta)
                                    safeEmit(JSONObject().put("delta", delta))
                                }
                                if (su.optString("step_type") == "tool") {
                                    val tinfo = su.optJSONObject("tool_info")
                                    val tname = su.optString("tool_name").ifBlank {
                                        tinfo?.optString("name") ?: "tool"
                                    }
                                    val targs = tinfo?.optJSONObject("parameters") ?: JSONObject()
                                    val label = formatAction(tname, targs)
                                    when (su.optString("state").uppercase()) {
                                        "ACTIVE" -> {
                                            safeEmit(JSONObject().put("status", label))
                                            safeEmit(JSONObject().put("tool", JSONObject().apply {
                                                put("name", tname)
                                                put("label", label)
                                                put("args", targs)
                                                put("status", "running")
                                            }))
                                        }
                                        "DONE" -> {
                                            val tOut = (tinfo?.optString("output") ?: "").take(2000)
                                            val editMeta = extractEditMeta(tname, targs, tOut)
                                            val toolObj = JSONObject().apply {
                                                put("name", tname)
                                                put("label", label)
                                                put("args", targs)
                                                put("output", tOut)
                                                put("status", "done")
                                                val fp = extractToolPath(targs)
                                                if (fp.isNotEmpty()) {
                                                    put("filePath", fp)
                                                    put("relPath", toWorkspaceRelPath(fp))
                                                }
                                                if (editMeta != null) {
                                                    put("isEdit", true)
                                                    put("added", editMeta.optInt("added"))
                                                    put("removed", editMeta.optInt("removed"))
                                                    put("diff", editMeta.optString("diff"))
                                                }
                                            }
                                            toolsArr.put(toolObj)
                                            safeEmit(JSONObject().put("tool", toolObj))
                                            safeEmit(JSONObject().put("status", "Working…"))
                                        }
                                    }
                                }
                            }
                            "result" -> {
                                val res = ev.optJSONObject("result")
                                if (res != null) {
                                    res.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }
                                    finalResponse = res.optString("response").ifBlank { res.optString("text") }.trim()
                                    resultError = res.optString("error").ifBlank { ev.optString("error") }.trim()
                                }
                                break
                            }
                            "error" -> {
                                val errObj = ev.optJSONObject("error")
                                val msg = errObj?.optString("message")?.ifBlank { errObj.toString() }
                                    ?: ev.optString("message").ifBlank { ev.optString("error") }
                                if (msg.isNotBlank()) resultError = msg.trim()
                                break
                            }
                        }
                    }

                    if (!hitImmediateEof) break
                }

                if (resultError.isBlank()) {
                    val stderrFallback = recentStderrSummary()
                    if (stderrFallback.isNotBlank()) resultError = stderrFallback
                }

                val toolSummary = if (finalResponse.isEmpty() && deltas.isEmpty() && toolsArr.length() > 0) {
                    buildString {
                        append("Completed tool calls:\n")
                        for (i in 0 until toolsArr.length()) {
                            val t = toolsArr.optJSONObject(i) ?: continue
                            val name = t.optString("name", "tool")
                            val outTail = t.optString("output").trim().lines().lastOrNull()?.take(140) ?: ""
                            append("- `$name`")
                            if (outTail.isNotEmpty()) append(": $outTail")
                            append("\n")
                        }
                    }.trim()
                } else ""

                val reply = when {
                    finalResponse.isNotEmpty() -> finalResponse
                    deltas.isNotEmpty() -> deltas.toString().trim()
                    resultError.isNotEmpty() -> {
                        val needsAuth = Regex("auth|login|sign.?in|credential|unauthenticated|oauth|token", RegexOption.IGNORE_CASE)
                            .containsMatchIn(resultError)
                        if (needsAuth) {
                            "Error: Host Android Node needs Google Sign-In (open World & Pairing → Google Sign-In on the host phone).\n\nDetails: $resultError"
                        } else {
                            "Error: $resultError"
                        }
                    }
                    toolSummary.isNotEmpty() -> toolSummary
                    else -> "(No text response returned — check AGY Console on the host phone for auth/model status.)"
                }

                val afterFp = configFingerprint()
                val autoReloaded = afterFp != beforeFp
                if (autoReloaded) {
                    NodeLog.add("[node] Detected MCP/plugin/skill change — auto-reloading libagy.so")
                    closeProcessLocked(preserveConversation = true)
                }

                return JSONObject().apply {
                    put("ok", true)
                    put("reply", reply)
                    put("tools", toolsArr)
                    put("autoReloaded", autoReloaded)
                    put("conversationId", conversationId)
                }
            } finally {
                isBusy = false
            }
        }
    }
}

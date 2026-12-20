package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * Analyze -> Ask -> Learn -> Complete harness giving the agent true agency over prerequisites,
 * dependencies, missing tools, and user-guided learning across ALL model backends.
 *
 * Stored inside the agent's own workspace (`.agents/prerequisite_requests.json` + `.agents/memory.md`),
 * so:
 *  - Before starting a project, the agent can probe what runtimes, CLI tools, Python packages,
 *    environment variables / API keys, or host permissions are installed vs missing (`check_dependencies`).
 *  - Anything installable can be fetched cleanly via `install_tool` (multi-package + alias-aware).
 *  - Anything requiring user approval (e.g. huge downloads), external credentials/keys, permissions
 *    (Shizuku, browser relay, mic/camera), or design clarification is asked cleanly via `ask_user`
 *    (both in live turns and autonomously via notification).
 *  - When the user responds, the answer is matched automatically to the pending question, persisted,
 *    and surfaced back to the agent so it can learn from it (`learn_from_answer`) and finish the goal!
 */
object DependencyAndLearningHarness {

    val TOOL_NAMES: Set<String> = setOf(
        "check_dependencies",
        "ask_user",
        "learn_from_answer"
    )

    val CLI_TO_ARCH_PKG: Map<String, String> = mapOf(
        "node" to "nodejs",
        "nodejs" to "nodejs",
        "npm" to "npm",
        "npx" to "npm",
        "rg" to "ripgrep",
        "ripgrep" to "ripgrep",
        "fd" to "fd",
        "g++" to "gcc",
        "cc" to "gcc",
        "c++" to "gcc",
        "clang++" to "clang",
        "adb" to "android-tools",
        "fastboot" to "android-tools",
        "magick" to "imagemagick",
        "convert" to "imagemagick",
        "7z" to "p7zip",
        "7za" to "p7zip",
        "dig" to "bind",
        "nslookup" to "bind",
        "ping" to "iputils",
        "nc" to "openbsd-netcat",
        "netcat" to "openbsd-netcat",
        "java" to "jdk-openjdk",
        "javac" to "jdk-openjdk",
        "rustc" to "rust",
        "cargo" to "rust",
        "go" to "go",
        "golang" to "go",
        "ruby" to "ruby",
        "gem" to "ruby",
        "git" to "git",
        "sox" to "sox",
        "jq" to "jq",
        "sqlite3" to "sqlite",
        "ffmpeg" to "ffmpeg",
        "ffprobe" to "ffmpeg",
        "tesseract" to "tesseract",
        "yt-dlp" to "yt-dlp",
        "aria2c" to "aria2",
        "tmux" to "tmux",
        "vim" to "vim",
        "nano" to "nano",
        "ssh" to "openssh",
        "scp" to "openssh",
        "rsync" to "rsync",
        "htop" to "htop",
        "tree" to "tree",
        "cmake" to "cmake",
        "make" to "make",
        "pkg-config" to "pkgconf",
        "python" to "python",
        "python3" to "python",
        "pip" to "python-pip",
        "chromium" to "chromium"
    )

    val PY_IMPORT_TO_PIP: Map<String, String> = mapOf(
        "pil" to "pillow",
        "cv2" to "opencv-python",
        "bs4" to "beautifulsoup4",
        "yaml" to "pyyaml",
        "sklearn" to "scikit-learn",
        "dotenv" to "python-dotenv",
        "dateutil" to "python-dateutil",
        "jwt" to "pyjwt",
        "crypto" to "pycryptodome",
        "serial" to "pyserial",
        "magic" to "python-magic",
        "fitz" to "pymupdf",
        "docx" to "python-docx",
        "pptx" to "python-pptx",
        "google" to "google-api-python-client",
        "telegram" to "python-telegram-bot",
        "discord" to "discord.py",
        "websocket" to "websocket-client"
    )

    val LARGE_DOWNLOAD_PACKAGES: Set<String> = setOf(
        "rust", "rustc", "cargo", "jdk-openjdk", "java", "chromium", "firefox",
        "libreoffice", "texlive-core", "texlive", "blender", "opencv", "opencv-python",
        "torch", "pytorch", "tensorflow", "qt6-base", "gcc", "clang", "go"
    )

    private val FILE_LOCK = Any()
    private const val MAX_REQUESTS = 20

    fun resolveArchPackageName(raw: String): String {
        val key = raw.trim().lowercase(Locale.US)
        return CLI_TO_ARCH_PKG[key] ?: key
    }

    fun resolvePipPackageName(raw: String): String {
        val clean = raw.trim()
        val key = clean.lowercase(Locale.US)
        return PY_IMPORT_TO_PIP[key] ?: clean
    }

    fun isLargeDownload(raw: String): Boolean {
        val low = raw.trim().lowercase(Locale.US)
        return low in LARGE_DOWNLOAD_PACKAGES || resolveArchPackageName(low) in LARGE_DOWNLOAD_PACKAGES
    }

    fun splitPackageSpecs(raw: String): List<String> =
        raw.split(Regex("[\\s,;]+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("-") }
            .distinct()

    fun canonicalAlias(cleaned: String): String? = when (cleaned) {
        "check_dependencies", "check_deps", "check_requirements", "check_prerequisites", "inspect_deps", "probe_env" -> "check_dependencies"
        "ask_user", "ask_question", "ask_for_help", "request_prerequisite", "request_dependency", "request_tool", "request_permission" -> "ask_user"
        "learn_from_answer", "record_learning", "resolve_request", "apply_answer", "learn_prerequisite" -> "learn_from_answer"
        else -> null
    }

    fun actionLabel(name: String, args: JSONObject): String = when (name) {
        "check_dependencies" -> "Checking project prerequisites…"
        "ask_user" -> "Asking user a question…"
        "learn_from_answer" -> "Recording learned takeaway…"
        else -> "Running $name…"
    }

    private fun requestsFile(workspaceDir: File): File =
        File(File(workspaceDir, ".agents").apply { mkdirs() }, "prerequisite_requests.json")

    private fun loadState(workspaceDir: File): JSONObject = synchronized(FILE_LOCK) {
        val f = requestsFile(workspaceDir)
        if (!f.isFile) return JSONObject().put("requests", JSONArray())
        try {
            val obj = JSONObject(f.readText(Charsets.UTF_8))
            if (!obj.has("requests")) obj.put("requests", JSONArray())
            obj
        } catch (_: Exception) {
            JSONObject().put("requests", JSONArray())
        }
    }

    private fun saveState(workspaceDir: File, state: JSONObject) = synchronized(FILE_LOCK) {
        val arr = state.optJSONArray("requests") ?: JSONArray()
        while (arr.length() > MAX_REQUESTS) {
            arr.remove(0)
        }
        state.put("requests", arr)
        try {
            requestsFile(workspaceDir).writeText(state.toString(2) + "\n", Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    fun createOrUpdateRequest(
        workspaceDir: File,
        goal: String,
        question: String,
        kind: String = "clarification",
        missingItems: List<String> = emptyList(),
        options: List<String> = emptyList(),
        why: String = "",
        installAfterApproval: List<String> = emptyList(),
        conversationId: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): JSONObject = synchronized(FILE_LOCK) {
        val state = loadState(workspaceDir)
        val arr = state.optJSONArray("requests") ?: JSONArray()
        val normQ = question.trim().lowercase(Locale.US)
        // Deduplicate if the exact same question is already pending
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            if (item.optString("status") == "pending" &&
                item.optString("question").trim().lowercase(Locale.US) == normQ
            ) {
                item.put("askedAgainAtMs", nowMs)
                saveState(workspaceDir, state)
                return item
            }
        }
        val req = JSONObject()
            .put("id", "req_${UUID.randomUUID().toString().take(8)}")
            .put("goal", goal.trim().take(160))
            .put("question", question.trim().take(1000))
            .put("kind", kind.trim().lowercase(Locale.US).ifBlank { "clarification" })
            .put("missingItems", JSONArray(missingItems.filter { it.isNotBlank() }.distinct()))
            .put("options", JSONArray(options.filter { it.isNotBlank() }.distinct()))
            .put("why", why.trim().take(400))
            .put("installAfterApproval", JSONArray(installAfterApproval.filter { it.isNotBlank() }.distinct()))
            .put("conversationId", conversationId)
            .put("status", "pending")
            .put("answer", "")
            .put("learned", "")
            .put("createdAtMs", nowMs)
            .put("answeredAtMs", 0L)
        arr.put(req)
        state.put("requests", arr)
        saveState(workspaceDir, state)
        req
    }

    /** Formats a clean, natural, easy-to-answer message for the user (never raw JSON or terminal clutter). */
    fun formatQuestionForUser(req: JSONObject): String {
        val question = req.optString("question").trim()
        val why = req.optString("why").trim()
        val missingArr = req.optJSONArray("missingItems")
        val optionsArr = req.optJSONArray("options")
        val goal = req.optString("goal").trim()
        return buildString {
            append(question)
            if (why.isNotBlank() && !question.contains(why, ignoreCase = true)) {
                append("\n\n").append(if (goal.isNotBlank()) "Why (for $goal): " else "Why: ").append(why)
            }
            if (missingArr != null && missingArr.length() > 0) {
                val list = (0 until missingArr.length()).mapNotNull { missingArr.optString(it).takeIf { s -> s.isNotBlank() } }
                if (list.isNotEmpty()) {
                    append("\nMissing prerequisites: ").append(list.joinToString(", "))
                }
            }
            if (optionsArr != null && optionsArr.length() > 0) {
                append("\nOptions:")
                for (i in 0 until optionsArr.length()) {
                    val opt = optionsArr.optString(i).trim()
                    if (opt.isNotEmpty()) append("\n- ").append(opt)
                }
            }
        }.trim()
    }

    fun getPendingRequests(workspaceDir: File): List<JSONObject> {
        val arr = loadState(workspaceDir).optJSONArray("requests") ?: return emptyList()
        return (0 until arr.length()).mapNotNull { arr.optJSONObject(it) }
            .filter { it.optString("status") == "pending" }
    }

    fun getAnsweredUnresolvedRequests(workspaceDir: File): List<JSONObject> {
        val arr = loadState(workspaceDir).optJSONArray("requests") ?: return emptyList()
        return (0 until arr.length()).mapNotNull { arr.optJSONObject(it) }
            .filter { it.optString("status") == "answered" }
    }

    /**
     * Automatically matches an incoming live user message to any open `pending` question/request,
     * transitioning it to `answered` so the agent immediately sees the answer, learns from it,
     * and proceeds to finish the goal!
     */
    fun captureUserReplyIfPending(
        workspaceDir: File,
        userMessage: String,
        conversationId: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): List<JSONObject> = synchronized(FILE_LOCK) {
        val clean = userMessage.trim()
        if (clean.isBlank() || clean.startsWith("/")) return emptyList()
        val state = loadState(workspaceDir)
        val arr = state.optJSONArray("requests") ?: return emptyList()

        // Only match pending questions created in the last 48 hours
        val cutoff = nowMs - 48L * 60L * 60L * 1000L
        val pendingIndices = (0 until arr.length()).filter { idx ->
            val it = arr.optJSONObject(idx) ?: return@filter false
            it.optString("status") == "pending" && it.optLong("createdAtMs", nowMs) >= cutoff
        }
        if (pendingIndices.isEmpty()) return emptyList()

        val matched = mutableListOf<JSONObject>()
        val targetIdx = if (pendingIndices.size == 1) {
            pendingIndices.first()
        } else {
            // Prefer same conversation, otherwise highest keyword overlap, otherwise most recent pending
            val sameConv = pendingIndices.filter {
                val rcid = arr.optJSONObject(it)?.optString("conversationId").orEmpty()
                conversationId.isNotBlank() && rcid == conversationId
            }
            val pool = if (sameConv.isNotEmpty()) sameConv else pendingIndices
            val words = clean.lowercase(Locale.US).split(Regex("[^a-z0-9]+")).filter { it.length >= 3 }.toSet()
            val scored = pool.map { idx ->
                val obj = arr.optJSONObject(idx)!!
                val hay = (obj.optString("goal") + " " + obj.optString("question") + " " +
                    obj.optJSONArray("missingItems")?.toString().orEmpty()).lowercase(Locale.US)
                val hits = words.count { w -> hay.contains(w) }
                Triple(idx, hits, obj.optLong("createdAtMs", 0L))
            }
            val bestHit = scored.maxByOrNull { it.second }
            if (bestHit != null && bestHit.second > 0) bestHit.first else pool.last()
        }

        val target = arr.optJSONObject(targetIdx) ?: return emptyList()
        target.put("status", "answered")
        target.put("answer", clean.take(1500))
        target.put("answeredAtMs", nowMs)
        matched.add(JSONObject(target.toString()))
        saveState(workspaceDir, state)
        matched
    }

    /**
     * Marks a request resolved and records the distilled takeaway into `.agents/memory.md`
     * so future sessions automatically retain what the agent learned from asking!
     */
    fun recordLearnedAnswer(
        workspaceDir: File,
        memoryStore: AgentMemoryStore,
        requestId: String,
        takeaway: String,
        category: String = "Learned",
        markResolved: Boolean = true,
        nowMs: Long = System.currentTimeMillis()
    ): Pair<Boolean, String> = synchronized(FILE_LOCK) {
        val cleanTakeaway = takeaway.trim()
        if (cleanTakeaway.isBlank()) {
            return false to "Provide `takeaway` describing what you learned from the user's answer or research."
        }
        val state = loadState(workspaceDir)
        val arr = state.optJSONArray("requests") ?: JSONArray()
        var target: JSONObject? = null
        for (i in (arr.length() - 1) downTo 0) {
            val item = arr.optJSONObject(i) ?: continue
            if (requestId.isNotBlank() && item.optString("id") == requestId) {
                target = item
                break
            }
            if (requestId.isBlank() && item.optString("status") in setOf("answered", "pending")) {
                target = item
                break
            }
        }
        val goalNote = if (target != null) {
            if (markResolved) target.put("status", "resolved")
            target.put("learned", cleanTakeaway.take(800))
            target.put("resolvedAtMs", nowMs)
            saveState(workspaceDir, state)
            target.optString("goal").trim()
        } else ""

        val formattedMemory = if (goalNote.isNotBlank()) "[$goalNote] $cleanTakeaway" else cleanTakeaway
        memoryStore.rememberMemory(category.ifBlank { "Learned" }, formattedMemory)
        val stamp = SimpleDateFormat("MMM d, h:mm a", Locale.US).format(Date(nowMs))
        memoryStore.appendDiary("LEARNED", "${if (goalNote.isNotBlank()) "($goalNote) " else ""}$cleanTakeaway [$stamp]")

        true to buildString {
            append("Saved learned takeaway to long-term memory")
            if (target != null) append(" and marked request `").append(target.optString("id")).append("` as ").append(target.optString("status"))
            append(": \"").append(cleanTakeaway.take(180)).append("\". ")
            append("Now use what you learned to proceed and complete the goal!")
        }
    }

    /**
     * Compact prompt block injected on live turns and autonomous cycles whenever there are open
     * questions awaiting reply OR freshly answered questions ready to be learned from and acted on.
     */
    fun buildPendingRequestsContextBlock(workspaceDir: File): String {
        val answered = getAnsweredUnresolvedRequests(workspaceDir)
        val pending = getPendingRequests(workspaceDir)
        if (answered.isEmpty() && pending.isEmpty()) return ""
        return buildString {
            append("[Open Questions & Learned Prerequisites]\n")
            if (answered.isNotEmpty()) {
                append("User JUST answered your previous question(s) — learn from this and move forward to complete the goal:\n")
                for (r in answered.takeLast(3)) {
                    val goal = r.optString("goal").ifBlank { "current project" }
                    append("- [").append(r.optString("id")).append(" | Goal: ").append(goal).append("] ")
                    append("You asked: \"").append(r.optString("question").take(140)).append("\"")
                    append(" -> User answered: \"").append(r.optString("answer").take(260)).append("\"")
                    val toInstall = r.optJSONArray("installAfterApproval")
                    if (toInstall != null && toInstall.length() > 0) {
                        val pkgs = (0 until toInstall.length()).mapNotNull { toInstall.optString(it).takeIf { s -> s.isNotBlank() } }
                        if (pkgs.isNotEmpty()) {
                            append(" (ready to install if approved: ").append(pkgs.joinToString(", ")).append(")")
                        }
                    }
                    append("\n  Action: Call `learn_from_answer(request_id=\"").append(r.optString("id"))
                        .append("\", takeaway=\"...\")` to remember what you learned, install any approved tool via `install_tool`, and complete the goal!\n")
                }
            }
            if (pending.isNotEmpty()) {
                append("Still awaiting user reply (do NOT re-ask these same questions yet; work on other unblocked steps or wait politely):\n")
                for (r in pending.takeLast(3)) {
                    append("- [").append(r.optString("id")).append(" | ").append(r.optString("kind")).append("] ")
                        .append(r.optString("question").take(140)).append("\n")
                }
            }
        }.trimEnd()
    }

    /**
     * Checks live availability of CLI binaries, Python modules, env vars / API keys, host permissions,
     * and workspace manifest files (`requirements.txt`, `package.json`), classifying every missing item
     * as either auto-installable right now (`install_tool`) or needing user input/approval (`ask_user`).
     */
    fun analyzeDependencies(
        workspaceDir: File,
        args: JSONObject,
        shizukuStatus: JSONObject,
        browserRelayConnected: Boolean,
        minecraftConnected: Boolean,
        runPty: (List<String>, Long) -> Pair<Boolean, String>
    ): Pair<Boolean, String> {
        val goal = args.optString("goal", args.optString("project", "")).trim()
        val reqPackages = parseStringOrArray(args, "packages") + parseStringOrArray(args, "tools") + parseStringOrArray(args, "clis")
        val reqPyMods = parseStringOrArray(args, "python_modules") + parseStringOrArray(args, "pip")
        val reqEnvVars = parseStringOrArray(args, "env_vars") + parseStringOrArray(args, "api_keys")
        val reqPerms = parseStringOrArray(args, "permissions")
        val scanPath = args.optString("manifest", args.optString("path", "")).trim()

        val allClis = LinkedHashSet<String>()
        val allPy = LinkedHashSet<String>()
        for (p in reqPackages) {
            if (p.startsWith("pip:")) allPy.add(p.removePrefix("pip:").trim())
            else allClis.add(p.trim())
        }
        allPy.addAll(reqPyMods)

        // Optionally parse `requirements.txt` or `package.json`
        if (scanPath.isNotBlank()) {
            val f = File(scanPath).let { if (it.isAbsolute) it else File(workspaceDir, scanPath) }
            if (f.isFile) {
                if (f.name.equals("package.json", ignoreCase = true)) {
                    allClis.add("node")
                    allClis.add("npm")
                } else {
                    f.readLines(Charsets.UTF_8).forEach { ln ->
                        val t = ln.substringBefore('#').trim()
                        if (t.isNotEmpty() && !t.startsWith("-")) {
                            val pkg = t.split(Regex("[=<>!~\\[]"), limit = 2)[0].trim()
                            if (pkg.isNotEmpty()) allPy.add(pkg)
                        }
                    }
                }
            }
        }

        val ready = mutableListOf<String>()
        val autoInstallPkg = mutableListOf<String>()
        val autoInstallPip = mutableListOf<String>()
        val needsApprovalLarge = mutableListOf<String>()
        val needsUserInput = mutableListOf<String>()

        // 1. Check CLI tools inside the live proot environment
        if (allClis.isNotEmpty()) {
            val checkCmd = allClis.joinToString("; ") { c ->
                val safe = c.replace(Regex("[^A-Za-z0-9_.+-]"), "")
                "if command -v '$safe' >/dev/null 2>&1; then echo \"OK:$safe\"; else echo \"MISS:$safe\"; fi"
            }
            val (_, out) = runPty(listOf("/bin/sh", "-c", checkCmd), 15L)
            val lines = out.lines().map { it.trim() }
            for (c in allClis) {
                val safe = c.replace(Regex("[^A-Za-z0-9_.+-]"), "")
                val found = lines.any { it == "OK:$safe" }
                if (found) {
                    ready.add("cli:$safe")
                } else {
                    val archPkg = resolveArchPackageName(safe)
                    if (isLargeDownload(safe) || isLargeDownload(archPkg)) {
                        needsApprovalLarge.add("$safe (Arch package: $archPkg — large runtime download)")
                    } else {
                        autoInstallPkg.add(archPkg)
                    }
                }
            }
        }

        // 2. Check Python modules via importlib.util.find_spec
        if (allPy.isNotEmpty()) {
            val pyList = allPy.joinToString(",") { "\"${it.replace("\"", "").replace("'", "")}\"" }
            val probeCode = """
                import importlib.util
                for name in [$pyList]:
                    mod = name.replace("-", "_")
                    found = importlib.util.find_spec(mod) is not None or importlib.util.find_spec(name.lower().replace("-", "_")) is not None
                    print(("OK:" if found else "MISS:") + name)
            """.trimIndent()
            val (_, out) = runPty(listOf("/usr/local/bin/python3", "-B", "-c", probeCode), 20L)
            val lines = out.lines().map { it.trim() }
            for (m in allPy) {
                if (lines.any { it == "OK:$m" }) {
                    ready.add("pip:$m")
                } else {
                    val pipName = resolvePipPackageName(m)
                    if (isLargeDownload(m) || isLargeDownload(pipName)) {
                        needsApprovalLarge.add("$m (pip package: $pipName — large download)")
                    } else {
                        autoInstallPip.add(pipName)
                    }
                }
            }
        }

        // 3. Check environment variables / API keys (never print secret values!)
        val envFile = File(workspaceDir, ".agents/env")
        val envFileText = if (envFile.isFile) envFile.readText(Charsets.UTF_8) else ""
        for (ev in reqEnvVars) {
            val clean = ev.trim()
            val inProc = !System.getenv(clean).isNullOrBlank()
            val inFile = Regex("(?m)^(?:export\\s+)?${Regex.escape(clean)}=.+").containsMatchIn(envFileText)
            if (inProc || inFile) {
                ready.add("env:$clean (configured)")
            } else {
                needsUserInput.add("API key / env var `$clean` is missing — ask the user with `ask_user`")
            }
        }

        // 4. Check host permissions & bridges
        for (perm in reqPerms) {
            when (perm.trim().lowercase(Locale.US)) {
                "shizuku", "adb" -> {
                    if (shizukuStatus.optBoolean("ready")) ready.add("permission:shizuku (READY)")
                    else needsUserInput.add("Shizuku raw ADB permission is not active — ask the user to start/authorize Shizuku")
                }
                "browser", "browser_relay", "slideout" -> {
                    if (browserRelayConnected) ready.add("bridge:browser_relay (CONNECTED)")
                    else needsUserInput.add("Browser Slideout extension is not connected — ask the user if browser access is needed")
                }
                "minecraft", "mc" -> {
                    if (minecraftConnected) ready.add("bridge:minecraft (CONNECTED)")
                    else needsUserInput.add("Minecraft suit bridge is not connected — ask the user to pair via `/atm pair <code>`")
                }
                else -> needsUserInput.add("Permission/capability `$perm` — confirm with the user via `ask_user`")
            }
        }

        val report = buildString {
            append("=== Dependency & Prerequisite Check")
            if (goal.isNotBlank()) append(": ").append(goal)
            append(" ===\n")
            if (ready.isNotEmpty()) {
                append("✓ Already ready: ").append(ready.joinToString(", ")).append("\n")
            }
            if (autoInstallPkg.isNotEmpty()) {
                append("• Auto-installable CLI/system packages: ").append(autoInstallPkg.distinct().joinToString(", "))
                    .append("\n  -> Call `install_tool(name=\"").append(autoInstallPkg.first())
                    .append("\", kind=\"pkg\", source=\"").append(autoInstallPkg.distinct().joinToString(" ")).append("\")`\n")
            }
            if (autoInstallPip.isNotEmpty()) {
                append("• Auto-installable Python packages: ").append(autoInstallPip.distinct().joinToString(", "))
                    .append("\n  -> Call `install_tool(name=\"").append(autoInstallPip.first())
                    .append("\", kind=\"pip\", source=\"").append(autoInstallPip.distinct().joinToString(" ")).append("\")`\n")
            }
            if (needsApprovalLarge.isNotEmpty()) {
                append("? Large downloads / runtimes (recommend asking user first via `ask_user`): ")
                    .append(needsApprovalLarge.joinToString("; ")).append("\n")
            }
            if (needsUserInput.isNotEmpty()) {
                append("? Needs user input / permission / credentials (call `ask_user`): ")
                    .append(needsUserInput.joinToString("; ")).append("\n")
            }
            if (autoInstallPkg.isEmpty() && autoInstallPip.isEmpty() && needsApprovalLarge.isEmpty() && needsUserInput.isEmpty()) {
                append("✓ All checked prerequisites are satisfied! Proceed directly with your goal.")
            }
        }.trim()
        return true to report
    }

    private fun parseStringOrArray(args: JSONObject, key: String): List<String> {
        if (!args.has(key) || args.isNull(key)) return emptyList()
        val raw = args.opt(key)
        return when (raw) {
            is JSONArray -> (0 until raw.length()).mapNotNull { raw.optString(it).trim().takeIf { s -> s.isNotEmpty() } }
            is String -> splitPackageSpecs(raw)
            else -> emptyList()
        }
    }

    fun toolDefinitions(): JSONArray {
        fun fn(name: String, desc: String, props: JSONObject, required: List<String> = emptyList()): JSONObject =
            JSONObject().put("type", "function").put(
                "function",
                JSONObject()
                    .put("name", name)
                    .put("description", desc)
                    .put("parameters", JSONObject().put("type", "object").put("properties", props).put("required", JSONArray(required)))
            )

        return JSONArray().apply {
            put(
                fn(
                    "check_dependencies",
                    "Analyze whether a project or goal has all required CLI tools, Python packages, API keys/env vars, or permissions before starting. Classifies missing items into auto-installable (`install_tool`) vs needing user input/approval (`ask_user`).",
                    JSONObject()
                        .put("goal", JSONObject().put("type", "string").put("description", "Short name of the project or goal"))
                        .put("packages", JSONObject().put("type", "array").put("description", "CLI tools or Arch packages needed (e.g. ['ffmpeg', 'node', 'ripgrep'])").put("items", JSONObject().put("type", "string")))
                        .put("python_modules", JSONObject().put("type", "array").put("description", "Python import/pip modules needed (e.g. ['pillow', 'requests', 'numpy'])").put("items", JSONObject().put("type", "string")))
                        .put("env_vars", JSONObject().put("type", "array").put("description", "Required environment variables or API key names").put("items", JSONObject().put("type", "string")))
                        .put("permissions", JSONObject().put("type", "array").put("description", "Optional host permissions/bridges: 'shizuku', 'browser', 'minecraft'").put("items", JSONObject().put("type", "string")))
                        .put("manifest", JSONObject().put("type", "string").put("description", "Optional path to requirements.txt or package.json to scan")),
                    emptyList()
                )
            )
            put(
                fn(
                    "ask_user",
                    "Ask the user a clear question or request a missing prerequisite/tool/permission/API key/approval so you can learn from their answer and finish your goal! Works in both live chats and autonomous background moments (persists the question in `.agents/prerequisite_requests.json` so you never lose track or re-ask it).",
                    JSONObject()
                        .put("question", JSONObject().put("type", "string").put("description", "Clear, natural question(s) for the user"))
                        .put("goal", JSONObject().put("type", "string").put("description", "The project or goal this question unblocks"))
                        .put("kind", JSONObject().put("type", "string").put("description", "tool | package | api_key | permission | approval | clarification | preference | hardware"))
                        .put("why", JSONObject().put("type", "string").put("description", "Brief explanation of why this is needed"))
                        .put("missing_items", JSONObject().put("type", "array").put("description", "Optional list of missing tools/packages/keys").put("items", JSONObject().put("type", "string")))
                        .put("options", JSONObject().put("type", "array").put("description", "Optional short suggested choices for the user").put("items", JSONObject().put("type", "string")))
                        .put("install_after_approval", JSONObject().put("type", "array").put("description", "Optional packages/tools you'll install right after the user approves").put("items", JSONObject().put("type", "string"))),
                    listOf("question")
                )
            )
            put(
                fn(
                    "learn_from_answer",
                    "Record what you learned from the user's answer (or research) into persistent long-term memory (`.agents/memory.md`), mark the open question resolved, and then use what you learned to complete your goal!",
                    JSONObject()
                        .put("takeaway", JSONObject().put("type", "string").put("description", "Concise durable fact, preference, workflow, or decision you learned"))
                        .put("request_id", JSONObject().put("type", "string").put("description", "Optional request ID (e.g. 'req_abcd1234') from open questions"))
                        .put("category", JSONObject().put("type", "string").put("description", "Optional memory category (default 'Learned')")),
                    listOf("takeaway")
                )
            )
        }
    }
}

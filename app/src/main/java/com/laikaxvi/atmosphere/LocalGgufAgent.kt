package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Local-GGUF turn driver. ALL framework capability lives in the single shared
 * [AgenticToolkit] (system prompt/.agents context, tool definitions,
 * tool execution, streaming) — this class only drives the local turn loop
 * (model load, compat/native protocol selection, explore/plan stages) and
 * delegates everything else to `agy.toolkit`, exactly like AblAgent (remote)
 * and the agy CLI path. There is no second toolkit.
 */
class LocalGgufAgent(
    private val agy: AgyProcessManager,
    val gguf: LocalGgufManager
) {
    // Cache models whose Jinja template rejects native OpenAI `tools` or `system` role
    private val compatModeModels = ConcurrentHashMap<String, Boolean>()

    fun runTurn(
        prompt: String,
        modelSpec: String,
        requestedConversationId: String? = null,
        priorMessages: JSONArray? = null,
        tempC: Double? = null,
        batteryPct: Int? = null,
        charging: Boolean = false,
        isCancelled: () -> Boolean = { false },
        onHeartbeat: (() -> Unit)? = null,
        maxSteps: Int = 0,
        autonomousMode: Boolean = false,
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        val cid = requestedConversationId?.takeIf { it.isNotBlank() } ?: ("gguf_" + UUID.randomUUID().toString().take(12))
        val toolsLog = JSONArray()
        var activePlanSteps = JSONArray()

        fun stepTitleFromTool(fnName: String, argsObj: JSONObject): String {
            val raw = agy.toolkit.actionLabel(fnName, argsObj).replace(Regex("(?:\\.\\.\\.|…)+$"), "").trim()
            return raw.replace(Regex("^Reading\\b", RegexOption.IGNORE_CASE), "Read")
                .replace(Regex("^Writing\\b", RegexOption.IGNORE_CASE), "Write")
                .replace(Regex("^Editing\\b", RegexOption.IGNORE_CASE), "Edit")
                .replace(Regex("^Listing\\b", RegexOption.IGNORE_CASE), "List")
                .replace(Regex("^Searching\\b", RegexOption.IGNORE_CASE), "Search")
                .replace(Regex("^Running\\b", RegexOption.IGNORE_CASE), "Run")
                .replace(Regex("^Installing\\b", RegexOption.IGNORE_CASE), "Install")
                .replace(Regex("^Checking\\b", RegexOption.IGNORE_CASE), "Check")
                .replace(Regex("^Creating\\b", RegexOption.IGNORE_CASE), "Create")
        }

        fun normalizePlanSteps(argsObj: JSONObject): JSONArray {
            val out = JSONArray()
            val arr = argsObj.optJSONArray("steps") ?: return out
            val curIdx = argsObj.optInt("current", -1)
            for (i in 0 until minOf(arr.length(), 12)) {
                when (val item = arr.opt(i)) {
                    is JSONObject -> {
                        val title = item.optString("title", item.optString("label", "")).trim()
                        val st = item.optString("status", if (i == 0) "in_progress" else "pending").trim().lowercase()
                        if (title.isNotBlank()) {
                            val normSt = if (st in setOf("pending", "in_progress", "done", "skipped", "failed")) st else "pending"
                            out.put(JSONObject().put("title", title).put("status", normSt))
                        }
                    }
                    is String -> {
                        val title = item.trim()
                        if (title.isNotBlank()) {
                            val st = when {
                                curIdx >= 0 && i < curIdx -> "done"
                                curIdx >= 0 && i == curIdx -> "in_progress"
                                curIdx < 0 && i == 0 -> "in_progress"
                                else -> "pending"
                            }
                            out.put(JSONObject().put("title", title).put("status", st))
                        }
                    }
                }
            }
            return out
        }

        // ---------------- Unified live checklist tracker ----------------
        // Each step: [title, status, touched("1" once a real tool ran for it)]
        val planSteps = mutableListOf<Array<String>>()
        val phasesLog = JSONArray()
        var activePhaseId: String? = null
        var activePhaseLabel = ""
        var activePhaseStartMs = 0L
        var phaseCounter = 0

        fun closeActivePhase() {
            val pid = activePhaseId ?: return
            val dur = maxOf(0L, System.currentTimeMillis() - activePhaseStartMs)
            val obj = JSONObject().put("id", pid).put("status", "done").put("label", activePhaseLabel).put("durationMs", dur)
            for (i in 0 until phasesLog.length()) {
                val p = phasesLog.optJSONObject(i)
                if (p?.optString("id") == pid) {
                    p.put("status", "done")
                    p.put("durationMs", dur)
                    break
                }
            }
            onEvent(JSONObject().put("phase", obj))
            activePhaseId = null
        }

        fun startFocusPhase(focus: String) {
            val clean = focus.trim()
            if (clean.isBlank() || clean == activePhaseLabel) return
            closeActivePhase()
            phaseCounter++
            val pid = "p_$phaseCounter"
            activePhaseId = pid
            activePhaseLabel = clean
            activePhaseStartMs = System.currentTimeMillis()
            val obj = JSONObject().put("id", pid).put("status", "running").put("label", clean)
            phasesLog.put(obj)
            onEvent(JSONObject().put("status", clean))
            onEvent(JSONObject().put("phase", obj))
        }
        val summaryTitleRx = Regex("^(?:summarize|verify\\s+and\\s+summarize|report|explain)", RegexOption.IGNORE_CASE)
        fun isSummaryStep(t: String) = summaryTitleRx.containsMatchIn(t)
        fun stepCategory(t: String): String = when {
            isSummaryStep(t) -> "summary"
            Regex("^(?:write|update|rewrite|edit|fix|create|convert|save)", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "write"
            Regex("^(?:run|test|verify|execute)", RegexOption.IGNORE_CASE).containsMatchIn(t) -> "run"
            else -> "other"
        }
        fun toolCategory(fn: String): String = when (fn) {
            "write_file", "edit_file" -> "write"
            "run_command", "run_python" -> "run"
            else -> "other"
        }
        fun emitPlan() {
            val arr = JSONArray()
            for (s in planSteps) arr.put(JSONObject().put("title", s[0]).put("status", s[1]))
            activePlanSteps = arr
            onEvent(JSONObject().put("steps", JSONArray(arr.toString())))
        }
        fun planToolStart(fn: String, title: String) {
            if (planSteps.isEmpty()) {
                // A single tool needs no checklist; show one as soon as a second step starts
                if (toolsLog.length() == 0) return
                for (i in 0 until toolsLog.length()) {
                    val t = toolsLog.optJSONObject(i) ?: continue
                    val tn = t.optString("name")
                    if (tn == "update_plan") continue
                    val st = if (t.optString("status") == "error") "failed" else "done"
                    planSteps.add(arrayOf(stepTitleFromTool(tn, t.optJSONObject("args") ?: JSONObject()), st, "1"))
                }
                planSteps.add(arrayOf(title, "in_progress", "1"))
                planSteps.add(arrayOf("Summarize result", "pending", "0"))
                emitPlan()
                return
            }
            for (s in planSteps) if (isSummaryStep(s[0]) && s[1] == "in_progress") s[1] = "pending"
            val cat = toolCategory(fn)
            // Retry of the step that just failed (e.g. rewrite after a syntax error)
            val lastFinished = planSteps.indexOfLast { it[1] == "done" || it[1] == "failed" }
            if (lastFinished >= 0 && planSteps[lastFinished][1] == "failed" &&
                stepCategory(planSteps[lastFinished][0]) == cat &&
                planSteps.subList(lastFinished + 1, planSteps.size).none { it[2] == "1" }
            ) {
                for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
                planSteps[lastFinished][1] = "in_progress"
                emitPlan()
                return
            }
            for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
            val claimable = planSteps.indexOfFirst { it[1] == "pending" && it[2] == "0" && !isSummaryStep(it[0]) }
            if (claimable >= 0 && stepCategory(planSteps[claimable][0]).let { it == cat || it == "other" }) {
                planSteps[claimable][1] = "in_progress"
                planSteps[claimable][2] = "1"
            } else {
                val sIdx = planSteps.indexOfFirst { isSummaryStep(it[0]) }
                val insertAt = when {
                    claimable >= 0 -> claimable
                    sIdx >= 0 -> sIdx
                    else -> planSteps.size
                }
                planSteps.add(insertAt, arrayOf(title, "in_progress", "1"))
            }
            emitPlan()
        }
        fun planToolDone(ok: Boolean) {
            val idx = planSteps.indexOfFirst { it[1] == "in_progress" && it[2] == "1" && !isSummaryStep(it[0]) }
            if (idx < 0) return
            planSteps[idx][1] = if (ok) "done" else "failed"
            emitPlan()
        }
        fun planSummaryStart() {
            if (planSteps.isEmpty()) return
            if (planSteps.any { it[1] == "in_progress" && it[2] == "1" && !isSummaryStep(it[0]) }) return
            val sIdx = planSteps.indexOfFirst { isSummaryStep(it[0]) }
            if (sIdx >= 0 && planSteps[sIdx][1] != "in_progress") {
                planSteps[sIdx][1] = "in_progress"
                planSteps[sIdx][2] = "1"
                emitPlan()
            }
        }
        var agentOwnedChecklist = false
        fun planFinalize() {
            if (planSteps.isEmpty()) return
            if (!agentOwnedChecklist) {
                // Drop heuristic steps that never actually ran so the checklist only shows real work
                planSteps.removeAll { !isSummaryStep(it[0]) && it[2] == "0" }
                if (planSteps.none { !isSummaryStep(it[0]) }) {
                    planSteps.clear()
                    emitPlan()
                    return
                }
            }
            val cancelled = isCancelled()
            for (s in planSteps) {
                if (cancelled) {
                    if (s[1] == "in_progress") s[1] = "skipped"
                } else {
                    if (isSummaryStep(s[0]) || s[1] == "in_progress" || s[1] == "pending") s[1] = "done"
                }
            }
            emitPlan()
        }

        // Keep Cloudflare / remote SSE streams alive during model load and long prompt prefill
        val hbExec = Executors.newSingleThreadScheduledExecutor()
        val hbTask = if (onHeartbeat != null) {
            hbExec.scheduleAtFixedRate({
                if (!isCancelled()) {
                    try { onHeartbeat.invoke() } catch (_: Exception) {}
                }
            }, 5, 5, TimeUnit.SECONDS)
        } else null

        try {
        val wasRunning = gguf.isRunning()
        onEvent(JSONObject().put("status", if (wasRunning) "Thinking…" else "Starting up…"))
        val (loaded, loadMsg) = gguf.ensureModelLoaded(
            modelSpec = modelSpec,
            tempC = tempC,
            batteryPct = batteryPct,
            charging = charging
        ) { _ ->
            onEvent(JSONObject().put("status", if (wasRunning) "Thinking…" else "Starting up…"))
        }
        if (!loaded) {
            val errReply = "Local GGUF error: $loadMsg"
            onEvent(JSONObject().put("delta", errReply))
            return JSONObject().put("reply", errReply).put("conversationId", cid).put("tools", toolsLog)
        }

        val modelKey = gguf.loadedModelPath ?: modelSpec
        // Native tool protocol FIRST for every local backend — the same
        // try-native-then-compat policy as the remote path. atmosphere-engine
        // now parses `tools` and emits real delta.tool_calls (UDS frame 0x06 /
        // HTTP SSE), so compat text <tool_call> mode is only the cached
        // fallback for backends/templates that reject native tools (HTTP 400
        // handling in the loop below flips and caches useCompat=true).
        var useCompat = compatModeModels[modelKey] ?: false

        val cleanUserText = prompt.substringAfterLast("[User message]\n")
            .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
            .trim()
        val ambiguityQuestion = ConversationalHarness.checkWorkspaceAmbiguity(
            cleanUserText = cleanUserText,
            explicitFile = ConversationalHarness.extractExplicitFilename(cleanUserText),
            recentConvFile = ConversationalHarness.findConversationActiveFile(cleanUserText, priorMessages),
            workspaceDir = agy.workspaceDir
        )
        if (ambiguityQuestion != null) {
            onEvent(JSONObject().put("delta", ambiguityQuestion))
            return JSONObject().apply {
                put("reply", ambiguityQuestion)
                put("conversationId", cid)
                put("tools", toolsLog)
                put("steps", activePlanSteps)
            }
        }
        val intentPlan = ConversationalHarness.analyze(cleanUserText, priorMessages, agy.workspaceDir)
        // Autonomous moments are open-ended agency: the full toolset is always offered there
        val needsTools = intentPlan.needsTools || autonomousMode
        val isToolListQuestion = intentPlan.kind == ConversationalHarness.IntentKind.TOOL_LIST_QUESTION
        val isRuntimeCapabilityQuestion = intentPlan.kind == ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION
        val isPureCapabilitiesQuestion = isToolListQuestion || isRuntimeCapabilityQuestion
        val isImperativeToolRequest = intentPlan.forceInitialPrefill
        val isModifyIntent = intentPlan.kind == ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE
        val recentFile = intentPlan.activeFile
        val isCodeFlow = intentPlan.kind == ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE ||
            intentPlan.kind == ConversationalHarness.IntentKind.VERIFY_OR_RUN_ACTIVE

        // Fast exact response for tool-inventory questions — but only with the
        // DEFAULT persona, exactly like the remote path. With a custom system
        // prompt the model itself must answer (it knows .agents better than
        // this canned list does).
        if (isToolListQuestion && !agy.toolkit.hasCustomSystemPrompt()) {
            val skillsBrief = agy.toolkit.loadSkillsBrief().ifBlank { "none installed yet" }
            val extBrief = agy.toolkit.extTools.listInstalledToolsBrief()
            val manNames = agy.toolkit.extTools.listManPageNames().joinToString(", ").ifBlank { "none" }
            val pyReady = agy.pythonRuntime.pythonBin.exists()
            val listReply = buildString {
                append("Here are my on-device tools:\n\n")
                append("- **Files:** `list_dir`, `read_file`, `write_file`, `edit_file`, `search_files`\n")
                append("- **PTY Shell & Code:** ")
                append(if (pyReady) "`run_python` (Python 3.14), " else "")
                append("`run_command` (real PTY: `bash`, `sh`, `pip`, `man`, `agy`, `.agents/bin/*`)\n")
                append("- **Extensible Tools & Man Pages:** `check_dependencies`, `read_man`, `install_tool`, `run_tool`, `ask_user`, `learn_from_answer`\n")
                append("- **Web & Device:** `web_search`, `fetch_url`, `device_info` (battery, RAM, storage)\n")
                append("- **Skills & Planning:** `read_skill`, `write_skill`, `propose_learning`, `update_steps`, `update_focus`\n")
                append("- **Registered tools (`.agents/tools/`):** $extBrief\n")
                append("- **Man pages (`.agents/man/`):** $manNames\n")
                append("- **Installed skills:** $skillsBrief")
            }
            onEvent(JSONObject().put("delta", listReply))
            return JSONObject().apply {
                put("reply", listReply)
                put("conversationId", cid)
                put("tools", toolsLog)
                put("steps", activePlanSteps)
            }
        }

        if (intentPlan.initialPlanSteps.size >= 2) {
            for ((title, st) in intentPlan.initialPlanSteps) planSteps.add(arrayOf(title, st, "0"))
            emitPlan()
        }

        val turnStartWallMs = System.currentTimeMillis()
        val turnStartSyncedMs = agy.toolkit.nowSyncedMs()
        val pacingProfile = ThoughtChainFramework.classifyTurnPacing(
            cleanUserText = cleanUserText,
            intentPlan = intentPlan,
            autonomousMode = autonomousMode,
            requestedMaxSteps = maxSteps
        )
        // Tier-based context budgets. A quick greeting does not need 4k tokens
        // of preamble: on-device prefill re-reads model weights per chunk, so
        // an unbounded prompt is minutes of prefill for a one-line reply.
        // Volatile blocks (clock/interpretation) are placed at the TAIL of the
        // user preamble so the system+continuity prefix stays byte-identical
        // across turns and the engine KV prefix cache actually hits.
        val isQuickTier = pacingProfile.tier == ThoughtChainFramework.TurnEffortTier.QUICK_CONVERSATIONAL && !autonomousMode
        // Pure chat (greeting/test/thanks/how-are-you): persona + user text only.
        // Dumping framework context here made a 4B model take minutes to
        // prefill and then ignore the actual message (roleplay continuation).
        val isPureChat = intentPlan.kind == ConversationalHarness.IntentKind.PURE_CHAT && !autonomousMode
        // History window sized by tier AFTER pacing is known: quick/pure turns
        // previously carried a 10-message/5000-char window (~600+ tokens) into
        // prefill for a one-word reply. Quick/pure cap at 4 messages/2000 chars.
        val histQuick = isPureChat || isQuickTier
        val rawHistory = ConversationalHarness.buildRecentHistoryWindow(
            priorMessages = priorMessages,
            maxMessages = if (histQuick) 4 else 10,
            maxPerMessageChars = if (histQuick) 600 else 1200,
            maxTotalChars = if (histQuick) 2000 else 5000,
            // Prefix-stable window: a sliding-by-one window shifts the whole
            // prompt every turn and busts the engine KV prefix cache, forcing
            // a full history re-prefill (tens of seconds on-device) per turn.
            // Quantizing the window start keeps the prefix byte-identical for
            // stretches of turns so only new tokens prefill.
            stableWindowAlign = 8,
            includeToolsMemory = false,
            assistantCleaner = { agy.toolkit.stripPromptLeakArtifacts(it) }
        ).toMutableList()
        val lastPriorAssistantText: String? = rawHistory
            .lastOrNull { it.optString("role") == "assistant" }
            ?.optString("content")
            ?.takeIf { it.isNotBlank() }
        val continuityBudget = when {
            autonomousMode -> 2200
            isQuickTier -> 900
            pacingProfile.tier == ThoughtChainFramework.TurnEffortTier.STANDARD_TASK -> 1600
            else -> 2200
        }
        val interpretBudget = when {
            autonomousMode -> Int.MAX_VALUE
            isQuickTier -> 900
            pacingProfile.tier == ThoughtChainFramework.TurnEffortTier.STANDARD_TASK -> 1600
            else -> Int.MAX_VALUE
        }
        val interpretCtx = agy.toolkit.interpretPromptForContext(prompt, interpretBudget)
        val temporalCtx = if (!autonomousMode) {
            agy.toolkit.memoryStore.buildTemporalContextBlock(
                nowMs = turnStartSyncedMs,
                priorMessages = priorMessages
            )
        } else ""
        val continuityCtx = agy.toolkit.memoryStore.buildContinuityContextBlock(
            conversationId = cid,
            priorMessages = priorMessages,
            keptVerbatimCount = rawHistory.size,
            maxChars = continuityBudget
        )
        val matchedSkillCtx = if (!isPureCapabilitiesQuestion) agy.toolkit.matchRelevantSkillContext(cleanUserText) else ""
        val workspaceCtx = if (!isPureCapabilitiesQuestion && (intentPlan.includeWorkspaceListing || intentPlan.includeActiveFileContent)) {
            ConversationalHarness.buildWorkspaceContextBlock(
                workspaceDir = agy.workspaceDir,
                activeFile = recentFile,
                includeListing = intentPlan.includeWorkspaceListing,
                includeActiveFileContent = intentPlan.includeActiveFileContent
            )
        } else ""
        val effectiveUserPrompt = when {
            isPureChat && !needsTools && !isRuntimeCapabilityQuestion && !isToolListQuestion -> {
                // Normal prose conversation: send ONLY the user's clean message (no [From ...] tag,
                // no timestamps, no cognitive scaffolds, no tool-scale instructions).
                cleanUserText.ifBlank { prompt }.take(16000)
            }
            isRuntimeCapabilityQuestion && !autonomousMode -> {
                "${if (temporalCtx.isNotBlank()) "$temporalCtx\n\n" else ""}${prompt.take(2200)}\n\nEnvironment facts: Pre-bundled locally are Python 3.14 (via run_python or run_command), pip, bash, sh, ffmpeg, curl, jq, sqlite3, and agy. Not pre-bundled (but installable via the Arch Linux ARM `pkg` / `install_tool` framework when needed): node, npm, go, rust, gcc, java, ruby. Answer the user's question directly and concisely in plain sentences without calling tools."
            }
            isToolListQuestion && !autonomousMode -> {
                val skillsDesc = agy.toolkit.loadSkillsBrief().ifBlank { "none installed yet" }
                "${if (temporalCtx.isNotBlank()) "$temporalCtx\n\n" else ""}${prompt.take(2200)}\n\nEnvironment facts: Workspace tools are read_file, write_file, edit_file, list_dir, search_files, run_python (pre-bundled Python 3.14), run_command (bash, sh, pip, agy), device_info (battery/RAM/storage), web_search (live web search), fetch_url (read web pages), remember_memory, recall_memory, append_diary, read_skill, write_skill, and propose_learning. Installed skills: $skillsDesc. Answer directly in plain sentences without calling tools."
            }
            else -> buildString {
                val cognitiveScaffold = ThoughtChainFramework.buildTurnCognitiveScaffold(
                    cleanUserText = cleanUserText,
                    priorMessages = priorMessages,
                    workspaceDir = agy.workspaceDir,
                    autonomousMode = autonomousMode,
                    conversationId = cid,
                    nowMs = turnStartSyncedMs
                )
                if (!autonomousMode && cleanUserText.isNotBlank()) {
                    DependencyAndLearningHarness.captureUserReplyIfPending(
                        workspaceDir = agy.workspaceDir,
                        userMessage = cleanUserText,
                        conversationId = cid,
                        nowMs = turnStartSyncedMs
                    )
                }
                val openRequestsCtx = DependencyAndLearningHarness.buildPendingRequestsContextBlock(agy.workspaceDir)
                if (continuityCtx.isNotBlank()) append(continuityCtx).append("\n")
                if (openRequestsCtx.isNotBlank()) append(openRequestsCtx).append("\n\n")
                if (matchedSkillCtx.isNotBlank()) append(matchedSkillCtx)
                if (workspaceCtx.isNotBlank()) append(workspaceCtx).append("\n")
                if (temporalCtx.isNotBlank()) append(temporalCtx).append("\n\n")
                if (interpretCtx.isNotBlank()) append(interpretCtx).append("\n\n")
                append(prompt.take(16000))
                if (intentPlan.taskGuidance.isNotBlank() && !autonomousMode) {
                    append("\n\n").append(intentPlan.taskGuidance)
                }
                if (cognitiveScaffold.isNotBlank()) {
                    append("\n\n").append(cognitiveScaffold)
                }
            }
        }
        val userMsgObj = JSONObject().put("role", "user").put("content", effectiveUserPrompt)
        rawHistory.add(userMsgObj)

        val toolsDef = agy.toolkit.toolDefinitions()
        // Lazily select ONLY the tools relevant to this task when tools are actually needed.
        val selectedToolsDef = if (needsTools) {
            AgenticToolkit.selectRelevantToolDefinitions(toolsDef, prompt, autonomousMode)
        } else {
            JSONArray()
        }
        // System prompt stays primary: normal-prose chat gets ONLY the user's system prompt
        // (zero tool dump), and task turns get ONLY the lazily matched tools for that task.
        val sysPrompt = when {
            !needsTools && !autonomousMode -> agy.toolkit.buildPureChatSystemPrompt()
            else -> agy.toolkit.buildTargetedToolSystemPrompt(selectedToolsDef, includeCompatTools = useCompat)
        }
        var activeToolPrefill = if (needsTools) intentPlan.initialPrefill else ""
        val agencyToolsDef = if (autonomousMode) {
            AgenticToolkit.filterToolDefinitions(toolsDef, AgenticToolkit.AGENCY_TOOL_NAMES)
        } else {
            JSONArray()
        }
        // Turn diagnostics: when a turn feels inexplicably slow (e.g. a
        // ~2-minute prefill on a greeting), this one line in the node log
        // separates prompt-size problems (sys/user/history chars, tier)
        // from engine-speed problems (backend/model) at a glance.
        NodeLog.add(
            "[gguf-turn] kind=${intentPlan.kind} tier=${pacingProfile.tier} model=$modelKey " +
                "backend=${gguf.engineBackend} compat=$useCompat sysChars=${sysPrompt.length} " +
                "userChars=${effectiveUserPrompt.length} histMsgs=${rawHistory.size} pureChat=$isPureChat quick=$isQuickTier"
        )
        var finalReply = ""
        var replyEmitted = false
        val seenToolCalls = HashSet<String>()
        val failedToolSigs = HashSet<String>()
        var forcePlainText = false
        var forceToolCallPrefill = false
        var lastWrittenScript: String? = null
        var autoVerifyCount = 0
        var autoFixCount = 0
        var echoRetryCount = 0
        var replanCount = 0
        val replanNotes = mutableListOf<String>()
        var historyCheckpoint = rawHistory.size
        var turnComplete = false

        fun appendAssistantToolCalls(calls: List<Triple<String, String, JSONObject>>) {
            if (useCompat) {
                val summary = calls.joinToString("\n") { (_, n, a) ->
                    if (n == "write_file") {
                        "<write_file path=\"${a.optString("path")}\">\n${a.optString("content").take(2600)}\n</write_file>"
                    } else {
                        "<tool_call>${JSONObject().put("name", n).put("arguments", a)}</tool_call>"
                    }
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", summary))
            } else {
                val tc = JSONArray()
                for ((id, n, a) in calls) {
                    tc.put(
                        JSONObject().put("id", id).put("type", "function")
                            .put("function", JSONObject().put("name", n).put("arguments", a.toString()))
                    )
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", "").put("tool_calls", tc))
            }
        }

        var activeStepIdx = 0
        var lastToolDurationMs = -1L
        var softPacingNudgeSent = false
        var consecutiveMetaOnlySteps = 0

        fun appendToolResult(callId: String, fnName: String, argsObj: JSONObject, ok: Boolean, output: String, hint: String) {
            val compactArgs = if (fnName == "write_file") {
                JSONObject().put("path", argsObj.optString("path")).toString()
            } else {
                argsObj.toString().take(240)
            }
            val stamp = AgentMemoryStore.MindState.formatMidTurnProprioception(
                turnStartMs = turnStartSyncedMs,
                nowMs = agy.toolkit.nowSyncedMs(),
                stepIndex = activeStepIdx,
                toolDurationMs = lastToolDurationMs
            )
            lastToolDurationMs = -1L
            val extraHints = mutableListOf<String>()
            if (hint.isNotBlank()) extraHints.add(hint)
            if (consecutiveMetaOnlySteps >= 2 && ThoughtChainFramework.isMetaPlanningTool(fnName)) {
                extraHints.add("Planning/focus state is already recorded — execute your concrete tool action or answer the user directly now without calling more planning tools.")
            }
            if (!softPacingNudgeSent) {
                val nudge = ThoughtChainFramework.buildMidTurnPacingNudge(
                    profile = pacingProfile,
                    elapsedMs = (System.currentTimeMillis() - turnStartWallMs).coerceAtLeast(0L),
                    stepIndex = activeStepIdx,
                    autonomousMode = autonomousMode
                )
                if (nudge.isNotBlank()) {
                    softPacingNudgeSent = true
                    extraHints.add(nudge)
                }
            }
            rawHistory.add(
                JSONObject()
                    .put("role", "tool")
                    .put("tool_call_id", callId)
                    .put("name", fnName)
                    .put("tool_ok", ok)
                    .put("tool_args", compactArgs)
                    .put("tool_hint", extraHints.joinToString(" "))
                    .put("user_goal", cleanUserText.take(160))
                    .put("content", ConversationalHarness.compactToolObservation(fnName, output) + "\n" + stamp)
            )
        }

        /** Executes one real tool call with live UI events, console tracing, and checklist tracking. */
        fun runTool(fnName: String, argsObj: JSONObject, precomputed: Pair<Boolean, String>? = null): Pair<Boolean, String> {
            val label = agy.toolkit.actionLabel(fnName, argsObj)
            planToolStart(fnName, stepTitleFromTool(fnName, argsObj))
            onEvent(JSONObject().put("status", label))
            onEvent(
                JSONObject().put(
                    "tool",
                    JSONObject().put("status", "running").put("name", fnName).put("label", label).put("args", argsObj)
                )
            )
            val t0 = System.currentTimeMillis()
            val logSummary = when (fnName) {
                "run_python" -> "python3 << ${argsObj.optString("code").replace("\n", "; ").take(180)}"
                "run_command" -> "$ ${argsObj.optString("command").take(180)}"
                "write_file" -> "write_file ${argsObj.optString("path")} (${argsObj.optString("content").length} chars)"
                else -> "$fnName ${argsObj.toString().take(180)}"
            }
            NodeLog.add("[tool] $logSummary")
            val (ok, output) = precomputed ?: agy.toolkit.executeTool(fnName, argsObj, isCancelled)
            val toolMs = maxOf(0L, System.currentTimeMillis() - t0)
            lastToolDurationMs = toolMs
            val outTag = when (fnName) {
                "run_python" -> "python"
                "run_command" -> "sh"
                "web_search", "fetch_url" -> "web"
                else -> "tool"
            }
            agy.toolkit.logToolOutputToConsole(outTag, output)
            NodeLog.add("[tool] ${if (ok) "OK" else "FAILED"} $fnName (${toolMs}ms)")
            val doneTool = JSONObject()
                .put("status", if (ok) "done" else "error")
                .put("name", fnName)
                .put("label", label)
                .put("args", argsObj)
                .put("output", output.take(4000))
                .put("durationMs", toolMs)
            agy.toolkit.attachToolEditMeta(doneTool, fnName, argsObj, output)
            toolsLog.put(doneTool)
            onEvent(JSONObject().put("tool", doneTool))
            planToolDone(ok)
            if (!ok) {
                val sig = "$fnName:$argsObj"
                if (failedToolSigs.add(sig)) {
                    // Allow one retry of a fixed/retried signature instead of aborting via duplicate guard
                    seenToolCalls.remove(sig)
                }
            }
            return ok to output
        }

        val attemptedInstalls = HashSet<String>()

        /** Installs Python packages via pip (preferring binary wheels, falling back to pure-Python source wheels/sdists). */
        fun installModules(modules: List<String>): Boolean {
            val fresh = modules.filter { attemptedInstalls.add(it) }
            if (fresh.isEmpty()) return false
            val pipNames = fresh.map { ConversationalHarness.pipNameFor(it) }.distinct()
            val args = JSONObject().put("command", "pip install --prefer-binary --no-input ${pipNames.joinToString(" ")}")
            val id = "pip_${attemptedInstalls.size}"
            appendAssistantToolCalls(listOf(Triple(id, "run_command", args)))
            seenToolCalls.add("run_command:$args")
            val (ok, out) = runTool("run_command", args)
            appendToolResult(id, "run_command", args, ok, out, "")
            return ok && agy.toolkit.findMissingPythonModules(fresh, isCancelled).isEmpty()
        }

        fun stdlibRewriteHint(path: String, modules: List<String>): String {
            val alts = modules.joinToString("; ") { m ->
                val alt = ConversationalHarness.stdlibAlternativeFor(m)
                if (alt != null) "$m -> $alt" else "$m -> Python standard library only"
            }
            return "These packages cannot be installed on this Android device ($alts). Rewrite the complete $path using only the Python standard library inside <write_file path=\"$path\">...</write_file>."
        }

        fun scheduleFix(path: String) {
            autoFixCount++
            forceToolCallPrefill = true
            activeToolPrefill = "<write_file path=\"$path\">\n"
        }

        /** Escalates repeated or structural failures into a fresh KV-rolled-back Re-plan turn. */
        fun escalateToReplan(diagnosis: ConversationalHarness.FailureDiagnosis, targetPath: String?) {
            replanCount++
            replanNotes.add(diagnosis.summary)
            onEvent(JSONObject().put("status", "Re-planning strategy…"))
            onEvent(
                JSONObject().put(
                    "phase",
                    JSONObject()
                        .put("id", "replan")
                        .put("status", "done")
                        .put("label", "Re-planned: ${diagnosis.summary.take(72)}")
                        .put("durationMs", 0L)
                )
            )
            while (rawHistory.size > historyCheckpoint) {
                rawHistory.removeAt(rawHistory.size - 1)
            }
            rawHistory.add(
                JSONObject().put("role", "user").put(
                    "content",
                    "[Re-plan Diagnosis]\nRoot cause: ${diagnosis.summary}\nNew strategy: ${diagnosis.repairGuidance}"
                )
            )
            if (!targetPath.isNullOrBlank()) {
                forceToolCallPrefill = true
                activeToolPrefill = "<write_file path=\"$targetPath\">\n"
            } else if (intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                forceToolCallPrefill = true
                activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
            }
        }

        /**
         * After a runnable script is saved, the harness itself runs it (no extra model round): fast,
         * exact command, real output.
         */
        fun verifyWrittenScript(step: Int, path: String) {
            val writtenFile = (agy.toolkit.resolveSafeWorkspaceFile(path).first ?: File(agy.workspaceDir, path))
            val body = try { writtenFile.readText(Charsets.UTF_8) } catch (_: Exception) { "" }
            val runCmd = ConversationalHarness.runCommandForFile(path)
            if (!ConversationalHarness.isSafeToAutoVerify(path, body) || autoVerifyCount >= 3) {
                turnComplete = true
                return
            }
            if (ConversationalHarness.scriptUsesInteractiveStdin(path, body)) {
                if (useCompat) {
                    autoVerifyCount++
                    forceToolCallPrefill = true
                    activeToolPrefill = "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"printf '"
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "$path reads input from stdin. Test it now with run_command by piping realistic sample input, e.g. printf 'Alice\\n' | $runCmd"
                        )
                    )
                } else {
                    turnComplete = true
                }
                return
            }
            autoVerifyCount++
            // Acquire missing third-party packages before running (explore -> acquire -> verify)
            if (path.endsWith(".py", ignoreCase = true)) {
                val missing = agy.toolkit.findMissingPythonModules(ConversationalHarness.pythonImports(body), isCancelled)
                if (missing.isNotEmpty() && !installModules(missing)) {
                    if (useCompat && autoFixCount < 2) {
                        scheduleFix(path)
                        rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(path, missing)))
                    } else {
                        turnComplete = true
                    }
                    return
                }
            }
            val runArgs = JSONObject().put("command", runCmd)
            val runId = "auto_${step}_$autoVerifyCount"
            appendAssistantToolCalls(listOf(Triple(runId, "run_command", runArgs)))
            seenToolCalls.add("run_command:$runArgs")
            val (rok, rout) = runTool("run_command", runArgs)
            if (rok) {
                if (path.endsWith(".py", ignoreCase = true) &&
                    ConversationalHarness.commandOutputBody(rout).isBlank() &&
                    Regex("\\b(print|say|show|display|output|greet|calculate|compute|list|count|format|draw)\\b", RegexOption.IGNORE_CASE).containsMatchIn(cleanUserText)
                ) {
                    val entryFixed = ConversationalHarness.repairUninvokedPythonEntry(body)
                    if (entryFixed != null) {
                        writtenFile.writeText(entryFixed, Charsets.UTF_8)
                        appendToolResult(runId, "run_command", runArgs, true, rout, "")
                        val reverifyId = "auto_entry_${step}_$autoVerifyCount"
                        appendAssistantToolCalls(listOf(Triple(reverifyId, "run_command", runArgs)))
                        val (rok2, rout2) = runTool("run_command", runArgs)
                        appendToolResult(reverifyId, "run_command", runArgs, rok2, rout2, "")
                        turnComplete = true
                        return
                    }
                }
                appendToolResult(runId, "run_command", runArgs, true, rout, "")
                turnComplete = true
                return
            }
            val missingMod = ConversationalHarness.missingModuleFromError(rout)
            if (missingMod != null && missingMod !in attemptedInstalls) {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                if (installModules(listOf(missingMod)) && autoVerifyCount < 3) {
                    seenToolCalls.remove("run_command:$runArgs")
                    verifyWrittenScript(step, path)
                } else if (useCompat && autoFixCount < 2) {
                    scheduleFix(path)
                    rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(path, listOf(missingMod))))
                } else {
                    turnComplete = true
                }
                return
            }
            val baseDiag = ConversationalHarness.diagnoseFailure("run_command", runArgs, rout, autoFixCount + 1)
            val diag = if (baseDiag.kind == ConversationalHarness.FailureKind.WRONG_API_SIGNATURE && path.endsWith(".py", ignoreCase = true)) {
                val apis = agy.toolkit.inspectPythonModules(ConversationalHarness.pythonImports(body), isCancelled)
                if (apis.isNotEmpty()) {
                    baseDiag.copy(repairGuidance = "${baseDiag.repairGuidance} Available module API: ${apis.joinToString("; ")}.")
                } else baseDiag
            } else baseDiag

            if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                autoFixCount++
                escalateToReplan(diag, path)
            } else if (autoFixCount < 2) {
                var researchNote = ""
                if (autoFixCount >= 1 && diag.kind != ConversationalHarness.FailureKind.SYNTAX_ERROR) {
                    // The first fix didn't work: research the error with the web before trying again
                    val errLine = rout.lines().map { it.trim() }.lastOrNull { Regex("(?:Error|Exception|error:)").containsMatchIn(it) }.orEmpty().take(140)
                    if (errLine.isNotBlank()) {
                        val q = JSONObject().put("query", "${if (path.endsWith(".py")) "python" else "bash"} $errLine")
                        val qid = "research_${step}"
                        appendAssistantToolCalls(listOf(Triple(qid, "web_search", q)))
                        seenToolCalls.add("web_search:$q")
                        val (sok, sout) = runTool("web_search", q)
                        appendToolResult(qid, "web_search", q, sok, sout, "")
                        if (sok) researchNote = " Use the web search results above to choose the right fix."
                    }
                }
                if (useCompat) {
                    scheduleFix(path)
                    appendToolResult(
                        runId, "run_command", runArgs, false, rout,
                        "Running `$runCmd` failed (${diag.summary}). ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$path\">...</write_file>.$researchNote"
                    )
                } else {
                    autoFixCount++
                    appendToolResult(
                        runId, "run_command", runArgs, false, rout,
                        "Running `$runCmd` failed (${diag.summary}). ${diag.repairGuidance} Call write_file on \"$path\" with the corrected code.$researchNote"
                    )
                }
            } else {
                appendToolResult(runId, "run_command", runArgs, false, rout, "")
                turnComplete = true
            }
        }

        // ---------------- Direct (model-free) action: args fully known from the user's words ----------------
        val direct = if (!isPureCapabilitiesQuestion) {
            ConversationalHarness.directActionFor(intentPlan, cleanUserText, agy.workspaceDir)
        } else null
        val solveDepth = ConversationalHarness.classifySolveDepth(intentPlan, cleanUserText, direct != null)
        var exploreBriefText = ""

        // ---------------- Stage 1: Parallel Read-Only Explore & Resource Acquisition ----------------
        val exploreKinds = setOf(
            ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE,
            ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE,
            ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET
        )
        val runExploreForGeneral = !autonomousMode &&
            intentPlan.kind == ConversationalHarness.IntentKind.GENERAL_AGENTIC &&
            (pacingProfile.tier != ThoughtChainFramework.TurnEffortTier.QUICK_CONVERSATIONAL ||
                ConversationalHarness.requestedPythonModules(cleanUserText).isNotEmpty() ||
                ConversationalHarness.requestedCliTools(cleanUserText).isNotEmpty() ||
                ConversationalHarness.extractExplicitFilename(cleanUserText) != null ||
                ConversationalHarness.extractPrefetchUrl(cleanUserText) != null)
        val runExploreForShell = intentPlan.kind == ConversationalHarness.IntentKind.RUN_SHELL_COMMAND &&
            (ConversationalHarness.requestedPythonModules(cleanUserText).isNotEmpty() ||
                ConversationalHarness.requestedCliTools(cleanUserText).isNotEmpty())
        if (direct == null && !isPureCapabilitiesQuestion && (intentPlan.kind in exploreKinds || runExploreForGeneral || runExploreForShell) && !isCancelled()) {
            val exploreT0 = System.currentTimeMillis()
            onEvent(JSONObject().put("status", "Exploring options…"))
            val requestedMods = LinkedHashSet<String>(ConversationalHarness.requestedPythonModules(cleanUserText))
            requestedMods.addAll(agy.toolkit.discoverMentionedSiteModules(cleanUserText))
            if (isModifyIntent && recentFile != null && recentFile.endsWith(".py", ignoreCase = true)) {
                val activeBody = try { (agy.toolkit.resolveSafeWorkspaceFile(recentFile).first ?: File(agy.workspaceDir, recentFile)).readText(Charsets.UTF_8) } catch (_: Exception) { "" }
                requestedMods.addAll(ConversationalHarness.pythonImports(activeBody))
            }
            val requestedClis = ConversationalHarness.requestedCliTools(cleanUserText)
            val availableClis = requestedClis.filter { agy.toolkit.isCliOnDevicePath(it) }
            val missingClis = requestedClis.filter { !agy.toolkit.isCliOnDevicePath(it) }
            val foreign = ConversationalHarness.requestedForeignRuntime(cleanUserText)
            val matchedSkillName = Regex("\\[Skill hint:\\s*([^\\]]+)\\]").find(matchedSkillCtx)?.groupValues?.get(1)?.trim().orEmpty()
            val prefetchUrl = ConversationalHarness.extractPrefetchUrl(cleanUserText)
            val researchQuery = if (prefetchUrl == null) ConversationalHarness.needsWebResearchBeforeCode(cleanUserText) else null

            val filesFuture = CompletableFuture.supplyAsync {
                ConversationalHarness.discoverRelevantWorkspaceFiles(cleanUserText, agy.workspaceDir)
            }
            val memoryFuture = CompletableFuture.supplyAsync { agy.toolkit.loadLearnedMemory() }
            val missingModsFuture = CompletableFuture.supplyAsync {
                agy.toolkit.findMissingPythonModules(requestedMods.toList(), isCancelled)
            }
            val matchedFiles = filesFuture.join()
            val learnedJson = memoryFuture.join()

            val showExploreStep = isCodeFlow || requestedMods.isNotEmpty() || requestedClis.isNotEmpty() ||
                foreign != null || matchedFiles.isNotEmpty() || prefetchUrl != null || researchQuery != null
            if (showExploreStep) {
                if (planSteps.isEmpty()) planSteps.add(arrayOf("Summarize result", "pending", "0"))
                for (s in planSteps) if (s[1] == "in_progress" && s[2] == "0") s[1] = "pending"
                planSteps.add(0, arrayOf("Explore workspace and tools", "in_progress", "1"))
                emitPlan()
            }
            val missingMods = missingModsFuture.join()
            if (showExploreStep) {
                // Close the assessment row before any pip/fetch/search tool runs so planToolStart/Done track them cleanly
                planSteps[0][1] = "done"
                emitPlan()
            }

            val installedMods = mutableListOf<String>()
            val unavailableMods = mutableListOf<String>()
            if (missingMods.isNotEmpty()) {
                if (installModules(missingMods)) {
                    installedMods.addAll(missingMods)
                } else {
                    val stillMissing = agy.toolkit.findMissingPythonModules(missingMods, isCancelled)
                    installedMods.addAll(missingMods - stillMissing.toSet())
                    unavailableMods.addAll(stillMissing)
                }
            }

            var fetchedCtx = ""
            if (!isCancelled() && !prefetchUrl.isNullOrBlank()) {
                val fArgs = JSONObject().put("url", prefetchUrl)
                val fid = "explore_fetch"
                appendAssistantToolCalls(listOf(Triple(fid, "fetch_url", fArgs)))
                seenToolCalls.add("fetch_url:$fArgs")
                val (fok, fout) = runTool("fetch_url", fArgs)
                appendToolResult(fid, "fetch_url", fArgs, fok, fout, "")
                if (fok) fetchedCtx = fout.take(1200)
            } else if (!isCancelled() && !researchQuery.isNullOrBlank()) {
                val sArgs = JSONObject().put("query", researchQuery)
                val sid = "explore_search"
                appendAssistantToolCalls(listOf(Triple(sid, "web_search", sArgs)))
                seenToolCalls.add("web_search:$sArgs")
                val (sok, sout) = runTool("web_search", sArgs)
                appendToolResult(sid, "web_search", sArgs, sok, sout, "")
                if (sok) fetchedCtx = sout.take(1200)
            }

            val availableRequestedMods = requestedMods.filter { it !in unavailableMods }
            val moduleApis = if (!isCancelled() && availableRequestedMods.isNotEmpty()) {
                agy.toolkit.inspectPythonModules(availableRequestedMods, isCancelled)
            } else emptyList()
            agy.toolkit.recordLearnedMemory(moduleApis, unavailableMods)
            val liveApiPkgs = moduleApis.map { it.substringBefore(':').trim().lowercase() }.toSet()

            // Unified extensible tool + man-page discovery across all languages/tools
            val promptTokens = cleanUserText.lowercase()
                .split(Regex("[^a-z0-9_-]+"))
                .filter { it.length >= 2 }
                .toSet()
            val extManifests = agy.toolkit.extTools.listToolManifests()
            val matchedExtTools = extManifests.filter { obj ->
                val tName = obj.name.lowercase()
                val tDesc = obj.description.lowercase()
                tName.isNotBlank() && (tName in promptTokens || promptTokens.any { it in tName || it in tDesc })
            }
            val matchedManPages = agy.toolkit.extTools.listManPageNames().filter { it.lowercase() in promptTokens }
            val extToolHints = buildList {
                if (matchedExtTools.isNotEmpty()) {
                    add(
                        "Registered tools matching request: " + matchedExtTools.joinToString("; ") { obj ->
                            "${obj.name} (${obj.kind}) — ${obj.description.take(80)}"
                        }
                    )
                } else if (extManifests.isNotEmpty()) {
                    add("Registered extensible tools: " + extManifests.take(12).joinToString(", ") { it.name })
                }
                if (matchedManPages.isNotEmpty()) {
                    add("Man pages available via read_man/man: ${matchedManPages.joinToString(", ")}")
                }
            }

            val learnedHints = (extToolHints + ConversationalHarness.formatLearnedMemoryHints(cleanUserText, learnedJson))
                .filterNot { hint ->
                    hint.startsWith("Learned API — ") &&
                        hint.removePrefix("Learned API — ").substringBefore(':').trim().lowercase() in liveApiPkgs
                }

            val exploreMs = maxOf(0L, System.currentTimeMillis() - exploreT0)
            val assessParts = buildList {
                add("Assessed tools")
                if (matchedFiles.isNotEmpty()) add("${matchedFiles.size} file(s)")
                if (installedMods.isNotEmpty()) add("installed ${installedMods.joinToString(", ")}")
                if (unavailableMods.isNotEmpty()) add("stdlib fallback for ${unavailableMods.joinToString(", ")}")
                if (missingClis.isNotEmpty()) add("fallback for ${missingClis.joinToString(", ")}")
                if (fetchedCtx.isNotBlank()) add("web context")
            }
            onEvent(
                JSONObject().put(
                    "phase",
                    JSONObject()
                        .put("id", "explore")
                        .put("status", "done")
                        .put("label", assessParts.joinToString(" · "))
                        .put("durationMs", exploreMs)
                )
            )

            val brief = ConversationalHarness.buildExploreBrief(
                ConversationalHarness.ExploreReport(
                    availableClis = availableClis,
                    missingClis = missingClis,
                    installedModules = installedMods,
                    unavailableModules = unavailableMods,
                    foreignRuntime = foreign,
                    matchedFiles = matchedFiles,
                    matchedSkill = matchedSkillName,
                    fetchedContext = fetchedCtx,
                    moduleApis = moduleApis,
                    learnedHints = learnedHints
                )
            )
            exploreBriefText = brief
            userMsgObj.put("content", brief + "\n" + userMsgObj.optString("content"))
            // Restore the first planned action as the active step
            planSteps.firstOrNull { it[1] == "pending" && it[2] == "0" && !isSummaryStep(it[0]) }?.let {
                it[1] = "in_progress"
                emitPlan()
            }
        }

        // ---------------- Stage 2: Explicit Plan -> Execute Split (DEEP_SYSTEMATIC) ----------------
        if (solveDepth == ConversationalHarness.SolveDepth.DEEP_SYSTEMATIC &&
            direct == null &&
            gguf.engineBackend == "atmosphere-engine" &&
            useCompat &&
            !isCancelled()
        ) {
            val planT0 = System.currentTimeMillis()
            onEvent(JSONObject().put("status", "Planning approach…"))
            val planHistory = ArrayList(rawHistory.dropLast(1))
            planHistory.add(
                JSONObject().put("role", "user")
                    .put("content", ConversationalHarness.buildPlannerPrompt(cleanUserText, exploreBriefText))
            )
            val planReq = JSONObject().apply {
                put("model", gguf.loadedModelName ?: "local-gguf")
                put("conversation_id", cid)
                put("messages", agy.toolkit.buildNormalizedMessages(sysPrompt, planHistory, true, keepSystemSeparate = gguf.engineBackend == "atmosphere-engine"))
                put("temperature", 0.2)
                put("top_k", 40)
                put("top_p", 0.9)
                put("repeat_penalty", 1.08)
                put("max_tokens", 180)
                put("stop", JSONArray().put("</plan>"))
                put("assistant_prefill", "<plan>\n1. ")
                put("agy_mode", "plan")
                put("cache_prompt", true)
                put("stream", true)
            }
            try {
                val planRes = agy.toolkit.callEngineStream(
                    reqBody = planReq,
                    udsPath = if (gguf.engineBackend == "atmosphere-engine" && gguf.udsActive) gguf.udsSocketPath else null,
                    endpointUrl = "${gguf.baseUrl}/v1/chat/completions",
                    isCancelled = isCancelled,
                    onHeartbeat = onHeartbeat,
                    holdAllProseDeltas = true,
                    bufferAllProse = true,
                    onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                ) {}
                val structured = ConversationalHarness.parseStructuredPlan(planRes.content)
                val planMs = maxOf(0L, System.currentTimeMillis() - planT0)
                if (structured != null) {
                    planSteps.clear()
                    structured.steps.forEachIndexed { idx, sTitle ->
                        planSteps.add(arrayOf(sTitle, if (idx == 0) "in_progress" else "pending", "0"))
                    }
                    if (planSteps.none { isSummaryStep(it[0]) }) {
                        planSteps.add(arrayOf("Summarize verified result", "pending", "0"))
                    }
                    emitPlan()
                    onEvent(
                        JSONObject().put(
                            "phase",
                            JSONObject()
                                .put("id", "plan")
                                .put("status", "done")
                                .put("label", "Planned ${structured.steps.size} steps")
                                .put("durationMs", planMs)
                        )
                    )
                    val planBlock = buildString {
                        append("[Execution Plan]\n")
                        structured.steps.forEachIndexed { idx, st -> append("${idx + 1}. $st\n") }
                        structured.verifyCommand?.let { append("Verify: $it\n") }
                        if (structured.replanTriggers.isNotEmpty()) {
                            append("Re-plan if: ").append(structured.replanTriggers.joinToString("; ")).append("\n")
                        }
                        append("[/Execution Plan]\n\n")
                    }
                    userMsgObj.put("content", planBlock + userMsgObj.optString("content"))
                }
            } catch (_: Exception) {
            }
        }

        historyCheckpoint = rawHistory.size

        if (direct != null && !isCancelled()) {
            val callId = "direct_0"
            appendAssistantToolCalls(listOf(Triple(callId, direct.tool, direct.args)))
            seenToolCalls.add("${direct.tool}:${direct.args}")
            var (ok, output) = runTool(direct.tool, direct.args)
            var directRepairNote = ""
            val fixTarget = intentPlan.activeFile
            // A simple syntax slip in an existing script is repaired locally and re-run before involving the model
            if (!ok && direct.fixOnFailure && !fixTarget.isNullOrBlank() &&
                Regex("SyntaxError|IndentationError|TabError|syntax error", RegexOption.IGNORE_CASE).containsMatchIn(output)
            ) {
                val (repOk, _, repNote) = agy.toolkit.checkAndRepairScript((agy.toolkit.resolveSafeWorkspaceFile(fixTarget).first ?: File(agy.workspaceDir, fixTarget)), isCancelled)
                if (repOk && repNote.isNotBlank()) {
                    appendToolResult(callId, direct.tool, direct.args, false, output, "")
                    val retryId = "direct_1"
                    appendAssistantToolCalls(listOf(Triple(retryId, direct.tool, direct.args)))
                    val retry = runTool(direct.tool, direct.args)
                    ok = retry.first
                    output = retry.second
                    if (ok) directRepairNote = "\n\nI first fixed a small syntax slip in `$fixTarget` ($repNote)."
                }
            }
            if (!ok && direct.fixOnFailure && useCompat && !fixTarget.isNullOrBlank()) {
                lastWrittenScript = fixTarget
                scheduleFix(fixTarget)
                appendToolResult(
                    callId, direct.tool, direct.args, false, output,
                    "Running `$fixTarget` failed with the error above. Fix the bug and output the complete corrected file inside <write_file path=\"$fixTarget\">...</write_file>."
                )
            } else {
                // Parity with remote: the deterministic direct action runs as a
                // normal tool step, then the MODEL writes the final reply in
                // its own persona. (Previously this bypassed the model entirely
                // and emitted a canned template reply — a local-only shortcut.)
                appendToolResult(
                    callId, direct.tool, direct.args, ok, output,
                    "Summarize the outcome above for the user in your configured persona without pasting raw shell commands or stderr logs." + directRepairNote
                )
            }
        }

        var autoLengthContinuations = 0
        var lastContinuedSegment = ""
        var budgetPlainTextWrapQueued = false
        var stepCounter = 0
        while (!turnComplete && !isCancelled() && stepCounter <= pacingProfile.maxSteps) {
            val elapsedBeforeStepMs = (System.currentTimeMillis() - turnStartWallMs).coerceAtLeast(0L)
            if (stepCounter > 0 && (stepCounter >= pacingProfile.maxSteps || elapsedBeforeStepMs >= pacingProfile.hardWrapUpMs)) {
                if (!budgetPlainTextWrapQueued && !forcePlainText) {
                    budgetPlainTextWrapQueued = true
                    forcePlainText = true
                    forceToolCallPrefill = false
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "Turn time/step budget (${elapsedBeforeStepMs / 1000L}s) has been reached while the user is waiting. Do not call any more tools — reply directly in your persona summarizing what you found or completed so far, and offer to continue or run remaining heavy work in the background."
                        )
                    )
                } else {
                    break
                }
            }
            val step = stepCounter++
            activeStepIdx = step
            onEvent(JSONObject().put("status", if (toolsLog.length() == 0) "Thinking…" else "Analyzing…"))
            onHeartbeat?.invoke()
            if (toolsLog.length() > 0 && !forceToolCallPrefill) planSummaryStart()

            val usePrefillNow = (step == 0 && isImperativeToolRequest && toolsLog.length() == 0) || forceToolCallPrefill
            // Buffer pure/quick conversational replies too (not just post-tool
            // summaries): their answers are short, and buffering lets the
            // degenerate-echo check below reject rambling/looping first
            // attempts and retry at lower temperature BEFORE the user sees
            // them. Streamed replies bypassed that check entirely, so a
            // loopy "salesman" greeting went straight to the user.
            val bufferFinalProse = toolsLog.length() > 0

            fun buildReq(compat: Boolean): JSONObject {
                // Same full .agents system prompt + interpretation block as the
                // remote path on EVERY step (the previous pure-chat short-prompt
                // bypass hid persona/rules/skills from local models on exactly
                // the turns where identity matters most). If compat flipped
                // mid-turn after a rejection, rebuild the prompt for the new
                // mode including the interpretation block, like AblAgent does.
                val effectiveSysPrompt = if (compat == useCompat) sysPrompt else {
                    if (!needsTools && !autonomousMode) agy.toolkit.buildPureChatSystemPrompt()
                    else agy.toolkit.buildTargetedToolSystemPrompt(selectedToolsDef, includeCompatTools = compat)
                }
                val msgs = agy.toolkit.buildNormalizedMessages(
                    effectiveSysPrompt,
                    rawHistory,
                    compat,
                    keepSystemSeparate = gguf.engineBackend == "atmosphere-engine"
                )
                val useAssistantPrefill = compat &&
                    gguf.engineBackend == "atmosphere-engine" &&
                    !forcePlainText &&
                    !isPureCapabilitiesQuestion &&
                    activeToolPrefill.isNotBlank() &&
                    usePrefillNow
                val useToolListPrefill = compat &&
                    gguf.engineBackend == "atmosphere-engine" &&
                    step == 0 &&
                    isToolListQuestion
                val isCodeWritePrefill = useAssistantPrefill && (
                    activeToolPrefill.startsWith("<write_file", ignoreCase = true) ||
                        activeToolPrefill.startsWith("<edit_file", ignoreCase = true) ||
                        activeToolPrefill.contains("\"run_python\"")
                    )
                return JSONObject().apply {
                    put("model", gguf.loadedModelName ?: "local-gguf")
                    put("conversation_id", cid)
                    put("messages", msgs)
                    if (!compat && !forcePlainText && !isPureCapabilitiesQuestion) {
                        if (needsTools && selectedToolsDef.length() > 0) {
                            put("tools", selectedToolsDef)
                            put("tool_choice", "auto")
                        } else if (autonomousMode && agencyToolsDef.length() > 0) {
                            put("tools", agencyToolsDef)
                            put("tool_choice", "auto")
                        }
                    }
                    val stepTemp = when {
                        isCodeWritePrefill -> if (autoFixCount > 0) 0.42 else 0.25
                        useAssistantPrefill -> 0.15
                        useToolListPrefill -> 0.25
                        echoRetryCount > 0 -> 0.45
                        toolsLog.length() > 0 -> 0.3
                        isPureChat -> 0.75
                        else -> 0.65
                    }
                    put("temperature", stepTemp)
                    put("top_k", 64)
                    put("repeat_penalty", when {
                        echoRetryCount > 0 -> 1.12
                        isPureChat || isQuickTier -> 1.03
                        else -> 1.06
                    })
                    put("top_p", 0.95)
                    // Pacing-tier token budgets mirroring the remote path's tiers,
                    // clamped to local ctx reality (remote: QUICK 1536 / STANDARD
                    // 2560 / DEEP 4096; local ctx is 2048-4096 total).
                    val maxTok = when {
                        isCodeWritePrefill -> 1536
                        useAssistantPrefill -> 768
                        isPureChat -> 256
                        autonomousMode -> 2048
                        pacingProfile.tier == ThoughtChainFramework.TurnEffortTier.QUICK_CONVERSATIONAL -> 1024
                        pacingProfile.tier == ThoughtChainFramework.TurnEffortTier.STANDARD_TASK -> 1536
                        bufferFinalProse -> 1024
                        else -> 2048
                    }
                    put("max_tokens", maxTok)
                    if (compat) {
                        put("stop", JSONArray().put("</tool_call>").put("</write_file>").put("</edit_file>"))
                    }
                    val isCasualGreeting = prompt.trim().length <= 16 &&
                        Regex("^(hi|hey|hello|yo|sup|hola|howdy|greetings|good\\s+(morning|afternoon|evening))[!?.\\s]*$", RegexOption.IGNORE_CASE)
                            .matches(prompt.trim())
                    if (useAssistantPrefill && !isCasualGreeting) {
                        put("assistant_prefill", activeToolPrefill)
                        if (compat && gguf.engineBackend == "atmosphere-engine") {
                            if (activeToolPrefill.startsWith("<write_file", ignoreCase = true) ||
                                activeToolPrefill.startsWith("<edit_file", ignoreCase = true)
                            ) {
                                put("agy_mode", "code_tag")
                            } else if (activeToolPrefill.startsWith("<tool_call>")) {
                                put("agy_mode", "tool_json")
                            }
                        }
                    } else if (useToolListPrefill && !isCasualGreeting) {
                        put("assistant_prefill", "Here are my on-device tools:\n- ")
                    }
                    put("cache_prompt", true)
                    put("stream", true)
                }
            }

            val handleEngineStatus: (String) -> Unit = { st -> onEvent(JSONObject().put("status", st)) }
            val activeEndpoint = "${gguf.baseUrl}/v1/chat/completions"
            val activeBearer = ""
            // Unified toolkit streaming: UDS binary IPC for atmosphere-engine,
            // HTTP SSE otherwise — one streaming implementation for all backends.
            val engineUdsPath = if (gguf.engineBackend == "atmosphere-engine" && gguf.udsActive) gguf.udsSocketPath else null

            val turnRes = try {
                val abortEarly = forcePlainText
                val canChainTools = !forcePlainText && !isPureCapabilitiesQuestion
                val holdProse = useCompat && canChainTools && (
                    usePrefillNow || step > 0 || bufferFinalProse || (needsTools && !recentFile.isNullOrBlank())
                    )
                val stopOnJson = useCompat && canChainTools
                var res = agy.toolkit.callEngineStream(
                    reqBody = buildReq(useCompat),
                    udsPath = engineUdsPath,
                    endpointUrl = activeEndpoint,
                    bearerToken = activeBearer,
                    isCancelled = isCancelled,
                    onHeartbeat = onHeartbeat,
                    abortOnToolCall = abortEarly,
                    holdAllProseDeltas = holdProse || bufferFinalProse,
                    stopOnCompleteToolCall = stopOnJson,
                    bufferAllProse = bufferFinalProse,
                    onEngineStatus = handleEngineStatus
                ) { tok ->
                    onEvent(JSONObject().put("delta", tok))
                }
                if (res.httpCode == 400 && !useCompat) {
                    NodeLog.add("[agent] Endpoint rejected native tools/roles (HTTP 400); switching $modelKey to universal compat mode.")
                    useCompat = true
                    compatModeModels[modelKey] = true
                    res = agy.toolkit.callEngineStream(
                        reqBody = buildReq(true),
                        udsPath = engineUdsPath,
                        endpointUrl = activeEndpoint,
                        bearerToken = activeBearer,
                        isCancelled = isCancelled,
                        onHeartbeat = onHeartbeat,
                        abortOnToolCall = abortEarly,
                        holdAllProseDeltas = true,
                        stopOnCompleteToolCall = canChainTools,
                        bufferAllProse = bufferFinalProse,
                        onEngineStatus = handleEngineStatus
                    ) { tok ->
                        onEvent(JSONObject().put("delta", tok))
                    }
                }
                if (res.httpCode !in 200..299) {
                    throw RuntimeException("llama-server HTTP ${res.httpCode}: ${res.errorText.take(300)}")
                }
                res
            } catch (e: Exception) {
                finalReply = "Local GGUF inference error: ${e.message}"
                onEvent(JSONObject().put("delta", finalReply))
                replyEmitted = true
                break
            }
            forceToolCallPrefill = false

            val contentText = turnRes.content
            val nativeCalls = turnRes.toolCalls

            val callsToRun = mutableListOf<Triple<String, String, JSONObject>>() // callId, name, args
            if (!forcePlainText && !isPureCapabilitiesQuestion) {
                if (nativeCalls.length() > 0) {
                    for (i in 0 until nativeCalls.length()) {
                        val tc = nativeCalls.optJSONObject(i) ?: continue
                        val fn = tc.optJSONObject("function") ?: continue
                        val callId = tc.optString("id").ifBlank { "call_${step}_$i" }
                        val canonical = AgenticToolkit.canonicalToolName(fn.optString("name").trim()) ?: continue
                        val argsObj = try { JSONObject(fn.optString("arguments", "{}")) } catch (_: Exception) { JSONObject() }
                        val normArgs = AgenticToolkit.normalizeToolArgs(canonical, argsObj)
                        if (!AgenticToolkit.isPlaceholderToolCall(canonical, normArgs)) {
                            callsToRun.add(Triple(callId, canonical, normArgs))
                        }
                    }
                } else {
                    val hasInlineAgencyCall = AgenticToolkit.AGENCY_CALL_IN_TEXT_REGEX.containsMatchIn(contentText)
                    if (
                        contentText.contains("<write_file", ignoreCase = true) ||
                        contentText.contains("<edit_file", ignoreCase = true) ||
                        contentText.contains("<tool_call>") ||
                        contentText.contains("```") ||
                        needsTools ||
                        hasInlineAgencyCall
                    ) {
                        agy.toolkit.parseFallbackToolCalls(contentText, allowBareJson = needsTools || hasInlineAgencyCall).forEachIndexed { idx, (n, a) ->
                            callsToRun.add(Triple("xml_${step}_$idx", n, a))
                        }
                    }
                }
            }

            if (callsToRun.isEmpty()) {
                val claimsUnexecuted = toolsLog.length() == 0 && !isPureCapabilitiesQuestion && !forcePlainText &&
                    ConversationalHarness.claimsUnexecutedAction(contentText)
                if (step == 0 && useCompat && (isImperativeToolRequest || claimsUnexecuted) && contentText.isNotBlank() && contentText.length < 900) {
                    val rePlan = ConversationalHarness.analyze("$cleanUserText $contentText", priorMessages, agy.workspaceDir)
                    activeToolPrefill = rePlan.initialPrefill.ifBlank { "<tool_call>{\"name\":\"" }
                    forceToolCallPrefill = true
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.trim()))
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "You have not executed any tool yet. Perform the action now using <write_file path=\"...\">...</write_file> or <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>."
                        )
                    )
                    continue
                }
                var stripped = agy.toolkit.stripPromptLeakArtifacts(agy.toolkit.stripLeadingMetaPreamble(contentText)).trim()
                if (toolsLog.length() > 0) {
                    // Parity with remote: trust the model's own final reply. The
                    // tool-verified grounded summary now applies ONLY when the
                    // model produced nothing (blank), as a fallback — previously
                    // any reply judged "ungrounded" was silently replaced with a
                    // template summary, overriding the persona the user configured.
                    if (stripped.isBlank()) {
                        val grounded = if (agy.toolkit.hasCustomSystemPrompt()) {
                            ConversationalHarness.buildCleanToolFallback(toolsLog)
                        } else {
                            ConversationalHarness.buildGroundedSummary(toolsLog, agy.workspaceDir, isModifyIntent)
                        }
                        if (grounded.isNotBlank()) stripped = grounded
                    }
                } else if (!turnRes.streamedDeltas && echoRetryCount == 0 && !isPureCapabilitiesQuestion &&
                    ConversationalHarness.isDegenerateEchoReply(stripped, cleanUserText, lastPriorAssistantText)
                ) {
                    echoRetryCount++
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "Do not repeat earlier messages or echo the question. Give a clear, direct, factual answer to the user's latest message now."
                        )
                    )
                    continue
                }
                if (isToolListQuestion) {
                    val toolMentions = listOf(
                        "read_file", "write_file", "edit_file", "list_dir", "search_files",
                        "run_python", "run_command", "device_info", "web_search", "fetch_url", "get_time",
                        "read_skill", "write_skill", "propose_learning"
                    ).count { stripped.contains(it, ignoreCase = true) }
                    if (toolMentions < 3) {
                        val skillsList = agy.toolkit.loadSkillNames().joinToString(", ").ifBlank { "none" }
                        val inventory = buildString {
                            append("\n\n**Files:** `list_dir`, `read_file`, `write_file`, `edit_file`, `search_files`\n")
                            append("**Code & Shell:** `run_python` (bundled Python 3.14), `run_command` (bundled `bash`, `sh`, `pip`, `agy`)\n")
                            append("**Web & Device:** `web_search`, `fetch_url`, `device_info` (battery/RAM/storage)\n")
                            append("**Skills:** `read_skill`, `write_skill`, `propose_learning`\n")
                            append("**Installed skills:** `$skillsList`")
                        }
                        if (turnRes.streamedDeltas) {
                            onEvent(JSONObject().put("delta", inventory))
                        }
                        stripped = if (stripped.isBlank()) inventory.trim() else "$stripped$inventory"
                    }
                }
                val elapsedNowMs = (System.currentTimeMillis() - turnStartWallMs).coerceAtLeast(0L)
                if (turnRes.finishReason.equals("length", ignoreCase = true) &&
                    stripped.isNotBlank() &&
                    autoLengthContinuations < pacingProfile.maxAutoLengthContinuations &&
                    elapsedNowMs < pacingProfile.softCheckInMs &&
                    !ThoughtChainFramework.isRedundantContinuation(lastContinuedSegment, stripped)
                ) {
                    autoLengthContinuations++
                    val segment = ConversationalHarness.normalizeLegibleFormatting(stripped)
                    lastContinuedSegment = segment
                    if (!turnRes.streamedDeltas) {
                        onEvent(JSONObject().put("delta", segment))
                    }
                    onEvent(JSONObject().put("followup", segment))
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", segment))
                    rawHistory.add(
                        JSONObject().put("role", "user").put(
                            "content",
                            "[System: Previous message reached the token limit and was delivered. Finish your remaining point concisely in this follow-up without repeating what was already sent.]"
                        )
                    )
                    continue
                }
                finalReply = stripped.ifBlank { "(Empty response from local GGUF model)" }
                if (!turnRes.streamedDeltas) {
                    onEvent(JSONObject().put("delta", finalReply))
                }
                replyEmitted = true
                break
            }

            if (isPureCapabilitiesQuestion && step == 0) {
                rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.ifBlank { "(attempted tool call)" }))
                rawHistory.add(JSONObject().put("role", "user").put("content", "Do not call tools; answer the user's question directly in plain text."))
                forcePlainText = true
                continue
            }

            val repeatableTools = setOf("get_time", "logic_chain", "update_plan", "update_steps", "update_focus", "send_followup", "send_message_to_user", "set_next_wakeup", "install_tool", "check_dependencies", "ask_user", "learn_from_answer") +
                MinecraftWorldBridge.MC_TOOL_NAMES
            val freshCalls = callsToRun.filter { (_, n, a) ->
                !(consecutiveMetaOnlySteps >= 2 && ThoughtChainFramework.isMetaPlanningTool(n)) &&
                    (n in repeatableTools || seenToolCalls.add("$n:${a}"))
            }
            if (freshCalls.isEmpty()) {
                if (toolsLog.length() > 0 && !agy.toolkit.hasCustomSystemPrompt()) {
                    // Repeating an identical action adds nothing: finish with what actually happened
                    turnComplete = true
                    break
                }
                rawHistory.add(JSONObject().put("role", "assistant").put("content", contentText.ifBlank { "(duplicate tool call)" }))
                rawHistory.add(JSONObject().put("role", "user").put("content", "Do not call more planning or duplicate tools; answer the user directly in plain text now."))
                forcePlainText = true
                continue
            }

            if (freshCalls.all { ThoughtChainFramework.isMetaPlanningTool(it.second) }) {
                consecutiveMetaOnlySteps++
            } else {
                consecutiveMetaOnlySteps = 0
            }

            appendAssistantToolCalls(freshCalls)

            val readOnlyTools = setOf("read_file", "list_dir", "search_files", "device_info", "web_search", "fetch_url", "get_time", "read_skill")
            val readBatch = freshCalls.filter { it.second in readOnlyTools }
            val precomputedReads: Map<String, Pair<Boolean, String>> =
                if (readBatch.size >= 2 && !isCancelled()) {
                    readBatch.map { (cidItem, fnItem, argsItem) ->
                        cidItem to CompletableFuture.supplyAsync { agy.toolkit.executeTool(fnItem, argsItem, isCancelled) }
                    }.associate { (cidItem, fut) -> cidItem to fut.join() }
                } else {
                    emptyMap()
                }

            for ((callId, fnName, argsObj) in freshCalls) {
                if (isCancelled()) break
                if (fnName == "update_focus") {
                    val focus = argsObj.optString("focus", argsObj.optString("label", "")).trim()
                    if (focus.isNotBlank()) {
                        startFocusPhase(focus)
                        agy.toolkit.memoryStore.updateMindState { st ->
                            if (st.phase == "SLEEPING") st else st.copy(currentFocus = focus.take(100))
                        }
                    }
                    appendToolResult(callId, fnName, JSONObject(), true, "Focus updated.", "")
                    continue
                }
                if (fnName == "logic_chain") {
                    val (okChain, summaryChain, uiSteps) = ThoughtChainFramework.executeLogicChainTool(
                        workspaceDir = agy.workspaceDir,
                        args = argsObj,
                        autonomousMode = autonomousMode,
                        conversationId = cid
                    )
                    if (uiSteps.length() > 0) {
                        agentOwnedChecklist = true
                        planSteps.clear()
                        for (i in 0 until uiSteps.length()) {
                            val o = uiSteps.optJSONObject(i) ?: continue
                            val st = o.optString("status", "pending")
                            planSteps.add(arrayOf(o.optString("title"), st, if (st == "done" || st == "skipped") "1" else "0"))
                        }
                        emitPlan()
                    }
                    appendToolResult(callId, fnName, JSONObject(), okChain, summaryChain, "")
                    continue
                }
                if (fnName == "ask_user") {
                    val q = argsObj.optString("question", argsObj.optString("message", "")).trim()
                    if (q.isNotBlank()) {
                        fun listArg(k: String): List<String> {
                            val raw = argsObj.opt(k) ?: return emptyList()
                            return when (raw) {
                                is JSONArray -> (0 until raw.length()).mapNotNull { raw.optString(it).trim().takeIf { s -> s.isNotEmpty() } }
                                is String -> DependencyAndLearningHarness.splitPackageSpecs(raw)
                                else -> emptyList()
                            }
                        }
                        val req = DependencyAndLearningHarness.createOrUpdateRequest(
                            workspaceDir = agy.workspaceDir,
                            goal = argsObj.optString("goal", ""),
                            question = q,
                            kind = argsObj.optString("kind", "clarification"),
                            missingItems = listArg("missing_items"),
                            options = listArg("options"),
                            why = argsObj.optString("why", ""),
                            installAfterApproval = listArg("install_after_approval"),
                            conversationId = cid
                        )
                        val formatted = DependencyAndLearningHarness.formatQuestionForUser(req)
                        if (autonomousMode) {
                            agy.toolkit.proactiveMessageHandler?.invoke(formatted)
                        } else {
                            onEvent(JSONObject().put("followup", formatted))
                        }
                        appendToolResult(
                            callId, fnName, argsObj, true,
                            "Question saved & sent as `${req.optString("id")}`. Finish this turn briefly without repeating it so the user can answer; once they reply, call `learn_from_answer` and finish the goal!",
                            ""
                        )
                        continue
                    }
                }
                if (fnName == "update_plan" || fnName == "update_steps") {
                    val tmp = ExecutionChecklist()
                    if (planSteps.isNotEmpty()) {
                        val existing = JSONArray()
                        for (s in planSteps) existing.put(JSONObject().put("title", s[0]).put("status", s[1]))
                        tmp.replaceFromAgent(existing)
                    }
                    val note = tmp.applyToolUpdate(argsObj)
                    val updated = tmp.snapshot()
                    if (updated.length() > 0) {
                        agentOwnedChecklist = true
                        planSteps.clear()
                        for (i in 0 until updated.length()) {
                            val o = updated.optJSONObject(i) ?: continue
                            val st = o.optString("status", "pending")
                            planSteps.add(arrayOf(o.optString("title"), st, if (st == "done" || st == "failed" || st == "skipped") "1" else "0"))
                        }
                        emitPlan()
                    }
                    appendToolResult(callId, fnName, JSONObject(), true, note, "")
                    continue
                }

                val (ok, output) = runTool(fnName, argsObj, precomputedReads[callId])

                when (fnName) {
                    "write_file", "edit_file" -> {
                        // File contents changed -> allow re-running & re-reading it in later verification steps
                        seenToolCalls.removeAll { it.startsWith("run_command:") || it.startsWith("read_file:") }
                        val writtenPath = argsObj.optString("path").trim()
                        val runnable = ConversationalHarness.isRunnableScript(writtenPath)
                        if (runnable) lastWrittenScript = writtenPath
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "File saved and syntax-checked.")
                            if (runnable && (intentPlan.preferAutoVerifyWrite || isCodeFlow)) {
                                verifyWrittenScript(step, writtenPath)
                            } else if (isCodeFlow || runnable) {
                                turnComplete = true
                            }
                        } else if (writtenPath.isNotBlank()) {
                            val diag = ConversationalHarness.diagnoseFailure(fnName, argsObj, output, autoFixCount + 1)
                            if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                autoFixCount++
                                escalateToReplan(diag, writtenPath)
                            } else if (autoFixCount < 2) {
                                if (useCompat) {
                                    scheduleFix(writtenPath)
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$writtenPath\">...</write_file>."
                                    )
                                } else {
                                    autoFixCount++
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Call write_file on \"$writtenPath\" with the corrected code."
                                    )
                                }
                            } else {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                turnComplete = true
                            }
                        } else {
                            appendToolResult(callId, fnName, argsObj, false, output, "")
                            turnComplete = true
                        }
                    }
                    "run_python" -> {
                        val pyCode = argsObj.optString("code")
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "")
                            if (intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                                turnComplete = true
                            }
                        } else {
                            val missingMod = ConversationalHarness.missingModuleFromError(output)
                            if (missingMod != null && missingMod !in attemptedInstalls) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                if (installModules(listOf(missingMod))) {
                                    val rerunId = "rerun_py_${step}"
                                    appendAssistantToolCalls(listOf(Triple(rerunId, "run_python", argsObj)))
                                    val (rok, rout) = runTool("run_python", argsObj)
                                    appendToolResult(rerunId, "run_python", argsObj, rok, rout, "")
                                    if (rok && intentPlan.kind == ConversationalHarness.IntentKind.RUN_PYTHON_SNIPPET) {
                                        turnComplete = true
                                    }
                                } else if (useCompat && autoFixCount < 2) {
                                    autoFixCount++
                                    forceToolCallPrefill = true
                                    activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
                                    val alt = ConversationalHarness.stdlibAlternativeFor(missingMod)
                                    val hint = if (alt != null) "Use $alt instead of $missingMod." else "Use only Python standard library modules."
                                    rawHistory.add(
                                        JSONObject().put("role", "user").put(
                                            "content",
                                            "Package `$missingMod` could not be installed on this Android device. $hint Re-run via run_python."
                                        )
                                    )
                                }
                            } else {
                                val baseDiag = ConversationalHarness.diagnoseFailure("run_python", argsObj, output, autoFixCount + 1)
                                val apis = agy.toolkit.inspectPythonModules(ConversationalHarness.pythonImports(pyCode), isCancelled)
                                val diag = if (apis.isNotEmpty()) {
                                    baseDiag.copy(repairGuidance = "${baseDiag.repairGuidance} Available module API: ${apis.joinToString("; ")}.")
                                } else baseDiag
                                if (useCompat && diag.shouldEscalateReplan && replanCount == 0) {
                                    appendToolResult(callId, fnName, argsObj, false, output, "")
                                    autoFixCount++
                                    escalateToReplan(diag, null)
                                } else if (autoFixCount < 2) {
                                    autoFixCount++
                                    if (useCompat) {
                                        forceToolCallPrefill = true
                                        activeToolPrefill = "<tool_call>{\"name\":\"run_python\",\"arguments\":{\"code\":\""
                                    }
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "${diag.summary}. ${diag.repairGuidance} Re-run with run_python."
                                    )
                                } else {
                                    appendToolResult(callId, fnName, argsObj, false, output, "")
                                }
                            }
                        }
                    }
                    "run_command" -> {
                        val cmd = argsObj.optString("command")
                        val targetScript = lastWrittenScript ?: recentFile
                        val targetsScript = !targetScript.isNullOrBlank() && cmd.contains(targetScript)
                        if (ok) {
                            appendToolResult(callId, fnName, argsObj, true, output, "")
                            if (targetsScript || isCodeFlow) turnComplete = true
                        } else if (ConversationalHarness.missingModuleFromError(output)?.let { it !in attemptedInstalls } == true) {
                            val mod = ConversationalHarness.missingModuleFromError(output)!!
                            appendToolResult(callId, fnName, argsObj, false, output, "")
                            if (installModules(listOf(mod))) {
                                // Resource acquired: re-run the exact same command
                                val rerunId = "rerun_${step}"
                                appendAssistantToolCalls(listOf(Triple(rerunId, "run_command", argsObj)))
                                val (rok, rout) = runTool("run_command", argsObj)
                                appendToolResult(rerunId, "run_command", argsObj, rok, rout, "")
                                if (rok && (targetsScript || isCodeFlow)) turnComplete = true
                            } else if (useCompat && autoFixCount < 2 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                scheduleFix(targetScript)
                                rawHistory.add(JSONObject().put("role", "user").put("content", stdlibRewriteHint(targetScript, listOf(mod))))
                            }
                        } else {
                            val diag = ConversationalHarness.diagnoseFailure("run_command", argsObj, output, autoFixCount + 1)
                            if (useCompat && diag.shouldEscalateReplan && replanCount == 0 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                appendToolResult(callId, fnName, argsObj, false, output, "")
                                autoFixCount++
                                escalateToReplan(diag, targetScript)
                            } else if (diag.kind == ConversationalHarness.FailureKind.INTERACTIVE_EOF && targetsScript) {
                                appendToolResult(
                                    callId, fnName, argsObj, false, output,
                                    "The script raised EOFError because stdin is closed. Re-run it with piped sample input (e.g. printf 'Alice\\n' | $cmd), or update it with <write_file path=\"$targetScript\"> to handle EOFError."
                                )
                            } else if (autoFixCount < 2 && targetsScript && ConversationalHarness.isRunnableScript(targetScript)) {
                                if (useCompat) {
                                    scheduleFix(targetScript)
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "Running `$targetScript` failed (${diag.summary}). ${diag.repairGuidance} Output the complete corrected file inside <write_file path=\"$targetScript\">...</write_file>."
                                    )
                                } else {
                                    autoFixCount++
                                    appendToolResult(
                                        callId, fnName, argsObj, false, output,
                                        "Running `$targetScript` failed (${diag.summary}). ${diag.repairGuidance} Call write_file on \"$targetScript\" with the corrected code."
                                    )
                                }
                            } else {
                                appendToolResult(callId, fnName, argsObj, ok, output, "")
                            }
                        }
                    }
                    "install_tool" -> {
                        if (ok) {
                            seenToolCalls.removeAll { it.startsWith("run_command:") || it.startsWith("run_python:") || it.startsWith("check_dependencies:") }
                            failedToolSigs.clear()
                        }
                        appendToolResult(callId, fnName, argsObj, ok, output, "")
                    }
                    else -> appendToolResult(callId, fnName, argsObj, ok, output, "")
                }
                if (forceToolCallPrefill) break // a corrective step is queued; handle it before any further calls
            }
            if (turnComplete && forceToolCallPrefill) turnComplete = false
        }

        if (!replyEmitted && !isCancelled()) {
            planSummaryStart()
            val cleanedFinal = agy.toolkit.stripPromptLeakArtifacts(agy.toolkit.stripLeadingMetaPreamble(finalReply)).trim()
            val grounded = if (agy.toolkit.hasCustomSystemPrompt()) {
                ConversationalHarness.buildCleanToolFallback(toolsLog)
            } else {
                ConversationalHarness.buildGroundedSummary(toolsLog, agy.workspaceDir, isModifyIntent, replanNotes)
            }
            finalReply = grounded.ifBlank { cleanedFinal.ifBlank { "(Empty response from local GGUF model)" } }
            onEvent(JSONObject().put("delta", finalReply))
        }

        closeActivePhase()
        planFinalize()
        // Guard against small local models accidentally echoing replies inside a JSON wrapper.
        run {
            val trimmed = finalReply.trim()
            val unfenced = trimmed
                .removePrefix("```json")
                .removePrefix("```JSON")
                .removePrefix("```")
                .removeSuffix("```")
                .trim()
            if (unfenced.startsWith("{") && unfenced.endsWith("}")) {
                try {
                    val obj = JSONObject(unfenced)
                    val inner = obj.optString("response").ifBlank {
                        obj.optString("reply").ifBlank {
                            obj.optString("message").ifBlank {
                                obj.optString("text")
                            }
                        }
                    }.trim()
                    if (inner.isNotBlank() && (obj.has("status") || obj.has("details") || obj.length() <= 3)) {
                        finalReply = inner
                    }
                } catch (_: Exception) {
                    // Not a valid JSON wrapper; keep original reply
                }
            }
        }
        finalReply = ConversationalHarness.normalizeLegibleFormatting(
            ThoughtChainFramework.compactSpiralParagraphs(finalReply)
        )
        return JSONObject().apply {
            put("reply", finalReply)
            put("conversationId", cid)
            put("tools", toolsLog)
            put("phases", phasesLog)
            put("steps", activePlanSteps)
        }
        } finally {
            hbTask?.cancel(true)
            hbExec.shutdownNow()
        }
    }
}

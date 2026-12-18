package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * Dedicated, independent agent handler for Abliteration.ai (`abl:<model>`) models.
 *
 * Uses the shared systemwide [AgenticToolkit] (`agy.toolkit`) for PTY execution, full recursive
 * workspace discovery, `.agents/tools/` & `.agents/man/` extensible tools, and compound
 * multi-step tool chaining without any dependency on `LocalGgufAgent` or local `llama-server`.
 */
class AblAgent(
    private val agy: AgyProcessManager,
    private val gguf: LocalGgufManager
) {
    private val toolkit: AgenticToolkit get() = agy.toolkit
    private val compatModeModels = ConcurrentHashMap<String, Boolean>()
    private val noPenaltyModels = ConcurrentHashMap<String, Boolean>()

    fun runTurn(
        prompt: String,
        modelSpec: String,
        requestedConversationId: String? = null,
        priorMessages: JSONArray? = null,
        isCancelled: () -> Boolean = { false },
        onHeartbeat: (() -> Unit)? = null,
        maxSteps: Int = 0,
        autonomousMode: Boolean = false,
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        val cid = requestedConversationId?.takeIf { it.isNotBlank() }
            ?: ("abl_" + UUID.randomUUID().toString().take(12))
        val ablModelId = modelSpec.removePrefix("abl:").trim().ifBlank { "abliterated-model" }
        val toolsLog = JSONArray()
        var activePlanSteps = JSONArray()

        if (gguf.ablApiKey.isBlank()) {
            val msg = "Abliteration.ai API key is not configured. Open Settings → Host this world → Abliteration.ai API Key to set it."
            onEvent(JSONObject().put("delta", msg))
            return JSONObject().apply {
                put("reply", msg)
                put("conversationId", cid)
                put("tools", toolsLog)
                put("steps", activePlanSteps)
            }
        }

        val hbExec = Executors.newSingleThreadScheduledExecutor()
        var hbTask: ScheduledFuture<*>? = null
        if (onHeartbeat != null) {
            hbTask = hbExec.scheduleAtFixedRate({
                try { if (!isCancelled()) onHeartbeat() } catch (_: Exception) {}
            }, 10, 10, TimeUnit.SECONDS)
        }

        try {
            val planSteps = mutableListOf<Array<String>>()
            var planFinalized = false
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

            fun emitPlan() {
                val arr = JSONArray()
                for (s in planSteps) {
                    arr.put(JSONObject().put("title", s[0]).put("status", s[1]))
                }
                activePlanSteps = arr
                onEvent(JSONObject().put("steps", arr))
            }

            fun planToolStart(fnName: String, argsObj: JSONObject) {
                val title = toolkit.stepTitleFromTool(fnName, argsObj)
                if (planSteps.isEmpty()) {
                    planSteps.add(arrayOf(title, "in_progress", "1"))
                    planSteps.add(arrayOf("Summarize result", "pending", "0"))
                } else {
                    for (s in planSteps) if (s[1] == "in_progress") s[1] = "done"
                    val sumIdx = planSteps.indexOfFirst { it[0].startsWith("Summarize", ignoreCase = true) }
                    if (sumIdx >= 0) planSteps.add(sumIdx, arrayOf(title, "in_progress", "1"))
                    else planSteps.add(arrayOf(title, "in_progress", "1"))
                }
                emitPlan()
            }

            fun planToolDone(ok: Boolean) {
                val cur = planSteps.lastOrNull { it[1] == "in_progress" } ?: return
                cur[1] = if (ok) "done" else "failed"
                emitPlan()
            }

            fun planSummaryStart() {
                if (planSteps.isEmpty()) return
                for (s in planSteps) if (s[1] == "in_progress") s[1] = "done"
                val sum = planSteps.firstOrNull { it[0].startsWith("Summarize", ignoreCase = true) }
                if (sum != null && sum[1] != "done") sum[1] = "in_progress"
                emitPlan()
            }

            fun planFinalize() {
                if (planFinalized || planSteps.isEmpty()) return
                planFinalized = true
                for (s in planSteps) {
                    if (s[1] == "in_progress" || s[1] == "pending") s[1] = "done"
                }
                emitPlan()
            }

            // Build history from prior turns (backward scan so newest paired turns stay intact)
            val rawHistory = ConversationalHarness.buildRecentHistoryWindow(
                priorMessages = priorMessages,
                maxMessages = 10,
                maxPerMessageChars = 1200,
                maxTotalChars = 5000,
                includeToolsMemory = false,
                assistantCleaner = { toolkit.stripPromptLeakArtifacts(it) }
            ).toMutableList()

            val cleanUserText = prompt.substringAfterLast("[User message]\n")
                .replace(Regex("^\\[From [^\\]]+\\]:\\s*"), "")
                .trim()
            val intentPlan = ConversationalHarness.analyze(cleanUserText, priorMessages, agy.workspaceDir)
            val isToolListQuestion = !autonomousMode && intentPlan.kind == ConversationalHarness.IntentKind.TOOL_LIST_QUESTION
            val isRuntimeCapabilityQuestion = !autonomousMode && intentPlan.kind == ConversationalHarness.IntentKind.RUNTIME_CAPABILITY_QUESTION
            val isPureCapabilitiesQuestion = isToolListQuestion || isRuntimeCapabilityQuestion

            if (isToolListQuestion && !toolkit.hasCustomSystemPrompt()) {
                val skillsBrief = toolkit.loadSkillsBrief().ifBlank { "none installed yet" }
                val extBrief = toolkit.extTools.listInstalledToolsBrief()
                val manNames = toolkit.extTools.listManPageNames().joinToString(", ").ifBlank { "none" }
                val pyReady = agy.pythonRuntime.pythonBin.exists()
                val listReply = buildString {
                    append("Here are my on-device tools:\n\n")
                    append("- **Files:** `list_dir` (supports `recursive: true`), `read_file`, `write_file`, `edit_file`, `search_files`\n")
                    append("- **PTY Shell & Code:** ")
                    append(if (pyReady) "`run_python` (Python 3.14), " else "")
                    append("`run_command` (real PTY: `bash`, `sh`, `pip`, `man`, `agy`, `.agents/bin/`)\n")
                    append("- **Extensible Tools & Man Pages:** `read_man`, `install_tool`, `run_tool`\n")
                    append("- **Web & Device:** `web_search`, `fetch_url`, `device_info` (battery, RAM, storage)\n")
                    append("- **Memory & Skills:** `remember_memory`, `recall_memory`, `append_diary`, `read_skill`, `write_skill`, `propose_learning`, `update_steps`, `update_focus`\n")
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

            val continuityCtx = toolkit.memoryStore.buildContinuityContextBlock(
                conversationId = cid,
                priorMessages = priorMessages,
                keptVerbatimCount = rawHistory.size,
                maxChars = 2200
            )
            val matchedSkillCtx = if (!isPureCapabilitiesQuestion) toolkit.matchRelevantSkillContext(cleanUserText) else ""
            val workspaceCtx = if (!isPureCapabilitiesQuestion && (intentPlan.includeWorkspaceListing || intentPlan.includeActiveFileContent)) {
                ConversationalHarness.buildWorkspaceContextBlock(
                    workspaceDir = agy.workspaceDir,
                    activeFile = intentPlan.activeFile,
                    includeListing = intentPlan.includeWorkspaceListing,
                    includeActiveFileContent = intentPlan.includeActiveFileContent
                )
            } else ""

            val cognitiveScaffold = ThoughtChainFramework.buildTurnCognitiveScaffold(
                cleanUserText = cleanUserText,
                priorMessages = priorMessages,
                workspaceDir = agy.workspaceDir,
                autonomousMode = autonomousMode
            )

            val effectiveUserPrompt = buildString {
                if (continuityCtx.isNotBlank()) append(continuityCtx).append("\n")
                if (matchedSkillCtx.isNotBlank()) append(matchedSkillCtx)
                if (workspaceCtx.isNotBlank()) append(workspaceCtx).append("\n")
                append(prompt.take(16000))
                if (intentPlan.taskGuidance.isNotBlank() && !autonomousMode) append("\n\n").append(intentPlan.taskGuidance)
                if (cognitiveScaffold.isNotBlank()) append("\n\n").append(cognitiveScaffold)
            }
            rawHistory.add(JSONObject().put("role", "user").put("content", effectiveUserPrompt))

            var useCompat = compatModeModels[modelSpec] ?: false
            val toolsDef = toolkit.toolDefinitions()
            val seenToolCalls = HashSet<String>()
            val failedCmdCounts = HashMap<String, Int>()
            var finalReply = ""
            var replyEmitted = false

            fun appendAssistantToolCalls(calls: List<Triple<String, String, JSONObject>>) {
                if (useCompat) {
                    val summary = calls.joinToString("\n") { (_, n, a) ->
                        if (n == "write_file") "<write_file path=\"${a.optString("path")}\">\n${a.optString("content").take(2600)}\n</write_file>"
                        else "<tool_call>{\"name\":\"$n\",\"arguments\":$a}</tool_call>"
                    }
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", summary))
                } else {
                    val tcArr = JSONArray()
                    for ((callId, n, a) in calls) {
                        tcArr.put(
                            JSONObject()
                                .put("id", callId)
                                .put("type", "function")
                                .put("function", JSONObject().put("name", n).put("arguments", a.toString()))
                        )
                    }
                    rawHistory.add(JSONObject().put("role", "assistant").put("content", JSONObject.NULL).put("tool_calls", tcArr))
                }
            }

            fun appendToolResult(callId: String, name: String, argsObj: JSONObject, ok: Boolean, out: String) {
                val clipOut = if (out.length > 4000) out.take(4000) + "\n… [truncated]" else out
                rawHistory.add(
                    JSONObject()
                        .put("role", "tool")
                        .put("tool_call_id", callId)
                        .put("name", name)
                        .put("tool_args", argsObj.toString().take(240))
                        .put("tool_ok", ok)
                        .put("content", clipOut)
                )
            }

            fun synthesizeFinalReply(reason: String): String {
                if (isCancelled()) return ""
                planSummaryStart()
                onEvent(JSONObject().put("status", "Summarizing…"))
                onHeartbeat?.invoke()
                return try {
                    val synthHistory = ArrayList(rawHistory)
                    synthHistory.add(
                        JSONObject()
                            .put("role", "user")
                            .put(
                                "content",
                                "Tool execution has finished ($reason). Do not call any more tools. " +
                                    "Write your final reply addressing ONLY the user's latest message based strictly on what actually succeeded or failed in this turn. " +
                                    "Never re-answer earlier turns or output raw shell commands, `[Tools used: ...]` summaries, file-path play-by-plays, exit codes, stack traces, or \"Here's what I did: Ran ...\" logs. " +
                                    "Stay strictly in your configured system prompt persona and summarize the outcome or blocker cleanly."
                            )
                    )
                    val sysPrompt = toolkit.buildSystemPrompt(includeCompatTools = false) + "\n\n" + toolkit.interpretPromptForContext(prompt)
                    val msgs = toolkit.buildNormalizedMessages(sysPrompt, synthHistory, useCompat)
                    val req = JSONObject().apply {
                        put("model", ablModelId)
                        put("messages", msgs)
                        put("temperature", 0.55)
                        put("top_p", 0.95)
                        put("max_tokens", 2048)
                        put("stream", true)
                    }
                    val res = toolkit.callChatCompletionsStream(
                        reqBody = req,
                        endpointUrl = "${gguf.ablBaseUrl}/chat/completions",
                        bearerToken = gguf.ablApiKey,
                        isCancelled = isCancelled,
                        onHeartbeat = onHeartbeat,
                        holdAllProseDeltas = true,
                        stopOnCompleteToolCall = false,
                        bufferAllProse = true,
                        onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                    ) {}
                    if (res.httpCode in 200..299) {
                        toolkit.stripPromptLeakArtifacts(toolkit.stripLeadingMetaPreamble(res.content)).trim()
                    } else {
                        ""
                    }
                } catch (_: Exception) {
                    ""
                }
            }

            var reasoningOnlyRetries = 0
            var autoLengthContinuations = 0
            var stepCounter = 0
            while (!isCancelled() && (maxSteps <= 0 || stepCounter < maxSteps)) {
                val step = stepCounter++
                onEvent(JSONObject().put("status", if (toolsLog.length() == 0) "Thinking…" else "Analyzing…"))
                onHeartbeat?.invoke()

                fun buildReq(compat: Boolean, includePenalties: Boolean = !(noPenaltyModels[modelSpec] ?: false)): JSONObject {
                    val sysPrompt = toolkit.buildSystemPrompt(includeCompatTools = compat) + "\n\n" + toolkit.interpretPromptForContext(prompt)
                    val msgs = toolkit.buildNormalizedMessages(sysPrompt, rawHistory, compat)
                    return JSONObject().apply {
                        put("model", ablModelId)
                        put("messages", msgs)
                        if (!compat && !isPureCapabilitiesQuestion) {
                            put("tools", toolsDef)
                            put("tool_choice", "auto")
                        }
                        put("temperature", if (toolsLog.length() > 0) 0.35 else 0.48)
                        put("top_p", 0.92)
                        if (includePenalties) {
                            put("presence_penalty", 0.35)
                            put("frequency_penalty", 0.30)
                        }
                        put("max_tokens", 4096)
                        if (compat) {
                            put("stop", JSONArray().put("</tool_call>").put("</write_file>").put("</edit_file>"))
                        }
                        put("stream", true)
                    }
                }

                val turnRes = try {
                    var res = toolkit.callChatCompletionsStream(
                        reqBody = buildReq(useCompat),
                        endpointUrl = "${gguf.ablBaseUrl}/chat/completions",
                        bearerToken = gguf.ablApiKey,
                        isCancelled = isCancelled,
                        onHeartbeat = onHeartbeat,
                        holdAllProseDeltas = useCompat && !isPureCapabilitiesQuestion,
                        stopOnCompleteToolCall = useCompat && !isPureCapabilitiesQuestion,
                        bufferAllProse = false,
                        onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                    ) { tok ->
                        onEvent(JSONObject().put("delta", tok))
                    }
                    val penaltyRejection = !(noPenaltyModels[modelSpec] ?: false) &&
                        (res.httpCode == 400 || res.httpCode == 422) &&
                        res.errorText.contains("penalty", ignoreCase = true)
                    if (penaltyRejection) {
                        noPenaltyModels[modelSpec] = true
                        res = toolkit.callChatCompletionsStream(
                            reqBody = buildReq(useCompat, includePenalties = false),
                            endpointUrl = "${gguf.ablBaseUrl}/chat/completions",
                            bearerToken = gguf.ablApiKey,
                            isCancelled = isCancelled,
                            onHeartbeat = onHeartbeat,
                            holdAllProseDeltas = useCompat && !isPureCapabilitiesQuestion,
                            stopOnCompleteToolCall = useCompat && !isPureCapabilitiesQuestion,
                            bufferAllProse = false,
                            onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                        ) { tok ->
                            onEvent(JSONObject().put("delta", tok))
                        }
                    }
                    val toolRejection = !useCompat && (
                        res.httpCode == 400 ||
                        res.httpCode == 422 ||
                        res.errorText.contains("function", ignoreCase = true) ||
                        res.errorText.contains("tool", ignoreCase = true)
                    )
                    if (toolRejection) {
                        NodeLog.add("[abl] Endpoint rejected native tools (HTTP ${res.httpCode}: ${res.errorText.take(120)}); switching $ablModelId to compat mode.")
                        useCompat = true
                        compatModeModels[modelSpec] = true
                        res = toolkit.callChatCompletionsStream(
                            reqBody = buildReq(true),
                            endpointUrl = "${gguf.ablBaseUrl}/chat/completions",
                            bearerToken = gguf.ablApiKey,
                            isCancelled = isCancelled,
                            onHeartbeat = onHeartbeat,
                            holdAllProseDeltas = true,
                            stopOnCompleteToolCall = true,
                            bufferAllProse = false,
                            onEngineStatus = { st -> onEvent(JSONObject().put("status", st)) }
                        ) { tok ->
                            onEvent(JSONObject().put("delta", tok))
                        }
                    }
                    if (res.httpCode !in 200..299) {
                        throw RuntimeException("Abliteration.ai HTTP ${res.httpCode}: ${res.errorText.take(300)}")
                    }
                    res
                } catch (e: Exception) {
                    finalReply = "Abliteration.ai API error: ${e.message}"
                    onEvent(JSONObject().put("delta", finalReply))
                    replyEmitted = true
                    break
                }

                val contentText = turnRes.content
                val nativeCalls = turnRes.toolCalls
                val callsToRun = mutableListOf<Triple<String, String, JSONObject>>()

                if (!isPureCapabilitiesQuestion) {
                    if (nativeCalls.length() > 0) {
                        for (i in 0 until nativeCalls.length()) {
                            val tc = nativeCalls.optJSONObject(i) ?: continue
                            val fn = tc.optJSONObject("function") ?: continue
                            val callId = tc.optString("id").ifBlank { "call_${step}_$i" }
                            val canonical = toolkit.canonicalToolName(fn.optString("name").trim()) ?: continue
                            val argsObj = try { JSONObject(fn.optString("arguments", "{}")) } catch (_: Exception) { JSONObject() }
                            val normArgs = toolkit.normalizeToolArgs(canonical, argsObj)
                            if (!toolkit.isPlaceholderToolCall(canonical, normArgs)) {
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
                            hasInlineAgencyCall
                        ) {
                            toolkit.parseFallbackToolCalls(contentText, allowBareJson = hasInlineAgencyCall).forEachIndexed { idx, (n, a) ->
                                callsToRun.add(Triple("xml_${step}_$idx", n, a))
                            }
                        } else if (contentText.isBlank() && turnRes.reasoning.isNotBlank()) {
                            val hasReasoningAgency = AgenticToolkit.AGENCY_CALL_IN_TEXT_REGEX.containsMatchIn(turnRes.reasoning)
                            toolkit.parseFallbackToolCalls(turnRes.reasoning, allowBareJson = hasReasoningAgency).forEachIndexed { idx, (n, a) ->
                                callsToRun.add(Triple("rsn_${step}_$idx", n, a))
                            }
                        }
                    }
                }

                if (callsToRun.isEmpty()) {
                    val stripped = toolkit.stripPromptLeakArtifacts(toolkit.stripLeadingMetaPreamble(contentText)).trim()
                    if (stripped.isBlank() && turnRes.reasoning.isNotBlank() && reasoningOnlyRetries < 1) {
                        reasoningOnlyRetries++
                        rawHistory.add(
                            JSONObject()
                                .put("role", "user")
                                .put("content", "Your previous turn spent all tokens in reasoning without emitting a tool call or final reply. Immediately call the required tool or provide a concise final response.")
                        )
                        continue
                    }
                    if (turnRes.finishReason.equals("length", ignoreCase = true) && stripped.isNotBlank() && autoLengthContinuations < 8) {
                        autoLengthContinuations++
                        val segment = ConversationalHarness.normalizeLegibleFormatting(stripped)
                        if (!turnRes.streamedDeltas || segment != contentText) {
                            onEvent(JSONObject().put("delta", segment))
                        }
                        onEvent(JSONObject().put("followup", segment))
                        rawHistory.add(JSONObject().put("role", "assistant").put("content", segment))
                        rawHistory.add(
                            JSONObject()
                                .put("role", "user")
                                .put("content", "[System: Your message hit the single-turn token boundary and was delivered cleanly. Immediately continue in this follow-up turn — keep writing from where you left off or call any tools you need, without repeating what was already sent.]")
                        )
                        continue
                    }
                    finalReply = stripped.ifBlank {
                        (if (toolsLog.length() > 0) synthesizeFinalReply("no final response was produced after tool calls") else "")
                            .ifBlank { ConversationalHarness.buildCleanToolFallback(toolsLog) }
                            .ifBlank { "(Empty response from Abliteration.ai)" }
                    }
                    if (!turnRes.streamedDeltas || finalReply != contentText) {
                        onEvent(JSONObject().put("delta", finalReply))
                    }
                    replyEmitted = true
                    break
                }

                val uniqueCalls = mutableListOf<Triple<String, String, JSONObject>>()
                for (c in callsToRun) {
                    val sig = "${c.second}:${c.third}"
                    val isRepeatedFailingExec = c.second in setOf("run_command", "adb_shell", "run_python", "run_tool") &&
                        (failedCmdCounts[sig] ?: 0) >= 3
                    if (isRepeatedFailingExec) continue
                    if (c.second in (setOf("update_plan", "update_steps", "update_focus", "logic_chain", "write_file", "edit_file", "run_command", "adb_shell", "run_python", "run_tool", "install_tool", "send_followup", "send_message_to_user", "spawn_task", "task_status", "set_next_wakeup") + MinecraftWorldBridge.MC_TOOL_NAMES) || sig !in seenToolCalls) {
                        seenToolCalls.add(sig)
                        uniqueCalls.add(c)
                    }
                }
                if (uniqueCalls.isEmpty()) {
                    finalReply = synthesizeFinalReply("duplicate or repeatedly failing tool calls were stopped")
                        .ifBlank { ConversationalHarness.buildCleanToolFallback(toolsLog) }
                        .ifBlank { toolkit.stripPromptLeakArtifacts(contentText).ifBlank { "Completed." } }
                    onEvent(JSONObject().put("delta", finalReply))
                    replyEmitted = true
                    break
                }

                appendAssistantToolCalls(uniqueCalls)

                // Run read-only calls concurrently, mutating/shell calls sequentially
                val readOnlyTools = setOf("read_file", "list_dir", "search_files", "device_info", "web_search", "fetch_url", "read_skill", "read_man")
                val precomputedReads = HashMap<String, Pair<Boolean, String>>()
                val readBatch = uniqueCalls.filter { it.second in readOnlyTools }
                if (readBatch.size >= 2) {
                    val futures = readBatch.map { (callId, fnName, argsObj) ->
                        callId to CompletableFuture.supplyAsync {
                            toolkit.executeTool(fnName, argsObj, isCancelled)
                        }
                    }
                    for ((callId, fut) in futures) {
                        precomputedReads[callId] = try { fut.join() } catch (e: Exception) { false to "Tool error: ${e.message}" }
                    }
                }

                for ((callId, fnName, argsObj) in uniqueCalls) {
                    if (isCancelled()) break
                    if (fnName == "update_focus") {
                        val focus = argsObj.optString("focus", argsObj.optString("label", "")).trim()
                        if (focus.isNotBlank()) {
                            startFocusPhase(focus)
                            toolkit.memoryStore.updateMindState { st ->
                                if (st.phase == "SLEEPING") st else st.copy(currentFocus = focus.take(100))
                            }
                        }
                        appendToolResult(callId, fnName, argsObj, true, "Focus updated.")
                        continue
                    }
                    if (fnName == "logic_chain") {
                        val (okChain, summaryChain, uiSteps) = ThoughtChainFramework.executeLogicChainTool(agy.workspaceDir, argsObj)
                        if (uiSteps.length() > 0) {
                            planSteps.clear()
                            for (i in 0 until uiSteps.length()) {
                                val item = uiSteps.optJSONObject(i) ?: continue
                                val title = item.optString("title", "").trim()
                                val st = item.optString("status", "pending")
                                if (title.isNotBlank()) planSteps.add(arrayOf(title, st, if (st == "done" || st == "skipped") "1" else "0"))
                            }
                            emitPlan()
                        }
                        appendToolResult(callId, fnName, argsObj, okChain, summaryChain)
                        continue
                    }
                    if (fnName == "update_plan") {
                        val arr = argsObj.optJSONArray("steps")
                        if (arr != null && arr.length() > 0) {
                            planSteps.clear()
                            for (i in 0 until minOf(arr.length(), 12)) {
                                val item = arr.optJSONObject(i) ?: continue
                                val title = item.optString("title", item.optString("label", "")).trim()
                                val rawSt = item.optString("status", "pending").trim().lowercase()
                                val st = if (rawSt in setOf("pending", "in_progress", "done", "skipped", "failed")) rawSt else "pending"
                                if (title.isNotBlank()) planSteps.add(arrayOf(title, st, if (st == "done" || st == "failed" || st == "skipped") "1" else "0"))
                            }
                            emitPlan()
                        }
                        appendToolResult(callId, fnName, argsObj, true, "Steps updated (${planSteps.size}).")
                        continue
                    }

                    val label = toolkit.actionLabel(fnName, argsObj)
                    planToolStart(fnName, argsObj)
                    onEvent(JSONObject().put("status", label))
                    val toolT0 = System.currentTimeMillis()
                    val toolEntry = JSONObject()
                        .put("id", callId)
                        .put("name", fnName)
                        .put("label", label)
                        .put("status", "running")
                        .put("args", argsObj)
                    onEvent(JSONObject().put("tool", toolEntry))

                    val (ok, output) = if (fnName == "send_followup") {
                        val fMsg = ConversationalHarness.normalizeLegibleFormatting(
                            argsObj.optString("message", argsObj.optString("text", argsObj.optString("content", ""))).trim()
                        )
                        if (fMsg.isBlank()) {
                            false to "Missing required `message` argument."
                        } else {
                            if (autonomousMode) {
                                toolkit.proactiveMessageHandler?.invoke(fMsg)
                            } else {
                                onEvent(JSONObject().put("followup", fMsg))
                            }
                            true to "Follow-up message delivered; continuing turn."
                        }
                    } else {
                        precomputedReads[callId] ?: toolkit.executeTool(fnName, argsObj, isCancelled)
                    }
                    val toolMs = maxOf(0L, System.currentTimeMillis() - toolT0)
                    planToolDone(ok)

                    val execSig = "$fnName:$argsObj"
                    if (fnName in setOf("run_command", "adb_shell", "run_python", "run_tool")) {
                        if (ok) failedCmdCounts.remove(execSig)
                        else failedCmdCounts[execSig] = (failedCmdCounts[execSig] ?: 0) + 1
                    }

                    val doneEntry = JSONObject()
                        .put("id", callId)
                        .put("name", fnName)
                        .put("label", label)
                        .put("status", if (ok) "done" else "error")
                        .put("args", argsObj)
                        .put("output", output.take(1600))
                        .put("durationMs", toolMs)
                    toolkit.attachToolEditMeta(doneEntry, fnName, argsObj, output)
                    toolsLog.put(doneEntry)
                    onEvent(JSONObject().put("tool", doneEntry))
                    appendToolResult(callId, fnName, argsObj, ok, output)

                    if (fnName == "write_file" || fnName == "edit_file") {
                        seenToolCalls.removeAll { it.startsWith("run_command:") || it.startsWith("read_file:") }
                        failedCmdCounts.clear()
                    }
                }
            }

            if (!replyEmitted && !isCancelled()) {
                finalReply = synthesizeFinalReply("maximum compound tool steps reached")
                    .ifBlank { ConversationalHarness.buildCleanToolFallback(toolsLog) }
                    .ifBlank { "(Reached maximum compound tool steps without final reply)" }
                onEvent(JSONObject().put("delta", finalReply))
            }

            closeActivePhase()
            planFinalize()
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

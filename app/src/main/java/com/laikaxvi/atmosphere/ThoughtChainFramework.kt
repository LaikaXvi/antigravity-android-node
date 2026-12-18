package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Structured executive-function & logic-chain cognitive framework for Atmosphere agents.
 *
 * Prevents circular multi-paragraph rambling and subject fixation by giving the agent:
 *  1. Automatic decomposition of multi-thought user messages into discrete sequential Logic Links (`L1 -> L2 -> ...`)
 *  2. Detection of saturated / stuck motifs from recent assistant turns so resolved subjects are dropped cleanly
 *  3. A persistent `logic_chain` (`think_chain`) scratchpad tool stored at `.agents/thought_chain.json`
 *     so the agent can explicitly decompose thoughts into `Premise -> Inference/Action -> Resolution` chains
 *     and execute its own thought processes step-by-step
 *  4. Deterministic post-generation anti-spiral compaction (`compactSpiralParagraphs`) that prunes redundant
 *     looping paragraphs and repeated sentences while preserving code blocks, lists, and natural persona voice.
 */
object ThoughtChainFramework {

    data class LogicLink(
        val id: String,
        val thought: String,
        val action: String = "",
        val status: String = "pending" // pending | in_progress | done | skipped
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("id", id)
            .put("thought", thought)
            .put("action", action)
            .put("status", status)
    }

    data class ThoughtChainState(
        val goal: String,
        val links: List<LogicLink>,
        val droppedSubjects: List<String> = emptyList(),
        val nextAction: String = "",
        val updatedAtMs: Long = System.currentTimeMillis(),
        val conversationId: String = "",
        val autonomous: Boolean = false
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("goal", goal)
            put("links", JSONArray().apply { links.forEach { put(it.toJson()) } })
            put("droppedSubjects", JSONArray().apply { droppedSubjects.forEach { put(it) } })
            put("nextAction", nextAction)
            put("updatedAtMs", updatedAtMs)
            if (conversationId.isNotBlank()) put("conversationId", conversationId)
            put("autonomous", autonomous)
        }
    }

    enum class TurnEffortTier {
        QUICK_CONVERSATIONAL,
        STANDARD_TASK,
        DEEP_MULTI_STEP,
        AUTONOMOUS_CYCLE
    }

    data class TurnPacingProfile(
        val tier: TurnEffortTier,
        val softCheckInMs: Long,
        val hardWrapUpMs: Long,
        val softStepWarn: Int,
        val maxSteps: Int,
        val maxAutoLengthContinuations: Int
    )

    private val META_PLANNING_TOOLS = setOf("logic_chain", "update_plan", "update_steps", "update_focus")

    fun isMetaPlanningTool(toolName: String): Boolean = toolName in META_PLANNING_TOOLS

    private val STOP_WORDS = setOf(
        "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were", "have", "has",
        "had", "not", "but", "what", "all", "can", "will", "just", "from", "they", "been", "some", "more",
        "when", "who", "how", "out", "about", "into", "than", "them", "then", "now", "only", "its", "it's",
        "also", "very", "much", "like", "know", "think", "really", "there", "their", "here", "where", "would",
        "could", "should", "going", "want", "need", "make", "made", "still", "even", "back", "right", "well",
        "okay", "yeah", "hey", "kid", "let", "lets", "don't", "dont", "i'm", "im", "i've", "ive", "i'll", "ill"
    )

    private val CLAUSE_SPLIT_REGEX = Regex(
        "(?<=[.?!])\\s+(?=[A-Z0-9\"'(])|\\n+|\\b(?:also,|and also|additionally,|on top of that,?|" +
            "another thing(?: is)?|meanwhile,|secondly,|thirdly,|next,|plus,)\\s+",
        RegexOption.IGNORE_CASE
    )

    private val BRACKET_MOTIF_REGEX = Regex("\\[\\[([^\\]]{2,40})\\]\\]")

    private fun chainFile(workspaceDir: File, autonomousMode: Boolean = false): File {
        val dir = File(workspaceDir, ".agents").apply { mkdirs() }
        return File(dir, if (autonomousMode) "thought_chain_autonomous.json" else "thought_chain.json")
    }

    fun loadActiveChain(
        workspaceDir: File,
        autonomousMode: Boolean = false,
        conversationId: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): ThoughtChainState? {
        val f = chainFile(workspaceDir, autonomousMode)
        if (!f.exists()) return null
        return try {
            val obj = JSONObject(f.readText(Charsets.UTF_8))
            val savedAutonomous = obj.optBoolean("autonomous", false)
            // Never allow an autonomous background chain to bleed into a live user chat turn
            if (!autonomousMode && savedAutonomous) {
                return null
            }
            val savedCid = obj.optString("conversationId", "").trim()
            if (!autonomousMode &&
                conversationId.isNotBlank() &&
                savedCid.isNotBlank() &&
                savedCid != conversationId
            ) {
                return null
            }
            val updatedAt = obj.optLong("updatedAtMs", 0L)
            // Expire stale user-chat chains after 10 minutes (autonomous chains after 45 minutes)
            val ttlMs = if (autonomousMode) 45 * 60_000L else 10 * 60_000L
            if (updatedAt > 0L && (nowMs - updatedAt) > ttlMs) {
                return null
            }
            val linksArr = obj.optJSONArray("links") ?: JSONArray()
            val links = mutableListOf<LogicLink>()
            for (i in 0 until linksArr.length()) {
                val item = linksArr.optJSONObject(i) ?: continue
                val thought = item.optString("thought", item.optString("premise", item.optString("title", ""))).trim()
                if (thought.isEmpty()) continue
                links.add(
                    LogicLink(
                        id = item.optString("id", "L${i + 1}").ifBlank { "L${i + 1}" },
                        thought = thought,
                        action = item.optString("action", item.optString("inference", "")).trim(),
                        status = normalizeStatus(item.optString("status", "pending"))
                    )
                )
            }
            val droppedArr = obj.optJSONArray("droppedSubjects") ?: JSONArray()
            val dropped = (0 until droppedArr.length()).mapNotNull { idx ->
                droppedArr.optString(idx, "").trim().takeIf { it.isNotEmpty() }
            }
            ThoughtChainState(
                goal = obj.optString("goal", "").trim(),
                links = links,
                droppedSubjects = dropped,
                nextAction = obj.optString("nextAction", "").trim(),
                updatedAtMs = updatedAt,
                conversationId = savedCid,
                autonomous = savedAutonomous
            )
        } catch (_: Exception) {
            null
        }
    }

    fun saveActiveChain(workspaceDir: File, state: ThoughtChainState, autonomousMode: Boolean = state.autonomous) {
        try {
            chainFile(workspaceDir, autonomousMode).writeText(state.toJson().toString(2), Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    private fun normalizeStatus(raw: String): String = when (raw.trim().lowercase(Locale.US)) {
        "active", "in_progress", "running", "working" -> "in_progress"
        "done", "complete", "completed", "resolved" -> "done"
        "skipped", "dropped" -> "skipped"
        "failed", "error" -> "failed"
        else -> "pending"
    }

    /**
     * Executes the `logic_chain` (`think_chain`) tool: lets the agent structure multi-part thoughts
     * into explicit `Premise -> Action/Inference -> Status` links, drop looping subjects, and drive
     * its own step-by-step execution.
     */
    fun executeLogicChainTool(
        workspaceDir: File,
        args: JSONObject,
        autonomousMode: Boolean = false,
        conversationId: String = ""
    ): Triple<Boolean, String, JSONArray> {
        val clear = args.optBoolean("clear", false)
        if (clear) {
            try { chainFile(workspaceDir, autonomousMode).delete() } catch (_: Exception) {}
            return Triple(true, "Cleared active logic chain.", JSONArray())
        }

        val goal = args.optString("goal", args.optString("objective", "")).trim()
        val chainArr = args.optJSONArray("chain")
            ?: args.optJSONArray("links")
            ?: args.optJSONArray("steps")
        val droppedArr = args.optJSONArray("drop_subjects") ?: args.optJSONArray("dropped_subjects")
        val nextAction = args.optString("next_action", args.optString("next_step", "")).trim()

        val links = mutableListOf<LogicLink>()
        if (chainArr != null) {
            for (i in 0 until minOf(chainArr.length(), 12)) {
                val entry = chainArr.opt(i)
                when (entry) {
                    is JSONObject -> {
                        val thought = entry.optString(
                            "thought",
                            entry.optString("premise", entry.optString("title", entry.optString("step", "")))
                        ).trim()
                        if (thought.isNotEmpty()) {
                            links.add(
                                LogicLink(
                                    id = entry.optString("id", "L${links.size + 1}").ifBlank { "L${links.size + 1}" },
                                    thought = thought,
                                    action = entry.optString("action", entry.optString("inference", "")).trim(),
                                    status = normalizeStatus(entry.optString("status", if (links.isEmpty()) "in_progress" else "pending"))
                                )
                            )
                        }
                    }
                    is String -> {
                        val t = entry.trim()
                        if (t.isNotEmpty()) {
                            links.add(
                                LogicLink(
                                    id = "L${links.size + 1}",
                                    thought = t,
                                    action = "",
                                    status = if (links.isEmpty()) "in_progress" else "pending"
                                )
                            )
                        }
                    }
                }
            }
        }

        // Support advancing a single link ID on an existing saved chain if `chain` wasn't re-passed
        val existing = loadActiveChain(workspaceDir, autonomousMode = autonomousMode, conversationId = conversationId)
        if (links.isEmpty() && existing != null) {
            val completeId = args.optString("complete_id", args.optString("done_id", "")).trim()
            var promotedNext = false
            for (old in existing.links) {
                val nextStatus = when {
                    completeId.isNotEmpty() && old.id.equals(completeId, ignoreCase = true) -> "done"
                    completeId.isNotEmpty() && !promotedNext && old.status == "pending" -> {
                        promotedNext = true
                        "in_progress"
                    }
                    else -> old.status
                }
                links.add(old.copy(status = nextStatus))
            }
        }

        if (links.isEmpty()) {
            return Triple(false, "Provide `chain` (array of `{thought, action, status}` links) to structure your logic chain.", JSONArray())
        }

        // Ensure at least one pending link is marked in_progress unless all links are done
        if (links.none { it.status == "in_progress" } && links.any { it.status == "pending" }) {
            val idx = links.indexOfFirst { it.status == "pending" }
            if (idx >= 0) links[idx] = links[idx].copy(status = "in_progress")
        }

        val dropped = mutableListOf<String>()
        if (droppedArr != null) {
            for (i in 0 until minOf(droppedArr.length(), 8)) {
                val s = droppedArr.optString(i, "").trim()
                if (s.isNotEmpty()) dropped.add(s)
            }
        } else if (existing != null) {
            dropped.addAll(existing.droppedSubjects)
        }

        val state = ThoughtChainState(
            goal = goal.ifBlank { existing?.goal.orEmpty().ifBlank { links.first().thought.take(80) } },
            links = links,
            droppedSubjects = dropped.distinct(),
            nextAction = nextAction,
            updatedAtMs = System.currentTimeMillis(),
            conversationId = conversationId.ifBlank { existing?.conversationId.orEmpty() },
            autonomous = autonomousMode
        )
        saveActiveChain(workspaceDir, state, autonomousMode = autonomousMode)

        val uiSteps = JSONArray()
        for (l in links) {
            val label = if (l.action.isNotBlank()) "${l.thought} → ${l.action}" else l.thought
            uiSteps.put(JSONObject().put("title", label.take(90)).put("status", l.status))
        }

        val activeLink = links.firstOrNull { it.status == "in_progress" }
        val summary = buildString {
            append("Logic chain structured (").append(links.count { it.status == "done" }).append("/").append(links.size).append(" complete)")
            if (state.goal.isNotBlank()) append(" — Goal: ").append(state.goal)
            append("\n")
            for (l in links) {
                val mark = when (l.status) {
                    "done" -> "[x]"
                    "in_progress" -> "[>]"
                    "skipped" -> "[-]"
                    else -> "[ ]"
                }
                append("  ").append(mark).append(" ").append(l.id).append(": ").append(l.thought)
                if (l.action.isNotBlank()) append(" -> ").append(l.action)
                append("\n")
            }
            if (dropped.isNotEmpty()) {
                append("Dropped stale subjects: ").append(dropped.joinToString(", ")).append("\n")
            }
            if (activeLink != null) {
                append("Execute ").append(activeLink.id).append(" now")
                if (nextAction.isNotBlank()) append(" (").append(nextAction).append(")")
                append(", then advance without restating settled links.")
            } else {
                append("All logic links resolved — deliver a concise, grounded synthesis without repeating earlier points.")
            }
        }
        return Triple(true, summary.trim(), uiSteps)
    }

    /**
     * Breaks a multi-thought user message into distinct sequential clauses so the agent addresses
     * each thought cleanly in order instead of spiraling on one topic.
     */
    fun decomposeUserThoughts(userText: String): List<String> {
        val clean = userText.trim()
        if (clean.length < 36) return if (clean.isEmpty()) emptyList() else listOf(clean)

        // Strip fenced code blocks before clause splitting so code lines aren't treated as separate prose thoughts
        val withoutCode = clean.replace(Regex("```[\\s\\S]*?```"), " [code block] ")
        val rawClauses = CLAUSE_SPLIT_REGEX.split(withoutCode)
            .map { it.replace(Regex("\\s+"), " ").trim() }
            .filter { it.length >= 6 }

        if (rawClauses.size <= 1) return listOf(clean)

        // Merge tiny fragments (< 22 chars that aren't questions) into their neighbor so we only isolate real distinct thoughts
        val merged = mutableListOf<String>()
        for (c in rawClauses) {
            val isQuestion = c.endsWith("?")
            val hasDistinctTopicShift = Regex(
                "^(?:also|and|plus|another|second|third|next|meanwhile|by the way|btw|what about|how about|can you|could you|why|when|where)\\b",
                RegexOption.IGNORE_CASE
            ).containsMatchIn(c)
            if (merged.isEmpty() || isQuestion || hasDistinctTopicShift || (c.length >= 28 && contentWords(c).size >= 4)) {
                // Only create a new link if its content words aren't mostly identical to the immediately preceding link
                val prevWords = merged.lastOrNull()?.let { contentWords(it) }.orEmpty()
                val curWords = contentWords(c)
                val overlap = jaccard(prevWords, curWords)
                if (merged.isNotEmpty() && overlap >= 0.55 && !isQuestion) {
                    merged[merged.lastIndex] = merged.last() + " " + c
                } else {
                    merged.add(c)
                }
            } else {
                merged[merged.lastIndex] = merged.last() + " " + c
            }
        }
        return merged.take(6)
    }

    /**
     * Detects phrases, bracketed motifs, or topic clusters repeated across 2+ recent assistant turns
     * that are NOT present in the user's current message — preventing subject fixation!
     */
    fun detectSaturatedMotifs(userText: String, priorMessages: JSONArray?): List<String> {
        if (priorMessages == null || priorMessages.length() == 0) return emptyList()
        val userLower = userText.lowercase(Locale.US)
        val userWords = contentWords(userText)

        val assistantTexts = mutableListOf<String>()
        for (i in (priorMessages.length() - 1) downTo 0) {
            val m = priorMessages.optJSONObject(i) ?: continue
            if (m.optString("role") == "assistant") {
                val c = m.optString("content", "").trim()
                if (c.isNotEmpty()) assistantTexts.add(c)
                if (assistantTexts.size >= 5) break
            }
        }
        if (assistantTexts.isEmpty()) return emptyList()

        val saturated = mutableListOf<String>()

        // 1. Over-repeated [[Bracketed Motifs]] across recent turns
        val bracketCounts = HashMap<String, Int>()
        for (txt in assistantTexts) {
            val seenInTurn = HashSet<String>()
            for (m in BRACKET_MOTIF_REGEX.findAll(txt)) {
                val phrase = m.groupValues[1].trim()
                val key = phrase.lowercase(Locale.US)
                if (key.length >= 3 && !userLower.contains(key)) {
                    // Count total hits within a single long rambling turn OR across multiple turns
                    bracketCounts[phrase] = (bracketCounts[phrase] ?: 0) + (if (seenInTurn.add(key)) 2 else 1)
                }
            }
        }
        bracketCounts.entries
            .filter { it.value >= 4 }
            .sortedByDescending { it.value }
            .take(4)
            .forEach { saturated.add("[[${it.key}]]") }

        // 2. Repeated 3-word content n-grams across >= 2 assistant turns that the user is NOT asking about
        if (assistantTexts.size >= 2) {
            val ngramTurnCounts = HashMap<String, Int>()
            for (txt in assistantTexts) {
                val words = Regex("[a-zA-Z0-9']{3,}").findAll(txt.lowercase(Locale.US))
                    .map { it.value }
                    .filter { it !in STOP_WORDS }
                    .toList()
                val seenNgrams = HashSet<String>()
                for (i in 0..(words.size - 3)) {
                    val ng = "${words[i]} ${words[i + 1]} ${words[i + 2]}"
                    if (seenNgrams.add(ng)) {
                        ngramTurnCounts[ng] = (ngramTurnCounts[ng] ?: 0) + 1
                    }
                }
            }
            ngramTurnCounts.entries
                .filter { (ng, cnt) ->
                    cnt >= 2 && ng.split(' ').none { it in userWords }
                }
                .sortedByDescending { it.value }
                .take(3)
                .forEach { saturated.add("\"${it.key}\"") }
        }

        return saturated.distinct().take(5)
    }

    /**
     * Core system-prompt executive reasoning framework injected into all agent turns.
     */
    fun buildSystemCognitiveProtocol(): String = buildString {
        append("\n[Cognitive Logic-Chain, Proportional Effort & Anti-Spiral Framework]\n")
        append("1. **Proportional Effort (Never Over-Grind Simple Prompts):** Scale your effort to the prompt. For a single-sentence question, casual remark, or quick lookup, answer directly (0–2 fast tool calls, zero `logic_chain` or `update_steps` overhead). Reserve `logic_chain(goal, chain=[...])` strictly for genuinely multi-thought messages or complex multi-step builds.\n")
        append("2. **Time Awareness & Live Pacing:** Ground yourself in `[Temporal Sense]` (current clock, elapsed time since last exchange) and monitor `[Turn elapsed: ...]` on tool results. Never grind silently for minutes on a live chat prompt — if work passes ~60 seconds, wrap up with a clear check-in or hand off heavy execution via `spawn_task(title, command)`.\n")
        append("3. **Execute Instead of Ruminating:** When a step requires checking state or running an action, execute the tool directly rather than writing speculative paragraphs—and never loop on planning tools without taking concrete action.\n")
        append("4. **One Pass Per Point (Zero Spiraling):** Resolve each point **once**, then advance or conclude cleanly (typically 1–3 focused paragraphs unless delivering multi-part technical content or code). Never restate settled points or rehash stale motifs from earlier turns.")
    }

    /**
     * Returns true only when an existing unfinished user-chat logic chain is genuinely connected
     * to the user's new prompt (either via explicit continuation cues or shared topic words),
     * preventing old unfinished goals from hijacking brand-new single-sentence prompts.
     */
    fun isChainRelevantToPrompt(chain: ThoughtChainState, cleanUserText: String): Boolean {
        val text = cleanUserText.trim()
        if (text.isEmpty()) return false
        val continuationCue = Regex(
            "\\b(continue|keep\\s+going|go\\s+on|next\\s+step|finish\\s+(?:it|that|up)|resume|carry\\s+on|what(?:'s|\\s+is)\\s+next|where\\s+were\\s+we)\\b",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(text) || ConversationalHarness.hasConversationalBackReference(text)
        if (continuationCue) return true

        val userWords = contentWords(text)
        if (userWords.isEmpty()) return false
        val chainCorpus = buildString {
            append(chain.goal).append(' ')
            chain.links.filter { it.status != "done" && it.status != "skipped" }.forEach {
                append(it.thought).append(' ').append(it.action).append(' ')
            }
        }
        val chainWords = contentWords(chainCorpus)
        if (chainWords.isEmpty()) return false
        val shared = userWords.count { it in chainWords }
        return shared >= 2 || (userWords.size <= 4 && shared >= 1)
    }

    /**
     * Computes a proportional time and step budget for the current turn so single-sentence prompts
     * stay snappy and never hang for 8 minutes, while multi-part/deep tasks get room + a ~60-75s check-in.
     */
    fun classifyTurnPacing(
        cleanUserText: String,
        intentPlan: ConversationalHarness.IntentPlan,
        autonomousMode: Boolean,
        requestedMaxSteps: Int = 0
    ): TurnPacingProfile {
        fun applyExplicitCap(base: TurnPacingProfile): TurnPacingProfile =
            if (requestedMaxSteps > 0) base.copy(maxSteps = minOf(base.maxSteps, requestedMaxSteps)) else base

        if (autonomousMode) {
            return applyExplicitCap(
                TurnPacingProfile(
                    tier = TurnEffortTier.AUTONOMOUS_CYCLE,
                    softCheckInMs = 75_000L,
                    hardWrapUpMs = 120_000L,
                    softStepWarn = 8,
                    maxSteps = 14,
                    maxAutoLengthContinuations = 1
                )
            )
        }

        val clauses = decomposeUserThoughts(cleanUserText)
        val wordCount = cleanUserText.trim().split(Regex("\\s+")).count { it.isNotBlank() }
        val solveDepth = ConversationalHarness.classifySolveDepth(intentPlan, cleanUserText, hasDirectAction = false)

        val profile = when {
            solveDepth == ConversationalHarness.SolveDepth.DEEP_SYSTEMATIC || clauses.size >= 3 || wordCount >= 40 -> {
                TurnPacingProfile(
                    tier = TurnEffortTier.DEEP_MULTI_STEP,
                    softCheckInMs = 75_000L,
                    hardWrapUpMs = 150_000L,
                    softStepWarn = 12,
                    maxSteps = 22,
                    maxAutoLengthContinuations = 3
                )
            }
            !intentPlan.needsTools && clauses.size <= 1 && wordCount <= 26 -> {
                TurnPacingProfile(
                    tier = TurnEffortTier.QUICK_CONVERSATIONAL,
                    softCheckInMs = 35_000L,
                    hardWrapUpMs = 65_000L,
                    softStepWarn = 3,
                    maxSteps = 5,
                    maxAutoLengthContinuations = 1
                )
            }
            clauses.size <= 1 && wordCount <= 20 &&
                intentPlan.kind !in setOf(
                    ConversationalHarness.IntentKind.CREATE_OR_BUILD_CODE,
                    ConversationalHarness.IntentKind.MODIFY_ACTIVE_CODE
                ) -> {
                TurnPacingProfile(
                    tier = TurnEffortTier.QUICK_CONVERSATIONAL,
                    softCheckInMs = 45_000L,
                    hardWrapUpMs = 85_000L,
                    softStepWarn = 4,
                    maxSteps = 7,
                    maxAutoLengthContinuations = 1
                )
            }
            else -> {
                TurnPacingProfile(
                    tier = TurnEffortTier.STANDARD_TASK,
                    softCheckInMs = 60_000L,
                    hardWrapUpMs = 110_000L,
                    softStepWarn = 8,
                    maxSteps = 14,
                    maxAutoLengthContinuations = 2
                )
            }
        }
        return applyExplicitCap(profile)
    }

    /**
     * Produces a mid-turn pacing check-in message once elapsed time or step count passes the soft
     * threshold, prompting the companion to answer/check in with the user or hand heavy work to `spawn_task`.
     */
    fun buildMidTurnPacingNudge(
        profile: TurnPacingProfile,
        elapsedMs: Long,
        stepIndex: Int,
        autonomousMode: Boolean
    ): String {
        val elapsedSec = (elapsedMs / 1000L).coerceAtLeast(1L)
        val overSoftTime = elapsedMs >= profile.softCheckInMs
        val overSoftSteps = (stepIndex + 1) >= profile.softStepWarn
        if (!overSoftTime && !overSoftSteps) return ""
        return if (autonomousMode) {
            "[Cycle Pacing — ${elapsedSec}s elapsed, step ${stepIndex + 1}/${profile.maxSteps}]: Wrap up this autonomous cycle cleanly now; your continuous reactive loop will automatically continue in 4s (or call `set_next_wakeup(seconds=0, reason=\"...\")`) so you stay responsive."
        } else {
            "[Time Check-In — ${elapsedSec}s elapsed, step ${stepIndex + 1}/${profile.maxSteps}]: You have been working on this live prompt for ${AgentMemoryStore.MindState.formatHumanDuration(elapsedMs)} while the user waits. Wrap up and reply directly now with what you've found or completed; if heavy multi-minute work remains, launch it asynchronously via `spawn_task(title, command)` (or schedule follow-up via `set_next_wakeup`) and check in with the user right away."
        }
    }

    /**
     * Detects when an auto-continued `finish_reason == "length"` segment is merely repeating the
     * preceding segment in a loop rather than advancing new content.
     */
    fun isRedundantContinuation(previousSegment: String, nextSegment: String): Boolean {
        val a = previousSegment.trim()
        val b = nextSegment.trim()
        if (a.length < 80 || b.length < 80) return a.equals(b, ignoreCase = true)
        val wordsA = contentWords(a)
        val wordsB = contentWords(b)
        if (wordsA.size >= 6 && wordsB.size >= 6 && jaccard(wordsA, wordsB) >= 0.56) return true
        val triA = charTrigrams(a)
        val triB = charTrigrams(b)
        return triA.isNotEmpty() && triB.isNotEmpty() && jaccard(triA, triB) >= 0.58
    }

    /**
     * Builds a lightweight per-turn logic scaffold when the user's message contains multiple distinct
     * thoughts, when an active relevant thought chain is in progress, or when prior turns show
     * repeated/stuck motifs.
     */
    fun buildTurnCognitiveScaffold(
        cleanUserText: String,
        priorMessages: JSONArray?,
        workspaceDir: File,
        autonomousMode: Boolean = false,
        conversationId: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): String {
        val clauses = if (!autonomousMode) decomposeUserThoughts(cleanUserText) else emptyList()
        val saturated = if (!autonomousMode) detectSaturatedMotifs(cleanUserText, priorMessages) else emptyList()
        val activeChain = loadActiveChain(
            workspaceDir = workspaceDir,
            autonomousMode = autonomousMode,
            conversationId = conversationId,
            nowMs = nowMs
        )?.takeIf { st ->
            st.links.any { it.status == "in_progress" || it.status == "pending" } &&
                (autonomousMode || isChainRelevantToPrompt(st, cleanUserText))
        }

        if (clauses.size <= 1 && saturated.isEmpty() && activeChain == null) {
            return ""
        }

        return buildString {
            append("\n[Turn Logic-Chain Scaffold]\n")
            if (clauses.size >= 2) {
                append("Decomposed user message into ").append(clauses.size).append(" sequential thought links — address each once in order, execute any needed actions, and move forward without circling back:\n")
                clauses.forEachIndexed { idx, clause ->
                    append("  L").append(idx + 1).append(": ").append(clause.take(180)).append("\n")
                }
            }
            if (activeChain != null) {
                val pending = activeChain.links.filter { it.status != "done" && it.status != "skipped" }
                if (pending.isNotEmpty()) {
                    append("Active saved logic chain (").append(activeChain.goal).append("): ")
                    append(pending.joinToString(" -> ") { "${it.id}: ${it.thought.take(70)}" }).append("\n")
                }
            }
            if (saturated.isNotEmpty()) {
                append("Subject-pivot guard — do NOT rehash or repeat these already-used motifs/topics from earlier turns: ")
                append(saturated.joinToString(", ")).append(".\n")
            }
            append("Conclude cleanly as soon as the final link is resolved (no repetitive recap paragraphs).")
        }.trimEnd()
    }

    /**
     * Deterministic anti-spiral post-processor:
     * - Leaves fenced code blocks (` ``` `), markdown lists/tables, and short replies completely untouched
     * - Removes verbatim or near-duplicate looping prose paragraphs (high content-word + trigram similarity)
     * - Collapses consecutive duplicate sentences inside a paragraph
     * - Caps runaway circular monologues (> 5 pure-prose paragraphs with overlapping vocabulary).
     */
    fun compactSpiralParagraphs(rawText: String, maxProseParagraphs: Int = 5): String {
        val trimmed = rawText.trim()
        if (trimmed.isEmpty() || trimmed.length < 220) return rawText

        // Split while preserving fenced code blocks intact as single atomic blocks
        val blocks = splitPreservingCodeFences(trimmed)
        if (blocks.size <= 1) {
            return dedupeSentencesInParagraph(trimmed)
        }

        val kept = mutableListOf<String>()
        val seenProseWordSets = mutableListOf<Set<String>>()
        val seenProseTrigrams = mutableListOf<Set<String>>()
        var pureProseCount = 0

        for (rawBlock in blocks) {
            val block = rawBlock.trim()
            if (block.isEmpty()) continue

            val isStructured = block.startsWith("```") ||
                block.startsWith("- ") ||
                block.startsWith("* ") ||
                block.startsWith("|") ||
                block.startsWith("#") ||
                block.startsWith(">") ||
                Regex("^\\d+\\.\\s").containsMatchIn(block)

            if (isStructured) {
                kept.add(block)
                continue
            }

            val cleanedPara = dedupeSentencesInParagraph(block)
            if (cleanedPara.isBlank()) continue

            val words = contentWords(cleanedPara)
            val trigrams = charTrigrams(cleanedPara)

            // Check if this prose paragraph is just restating an earlier paragraph in the same message
            var isSpiralDuplicate = false
            if (words.size >= 4) {
                for (i in seenProseWordSets.indices) {
                    val wordSim = jaccard(words, seenProseWordSets[i])
                    val triSim = jaccard(trigrams, seenProseTrigrams[i])
                    // Stricter threshold once we're already past 3 prose paragraphs
                    val wordThresh = if (pureProseCount >= 3) 0.40 else 0.50
                    val triThresh = if (pureProseCount >= 3) 0.44 else 0.54
                    if (wordSim >= wordThresh || triSim >= triThresh) {
                        isSpiralDuplicate = true
                        break
                    }
                }
            } else if (kept.any { it.equals(cleanedPara, ignoreCase = true) }) {
                isSpiralDuplicate = true
            }

            if (isSpiralDuplicate) continue

            // Hard cap runaway unstructured prose monologues when trailing paragraphs add little new vocabulary
            if (pureProseCount >= maxProseParagraphs) {
                val allPriorWords = seenProseWordSets.flatten().toSet()
                val novelRatio = if (words.isEmpty()) 0.0 else words.count { it !in allPriorWords }.toDouble() / words.size.toDouble()
                // Only keep a 6th+ paragraph if >= 55% of its content words are genuinely brand-new concepts
                if (novelRatio < 0.55) continue
            }

            kept.add(cleanedPara)
            if (words.isNotEmpty()) {
                seenProseWordSets.add(words)
                seenProseTrigrams.add(trigrams)
            }
            pureProseCount++
        }

        return if (kept.isEmpty()) trimmed else kept.joinToString("\n\n")
    }

    private fun dedupeSentencesInParagraph(paragraph: String): String {
        if (paragraph.startsWith("```") || paragraph.contains("\n- ") || paragraph.length < 90) {
            return paragraph
        }
        val parts = Regex("(?<=[.?!])\\s+").split(paragraph)
        if (parts.size <= 1) return paragraph
        val kept = mutableListOf<String>()
        val seenNorm = HashSet<String>()
        val seenWords = mutableListOf<Set<String>>()
        for (p in parts) {
            val s = p.trim()
            if (s.isEmpty()) continue
            val norm = s.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "")
            if (norm.length >= 12 && !seenNorm.add(norm)) continue
            val w = contentWords(s)
            if (w.size >= 5 && seenWords.any { jaccard(w, it) >= 0.68 }) continue
            kept.add(s)
            if (w.size >= 5) seenWords.add(w)
        }
        return kept.joinToString(" ")
    }

    private fun splitPreservingCodeFences(text: String): List<String> {
        val result = mutableListOf<String>()
        val fenceRegex = Regex("```[\\s\\S]*?(?:```|$)")
        var cursor = 0
        for (m in fenceRegex.findAll(text)) {
            if (m.range.first > cursor) {
                val before = text.substring(cursor, m.range.first)
                before.split(Regex("\\n\\s*\\n+")).map { it.trim() }.filter { it.isNotEmpty() }.forEach { result.add(it) }
            }
            result.add(m.value.trim())
            cursor = m.range.last + 1
        }
        if (cursor < text.length) {
            text.substring(cursor).split(Regex("\\n\\s*\\n+")).map { it.trim() }.filter { it.isNotEmpty() }.forEach { result.add(it) }
        }
        return result
    }

    internal fun contentWords(text: String): Set<String> {
        return Regex("[a-zA-Z0-9']{3,}").findAll(text.lowercase(Locale.US))
            .map { it.value }
            .filter { it !in STOP_WORDS }
            .toSet()
    }

    private fun charTrigrams(text: String): Set<String> {
        val clean = text.lowercase(Locale.US).replace(Regex("[^a-z0-9 ]+"), " ").replace(Regex("\\s+"), " ").trim()
        if (clean.length < 6) return if (clean.isEmpty()) emptySet() else setOf(clean)
        val out = HashSet<String>(clean.length)
        for (i in 0..(clean.length - 3)) {
            out.add(clean.substring(i, i + 3))
        }
        return out
    }

    private fun <T> jaccard(a: Set<T>, b: Set<T>): Double {
        if (a.isEmpty() || b.isEmpty()) return 0.0
        var inter = 0
        val smaller = if (a.size <= b.size) a else b
        val larger = if (a.size <= b.size) b else a
        for (x in smaller) {
            if (x in larger) inter++
        }
        val union = a.size + b.size - inter
        return if (union <= 0) 0.0 else inter.toDouble() / union.toDouble()
    }
}

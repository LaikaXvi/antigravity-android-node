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
        val updatedAtMs: Long = System.currentTimeMillis()
    ) {
        fun toJson(): JSONObject = JSONObject().apply {
            put("goal", goal)
            put("links", JSONArray().apply { links.forEach { put(it.toJson()) } })
            put("droppedSubjects", JSONArray().apply { droppedSubjects.forEach { put(it) } })
            put("nextAction", nextAction)
            put("updatedAtMs", updatedAtMs)
        }
    }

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

    private fun chainFile(workspaceDir: File): File {
        val dir = File(workspaceDir, ".agents").apply { mkdirs() }
        return File(dir, "thought_chain.json")
    }

    fun loadActiveChain(workspaceDir: File): ThoughtChainState? {
        val f = chainFile(workspaceDir)
        if (!f.exists()) return null
        return try {
            val obj = JSONObject(f.readText(Charsets.UTF_8))
            val updatedAt = obj.optLong("updatedAtMs", 0L)
            // Expire stale chains older than 45 minutes if all links were left idle
            if (updatedAt > 0L && (System.currentTimeMillis() - updatedAt) > 45 * 60_000L) {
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
                updatedAtMs = updatedAt
            )
        } catch (_: Exception) {
            null
        }
    }

    fun saveActiveChain(workspaceDir: File, state: ThoughtChainState) {
        try {
            chainFile(workspaceDir).writeText(state.toJson().toString(2), Charsets.UTF_8)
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
        args: JSONObject
    ): Triple<Boolean, String, JSONArray> {
        val clear = args.optBoolean("clear", false)
        if (clear) {
            try { chainFile(workspaceDir).delete() } catch (_: Exception) {}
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
        val existing = loadActiveChain(workspaceDir)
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
            updatedAtMs = System.currentTimeMillis()
        )
        saveActiveChain(workspaceDir, state)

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
        append("\n[Cognitive Logic-Chain & Anti-Spiral Framework]\n")
        append("1. **Decompose Multi-Thought Inputs into Logic Chains:** When a message or situation contains multiple thoughts, questions, or goals, break them into an ordered sequence (`Premise/Observation -> Reasoning or Tool Action -> Concrete Conclusion`). For multi-part reasoning or multi-step goals, call `logic_chain(goal, chain=[...], drop_subjects=[...])` to map and execute your thought chain step-by-step.\n")
        append("2. **Execute Instead of Ruminating:** When a thought link implies checking something, testing an idea, inspecting state, or taking an action, execute the tool directly rather than writing paragraphs speculating about doing it.\n")
        append("3. **One Pass Per Point (Zero Spiraling):** Resolve each link in your logic chain **once**, then immediately advance to the next link. Never restate the same point in multiple variations, never loop back to subjects already settled earlier in your reply or in previous turns, and let go of old topics as soon as the conversation moves on.\n")
        append("4. **Focused, Proportional Replies:** Keep conversational responses tight, grounded, and easy to follow (typically 1–3 focused paragraphs; only go longer when delivering concrete multi-part technical content or code). Never pad replies into 6–8 paragraphs of repetitive riffing.")
    }

    /**
     * Builds a lightweight per-turn logic scaffold when the user's message contains multiple distinct
     * thoughts, when an active `.agents/thought_chain.json` is in progress, or when prior turns show
     * repeated/stuck motifs.
     */
    fun buildTurnCognitiveScaffold(
        cleanUserText: String,
        priorMessages: JSONArray?,
        workspaceDir: File,
        autonomousMode: Boolean = false
    ): String {
        val clauses = if (!autonomousMode) decomposeUserThoughts(cleanUserText) else emptyList()
        val saturated = if (!autonomousMode) detectSaturatedMotifs(cleanUserText, priorMessages) else emptyList()
        val activeChain = loadActiveChain(workspaceDir)
            ?.takeIf { st -> st.links.any { it.status == "in_progress" || it.status == "pending" } }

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
                    val wordThresh = if (pureProseCount >= 3) 0.40 else 0.54
                    val triThresh = if (pureProseCount >= 3) 0.46 else 0.60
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

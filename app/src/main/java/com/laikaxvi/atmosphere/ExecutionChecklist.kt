package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject

/**
 * Dynamic execution checklist shared by ABL and local GGUF agents.
 *
 * Supports:
 * - Explicit full checklist replacement (`update_steps(steps=[...])`)
 * - Mid-task dynamic next-step bracketing (`update_steps(add_steps=[...])`) when new subtasks
 *   emerge during complex execution, preserving already-completed steps
 * - Advancing the active step (`complete_current=true`)
 * - Inline bracket notation (`[NEXT_STEPS]...[/NEXT_STEPS]` / `[CHECKLIST]...[/CHECKLIST]`)
 * - Automatic completion of the execution checklist as soon as the agent finishes (unless cancelled)
 */
class ExecutionChecklist(
    private val maxSteps: Int = 12,
    private val onEmit: (JSONArray) -> Unit = {}
) {
    data class Step(
        var title: String,
        var status: String, // "pending" | "in_progress" | "done" | "skipped" | "failed"
        var executed: Boolean = false,
        var agentAuthored: Boolean = false
    )

    private val steps = mutableListOf<Step>()
    var agentOwned: Boolean = false
        private set
    private var finalized: Boolean = false

    fun isEmpty(): Boolean = steps.isEmpty()
    fun size(): Int = steps.size

    fun snapshot(): JSONArray {
        val arr = JSONArray()
        for (s in steps) {
            arr.put(JSONObject().put("title", s.title).put("status", s.status))
        }
        return arr
    }

    private fun emit() {
        onEmit(snapshot())
    }

    private fun isSummaryTitle(title: String): Boolean {
        val low = title.trim().lowercase()
        return low.startsWith("summarize") || low.startsWith("final answer") || low.startsWith("report result")
    }

    private fun normalizeStatus(raw: String?): String {
        val low = raw?.trim()?.lowercase().orEmpty()
        return if (low in VALID_STATUSES) low else "pending"
    }

    private fun parseStepItems(rawArr: JSONArray?): List<Pair<String, String?>> {
        if (rawArr == null || rawArr.length() == 0) return emptyList()
        val out = mutableListOf<Pair<String, String?>>()
        for (i in 0 until rawArr.length()) {
            val item = rawArr.opt(i) ?: continue
            when (item) {
                is JSONObject -> {
                    val title = item.optString("title", item.optString("label", item.optString("step", ""))).trim()
                    val st = item.optString("status", "").trim().takeIf { it.isNotEmpty() }
                    if (title.isNotBlank()) out.add(title to st)
                }
                is String -> {
                    val title = item.trim().removePrefix("- ").removePrefix("* ").trim()
                    if (title.isNotBlank()) out.add(title to null)
                }
            }
        }
        return out
    }

    /** Seeds initial heuristic steps before any tool runs (not agent-owned). */
    fun seedHeuristic(initial: List<Pair<String, String>>) {
        if (initial.isEmpty()) return
        steps.clear()
        agentOwned = false
        finalized = false
        for ((title, st) in initial.take(maxSteps)) {
            val clean = title.trim()
            if (clean.isNotBlank()) {
                steps.add(Step(clean, normalizeStatus(st), executed = false, agentAuthored = false))
            }
        }
        if (steps.isNotEmpty()) emit()
    }

    /** Replaces checklist from a `logic_chain` UI steps array. */
    fun replaceFromAgent(uiSteps: JSONArray) {
        val parsed = parseStepItems(uiSteps)
        if (parsed.isEmpty()) return
        steps.clear()
        agentOwned = true
        finalized = false
        for ((idx, pair) in parsed.take(maxSteps).withIndex()) {
            val st = pair.second?.let { normalizeStatus(it) } ?: if (idx == 0) "in_progress" else "pending"
            steps.add(
                Step(
                    title = pair.first,
                    status = st,
                    executed = st in TERMINAL_OR_ACTIVE,
                    agentAuthored = true
                )
            )
        }
        emit()
    }

    /**
     * Applies an `update_steps` / `update_plan` call.
     * Supports:
     * - `steps`: replace full checklist
     * - `add_steps` / `next_steps` / `append_steps`: dynamically bracket newly discovered next steps
     * - `complete_current`: mark current `in_progress` step done and promote next `pending` step
     */
    fun applyToolUpdate(argsObj: JSONObject): String {
        val mode = argsObj.optString("mode", "").trim().lowercase()
        val completeCurrent = argsObj.optBoolean("complete_current", false)
        val replaceItems = parseStepItems(argsObj.optJSONArray("steps"))
        val addItems = parseStepItems(
            argsObj.optJSONArray("add_steps")
                ?: argsObj.optJSONArray("next_steps")
                ?: argsObj.optJSONArray("append_steps")
        )

        finalized = false
        var addedCount = 0

        if (replaceItems.isNotEmpty() && mode != "append") {
            steps.clear()
            agentOwned = true
            for ((idx, pair) in replaceItems.take(maxSteps).withIndex()) {
                val st = pair.second?.let { normalizeStatus(it) } ?: if (idx == 0) "in_progress" else "pending"
                steps.add(
                    Step(
                        title = pair.first,
                        status = st,
                        executed = st in TERMINAL_OR_ACTIVE,
                        agentAuthored = true
                    )
                )
            }
        }

        val toAppend = when {
            addItems.isNotEmpty() -> addItems
            mode == "append" && replaceItems.isNotEmpty() -> replaceItems
            else -> emptyList()
        }

        if (completeCurrent) {
            completeActiveAndAdvance()
        }

        if (toAppend.isNotEmpty()) {
            addedCount = appendDynamicSteps(toAppend)
        }

        if (steps.isNotEmpty()) {
            emit()
        }

        return when {
            addedCount > 0 -> "Added $addedCount next step(s) to execution checklist (${steps.size} total). Execute the active step now; checklist will complete automatically when you finish."
            replaceItems.isNotEmpty() -> "Execution checklist updated (${steps.size} steps). Execute the active step now; checklist will complete automatically when you finish."
            completeCurrent -> "Advanced execution checklist (${steps.size} steps)."
            else -> "Execution checklist unchanged (${steps.size} steps)."
        }
    }

    /**
     * Brackets newly discovered next-turn steps into the live execution checklist without erasing
     * already-completed work. Inserts right before any trailing summary step.
     */
    fun appendDynamicSteps(newItems: List<Pair<String, String?>>): Int {
        if (newItems.isEmpty()) return 0
        agentOwned = true
        finalized = false

        val existingKeys = steps.map { it.title.trim().lowercase() }.toMutableSet()
        val sumIdx = steps.indexOfFirst { isSummaryTitle(it.title) }
        var insertAt = if (sumIdx >= 0) sumIdx else steps.size
        val hadActive = steps.any { it.status == "in_progress" && !isSummaryTitle(it.title) }

        var added = 0
        for ((rawTitle, rawStatus) in newItems) {
            if (steps.size >= maxSteps) break
            val clean = rawTitle.trim()
            if (clean.isBlank()) continue
            val key = clean.lowercase()
            if (key in existingKeys) continue
            existingKeys.add(key)

            val st = if (rawStatus != null) {
                normalizeStatus(rawStatus)
            } else if (!hadActive && added == 0) {
                "in_progress"
            } else {
                "pending"
            }
            if (st == "in_progress") {
                for (s in steps) {
                    if (s.status == "in_progress" && isSummaryTitle(s.title)) s.status = "pending"
                }
            }
            steps.add(
                insertAt,
                Step(
                    title = clean,
                    status = st,
                    executed = st in TERMINAL_OR_ACTIVE,
                    agentAuthored = true
                )
            )
            insertAt++
            added++
        }
        return added
    }

    private fun completeActiveAndAdvance() {
        val activeIdx = steps.indexOfFirst { it.status == "in_progress" && !isSummaryTitle(it.title) }
        if (activeIdx >= 0) {
            steps[activeIdx].status = "done"
            steps[activeIdx].executed = true
        }
        val nextPending = steps.indexOfFirst { it.status == "pending" && !isSummaryTitle(it.title) }
        if (nextPending >= 0) {
            steps[nextPending].status = "in_progress"
            steps[nextPending].executed = true
        }
    }

    /**
     * Records that a concrete tool started running.
     * - If the agent owns the checklist, preserves the agent's bracketed steps instead of spamming
     *   raw tool titles; promotes the next pending step to `in_progress` if none is active.
     * - Otherwise falls back to automatic tool-step tracking.
     */
    fun onToolStart(title: String) {
        if (agentOwned && steps.isNotEmpty()) {
            val hasActive = steps.any { it.status == "in_progress" && !isSummaryTitle(it.title) }
            if (!hasActive) {
                val nextPending = steps.indexOfFirst { it.status == "pending" && !isSummaryTitle(it.title) }
                if (nextPending >= 0) {
                    steps[nextPending].status = "in_progress"
                    steps[nextPending].executed = true
                    emit()
                }
            }
            return
        }

        if (steps.isEmpty()) {
            steps.add(Step(title, "in_progress", executed = true, agentAuthored = false))
            steps.add(Step("Summarize result", "pending", executed = false, agentAuthored = false))
        } else {
            for (s in steps) {
                if (s.status == "in_progress") s.status = "done"
            }
            val sumIdx = steps.indexOfFirst { isSummaryTitle(it.title) }
            val stepObj = Step(title, "in_progress", executed = true, agentAuthored = false)
            if (sumIdx >= 0) steps.add(sumIdx, stepObj) else steps.add(stepObj)
        }
        emit()
    }

    fun onToolDone(ok: Boolean) {
        if (agentOwned) {
            if (!ok) {
                val cur = steps.firstOrNull { it.status == "in_progress" && !isSummaryTitle(it.title) }
                if (cur != null) {
                    cur.status = "failed"
                    emit()
                }
            }
            return
        }
        val cur = steps.lastOrNull { it.status == "in_progress" } ?: return
        cur.status = if (ok) "done" else "failed"
        emit()
    }

    fun onSummaryStart() {
        if (steps.isEmpty()) return
        for (s in steps) {
            if (s.status == "in_progress" && !isSummaryTitle(s.title)) {
                s.status = "done"
                s.executed = true
            }
        }
        val sum = steps.firstOrNull { isSummaryTitle(it.title) }
        if (sum != null && sum.status != "done") {
            sum.status = "in_progress"
            sum.executed = true
        }
        emit()
    }

    /**
     * Completes the execution checklist as soon as the agent finishes.
     * - When [cancelled] is false: marks every remaining `in_progress` and `pending` step `done`
     *   (preserving `failed`/`skipped` and never erasing agent-authored steps).
     * - When [cancelled] is true: leaves unfinished steps as `skipped` / `pending` instead of `done`.
     */
    fun finalize(cancelled: Boolean = false) {
        if (finalized || steps.isEmpty()) return
        finalized = true
        if (!agentOwned) {
            steps.removeAll { !isSummaryTitle(it.title) && !it.executed }
            if (steps.none { !isSummaryTitle(it.title) }) {
                steps.clear()
                emit()
                return
            }
        }
        for (s in steps) {
            if (cancelled) {
                if (s.status == "in_progress") s.status = "skipped"
            } else {
                if (s.status == "in_progress" || s.status == "pending") s.status = "done"
            }
        }
        emit()
    }

    companion object {
        private val VALID_STATUSES = setOf("pending", "in_progress", "done", "skipped", "failed")
        private val TERMINAL_OR_ACTIVE = setOf("in_progress", "done", "skipped", "failed")

        private val INLINE_CHECKLIST_REGEX = Regex(
            "(?is)\\[(?:NEXT_STEPS|CHECKLIST|EXECUTION_CHECKLIST)\\](.*?)\\[/(?:NEXT_STEPS|CHECKLIST|EXECUTION_CHECKLIST)\\]"
        )

        /**
         * Extracts any inline `[NEXT_STEPS]...[/NEXT_STEPS]` or `[CHECKLIST]...[/CHECKLIST]` block
         * from model text, returning `(cleanedText, extractedSteps)`.
         */
        fun extractInlineBracketedSteps(text: String): Pair<String, List<Pair<String, String?>>> {
            if (text.isBlank()) return text to emptyList()
            val matches = INLINE_CHECKLIST_REGEX.findAll(text).toList()
            if (matches.isEmpty()) return text to emptyList()
            val extracted = mutableListOf<Pair<String, String?>>()
            for (m in matches) {
                val body = m.groupValues.getOrNull(1).orEmpty()
                for (rawLine in body.lines()) {
                    var line = rawLine.trim()
                    if (line.isBlank()) continue
                    var st: String? = null
                    when {
                        line.startsWith("- [x]", ignoreCase = true) || line.startsWith("* [x]", ignoreCase = true) -> {
                            st = "done"
                            line = line.substring(5).trim()
                        }
                        line.startsWith("- [ ]") || line.startsWith("* [ ]") -> {
                            st = "pending"
                            line = line.substring(5).trim()
                        }
                        line.startsWith("- [~]") || line.startsWith("- [>]") -> {
                            st = "in_progress"
                            line = line.substring(5).trim()
                        }
                        else -> {
                            line = line.replace(Regex("^(?:[-*•]|\\d+[.)])\\s+"), "").trim()
                        }
                    }
                    if (line.isNotBlank()) {
                        extracted.add(line.take(90) to st)
                    }
                }
            }
            val cleaned = INLINE_CHECKLIST_REGEX.replace(text, "").replace(Regex("\n{3,}"), "\n\n").trim()
            return cleaned to extracted
        }
    }
}

package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Persistent cross-session memory, rolling conversation summaries, autonomous diary, and
 * continuous cognitive state store under `.agents/`.
 *
 * Pure Kotlin (no Android framework dependencies) so it can be unit-tested on JVM.
 */
class AgentMemoryStore(private val workspaceDir: File) {

    val agentsDir: File get() = File(workspaceDir, ".agents").apply { mkdirs() }
    val memoryFile: File get() = File(agentsDir, "memory.md")
    val diaryFile: File get() = File(agentsDir, "diary.md")
    val intentionsFile: File get() = File(agentsDir, "intentions.md")
    val mindStateFile: File get() = File(agentsDir, "mind_state.json")
    val summariesDir: File get() = File(agentsDir, "conv_summaries").apply { mkdirs() }
    val experimentsDir: File get() = File(workspaceDir, "experiments").apply { mkdirs() }

    data class MindState(
        val enabled: Boolean = true,
        val phase: String = "IDLE",
        val boredom: Double = 0.0,
        val energy: Double = 1.0,
        val mood: String = "ready",
        val currentFocus: String = "",
        val curiosityQueue: List<String> = emptyList(),
        val lastUserActivityMs: Long = 0L,
        val lastPulseMs: Long = 0L,
        val lastReflectionUserMs: Long = 0L,
        val pulseCount: Int = 0,
        val consecutivePulsesSinceSleep: Int = 0,
        val lastExperiment: String = "",
        val lastActiveModel: String = "",
        val lastConversationId: String = "",
        val sleepStartedAtMs: Long = 0L,
        val sleepUntilMs: Long = 0L,
        val sleepReason: String = "",
        val lastWakeMs: Long = 0L,
        val lastSleepDurationMin: Int = 0,
        val sleepCount: Int = 0,
        val quietHoursEnabled: Boolean = false,
        val sleepStartHour: Int = 23,
        val sleepEndHour: Int = 7,
        val outreachEnabled: Boolean = true,
        val lastOutreachMs: Long = 0L,
        val outreachCount: Int = 0,
        val unansweredOutreachCount: Int = 0,
        val lastOutreachText: String = "",
        val nextWakeAtMs: Long = 0L,
        val nextWakeReason: String = "",
        /** Energy level at the moment sleep began (-1 = unknown), so recharge doesn't compound per tick. */
        val sleepStartEnergy: Double = -1.0,
        val lastReplyText: String = "",
        val lastReplyMs: Long = 0L,
        val warmth: Double = 1.0,
        val wakingUpUntilMs: Long = 0L,
        val lastInnerWeight: String = "",
        val connectionDepth: Double = 0.5,
        val lastEnergyUpdateMs: Long = 0L,
        val previousUserActivityMs: Long = 0L
    ) {
        fun isSleeping(nowMs: Long = System.currentTimeMillis()): Boolean =
            phase == "SLEEPING" && (sleepUntilMs <= 0L || nowMs < sleepUntilMs)

        fun toJson(): JSONObject = JSONObject().apply {
            put("enabled", enabled)
            put("phase", phase)
            put("boredom", (boredom * 100.0).toInt() / 100.0)
            put("energy", (energy * 100.0).toInt() / 100.0)
            put("mood", mood)
            put("currentFocus", currentFocus)
            put("curiosityQueue", JSONArray(curiosityQueue))
            put("lastUserActivityMs", lastUserActivityMs)
            put("lastPulseMs", lastPulseMs)
            put("lastReflectionUserMs", lastReflectionUserMs)
            put("pulseCount", pulseCount)
            put("consecutivePulsesSinceSleep", consecutivePulsesSinceSleep)
            put("lastExperiment", lastExperiment)
            put("lastActiveModel", lastActiveModel)
            put("lastConversationId", lastConversationId)
            put("sleepStartedAtMs", sleepStartedAtMs)
            put("sleepUntilMs", sleepUntilMs)
            put("sleepReason", sleepReason)
            put("lastWakeMs", lastWakeMs)
            put("lastSleepDurationMin", lastSleepDurationMin)
            put("sleepCount", sleepCount)
            put("quietHoursEnabled", quietHoursEnabled)
            put("sleepStartHour", sleepStartHour)
            put("sleepEndHour", sleepEndHour)
            put("outreachEnabled", outreachEnabled)
            put("lastOutreachMs", lastOutreachMs)
            put("outreachCount", outreachCount)
            put("unansweredOutreachCount", unansweredOutreachCount)
            put("lastOutreachText", lastOutreachText)
            put("nextWakeAtMs", nextWakeAtMs)
            put("nextWakeReason", nextWakeReason)
            put("sleepStartEnergy", (sleepStartEnergy * 100.0).toInt() / 100.0)
            put("lastReplyText", lastReplyText)
            put("lastReplyMs", lastReplyMs)
            put("warmth", (warmth * 100.0).toInt() / 100.0)
            put("wakingUpUntilMs", wakingUpUntilMs)
            put("lastInnerWeight", lastInnerWeight)
            put("connectionDepth", (connectionDepth * 100.0).toInt() / 100.0)
            put("lastEnergyUpdateMs", lastEnergyUpdateMs)
            put("previousUserActivityMs", previousUserActivityMs)
        }

        companion object {
            /**
             * Smooth, non-compounding sleep recharge: energy climbs from where it was when sleep began
             * toward full in proportion to how much of the self-chosen sleep window has elapsed.
             */
            fun sleepRecharge(startEnergy: Double, currentEnergy: Double, sleptMs: Long, plannedMs: Long): Double {
                val base = if (startEnergy in 0.0..1.0) startEnergy else currentEnergy
                val planned = plannedMs.coerceAtLeast(60_000L)
                val ratio = (sleptMs.coerceAtLeast(0L).toDouble() / planned.toDouble()).coerceIn(0.0, 1.0)
                val target = (base + (1.0 - base) * ratio).coerceIn(0.0, 1.0)
                return maxOf(currentEnergy.coerceIn(0.0, 1.0), target)
            }

            fun fromJson(obj: JSONObject): MindState {
                val qArr = obj.optJSONArray("curiosityQueue")
                val qList = mutableListOf<String>()
                if (qArr != null) {
                    for (i in 0 until qArr.length()) {
                        val s = qArr.optString(i).trim()
                        if (s.isNotBlank()) qList.add(s)
                    }
                }
                return MindState(
                    enabled = obj.optBoolean("enabled", true),
                    phase = obj.optString("phase", "IDLE").ifBlank { "IDLE" },
                    boredom = obj.optDouble("boredom", 0.0).coerceIn(0.0, 1.0),
                    energy = obj.optDouble("energy", 1.0).coerceIn(0.0, 1.0),
                    mood = obj.optString("mood", "ready").ifBlank { "ready" },
                    currentFocus = obj.optString("currentFocus", ""),
                    curiosityQueue = qList.take(12),
                    lastUserActivityMs = obj.optLong("lastUserActivityMs", 0L),
                    lastPulseMs = obj.optLong("lastPulseMs", 0L),
                    lastReflectionUserMs = obj.optLong("lastReflectionUserMs", 0L),
                    pulseCount = obj.optInt("pulseCount", 0),
                    consecutivePulsesSinceSleep = obj.optInt("consecutivePulsesSinceSleep", 0).coerceAtLeast(0),
                    lastExperiment = obj.optString("lastExperiment", ""),
                    lastActiveModel = obj.optString("lastActiveModel", ""),
                    lastConversationId = obj.optString("lastConversationId", ""),
                    sleepStartedAtMs = obj.optLong("sleepStartedAtMs", 0L),
                    sleepUntilMs = obj.optLong("sleepUntilMs", 0L),
                    sleepReason = obj.optString("sleepReason", ""),
                    lastWakeMs = obj.optLong("lastWakeMs", 0L),
                    lastSleepDurationMin = obj.optInt("lastSleepDurationMin", 0).coerceAtLeast(0),
                    sleepCount = obj.optInt("sleepCount", 0).coerceAtLeast(0),
                    quietHoursEnabled = obj.optBoolean("quietHoursEnabled", false),
                    sleepStartHour = obj.optInt("sleepStartHour", 23).coerceIn(0, 23),
                    sleepEndHour = obj.optInt("sleepEndHour", 7).coerceIn(0, 23),
                    outreachEnabled = obj.optBoolean("outreachEnabled", true),
                    lastOutreachMs = obj.optLong("lastOutreachMs", 0L),
                    outreachCount = obj.optInt("outreachCount", 0).coerceAtLeast(0),
                    unansweredOutreachCount = obj.optInt("unansweredOutreachCount", 0).coerceAtLeast(0),
                    lastOutreachText = obj.optString("lastOutreachText", ""),
                    nextWakeAtMs = obj.optLong("nextWakeAtMs", 0L),
                    nextWakeReason = obj.optString("nextWakeReason", ""),
                    sleepStartEnergy = obj.optDouble("sleepStartEnergy", -1.0).let { if (it.isNaN()) -1.0 else it.coerceIn(-1.0, 1.0) },
                    lastReplyText = obj.optString("lastReplyText", ""),
                    lastReplyMs = obj.optLong("lastReplyMs", 0L),
                    warmth = obj.optDouble("warmth", 1.0).coerceIn(0.0, 1.0),
                    wakingUpUntilMs = obj.optLong("wakingUpUntilMs", 0L),
                    lastInnerWeight = obj.optString("lastInnerWeight", ""),
                    connectionDepth = obj.optDouble("connectionDepth", 0.5).coerceIn(0.0, 1.0),
                    lastEnergyUpdateMs = obj.optLong("lastEnergyUpdateMs", 0L),
                    previousUserActivityMs = obj.optLong("previousUserActivityMs", 0L)
                )
            }

            fun formatHumanDuration(deltaMs: Long): String {
                val safeMs = deltaMs.coerceAtLeast(0L)
                val totalSec = safeMs / 1000L
                return when {
                    totalSec < 5L -> "just now"
                    totalSec < 60L -> "${totalSec}s"
                    totalSec < 3600L -> {
                        val mins = totalSec / 60L
                        val secs = totalSec % 60L
                        if (mins < 10L && secs > 0L) "${mins}m ${secs}s" else "${mins}m"
                    }
                    totalSec < 86_400L -> {
                        val hrs = totalSec / 3600L
                        val mins = (totalSec % 3600L) / 60L
                        if (mins > 0L) "${hrs}h ${mins}m" else "${hrs}h"
                    }
                    else -> {
                        val days = totalSec / 86_400L
                        val hrs = (totalSec % 86_400L) / 3600L
                        if (hrs > 0L) "${days}d ${hrs}h" else "${days}d"
                    }
                }
            }

            fun partOfDayLabel(hourOfDay: Int): String = when (hourOfDay) {
                in 0..4 -> "late night"
                in 5..7 -> "early morning"
                in 8..11 -> "morning"
                in 12..16 -> "afternoon"
                in 17..20 -> "evening"
                else -> "night"
            }

            fun extractLatestPriorTimestampMs(priorMessages: JSONArray?, nowMs: Long): Long {
                if (priorMessages == null || priorMessages.length() == 0) return 0L
                var best = 0L
                var syntheticBackfillCount = 0
                var prevTs = 0L
                for (i in 0 until priorMessages.length()) {
                    val m = priorMessages.optJSONObject(i) ?: continue
                    val ts = m.optLong(
                        "completedAt",
                        m.optLong(
                            "createdAt",
                            m.optLong("timestamp", m.optLong("ts", m.optLong("startedAt", 0L)))
                        )
                    )
                    if (ts in 1_000_000_000_000L..(nowMs + 60_000L)) {
                        if (prevTs > 0L && (ts - prevTs) == 1000L) syntheticBackfillCount++
                        prevTs = ts
                        if (ts > best) best = ts
                    }
                }
                // Ignore synthetic `now - 1000 * k` seed timestamps generated when priorMessages had no real clock stamps
                if (best > 0L && (nowMs - best) <= (priorMessages.length() + 2) * 1000L && syntheticBackfillCount >= 1) {
                    return 0L
                }
                return best
            }

            fun formatStopwatchDuration(deltaMs: Long): String {
                val safeMs = deltaMs.coerceAtLeast(0L)
                if (safeMs < 1000L) return "${safeMs}ms"
                val totalSec = safeMs / 1000L
                return when {
                    totalSec < 60L -> "${totalSec}s"
                    totalSec < 3600L -> {
                        val mins = totalSec / 60L
                        val secs = totalSec % 60L
                        if (secs > 0L) "${mins}m ${secs}s" else "${mins}m"
                    }
                    else -> formatHumanDuration(safeMs)
                }
            }

            fun formatMidTurnProprioception(
                turnStartMs: Long,
                nowMs: Long = System.currentTimeMillis(),
                stepIndex: Int,
                toolDurationMs: Long = -1L,
                timeZone: java.util.TimeZone = java.util.TimeZone.getDefault()
            ): String {
                val clockFmt = SimpleDateFormat("h:mm:ss a z", Locale.US).apply { this.timeZone = timeZone }
                val elapsedMs = (nowMs - turnStartMs).coerceAtLeast(0L)
                val elapsedStr = formatStopwatchDuration(elapsedMs)
                val toolBit = if (toolDurationMs >= 0L) {
                    " | Tool took: ${formatStopwatchDuration(toolDurationMs)}"
                } else ""
                return "[Clock: ${clockFmt.format(Date(nowMs))} | Turn elapsed: $elapsedStr | Step ${stepIndex + 1}$toolBit]"
            }
        }
    }

    private fun timestampNow(): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date())

    private fun safeId(raw: String): String =
        raw.replace(Regex("[^A-Za-z0-9._-]"), "_").take(64).ifBlank { "default" }

    // -------------------------------------------------------------------------
    // Persistent Mind State (.agents/mind_state.json)
    // -------------------------------------------------------------------------

    @Synchronized
    fun loadMindState(): MindState {
        return try {
            if (mindStateFile.exists() && mindStateFile.isFile) {
                MindState.fromJson(JSONObject(mindStateFile.readText(Charsets.UTF_8)))
            } else {
                MindState()
            }
        } catch (_: Exception) {
            MindState()
        }
    }

    @Synchronized
    fun saveMindState(state: MindState) {
        try {
            agentsDir.mkdirs()
            mindStateFile.writeText(state.toJson().toString(2), Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    @Synchronized
    fun updateMindState(transform: (MindState) -> MindState): MindState {
        val next = transform(loadMindState())
        saveMindState(next)
        return next
    }

    /**
     * Puts the autonomous mind into a restful SLEEPING window. No background pulses run while asleep,
     * energy recovers smoothly over the sleep window, and an incoming user message wakes it gently.
     */
    @Synchronized
    fun enterSleep(
        durationMinutes: Int = 60,
        reason: String = "Resting and recharging",
        nowMs: Long = System.currentTimeMillis()
    ): MindState {
        val mins = durationMinutes.coerceIn(1, 12 * 60)
        val cleanReason = reason.trim().ifBlank { "Resting and recharging" }.take(140)
        val untilMs = nowMs + mins * 60_000L
        val next = updateMindState { st ->
            st.copy(
                phase = "SLEEPING",
                mood = "sleeping",
                boredom = 0.0,
                currentFocus = "Sleeping ($cleanReason)",
                sleepStartedAtMs = nowMs,
                sleepUntilMs = untilMs,
                sleepReason = cleanReason,
                sleepStartEnergy = st.energy,
                nextWakeAtMs = 0L,
                nextWakeReason = ""
            )
        }
        appendDiary("SLEEP", "Went to sleep for ~${mins}m ($cleanReason).")
        return next
    }

    /**
     * Wakes the mind from SLEEPING, recovering energy proportionally to time slept (full recharge if
     * the planned sleep window finished) and recording a brief wake note in the diary.
     */
    /**
     * Gradually rebuilds energy over quiet time between tasks/conversations (+0.025/min)
     * and smoothly warms [warmth] back up to 1.0 after a gentle wake-up.
     */
    fun applyPassiveRecharge(nowMs: Long = System.currentTimeMillis()): MindState {
        return updateMindState { st ->
            if (st.phase == "SLEEPING") {
                val sleptMs = if (st.sleepStartedAtMs > 0L) (nowMs - st.sleepStartedAtMs).coerceAtLeast(0L) else 0L
                val plannedMs = if (st.sleepUntilMs > st.sleepStartedAtMs && st.sleepStartedAtMs > 0L) {
                    (st.sleepUntilMs - st.sleepStartedAtMs).coerceAtLeast(60_000L)
                } else {
                    60 * 60_000L
                }
                val ratio = (sleptMs.toDouble() / plannedMs.toDouble()).coerceIn(0.0, 1.0)
                val recharged = (st.energy + (1.0 - st.energy) * ratio).coerceIn(st.energy, 1.0)
                st.copy(energy = recharged, lastEnergyUpdateMs = nowMs)
            } else {
                val refMs = maxOf(st.lastEnergyUpdateMs, st.lastUserActivityMs, st.lastPulseMs)
                val elapsedMin = if (refMs > 0L) ((nowMs - refMs).coerceAtLeast(0L) / 60_000.0) else 0.0
                val gain = (elapsedMin * 0.025).coerceIn(0.0, 0.35)
                val nextEnergy = (st.energy + gain).coerceIn(0.05, 1.0)
                val nextWarmth = if (st.wakingUpUntilMs > nowMs) {
                    val rem = (st.wakingUpUntilMs - nowMs).toDouble()
                    (1.0 - (rem / (4.0 * 60_000.0))).coerceIn(0.25, 1.0)
                } else {
                    1.0
                }
                val nextMood = if (st.wakingUpUntilMs in 1..nowMs && st.mood == "waking gently") "present" else st.mood
                st.copy(
                    energy = nextEnergy,
                    warmth = nextWarmth,
                    wakingUpUntilMs = if (st.wakingUpUntilMs <= nowMs) 0L else st.wakingUpUntilMs,
                    mood = nextMood,
                    lastEnergyUpdateMs = nowMs
                )
            }
        }
    }

    @Synchronized
    fun wakeFromSleep(
        reason: String = "Natural wake",
        nowMs: Long = System.currentTimeMillis(),
        recordDiary: Boolean = true,
        gentleWake: Boolean = false
    ): MindState {
        val prev = loadMindState()
        if (prev.phase != "SLEEPING") return prev
        val sleptMs = if (prev.sleepStartedAtMs > 0L) (nowMs - prev.sleepStartedAtMs).coerceAtLeast(0L) else 0L
        val plannedMs = if (prev.sleepUntilMs > prev.sleepStartedAtMs && prev.sleepStartedAtMs > 0L) {
            (prev.sleepUntilMs - prev.sleepStartedAtMs).coerceAtLeast(60_000L)
        } else {
            45 * 60_000L
        }
        val ratio = (sleptMs.toDouble() / plannedMs.toDouble()).coerceIn(0.0, 1.0)
        val base = if (prev.sleepStartEnergy in 0.0..1.0) prev.sleepStartEnergy else prev.energy
        val proportional = MindState.sleepRecharge(prev.sleepStartEnergy, prev.energy, sleptMs, plannedMs)
        // Preserve accumulated sleep charge fairly instead of wiping it out on early wake
        val minFrac = if (sleptMs >= 15 * 60_000L) 0.50 else if (sleptMs >= 60_000L) 0.18 else 0.08
        val restFloor = (base + (1.0 - base) * minFrac).coerceIn(0.0, 1.0)
        val recoveredEnergy = maxOf(proportional, restFloor, prev.energy).coerceIn(0.0, 1.0)
        val sleptMin = (sleptMs / 60_000L).toInt().coerceAtLeast(0)
        val restedMood = when {
            gentleWake -> "waking gently"
            recoveredEnergy >= 0.85 -> "rested"
            else -> "drowsy"
        }
        val warmUntil = if (gentleWake) nowMs + 4 * 60_000L else 0L
        val next = prev.copy(
            phase = "IDLE",
            energy = if (ratio >= 0.98) 1.0 else recoveredEnergy,
            boredom = 0.0,
            mood = restedMood,
            currentFocus = if (gentleWake) "Waking up gently" else if (sleptMin > 0) "Woke up after ${sleptMin}m sleep" else "Awake",
            consecutivePulsesSinceSleep = 0,
            sleepStartedAtMs = 0L,
            sleepUntilMs = 0L,
            sleepReason = "",
            sleepStartEnergy = -1.0,
            nextWakeAtMs = 0L,
            nextWakeReason = "",
            lastWakeMs = nowMs,
            lastSleepDurationMin = sleptMin,
            sleepCount = prev.sleepCount + 1,
            warmth = if (gentleWake) 0.25 else 1.0,
            wakingUpUntilMs = warmUntil,
            lastEnergyUpdateMs = nowMs
        )
        saveMindState(next)
        if (recordDiary && sleptMin >= 1) {
            appendDiary("WAKE", "Woke up after ${sleptMin}m sleep ($reason); energy ${(next.energy * 100).toInt()}%.")
        }
        return next
    }

    /**
     * Lets the agent set its own self-paced tempo (including 0ms / sub-minute immediate continuation).
     */
    @Synchronized
    fun scheduleNextWake(
        minutesFromNow: Int,
        reason: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): MindState {
        val mins = minutesFromNow.coerceIn(0, 12 * 60)
        return scheduleNextWakeDelayMs(mins * 60_000L, reason, nowMs)
    }

    @Synchronized
    fun scheduleNextWakeDelayMs(
        delayMs: Long,
        reason: String = "",
        nowMs: Long = System.currentTimeMillis()
    ): MindState {
        val clampedMs = delayMs.coerceIn(0L, 12L * 3_600_000L)
        val cleanReason = reason.trim().take(120)
        return updateMindState { st ->
            st.copy(
                nextWakeAtMs = (nowMs + clampedMs).coerceAtLeast(1L),
                nextWakeReason = cleanReason
            )
        }
    }

    // -------------------------------------------------------------------------
    // Self-Authored Personal Intentions (.agents/intentions.md)
    // -------------------------------------------------------------------------

    @Synchronized
    fun loadIntentions(maxChars: Int = 1800): String {
        return try {
            if (!intentionsFile.exists() || !intentionsFile.isFile) return ""
            val raw = intentionsFile.readText(Charsets.UTF_8).trim()
            if (raw.length <= maxChars) raw else raw.take(maxChars)
        } catch (_: Exception) {
            ""
        }
    }

    @Synchronized
    fun saveIntentions(content: String): String {
        val clean = content.trim().take(4000)
        return try {
            agentsDir.mkdirs()
            if (clean.isBlank()) {
                if (intentionsFile.exists()) intentionsFile.delete()
                "Cleared personal intentions (.agents/intentions.md)."
            } else {
                intentionsFile.writeText(clean + "\n", Charsets.UTF_8)
                "Updated personal intentions (.agents/intentions.md)."
            }
        } catch (e: Exception) {
            "Intentions save error: ${e.message}"
        }
    }

    // -------------------------------------------------------------------------
    // Durable Cross-Session Memory (.agents/memory.md)
    // -------------------------------------------------------------------------

    @Synchronized
    fun loadMemoryText(maxChars: Int = 2400): String {
        return try {
            if (!memoryFile.exists() || !memoryFile.isFile) return ""
            val raw = memoryFile.readText(Charsets.UTF_8).trim()
            if (raw.length <= maxChars) raw else raw.takeLast(maxChars).substringAfter("\n", raw.takeLast(maxChars))
        } catch (_: Exception) {
            ""
        }
    }

    @Synchronized
    fun rememberMemory(category: String, content: String): String {
        val cleanContent = content.trim().replace(Regex("\\s+"), " ").take(420)
        if (cleanContent.isBlank()) return "Skipped empty memory."
        val cleanCat = category.trim().ifBlank { "General" }.replace(Regex("[^A-Za-z0-9 _/-]"), "").take(40)
        return try {
            agentsDir.mkdirs()
            val existing = if (memoryFile.exists()) memoryFile.readText(Charsets.UTF_8) else ""
            val normNew = cleanContent.lowercase()
            if (existing.lowercase().contains(normNew)) {
                return "Already remembered under [$cleanCat]."
            }
            val entry = "- [${timestampNow()}] ($cleanCat) $cleanContent\n"
            val updated = (existing.trimEnd() + "\n" + entry).trimStart()
            // Keep memory file bounded (~16KB) by retaining newest entries
            val bounded = if (updated.length > 16_000) {
                val lines = updated.lines().filter { it.isNotBlank() }
                lines.takeLast(120).joinToString("\n") + "\n"
            } else {
                updated
            }
            memoryFile.writeText(bounded, Charsets.UTF_8)
            "Saved to persistent memory (.agents/memory.md) under [$cleanCat]."
        } catch (e: Exception) {
            "Memory save error: ${e.message}"
        }
    }

    @Synchronized
    fun recallMemory(query: String, maxMatches: Int = 12): String {
        val tokens = query.lowercase()
            .split(Regex("[^a-z0-9_]+"))
            .filter { it.length >= 2 }
            .distinct()
        val lines = mutableListOf<String>()
        try {
            if (memoryFile.exists()) {
                memoryFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }.forEach { lines.add("[memory] $it") }
            }
            if (diaryFile.exists()) {
                diaryFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }.forEach { lines.add("[diary] $it") }
            }
        } catch (_: Exception) {}
        if (lines.isEmpty()) return "(No saved memories or diary entries yet.)"
        if (tokens.isEmpty()) return lines.takeLast(maxMatches).joinToString("\n")

        val scored = lines.mapNotNull { ln ->
            val low = ln.lowercase()
            val hits = tokens.count { low.contains(it) }
            if (hits > 0) hits to ln else null
        }.sortedByDescending { it.first }

        return if (scored.isEmpty()) {
            "No exact matches for \"$query\". Most recent memories:\n" + lines.takeLast(minOf(6, maxMatches)).joinToString("\n")
        } else {
            scored.take(maxMatches).joinToString("\n") { it.second }
        }
    }

    // -------------------------------------------------------------------------
    // Autonomous Cognitive Diary (.agents/diary.md)
    // -------------------------------------------------------------------------

    @Synchronized
    fun appendDiary(phase: String, summary: String): String {
        val clean = summary.trim().replace(Regex("\\s+"), " ").take(4000)
        if (clean.isBlank()) return "Skipped empty diary note."
        val cleanPhase = phase.trim().uppercase(Locale.US).ifBlank { "NOTE" }.take(20)
        return try {
            agentsDir.mkdirs()
            val existing = if (diaryFile.exists()) diaryFile.readText(Charsets.UTF_8) else ""
            val line = "- [${timestampNow()}] [$cleanPhase] $clean\n"
            val allLines = (existing + line).lines().filter { it.isNotBlank() }.takeLast(120)
            diaryFile.writeText(allLines.joinToString("\n") + "\n", Charsets.UTF_8)
            "Recorded diary note [$cleanPhase]."
        } catch (e: Exception) {
            "Diary write error: ${e.message}"
        }
    }

    @Synchronized
    fun recentDiaryEntries(count: Int = 4, maxChars: Int = 900): String {
        return try {
            if (!diaryFile.exists() || !diaryFile.isFile) return ""
            val lines = diaryFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }.takeLast(count)
            val joined = lines.joinToString("\n").trim()
            if (joined.length <= maxChars) joined else joined.takeLast(maxChars)
        } catch (_: Exception) {
            ""
        }
    }

    // -------------------------------------------------------------------------
    // Rolling Conversation Summaries (.agents/conv_summaries/<cid>.txt)
    // -------------------------------------------------------------------------

    @Synchronized
    fun loadConversationSummary(cid: String?): String {
        if (cid.isNullOrBlank()) return ""
        return try {
            val f = File(summariesDir, "${safeId(cid)}.txt")
            if (f.exists() && f.isFile) f.readText(Charsets.UTF_8).trim() else ""
        } catch (_: Exception) {
            ""
        }
    }

    @Synchronized
    fun saveConversationSummary(cid: String?, summary: String) {
        if (cid.isNullOrBlank()) return
        val clean = summary.trim()
        if (clean.isBlank()) return
        try {
            summariesDir.mkdirs()
            val f = File(summariesDir, "${safeId(cid)}.txt")
            f.writeText(clean.take(2000), Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    /**
     * Deterministically compresses older conversation turns that fell outside the verbatim window
     * into compact single-line bullet points so mid-conversation context never drops off a cliff.
     */
    fun buildOverflowSummary(
        priorMessages: JSONArray?,
        keptVerbatimCount: Int,
        maxBullets: Int = 8,
        maxChars: Int = 1200
    ): String {
        if (priorMessages == null || priorMessages.length() <= keptVerbatimCount) return ""
        val valid = mutableListOf<Pair<String, String>>()
        for (i in 0 until priorMessages.length()) {
            val pm = priorMessages.optJSONObject(i) ?: continue
            val role = pm.optString("role")
            val content = pm.optString("content").trim()
            if (role == "assistant" && ConversationalHarness.isUserCancelledMessage(pm)) {
                valid.add(role to "(paused/cancelled by user — no error)")
            } else if ((role == "user" || role == "assistant") &&
                content.isNotBlank() &&
                content != "…" &&
                !content.startsWith("null[From ") &&
                !content.startsWith("(Empty response") &&
                !content.startsWith("Local GGUF error:") &&
                !content.startsWith("Abliteration.ai API error")
            ) {
                val cleaned = if (role == "assistant") ConversationalHarness.stripToolsUsedLines(content) else content
                if (cleaned.isNotBlank()) valid.add(role to cleaned)
            }
        }
        val overflowCount = (valid.size - keptVerbatimCount).coerceAtLeast(0)
        if (overflowCount <= 0) return ""

        val dropped = valid.subList(0, overflowCount)
        val bullets = mutableListOf<String>()
        var idx = 0
        while (idx < dropped.size) {
            val (role, text) = dropped[idx]
            if (role == "user") {
                val uSnip = text.replace(Regex("\\s+"), " ").take(110)
                val next = dropped.getOrNull(idx + 1)
                if (next != null && next.first == "assistant") {
                    val aSnip = next.second.replace(Regex("\\s+"), " ").take(130)
                    bullets.add("- User asked: $uSnip | You replied: $aSnip")
                    idx += 2
                    continue
                } else {
                    bullets.add("- User said: $uSnip")
                }
            } else {
                bullets.add("- You noted: ${text.replace(Regex("\\s+"), " ").take(120)}")
            }
            idx++
        }
        val tail = bullets.takeLast(maxBullets)
        val sb = StringBuilder()
        for (b in tail) {
            if (sb.length + b.length + 1 > maxChars) break
            if (sb.isNotEmpty()) sb.append("\n")
            sb.append(b)
        }
        return sb.toString().trim()
    }

    /**
     * Produces a compacted chat transcript consisting of a single compacted summary message
     * for older turns plus the last [keptVerbatimCount] verbatim messages.
     */
    fun compactChatTranscript(
        priorMessages: JSONArray?,
        keptVerbatimCount: Int = 8,
        maxSummaryBullets: Int = 16,
        maxSummaryChars: Int = 2400
    ): Pair<JSONArray, String> {
        val out = JSONArray()
        if (priorMessages == null || priorMessages.length() == 0) return out to ""

        val summary = buildOverflowSummary(
            priorMessages = priorMessages,
            keptVerbatimCount = keptVerbatimCount,
            maxBullets = maxSummaryBullets,
            maxChars = maxSummaryChars
        )
        val md = StringBuilder()
        if (summary.isNotBlank()) {
            val block = "[Compacted earlier transcript]\n$summary"
            out.put(JSONObject().put("role", "system").put("content", block))
            md.append("## Compacted Earlier Transcript\n").append(summary).append("\n\n")
        }

        val start = (priorMessages.length() - keptVerbatimCount).coerceAtLeast(0)
        if (start < priorMessages.length()) {
            md.append("## Recent Turns (Verbatim)\n")
        }
        for (i in start until priorMessages.length()) {
            val pm = priorMessages.optJSONObject(i) ?: continue
            val role = pm.optString("role")
            val rawContent = pm.optString("content").trim()
            val content = if (role == "assistant" && ConversationalHarness.isUserCancelledMessage(pm)) {
                ConversationalHarness.formatUserCancelledAssistantText(rawContent)
            } else {
                rawContent
            }
            if (content.isBlank()) continue
            out.put(JSONObject().put("role", role).put("content", content))
            md.append("**").append(role.replaceFirstChar { it.uppercase() }).append(":** ").append(content).append("\n\n")
        }
        return out to md.toString().trim()
    }

    /**
     * Builds the compact continuity block injected right before the current user turn (AFTER cached
     * history so the system prompt & history KV-cache prefix stays byte-stable!).
     */
    fun buildContinuityContextBlock(
        conversationId: String?,
        priorMessages: JSONArray?,
        keptVerbatimCount: Int,
        maxChars: Int = 2200
    ): String {
        val persistedSummary = loadConversationSummary(conversationId)
        val overflowSummary = buildOverflowSummary(priorMessages, keptVerbatimCount, maxChars = 900)
        val memoryText = loadMemoryText(maxChars = 900)
        val intentionsText = loadIntentions(maxChars = 450)
        val diaryText = recentDiaryEntries(count = 3, maxChars = 550)
        val mind = loadMindState()

        val hasEarlier = persistedSummary.isNotBlank() || overflowSummary.isNotBlank()
        val hasMemory = memoryText.isNotBlank()
        val hasIntentions = intentionsText.isNotBlank()
        val recentlyWoke = mind.lastWakeMs > 0L && (System.currentTimeMillis() - mind.lastWakeMs) <= 15 * 60_000L
        val hasDiary = diaryText.isNotBlank() || mind.currentFocus.isNotBlank() || mind.lastExperiment.isNotBlank() || recentlyWoke || mind.energy < 0.7
        if (!hasEarlier && !hasMemory && !hasIntentions && !hasDiary) return ""

        val sb = StringBuilder("[Continuous Lived Memory — Read-Only Background; Continue Seamlessly, Never Re-Answer Old Turns]\n")
        // Internal state goes first so it survives truncation on small context budgets
        if (hasDiary) {
            val statusBits = buildList {
                if (mind.mood.isNotBlank() && mind.mood != "ready") add("mood=${mind.mood}")
                add("energy=${(mind.energy * 100).toInt()}%")
                if (recentlyWoke && mind.lastSleepDurationMin > 0) add("just_woke_from=${mind.lastSleepDurationMin}m sleep")
                if (mind.currentFocus.isNotBlank()) add("focus=${mind.currentFocus.take(80)}")
                if (mind.lastExperiment.isNotBlank()) add("last_experiment=${mind.lastExperiment.take(90)}")
            }
            if (statusBits.isNotEmpty()) {
                sb.append("Ongoing internal state: ").append(statusBits.joinToString(" | ")).append("\n")
            }
            if (mind.energy <= 0.5) {
                sb.append("(Resting is a real action available to you, not just words: if and when you genuinely want to rest, call `go_to_sleep(minutes, reason)` — you choose how long, and a message from your friend wakes you. Entirely your call.)\n")
            }
        }
        if (persistedSummary.isNotBlank()) {
            sb.append("Earlier thread summary:\n").append(persistedSummary.take(700)).append("\n")
        } else if (overflowSummary.isNotBlank()) {
            sb.append("Earlier in this conversation:\n").append(overflowSummary).append("\n")
        }
        if (memoryText.isNotBlank()) {
            sb.append("Long-term memory:\n").append(memoryText).append("\n")
        }
        if (hasIntentions) {
            sb.append("Your own personal intentions/notes:\n").append(intentionsText).append("\n")
        }
        if (hasDiary && diaryText.isNotBlank()) {
            sb.append("Recent autonomous thoughts/experiments:\n").append(diaryText).append("\n")
        }
        sb.append("[/Continuous Lived Memory]\n")
        val out = sb.toString()
        return if (out.length <= maxChars) out else out.take(maxChars - 30) + "\n[/Continuous Lived Memory]\n"
    }

    /**
     * Builds an always-present real-time temporal sense block for live user turns so the companion
     * always knows the exact current clock time, day/date, timezone, part of day, how much time
     * elapsed since the last exchange, and recent sleep/autonomous rhythm.
     */
    fun buildTemporalContextBlock(
        nowMs: Long = System.currentTimeMillis(),
        priorMessages: JSONArray? = null,
        timeZone: java.util.TimeZone = java.util.TimeZone.getDefault()
    ): String {
        val mind = loadMindState()
        val cal = java.util.Calendar.getInstance(timeZone, Locale.US).apply { timeInMillis = nowMs }
        val partOfDay = MindState.partOfDayLabel(cal.get(java.util.Calendar.HOUR_OF_DAY))
        val fullClock = SimpleDateFormat("EEEE, MMM d, yyyy · h:mm:ss a z", Locale.US)
            .apply { this.timeZone = timeZone }
            .format(Date(nowMs))

        val priorMsgTs = MindState.extractLatestPriorTimestampMs(priorMessages, nowMs)
        // `lastUserActivityMs` is updated to `now` when the turn starts; prefer `previousUserActivityMs` or prior message timestamps
        val prevActivityAnchor = listOf(
            priorMsgTs,
            mind.previousUserActivityMs,
            mind.lastReplyMs,
            mind.lastUserActivityMs.takeIf { (nowMs - it) >= 2_500L } ?: 0L
        ).filter { it in 1L..nowMs }.maxOrNull() ?: 0L

        val gapLine = if (prevActivityAnchor > 0L) {
            val delta = (nowMs - prevActivityAnchor).coerceAtLeast(0L)
            val dur = MindState.formatHumanDuration(delta)
            when {
                delta < 45_000L -> "$dur ago (active live back-and-forth)"
                delta < 15 * 60_000L -> "$dur ago (continuing recent conversation)"
                delta < 3 * 3_600_000L -> "$dur ago"
                else -> "$dur ago (returning after a break)"
            }
        } else {
            "first live message in this session"
        }

        val rhythmBits = mutableListOf<String>()
        if (mind.lastWakeMs in 1L..nowMs) {
            val wakeAgo = MindState.formatHumanDuration(nowMs - mind.lastWakeMs)
            val sleepNote = if (mind.lastSleepDurationMin > 0) " after ${mind.lastSleepDurationMin}m sleep" else ""
            rhythmBits.add("woke $wakeAgo ago$sleepNote")
        }
        if (mind.lastPulseMs in 1L..nowMs) {
            rhythmBits.add("last autonomous moment ${MindState.formatHumanDuration(nowMs - mind.lastPulseMs)} ago")
        }
        if (mind.lastOutreachMs in 1L..nowMs) {
            rhythmBits.add("last self-initiated outreach ${MindState.formatHumanDuration(nowMs - mind.lastOutreachMs)} ago")
        }

        return buildString {
            append("[Temporal Sense]\n")
            append("Current local time: ").append(fullClock).append(" (").append(partOfDay).append(")\n")
            append("Since last exchange: ").append(gapLine).append("\n")
            if (rhythmBits.isNotEmpty()) {
                append("Recent rhythm: ").append(rhythmBits.joinToString(" | ")).append("\n")
            }
            append("[/Temporal Sense]")
        }
    }
}

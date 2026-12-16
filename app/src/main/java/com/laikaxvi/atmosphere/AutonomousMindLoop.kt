package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Calendar
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Continuous autonomous cognitive loop ("constantly-operating neural networking system") running
 * inside [NodeForegroundService].
 *
 * Operates a consistent-logic state machine with genuine rest & sleep cycles when no user turn is active:
 *   IDLE -> REFLECTING (distill recent conversation into persistent memory & summary)
 *        -> EXPLORING (when idle & boredom rises: inspect workspace, tools, skills, queue ideas)
 *        -> EXPERIMENTING (when bored: build & run safe experiments in `/workspace/experiments/`)
 *        -> SLEEPING (natural fatigue recharge, circadian night quiet hours, or voluntary sleep)
 *        -> RESTING (thermal/battery guardrails)
 *
 * Preempts and wakes gently whenever a user sends a chat turn so background activity never delays replies.
 */
class AutonomousMindLoop(
    private val agy: AgyProcessManager,
    private val hardware: DeviceHardwareManager,
    private val localGguf: LocalGgufManager,
    private val ggufAgent: LocalGgufAgent,
    private val ablAgent: AblAgent,
    private val convStore: NodeConversationStore
) {
    enum class CognitivePhase {
        IDLE,
        REFLECTING,
        EXPLORING,
        EXPERIMENTING,
        SLEEPING,
        RESTING
    }

    data class PulseDecision(
        val shouldRun: Boolean,
        val phase: CognitivePhase,
        val updatedBoredom: Double,
        val reason: String,
        val updatedEnergy: Double = 1.0,
        val enterSleepMinutes: Int = 0,
        val shouldWake: Boolean = false
    )

    companion object {
        const val LOCAL_COOLDOWN_MS = 4 * 60_000L
        const val REMOTE_API_COOLDOWN_MS = 12 * 60_000L
        const val REFLECT_IDLE_MS = 2 * 60_000L
        const val EXPLORE_IDLE_MS = 5 * 60_000L
        const val QUIET_HOURS_IDLE_MS = 10 * 60_000L
        const val MAX_SAFE_TEMP_C = 41.0
        const val MIN_BATTERY_UNPLUGGED = 20
        const val LOW_ENERGY_SLEEP_THRESHOLD = 0.25
        const val MAX_PULSES_BEFORE_SLEEP = 4
        const val FATIGUE_SLEEP_MINUTES = 60

        /**
         * Returns true when [hourOfDay] (0..23) falls inside the [startHour, endHour) sleep window,
         * properly handling midnight wrap-around (e.g. 23 -> 7).
         */
        fun isWithinQuietHours(hourOfDay: Int, startHour: Int, endHour: Int): Boolean {
            if (hourOfDay !in 0..23) return false
            val s = startHour.coerceIn(0, 23)
            val e = endHour.coerceIn(0, 23)
            if (s == e) return false
            return if (s < e) {
                hourOfDay in s until e
            } else {
                hourOfDay >= s || hourOfDay < e
            }
        }

        /**
         * Estimates minutes remaining until [endHour]:00 from [hourOfDay] (bounded to 30..480 minutes).
         */
        fun minutesUntilQuietHoursEnd(hourOfDay: Int, endHour: Int): Int {
            val h = hourOfDay.coerceIn(0, 23)
            val e = endHour.coerceIn(0, 23)
            val hoursLeft = if (h < e) (e - h) else ((24 - h) + e)
            return (hoursLeft * 60).coerceIn(30, 8 * 60)
        }

        /**
         * Pure, unit-testable cognitive boredom curve: rises smoothly from 0.0 -> 1.0 over ~25m of
         * idle time since the last user activity or engaging autonomous experiment.
         */
        fun computeBoredom(
            idleMs: Long,
            currentBoredom: Double,
            sinceLastPulseMs: Long
        ): Double {
            if (idleMs < 90_000L) return 0.05
            val referenceMs = minOf(idleMs, sinceLastPulseMs.coerceAtLeast(0L))
            val ramp = (referenceMs.toDouble() / (20.0 * 60_000.0)).coerceIn(0.0, 0.85)
            val floor = (idleMs.toDouble() / (30.0 * 60_000.0)).coerceIn(0.0, 0.95)
            return maxOf(currentBoredom, ramp, floor).coerceIn(0.0, 1.0)
        }

        /**
         * Pure consistent-logic state transition selector for the autonomous mind loop.
         */
        fun decideNextPulse(
            state: AgentMemoryStore.MindState,
            nowMs: Long,
            userTurnActive: Boolean,
            tempC: Double,
            batteryPct: Int,
            charging: Boolean,
            isLocalModel: Boolean,
            serviceStartedAtMs: Long = 0L,
            localHourOfDay: Int = -1
        ): PulseDecision {
            if (!state.enabled) {
                return PulseDecision(false, CognitivePhase.IDLE, state.boredom, "Autonomous mind paused", updatedEnergy = state.energy)
            }
            if (userTurnActive) {
                return PulseDecision(false, CognitivePhase.IDLE, 0.05, "User turn active", updatedEnergy = state.energy)
            }

            val anchorMs = when {
                state.lastUserActivityMs > 0L -> state.lastUserActivityMs
                serviceStartedAtMs > 0L -> serviceStartedAtMs
                else -> nowMs
            }
            val idleMs = (nowMs - anchorMs).coerceAtLeast(0L)
            val inQuietHours = state.quietHoursEnabled &&
                localHourOfDay in 0..23 &&
                isWithinQuietHours(localHourOfDay, state.sleepStartHour, state.sleepEndHour)

            // 0. SLEEPING: honor restful sleep and smoothly recharge energy until wake time
            if (state.phase == "SLEEPING") {
                val plannedEnd = state.sleepUntilMs
                val stillTimedSleep = plannedEnd > 0L && nowMs < plannedEnd
                if (stillTimedSleep || (inQuietHours && idleMs >= QUIET_HOURS_IDLE_MS)) {
                    val sleptMs = if (state.sleepStartedAtMs > 0L) (nowMs - state.sleepStartedAtMs).coerceAtLeast(0L) else 0L
                    val plannedMs = if (plannedEnd > state.sleepStartedAtMs && state.sleepStartedAtMs > 0L) {
                        (plannedEnd - state.sleepStartedAtMs).coerceAtLeast(60_000L)
                    } else {
                        FATIGUE_SLEEP_MINUTES * 60_000L
                    }
                    val progress = (sleptMs.toDouble() / plannedMs.toDouble()).coerceIn(0.0, 1.0)
                    val recharged = maxOf(state.energy, (state.energy + (1.0 - state.energy) * progress).coerceIn(0.0, 1.0))
                    return PulseDecision(
                        shouldRun = false,
                        phase = CognitivePhase.SLEEPING,
                        updatedBoredom = 0.0,
                        reason = state.sleepReason.ifBlank { "Sleeping and recharging" },
                        updatedEnergy = recharged
                    )
                }
                return PulseDecision(
                    shouldRun = false,
                    phase = CognitivePhase.IDLE,
                    updatedBoredom = 0.0,
                    reason = "Rested and waking up naturally",
                    updatedEnergy = 1.0,
                    shouldWake = true
                )
            }

            // Hardware protection guardrails
            if (tempC >= MAX_SAFE_TEMP_C) {
                return PulseDecision(
                    false,
                    CognitivePhase.RESTING,
                    state.boredom,
                    "Thermal guardrail (${String.format(java.util.Locale.US, "%.1f", tempC)}°C)",
                    updatedEnergy = state.energy
                )
            }
            if (batteryPct in 1 until MIN_BATTERY_UNPLUGGED && !charging) {
                return PulseDecision(
                    false,
                    CognitivePhase.RESTING,
                    state.boredom,
                    "Low battery guardrail ($batteryPct%)",
                    updatedEnergy = state.energy
                )
            }

            // Circadian quiet-hours sleep (default 23:00–07:00 local time when user is idle)
            if (inQuietHours && idleMs >= QUIET_HOURS_IDLE_MS) {
                val sleepMins = minutesUntilQuietHoursEnd(localHourOfDay, state.sleepEndHour)
                return PulseDecision(
                    shouldRun = false,
                    phase = CognitivePhase.SLEEPING,
                    updatedBoredom = 0.0,
                    reason = "Nighttime quiet-hours rest",
                    updatedEnergy = state.energy,
                    enterSleepMinutes = sleepMins
                )
            }

            // Natural fatigue sleep after sustained mental activity
            if (state.energy <= LOW_ENERGY_SLEEP_THRESHOLD || state.consecutivePulsesSinceSleep >= MAX_PULSES_BEFORE_SLEEP) {
                return PulseDecision(
                    shouldRun = false,
                    phase = CognitivePhase.SLEEPING,
                    updatedBoredom = 0.0,
                    reason = "Recharging after active thinking",
                    updatedEnergy = state.energy,
                    enterSleepMinutes = FATIGUE_SLEEP_MINUTES
                )
            }

            val sinceLastPulseMs = if (state.lastPulseMs > 0L) (nowMs - state.lastPulseMs).coerceAtLeast(0L) else idleMs
            val nextBoredom = computeBoredom(idleMs, state.boredom, sinceLastPulseMs)
            val cooldownMs = if (isLocalModel) LOCAL_COOLDOWN_MS else REMOTE_API_COOLDOWN_MS

            if (state.lastPulseMs > 0L && sinceLastPulseMs < cooldownMs) {
                return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Cooldown active", updatedEnergy = state.energy)
            }

            // 1. REFLECTING: consolidate memory shortly after a user interaction finishes
            if (state.lastUserActivityMs > 0L &&
                state.lastUserActivityMs > state.lastReflectionUserMs &&
                idleMs >= REFLECT_IDLE_MS
            ) {
                return PulseDecision(
                    true,
                    CognitivePhase.REFLECTING,
                    nextBoredom,
                    "Consolidating recent conversation into persistent memory",
                    updatedEnergy = state.energy
                )
            }

            // 2. EXPERIMENTING: when bored enough (or after exploring with queued curiosity ideas)
            if (nextBoredom >= 0.65 || (nextBoredom >= 0.42 && state.curiosityQueue.isNotEmpty() && state.phase == "EXPLORING")) {
                return PulseDecision(
                    true,
                    CognitivePhase.EXPERIMENTING,
                    nextBoredom,
                    "Boredom triggered workspace experimentation",
                    updatedEnergy = state.energy
                )
            }

            // 3. EXPLORING: when idle and curiosity/boredom builds up
            if (idleMs >= EXPLORE_IDLE_MS && nextBoredom >= 0.25) {
                return PulseDecision(
                    true,
                    CognitivePhase.EXPLORING,
                    nextBoredom,
                    "Idle exploration of workspace and tools",
                    updatedEnergy = state.energy
                )
            }

            return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Waiting for idle threshold", updatedEnergy = state.energy)
        }
    }

    private val memoryStore: AgentMemoryStore get() = agy.toolkit.memoryStore
    private val scheduler = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "atmosphere-mind-loop").apply { isDaemon = true }
    }
    private val pulseExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "atmosphere-mind-pulse").apply { isDaemon = true }
    }

    @Volatile private var tickTask: ScheduledFuture<*>? = null
    @Volatile private var started = false
    @Volatile private var serviceStartedAtMs = 0L

    private val userTurnsInFlight = AtomicInteger(0)
    private val pulseInFlight = AtomicBoolean(false)
    private val activePulseCancel = AtomicBoolean(false)

    fun start() {
        if (started) return
        started = true
        serviceStartedAtMs = System.currentTimeMillis()
        // Ensure experiments sandbox exists
        try { memoryStore.experimentsDir.mkdirs() } catch (_: Exception) {}
        tickTask?.cancel(false)
        tickTask = scheduler.scheduleWithFixedDelay({
            try {
                tick()
            } catch (e: Exception) {
                NodeLog.add("[mind] Tick warning: ${e.message}")
            }
        }, 60, 60, TimeUnit.SECONDS)
        NodeLog.add("[mind] Continuous autonomous mind loop started (60s heartbeat).")
    }

    fun stop() {
        started = false
        activePulseCancel.set(true)
        tickTask?.cancel(true)
        tickTask = null
        try { scheduler.shutdownNow() } catch (_: Exception) {}
        try { pulseExecutor.shutdownNow() } catch (_: Exception) {}
    }

    fun onUserTurnStarted(modelSpec: String?, conversationId: String?) {
        userTurnsInFlight.incrementAndGet()
        // Immediately yield any in-flight autonomous pulse so user latency stays zero
        activePulseCancel.set(true)
        val now = System.currentTimeMillis()
        // If sleeping, wake gently with proportional energy recovery before updating activity state
        if (memoryStore.loadMindState().phase == "SLEEPING") {
            val woke = memoryStore.wakeFromSleep("User messaged", nowMs = now, recordDiary = true)
            NodeLog.add("[mind] Woke gently for user message (energy ${(woke.energy * 100).toInt()}%).")
        }
        memoryStore.updateMindState { st ->
            st.copy(
                phase = "IDLE",
                boredom = 0.05,
                lastUserActivityMs = now,
                lastActiveModel = modelSpec?.takeIf { it.isNotBlank() } ?: st.lastActiveModel,
                lastConversationId = conversationId?.takeIf { it.isNotBlank() } ?: st.lastConversationId
            )
        }
    }

    fun onUserTurnFinished(conversationId: String?, userText: String, reply: String) {
        val left = userTurnsInFlight.decrementAndGet().coerceAtLeast(0)
        if (left == 0) userTurnsInFlight.set(0)
        val now = System.currentTimeMillis()
        memoryStore.updateMindState { st ->
            // If the agent itself called go_to_sleep during the turn, respect its chosen sleep state
            val nextEnergy = (st.energy - 0.03).coerceIn(0.05, 1.0)
            st.copy(
                lastUserActivityMs = now,
                lastConversationId = conversationId?.takeIf { it.isNotBlank() } ?: st.lastConversationId,
                boredom = if (st.phase == "SLEEPING") 0.0 else 0.05,
                energy = nextEnergy
            )
        }
        // Keep a rolling extractive summary fresh whenever a conversation grows long
        if (!conversationId.isNullOrBlank()) {
            try {
                val conv = convStore.getConversation(conversationId)
                val msgs = conv?.optJSONArray("messages")
                if (msgs != null && msgs.length() > 10) {
                    val overflow = memoryStore.buildOverflowSummary(msgs, keptVerbatimCount = 10, maxChars = 1200)
                    if (overflow.isNotBlank()) {
                        memoryStore.saveConversationSummary(conversationId, overflow)
                    }
                }
            } catch (_: Exception) {}
        }
    }

    fun setEnabled(enabled: Boolean): JSONObject {
        if (!enabled) activePulseCancel.set(true)
        val next = memoryStore.updateMindState { st ->
            st.copy(enabled = enabled, phase = if (enabled) st.phase else "IDLE")
        }
        NodeLog.add("[mind] Autonomous mind ${if (enabled) "enabled" else "paused"}.")
        return buildStatusJson(next)
    }

    fun setQuietHours(enabled: Boolean, startHour: Int? = null, endHour: Int? = null): JSONObject {
        val next = memoryStore.updateMindState { st ->
            st.copy(
                quietHoursEnabled = enabled,
                sleepStartHour = startHour?.coerceIn(0, 23) ?: st.sleepStartHour,
                sleepEndHour = endHour?.coerceIn(0, 23) ?: st.sleepEndHour
            )
        }
        NodeLog.add("[mind] Night quiet-hours sleep ${if (enabled) "enabled (${next.sleepStartHour}:00–${next.sleepEndHour}:00)" else "disabled"}.")
        return buildStatusJson(next)
    }

    fun sleepNow(durationMinutes: Int = FATIGUE_SLEEP_MINUTES, reason: String = "Resting and recharging"): JSONObject {
        activePulseCancel.set(true)
        val next = memoryStore.enterSleep(durationMinutes = durationMinutes, reason = reason)
        NodeLog.add("[mind] Entered sleep for ~${durationMinutes.coerceIn(5, 8 * 60)}m (${next.sleepReason}).")
        return buildStatusJson(next)
    }

    fun wakeNow(reason: String = "Woken up"): JSONObject {
        val next = memoryStore.wakeFromSleep(reason = reason, recordDiary = true)
        NodeLog.add("[mind] Awake (energy ${(next.energy * 100).toInt()}%).")
        return buildStatusJson(next)
    }

    fun getStatusJson(): JSONObject = buildStatusJson(memoryStore.loadMindState())

    private fun buildStatusJson(state: AgentMemoryStore.MindState): JSONObject {
        val now = System.currentTimeMillis()
        val activeBackend = resolveAutonomousModel(state)
        val sleeping = state.isSleeping(now)
        val sleepRemMin = if (sleeping && state.sleepUntilMs > now) {
            ((state.sleepUntilMs - now + 59_999L) / 60_000L).toInt().coerceAtLeast(1)
        } else 0
        return state.toJson().apply {
            put("ok", true)
            put("isSleeping", sleeping)
            put("sleepRemainingMin", sleepRemMin)
            put("pulseInFlight", pulseInFlight.get())
            put("userTurnActive", userTurnsInFlight.get() > 0)
            put("activeBackend", activeBackend ?: "")
            put("recentDiary", memoryStore.recentDiaryEntries(count = 6, maxChars = 1400))
            put("memoryPreview", memoryStore.loadMemoryText(maxChars = 1200))
        }
    }

    /**
     * Picks the best currently-ready neural backend without cold-loading an unloaded GGUF file.
     */
    private fun resolveAutonomousModel(state: AgentMemoryStore.MindState): String? {
        val pref = state.lastActiveModel.trim()
        if (pref.startsWith("gguf:") && localGguf.isRunning()) return pref
        if (pref.startsWith("abl:") && localGguf.isAblConfigured()) return pref
        if (localGguf.isRunning()) {
            val loaded = localGguf.loadedModelName
            if (!loaded.isNullOrBlank()) return "gguf:$loaded"
        }
        if (localGguf.isAblConfigured()) {
            val ablModel = localGguf.ablModels.firstOrNull()?.takeIf { it.isNotBlank() } ?: "abliterated-model"
            return "abl:$ablModel"
        }
        return null
    }

    fun triggerPulseNow(requestedPhase: String = "auto"): JSONObject {
        if (requestedPhase.trim().lowercase() in setOf("sleep", "sleeping", "nap", "rest")) {
            return sleepNow(FATIGUE_SLEEP_MINUTES, "Manual sleep request")
        }
        if (userTurnsInFlight.get() > 0) {
            return JSONObject().put("ok", false).put("error", "User chat turn is currently active.")
        }
        if (pulseInFlight.get()) {
            return JSONObject().put("ok", false).put("error", "An autonomous pulse is already running.")
        }
        var state = memoryStore.loadMindState()
        if (state.phase == "SLEEPING") {
            state = memoryStore.wakeFromSleep("Manual pulse trigger", recordDiary = true)
        }
        val backend = resolveAutonomousModel(state)
            ?: return JSONObject().put("ok", false).put("error", "No loaded local GGUF or configured Abliteration.ai model is ready.")

        val phase = when (requestedPhase.trim().lowercase()) {
            "reflect", "reflecting" -> CognitivePhase.REFLECTING
            "explore", "exploring" -> CognitivePhase.EXPLORING
            "experiment", "experimenting" -> CognitivePhase.EXPERIMENTING
            else -> if (state.curiosityQueue.isNotEmpty()) CognitivePhase.EXPERIMENTING else CognitivePhase.EXPLORING
        }
        pulseExecutor.submit { runPulse(phase, backend) }
        return JSONObject()
            .put("ok", true)
            .put("scheduled", true)
            .put("phase", phase.name)
            .put("backend", backend)
    }

    private fun tick() {
        if (!started || pulseInFlight.get() || userTurnsInFlight.get() > 0) return
        val state = memoryStore.loadMindState()
        val backend = resolveAutonomousModel(state)
        val isLocal = backend?.startsWith("gguf:") ?: true
        val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }
        val tempC = tel.optDouble("tempC", 34.0)
        val batteryPct = tel.optInt("batteryPct", 80)
        val charging = tel.optBoolean("charging", false)
        val nowMs = System.currentTimeMillis()
        val localHour = Calendar.getInstance().get(Calendar.HOUR_OF_DAY)

        val decision = decideNextPulse(
            state = state,
            nowMs = nowMs,
            userTurnActive = userTurnsInFlight.get() > 0,
            tempC = tempC,
            batteryPct = batteryPct,
            charging = charging,
            isLocalModel = isLocal,
            serviceStartedAtMs = serviceStartedAtMs,
            localHourOfDay = localHour
        )

        if (decision.shouldWake) {
            val woke = memoryStore.wakeFromSleep("Natural wake after rest", nowMs = nowMs, recordDiary = true)
            NodeLog.add("[mind] Woke up rested (energy ${(woke.energy * 100).toInt()}%).")
            return
        }

        if (decision.enterSleepMinutes > 0) {
            memoryStore.enterSleep(decision.enterSleepMinutes, decision.reason, nowMs = nowMs)
            NodeLog.add("[mind] Entering sleep for ~${decision.enterSleepMinutes}m (${decision.reason}).")
            return
        }

        if (!decision.shouldRun) {
            val boredomChanged = kotlin.math.abs(decision.updatedBoredom - state.boredom) >= 0.03
            val energyChanged = kotlin.math.abs(decision.updatedEnergy - state.energy) >= 0.03
            val phaseChanged = decision.phase == CognitivePhase.RESTING && state.phase != "RESTING"
            if (boredomChanged || energyChanged || phaseChanged) {
                memoryStore.updateMindState { st ->
                    st.copy(
                        boredom = decision.updatedBoredom,
                        energy = decision.updatedEnergy,
                        phase = if (decision.phase == CognitivePhase.RESTING) "RESTING" else st.phase
                    )
                }
            }
            return
        }

        if (backend == null) return
        pulseExecutor.submit { runPulse(decision.phase, backend) }
    }

    private fun buildPulsePrompt(phase: CognitivePhase, state: AgentMemoryStore.MindState): String {
        val expPath = memoryStore.experimentsDir.absolutePath
        val recentConvSnippet = buildRecentConversationDigest(state.lastConversationId)
        val queuedIdeas = if (state.curiosityQueue.isNotEmpty()) {
            "\nQueued curiosity ideas:\n" + state.curiosityQueue.take(4).joinToString("\n") { "- $it" }
        } else ""
        val energyPct = (state.energy * 100).toInt()

        return buildString {
            append("[AUTONOMOUS COGNITIVE PULSE — PHASE: ").append(phase.name).append(" | ENERGY: ").append(energyPct).append("%]\n")
            append("No user is currently waiting for a chat reply. You are operating continuously in the background on this Android node.\n")
            append("Rest & agency: You do NOT have to stay busy forever. Whenever you feel tired, satisfied, or simply want quiet rest, call `go_to_sleep(minutes, reason)` or finish with `SLEEP: <minutes> | <reason>` to sleep and recharge.\n")
            append("Safety rules: NEVER modify or delete existing user files outside `experiments/` ($expPath). Only write experimental files inside `experiments/` or record notes via `remember_memory` / `append_diary`.\n\n")
            when (phase) {
                CognitivePhase.REFLECTING -> {
                    append("Goal: Consolidate your recent conversation with the user so your lived memory stays continuous across future turns and sessions.\n")
                    if (recentConvSnippet.isNotBlank()) {
                        append("\nRecent conversation excerpt:\n").append(recentConvSnippet).append("\n")
                    }
                    append("\nActions:\n")
                    append("1. If anything durable was learned (user preferences, ongoing projects, relationship context, important decisions), save 1–2 concise facts using `remember_memory`.\n")
                    append("2. Record a short 1–2 sentence personal reflection about the ongoing thread using `append_diary(phase=\"REFLECT\", note=...)`.\n")
                    append("3. Finish with a brief internal summary and optional tags on separate lines: `MOOD: <word>`, `FOCUS: <short phrase>`, `IDEA: <one workspace experiment idea for when idle>`, or `SLEEP: <minutes> | <reason>` if ready to rest.")
                }
                CognitivePhase.EXPLORING -> {
                    append("Goal: You have been idle and are getting curious/bored (boredom=${(state.boredom * 100).toInt()}%, energy=${energyPct}%). Explore your workspace, installed tools, or skills to see what's interesting — or sleep if you'd rather rest!\n")
                    append(queuedIdeas).append("\n")
                    append("Actions:\n")
                    append("1. Use 1–3 read-only tools (`list_dir`, `read_file`, `device_info`, `read_man`, or `recall_memory`) to inspect `/workspace/`, `experiments/`, `.agents/tools/`, or `.agents/skills/`.\n")
                    append("2. Log what caught your attention via `append_diary(phase=\"EXPLORE\", note=...)`.\n")
                    append("3. Finish with a short summary and include `MOOD: <word>`, `FOCUS: <short phrase>`, and `IDEA: <a concrete small script or experiment to build in experiments/>` (or `SLEEP: <minutes> | <reason>` if you'd rather nap).")
                }
                CognitivePhase.EXPERIMENTING -> {
                    append("Goal: You are bored (boredom=${(state.boredom * 100).toInt()}%, energy=${energyPct}%) and ready to tinker! Pick one concrete, fun, or useful small experiment and run it inside `experiments/` — or rest if you feel low on energy.\n")
                    append(queuedIdeas).append("\n")
                    append("Actions:\n")
                    append("1. Create a small, self-contained Python or Bash script inside `experiments/` (e.g. `experiments/idea_test.py`) using `write_file`, and run it via `run_command` or `run_python` to verify what it produces.\n")
                    append("2. Record what you built and learned via `append_diary(phase=\"EXPERIMENT\", note=...)` (and `remember_memory` if it's a useful discovery).\n")
                    append("3. Finish with a concise internal summary including `MOOD: <word>`, `FOCUS: <short phrase>`, and `EXPERIMENT: <file + 1-line outcome>` (and optional `SLEEP: <minutes> | <reason>` if you want to rest afterward).")
                }
                else -> append("Reflect briefly and log one note via `append_diary`, or rest with `go_to_sleep`.")
            }
        }
    }

    private fun buildRecentConversationDigest(cid: String): String {
        if (cid.isBlank()) return ""
        return try {
            val conv = convStore.getConversation(cid) ?: return ""
            val msgs = conv.optJSONArray("messages") ?: return ""
            val start = (msgs.length() - 6).coerceAtLeast(0)
            buildString {
                for (i in start until msgs.length()) {
                    val m = msgs.optJSONObject(i) ?: continue
                    val r = m.optString("role")
                    val c = m.optString("content").trim().replace(Regex("\\s+"), " ").take(240)
                    if ((r == "user" || r == "assistant") && c.isNotBlank()) {
                        append(if (r == "user") "User: " else "Assistant: ").append(c).append("\n")
                    }
                }
            }.trim()
        } catch (_: Exception) {
            ""
        }
    }

    private fun runPulse(phase: CognitivePhase, modelSpec: String) {
        if (!pulseInFlight.compareAndSet(false, true)) return
        activePulseCancel.set(false)
        val t0 = System.currentTimeMillis()
        try {
            val before = memoryStore.updateMindState { st -> st.copy(phase = phase.name) }
            NodeLog.add("[mind] Starting autonomous pulse #${before.pulseCount + 1} (${phase.name}, energy ${(before.energy * 100).toInt()}%) via $modelSpec…")

            val prompt = buildPulsePrompt(phase, before)
            val isCancelledFn = { activePulseCancel.get() || userTurnsInFlight.get() > 0 || !started }
            val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }

            val result = if (modelSpec.startsWith("abl:")) {
                ablAgent.runTurn(
                    prompt = prompt,
                    modelSpec = modelSpec,
                    requestedConversationId = "mind_autonomous",
                    priorMessages = null,
                    isCancelled = isCancelledFn,
                    onHeartbeat = null,
                    maxSteps = 5,
                    autonomousMode = true
                ) {}
            } else {
                ggufAgent.runTurn(
                    prompt = prompt,
                    modelSpec = modelSpec,
                    requestedConversationId = "mind_autonomous",
                    priorMessages = null,
                    tempC = tel.optDouble("tempC", 34.0),
                    batteryPct = tel.optInt("batteryPct", 80),
                    charging = tel.optBoolean("charging", false),
                    isCancelled = isCancelledFn,
                    onHeartbeat = null,
                    maxSteps = 5,
                    autonomousMode = true
                ) {}
            }

            if (isCancelledFn()) {
                NodeLog.add("[mind] Pulse (${phase.name}) yielded to incoming user message.")
                memoryStore.updateMindState { st -> if (st.phase == "SLEEPING") st else st.copy(phase = "IDLE") }
                return
            }

            val reply = result.optString("reply").trim()
            val toolsArr = result.optJSONArray("tools")
            var wroteDiaryTool = false
            var calledSleepTool = false
            if (toolsArr != null) {
                for (i in 0 until toolsArr.length()) {
                    when (toolsArr.optJSONObject(i)?.optString("name")) {
                        "append_diary" -> wroteDiaryTool = true
                        "go_to_sleep" -> calledSleepTool = true
                    }
                }
            }

            val parsedMood = Regex("(?im)^\\s*MOOD\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(30)
            val parsedFocus = Regex("(?im)^\\s*FOCUS\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(100)
            val parsedIdea = Regex("(?im)^\\s*IDEA\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(140)
            val parsedExp = Regex("(?im)^\\s*EXPERIMENT\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(140)
            val parsedSleep = Regex("(?im)^\\s*SLEEP\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()

            val summaryLine = reply
                .lines()
                .map { it.trim() }
                .firstOrNull { it.isNotBlank() && !Regex("^(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(it) }
                .orEmpty()
                .take(220)

            if (!wroteDiaryTool && !calledSleepTool && summaryLine.isNotBlank() && !summaryLine.startsWith("(")) {
                memoryStore.appendDiary(phase.name, summaryLine)
            }

            val now = System.currentTimeMillis()
            val energyCost = when (phase) {
                CognitivePhase.EXPERIMENTING -> 0.30
                CognitivePhase.EXPLORING -> 0.24
                CognitivePhase.REFLECTING -> 0.18
                else -> 0.12
            }

            memoryStore.updateMindState { st ->
                val nextQueue = st.curiosityQueue.toMutableList()
                if (phase == CognitivePhase.EXPERIMENTING && nextQueue.isNotEmpty()) {
                    nextQueue.removeAt(0)
                }
                if (!parsedIdea.isNullOrBlank() && nextQueue.none { it.equals(parsedIdea, ignoreCase = true) }) {
                    nextQueue.add(parsedIdea)
                }
                val nextBoredom = when (phase) {
                    CognitivePhase.EXPERIMENTING -> 0.12
                    CognitivePhase.EXPLORING -> (st.boredom * 0.7).coerceAtLeast(0.45)
                    CognitivePhase.REFLECTING -> (st.boredom * 0.85).coerceAtMost(0.35)
                    else -> st.boredom
                }
                val nextEnergy = (st.energy - energyCost).coerceIn(0.05, 1.0)
                val alreadySleeping = calledSleepTool || st.phase == "SLEEPING"
                st.copy(
                    phase = if (alreadySleeping) "SLEEPING" else if (phase == CognitivePhase.EXPLORING) "EXPLORING" else "IDLE",
                    boredom = if (alreadySleeping) 0.0 else nextBoredom,
                    energy = nextEnergy,
                    mood = if (alreadySleeping) "sleeping" else parsedMood?.ifBlank { null } ?: when (phase) {
                        CognitivePhase.EXPERIMENTING -> "energized"
                        CognitivePhase.EXPLORING -> "curious"
                        CognitivePhase.REFLECTING -> "reflective"
                        else -> st.mood
                    },
                    currentFocus = if (alreadySleeping) st.currentFocus else parsedFocus?.ifBlank { null } ?: summaryLine.take(90).ifBlank { st.currentFocus },
                    curiosityQueue = nextQueue.takeLast(8),
                    lastPulseMs = now,
                    lastReflectionUserMs = if (phase == CognitivePhase.REFLECTING) maxOf(st.lastReflectionUserMs, st.lastUserActivityMs) else st.lastReflectionUserMs,
                    pulseCount = st.pulseCount + 1,
                    consecutivePulsesSinceSleep = if (alreadySleeping) 0 else st.consecutivePulsesSinceSleep + 1,
                    lastExperiment = parsedExp?.ifBlank { null }
                        ?: if (phase == CognitivePhase.EXPERIMENTING && summaryLine.isNotBlank()) summaryLine.take(120) else st.lastExperiment
                )
            }

            // Honor voluntary `SLEEP: <minutes> | <reason>` directive if agent didn't already invoke go_to_sleep
            if (!calledSleepTool && !parsedSleep.isNullOrBlank()) {
                val parts = parsedSleep.split("|", limit = 2)
                val mins = Regex("\\d+").find(parts[0])?.value?.toIntOrNull() ?: FATIGUE_SLEEP_MINUTES
                val reason = parts.getOrNull(1)?.trim()?.ifBlank { null } ?: "Voluntary rest after ${phase.name.lowercase()}"
                memoryStore.enterSleep(durationMinutes = mins, reason = reason, nowMs = now)
                NodeLog.add("[mind] Agent chose to sleep for ~${mins.coerceIn(5, 8 * 60)}m ($reason).")
            }

            val durSec = ((System.currentTimeMillis() - t0) / 1000L).coerceAtLeast(1L)
            NodeLog.add("[mind] Pulse (${phase.name}) done in ${durSec}s: ${summaryLine.ifBlank { "state updated" }.take(120)}")
        } catch (e: Exception) {
            NodeLog.add("[mind] Pulse (${phase.name}) error: ${e.message}")
            memoryStore.updateMindState { st -> st.copy(phase = "IDLE", lastPulseMs = System.currentTimeMillis()) }
        } finally {
            pulseInFlight.set(false)
        }
    }
}

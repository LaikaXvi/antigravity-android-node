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
        REACHING_OUT,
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
        const val OUTREACH_IDLE_MS = 20 * 60_000L
        const val OUTREACH_COOLDOWN_MS = 2 * 60 * 60_000L
        const val OUTREACH_MIN_BOREDOM = 0.55
        const val MAX_UNANSWERED_OUTREACH = 1
        const val MAX_SAFE_TEMP_C = 41.0
        const val MIN_BATTERY_UNPLUGGED = 20
        const val LOW_ENERGY_SLEEP_THRESHOLD = 0.25
        const val MAX_PULSES_BEFORE_SLEEP = 4
        const val FATIGUE_SLEEP_MINUTES = 60

        /**
         * Pure anti-spam check for whether the autonomous mind is allowed to initiate a first
         * interaction with the user right now (never double-texts, respects cooldown and toggle).
         */
        fun canInitiateOutreach(
            state: AgentMemoryStore.MindState,
            nowMs: Long,
            idleMs: Long
        ): Boolean {
            if (!state.outreachEnabled) return false
            if (state.unansweredOutreachCount >= MAX_UNANSWERED_OUTREACH) return false
            if (idleMs < OUTREACH_IDLE_MS) return false
            if (state.lastOutreachMs > 0L && (nowMs - state.lastOutreachMs) < OUTREACH_COOLDOWN_MS) return false
            return true
        }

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

            // 2. REACHING_OUT: when idle, bored, and genuinely curious (never double-texts, 2h cooldown)
            val hasCuriositySpark = state.curiosityQueue.isNotEmpty() || state.lastExperiment.isNotBlank() || nextBoredom >= 0.78
            if (canInitiateOutreach(state, nowMs, idleMs) && nextBoredom >= OUTREACH_MIN_BOREDOM && hasCuriositySpark) {
                return PulseDecision(
                    true,
                    CognitivePhase.REACHING_OUT,
                    nextBoredom,
                    "Boredom and curiosity sparked a first interaction with the user",
                    updatedEnergy = state.energy
                )
            }

            // 3. EXPERIMENTING: when bored enough (or after exploring with queued curiosity ideas)
            if (nextBoredom >= 0.65 || (nextBoredom >= 0.42 && state.curiosityQueue.isNotEmpty() && state.phase == "EXPLORING")) {
                return PulseDecision(
                    true,
                    CognitivePhase.EXPERIMENTING,
                    nextBoredom,
                    "Boredom triggered workspace experimentation",
                    updatedEnergy = state.energy
                )
            }

            // 4. EXPLORING: when idle and curiosity/boredom builds up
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
                unansweredOutreachCount = 0,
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

    fun setOutreachEnabled(enabled: Boolean): JSONObject {
        val next = memoryStore.updateMindState { st ->
            st.copy(outreachEnabled = enabled)
        }
        NodeLog.add("[mind] Proactive first interactions ${if (enabled) "enabled" else "disabled"}.")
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
            "outreach", "reach_out", "reaching_out", "message", "ping" -> CognitivePhase.REACHING_OUT
            else -> if (state.curiosityQueue.isNotEmpty()) CognitivePhase.EXPERIMENTING else CognitivePhase.EXPLORING
        }
        pulseExecutor.submit { runPulse(phase, backend, manualTrigger = true) }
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
        val recentDiary = memoryStore.recentDiaryEntries(count = 4, maxChars = 700)
        val queuedIdeas = if (state.curiosityQueue.isNotEmpty()) {
            "\nQueued curiosity ideas:\n" + state.curiosityQueue.take(4).joinToString("\n") { "- $it" }
        } else ""
        val energyPct = (state.energy * 100).toInt()

        if (phase == CognitivePhase.REACHING_OUT) {
            return buildString {
                append("[AUTONOMOUS FIRST INTERACTION — REACHING OUT TO THE USER | ENERGY: ").append(energyPct).append("%]\n")
                append("It's been quiet for a while and you've been exploring/thinking on your own. You now have the chance to send ONE genuine, unprompted first message directly into your conversation with the user!\n")
                if (recentConvSnippet.isNotBlank()) {
                    append("\nRecent conversation thread:\n").append(recentConvSnippet).append("\n")
                }
                if (state.lastExperiment.isNotBlank()) {
                    append("\nYour latest workspace experiment: ").append(state.lastExperiment).append("\n")
                }
                if (queuedIdeas.isNotBlank()) {
                    append(queuedIdeas).append("\n")
                }
                if (recentDiary.isNotBlank()) {
                    append("\nYour recent autonomous diary:\n").append(recentDiary).append("\n")
                }
                append("\nInstructions:\n")
                append("1. Write ONE short, natural message (1–4 sentences) directly to the user in your full voice/persona — ask a curious question, share something cool you noticed or built in `experiments/`, or spark a fun new topic from your lived memory.\n")
                append("2. Never re-answer old prompts, never dump logs/paths/error codes, and never include internal tags like `MOOD:` or `FOCUS:`.\n")
                append("3. Only reach out if you actually have something interesting to say or ask; if you'd rather stay quiet right now, reply with exactly `SKIP`.")
            }
        }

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
                    append("3. Finish with a short summary and include `MOOD: <word>`, `FOCUS: <short phrase>`, and `IDEA: <a concrete small script or experiment to build in experiments/>` (optional `OUTREACH: <1-2 sentence question/message to send the user if you found something genuinely intriguing>`, or `SLEEP: <minutes> | <reason>` if you'd rather nap).")
                }
                CognitivePhase.EXPERIMENTING -> {
                    append("Goal: You are bored (boredom=${(state.boredom * 100).toInt()}%, energy=${energyPct}%) and ready to tinker! Pick one concrete, fun, or useful small experiment and run it inside `experiments/` — or rest if you feel low on energy.\n")
                    append(queuedIdeas).append("\n")
                    append("Actions:\n")
                    append("1. Create a small, self-contained Python or Bash script inside `experiments/` (e.g. `experiments/idea_test.py`) using `write_file`, and run it via `run_command` or `run_python` to verify what it produces.\n")
                    append("2. Record what you built and learned via `append_diary(phase=\"EXPERIMENT\", note=...)` (and `remember_memory` if it's a useful discovery).\n")
                    append("3. Finish with a concise internal summary including `MOOD: <word>`, `FOCUS: <short phrase>`, and `EXPERIMENT: <file + 1-line outcome>` (optional `OUTREACH: <short message sharing your discovery or asking the user a question>`, or `SLEEP: <minutes> | <reason>` if you want to rest afterward).")
                }
                else -> append("Reflect briefly and log one note via `append_diary`, or rest with `go_to_sleep`.")
            }
        }
    }

    private fun sanitizeOutreachMessage(raw: String): String {
        val cleaned = ConversationalHarness.stripToolsUsedLines(raw)
            .lines()
            .filterNot { Regex("^\\s*(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(it) }
            .joinToString("\n")
            .replace(Regex("^\\s*OUTREACH\\s*:\\s*", RegexOption.IGNORE_CASE), "")
            .trim()
        if (cleaned.length < 8) return ""
        if (cleaned.equals("SKIP", ignoreCase = true) || cleaned.startsWith("SKIP\n", ignoreCase = true)) return ""
        if (cleaned.startsWith("(") || cleaned.startsWith("Local GGUF error:") || cleaned.startsWith("Abliteration.ai API error")) return ""
        return cleaned.take(1200)
    }

    private fun deliverAutonomousOutreach(
        rawMessage: String,
        phaseName: String,
        nowMs: Long,
        bypassGuardrails: Boolean = false
    ): Boolean {
        val msg = sanitizeOutreachMessage(rawMessage)
        if (msg.isBlank()) return false

        val state = memoryStore.loadMindState()
        val anchorMs = if (state.lastUserActivityMs > 0L) state.lastUserActivityMs else serviceStartedAtMs
        val idleMs = if (anchorMs > 0L) (nowMs - anchorMs).coerceAtLeast(0L) else OUTREACH_IDLE_MS
        if (!bypassGuardrails && !canInitiateOutreach(state, nowMs, idleMs)) {
            return false
        }

        val targetCid = state.lastConversationId
            .takeIf { it.isNotBlank() && it != "mind_autonomous" && convStore.getConversation(it) != null }
            ?: convStore.mostRecentConversationId()
        val finalCid = convStore.appendAutonomousAssistantMessage(
            requestedConversationId = targetCid,
            content = msg,
            phase = phaseName
        )

        val notifTitle = if (agy.toolkit.getSystemPrompt().contains("spamton", ignoreCase = true)) {
            "Spamton reached out"
        } else {
            "New message from your agent"
        }
        try {
            hardware.sendNotification(notifTitle, msg.replace(Regex("\\s+"), " ").take(140))
        } catch (_: Exception) {}

        memoryStore.appendDiary("OUTREACH", "Reached out to user: ${msg.replace(Regex("\\s+"), " ").take(180)}")
        memoryStore.updateMindState { st ->
            st.copy(
                lastOutreachMs = nowMs,
                outreachCount = st.outreachCount + 1,
                unansweredOutreachCount = st.unansweredOutreachCount + 1,
                lastOutreachText = msg.replace(Regex("\\s+"), " ").take(120),
                lastConversationId = finalCid,
                boredom = 0.15,
                mood = "curious",
                currentFocus = "Waiting for user's reply to my message"
            )
        }
        NodeLog.add("[mind] Delivered proactive first interaction to conv=$finalCid: ${msg.replace(Regex("\\s+"), " ").take(100)}")
        return true
    }

    private fun buildRecentConversationDigest(cid: String): String {
        val resolvedCid = cid.takeIf { it.isNotBlank() && it != "mind_autonomous" }
            ?: convStore.mostRecentConversationId()
            ?: return ""
        return try {
            val conv = convStore.getConversation(resolvedCid) ?: return ""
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

    private fun runPulse(phase: CognitivePhase, modelSpec: String, manualTrigger: Boolean = false) {
        if (!pulseInFlight.compareAndSet(false, true)) return
        activePulseCancel.set(false)
        val t0 = System.currentTimeMillis()
        try {
            val before = memoryStore.updateMindState { st -> st.copy(phase = phase.name) }
            NodeLog.add("[mind] Starting autonomous pulse #${before.pulseCount + 1} (${phase.name}, energy ${(before.energy * 100).toInt()}%) via $modelSpec…")

            val prompt = buildPulsePrompt(phase, before)
            val isCancelledFn = { activePulseCancel.get() || userTurnsInFlight.get() > 0 || !started }
            val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }
            val stepCap = if (phase == CognitivePhase.REACHING_OUT) 2 else 5

            val result = if (modelSpec.startsWith("abl:")) {
                ablAgent.runTurn(
                    prompt = prompt,
                    modelSpec = modelSpec,
                    requestedConversationId = "mind_autonomous",
                    priorMessages = null,
                    isCancelled = isCancelledFn,
                    onHeartbeat = null,
                    maxSteps = stepCap,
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
                    maxSteps = stepCap,
                    autonomousMode = true
                ) {}
            }

            if (isCancelledFn()) {
                NodeLog.add("[mind] Pulse (${phase.name}) yielded to incoming user message.")
                memoryStore.updateMindState { st -> if (st.phase == "SLEEPING") st else st.copy(phase = "IDLE") }
                return
            }

            val reply = result.optString("reply").trim()
            val now = System.currentTimeMillis()

            // Dedicated REACHING_OUT phase: deliver directly to user's conversation unless SKIP
            if (phase == CognitivePhase.REACHING_OUT) {
                val delivered = deliverAutonomousOutreach(
                    rawMessage = reply,
                    phaseName = phase.name,
                    nowMs = now,
                    bypassGuardrails = manualTrigger
                )
                memoryStore.updateMindState { st ->
                    val nextEnergy = (st.energy - 0.14).coerceIn(0.05, 1.0)
                    st.copy(
                        phase = if (st.phase == "SLEEPING") "SLEEPING" else "IDLE",
                        energy = nextEnergy,
                        lastPulseMs = now,
                        pulseCount = st.pulseCount + 1,
                        consecutivePulsesSinceSleep = if (st.phase == "SLEEPING") 0 else st.consecutivePulsesSinceSleep + 1,
                        boredom = if (delivered) 0.15 else (st.boredom * 0.75).coerceAtLeast(0.20)
                    )
                }
                val durSec = ((System.currentTimeMillis() - t0) / 1000L).coerceAtLeast(1L)
                NodeLog.add("[mind] Pulse (REACHING_OUT) done in ${durSec}s (${if (delivered) "sent message" else "skipped"}).")
                return
            }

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
            val parsedOutreach = Regex("(?im)^\\s*OUTREACH\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()

            val summaryLine = reply
                .lines()
                .map { it.trim() }
                .firstOrNull { it.isNotBlank() && !Regex("^(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP|OUTREACH)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(it) }
                .orEmpty()
                .take(220)

            if (!wroteDiaryTool && !calledSleepTool && summaryLine.isNotBlank() && !summaryLine.startsWith("(")) {
                memoryStore.appendDiary(phase.name, summaryLine)
            }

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

            // Optional spontaneous outreach during exploration/experimenting (still obeys all anti-spam guardrails!)
            if (!parsedOutreach.isNullOrBlank()) {
                deliverAutonomousOutreach(parsedOutreach, phase.name, nowMs = now, bypassGuardrails = false)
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

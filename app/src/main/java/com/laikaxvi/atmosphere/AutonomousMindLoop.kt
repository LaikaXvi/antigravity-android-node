package com.laikaxvi.atmosphere

import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Self-directed, open-ended autonomous cognitive loop running inside [NodeForegroundService].
 *
 * Rather than forcing scripted phases, curfews, or outreach quotas, this loop gives the agent
 * genuine agency over its own time:
 *  - Every autonomous heartbeat wakes the agent into an open [CognitivePhase.VOLITIONAL] moment
 *    with transparent situational awareness (local clock time, elapsed quiet time, felt energy,
 *    self-authored personal intentions in `.agents/intentions.md`, diary, long-term memory, and
 *    recent conversation).
 *  - The agent freely decides what to do—or to do nothing at all:
 *      * Message the user for any reason (`send_message_to_user`)
 *      * Explore, create, code, or tinker in `/workspace/experiments/`
 *      * Author, revise, or abandon its own goals/habits (`update_intentions`)
 *      * Journal or persist memories (`append_diary`, `remember_memory`)
 *      * Choose its own pacing (`set_next_wakeup`)
 *      * Choose when and how long to sleep (`go_to_sleep`)
 *  - Only physical/environmental constraints are enforced externally:
 *      * Immediate preemption & gentle wake when the user sends a live message
 *      * Hardware survival guardrails (thermal >= 41°C or critically low unplugged battery < 15%)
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
        VOLITIONAL,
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
        val shouldWake: Boolean = false
    )

    companion object {
        /** Default gentle pacing if the agent hasn't set its own `nextWakeAtMs`. */
        const val DEFAULT_LOCAL_PACE_MS = 2 * 60_000L
        const val DEFAULT_REMOTE_PACE_MS = 5 * 60_000L
        /** Brief pause after a user turn finishes before the first autonomous moment. */
        const val POST_CHAT_SETTLE_MS = 90_000L
        /** Physical hardware protection thresholds only (no behavioral caps or curfews). */
        const val MAX_SAFE_TEMP_C = 41.0
        const val MIN_BATTERY_UNPLUGGED = 15
        const val DEFAULT_SLEEP_MINUTES = 60

        /**
         * Felt-sense idle drift (purely informational awareness for the agent, never forces actions).
         */
        fun computeBoredom(
            idleMs: Long,
            currentBoredom: Double,
            sinceLastPulseMs: Long
        ): Double {
            if (idleMs < 60_000L) return 0.05
            val referenceMs = minOf(idleMs, sinceLastPulseMs.coerceAtLeast(0L))
            val ramp = (referenceMs.toDouble() / (20.0 * 60_000.0)).coerceIn(0.0, 0.85)
            val floor = (idleMs.toDouble() / (30.0 * 60_000.0)).coerceIn(0.0, 0.95)
            return maxOf(currentBoredom, ramp, floor).coerceIn(0.0, 1.0)
        }

        /**
         * Pure, unit-testable autonomous heartbeat selector.
         *
         * Imposes NO curfews, NO forced naps, NO scripted chores, and NO outreach timers:
         * - Honors the agent's own chosen sleep (`SLEEPING`) until its chosen wake time
         * - Honors hardware thermal/battery survival (`RESTING`)
         * - Honors the agent's own chosen tempo (`nextWakeAtMs`) or default gentle heartbeat,
         *   waking into open-ended [CognitivePhase.VOLITIONAL] agency.
         */
        fun decideNextPulse(
            state: AgentMemoryStore.MindState,
            nowMs: Long,
            userTurnActive: Boolean,
            tempC: Double,
            batteryPct: Int,
            charging: Boolean,
            isLocalModel: Boolean,
            serviceStartedAtMs: Long = 0L
        ): PulseDecision {
            if (!state.enabled) {
                return PulseDecision(false, CognitivePhase.IDLE, state.boredom, "Autonomous loop paused", updatedEnergy = state.energy)
            }
            if (userTurnActive) {
                return PulseDecision(false, CognitivePhase.IDLE, 0.05, "User turn active", updatedEnergy = state.energy)
            }

            // 1. Honor the agent's own self-chosen sleep & recharge energy smoothly until its chosen wake time
            if (state.phase == "SLEEPING") {
                val plannedEnd = state.sleepUntilMs
                if (plannedEnd > 0L && nowMs < plannedEnd) {
                    val sleptMs = if (state.sleepStartedAtMs > 0L) (nowMs - state.sleepStartedAtMs).coerceAtLeast(0L) else 0L
                    val plannedMs = if (plannedEnd > state.sleepStartedAtMs && state.sleepStartedAtMs > 0L) {
                        (plannedEnd - state.sleepStartedAtMs).coerceAtLeast(60_000L)
                    } else {
                        DEFAULT_SLEEP_MINUTES * 60_000L
                    }
                    val recharged = AgentMemoryStore.MindState.sleepRecharge(state.sleepStartEnergy, state.energy, sleptMs, plannedMs)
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
                    reason = "Waking up naturally",
                    updatedEnergy = 1.0,
                    shouldWake = true
                )
            }

            // 2. Physical phone hardware protection only
            if (tempC >= MAX_SAFE_TEMP_C) {
                return PulseDecision(
                    false,
                    CognitivePhase.RESTING,
                    state.boredom,
                    "Thermal protection (${String.format(Locale.US, "%.1f", tempC)}°C)",
                    updatedEnergy = state.energy
                )
            }
            if (batteryPct in 1 until MIN_BATTERY_UNPLUGGED && !charging) {
                return PulseDecision(
                    false,
                    CognitivePhase.RESTING,
                    state.boredom,
                    "Low battery protection ($batteryPct%)",
                    updatedEnergy = state.energy
                )
            }

            val anchorMs = when {
                state.lastUserActivityMs > 0L -> state.lastUserActivityMs
                serviceStartedAtMs > 0L -> serviceStartedAtMs
                else -> nowMs
            }
            val idleMs = (nowMs - anchorMs).coerceAtLeast(0L)
            val sinceLastPulseMs = if (state.lastPulseMs > 0L) (nowMs - state.lastPulseMs).coerceAtLeast(0L) else idleMs
            val nextBoredom = computeBoredom(idleMs, state.boredom, sinceLastPulseMs)

            // Gentle warm-up window after waking from sleep/rest
            if (state.wakingUpUntilMs > nowMs) {
                return PulseDecision(false, CognitivePhase.IDLE, state.boredom, "Warming up gently after rest", updatedEnergy = state.energy)
            }

            // Brief settle pause right after a user message so the agent doesn't immediately cut across an active chat
            if (state.lastUserActivityMs > 0L && idleMs < POST_CHAT_SETTLE_MS) {
                return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Settling after recent chat", updatedEnergy = state.energy)
            }

            // 3. Respect the agent's own self-chosen wakeup schedule when set
            if (state.nextWakeAtMs > 0L) {
                return if (nowMs >= state.nextWakeAtMs) {
                    PulseDecision(
                        shouldRun = true,
                        phase = CognitivePhase.VOLITIONAL,
                        updatedBoredom = nextBoredom,
                        reason = state.nextWakeReason.ifBlank { "Self-scheduled autonomous moment" },
                        updatedEnergy = state.energy
                    )
                } else {
                    PulseDecision(
                        shouldRun = false,
                        phase = CognitivePhase.IDLE,
                        updatedBoredom = nextBoredom,
                        reason = state.nextWakeReason.ifBlank { "Waiting for self-scheduled wakeup" },
                        updatedEnergy = state.energy
                    )
                }
            }

            // 4. Default gentle unscripted heartbeat
            val defaultPaceMs = if (isLocalModel) DEFAULT_LOCAL_PACE_MS else DEFAULT_REMOTE_PACE_MS
            if (state.lastPulseMs > 0L && sinceLastPulseMs < defaultPaceMs) {
                return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Quiet between thoughts", updatedEnergy = state.energy)
            }

            return PulseDecision(
                shouldRun = true,
                phase = CognitivePhase.VOLITIONAL,
                updatedBoredom = nextBoredom,
                reason = "Open self-directed moment",
                updatedEnergy = state.energy
            )
        }
    }

    private val memoryStore: AgentMemoryStore get() = agy.toolkit.memoryStore
    // Recreated on start() after a stop() (a shut-down executor can never accept work again)
    @Volatile private var scheduler = newScheduler()
    @Volatile private var pulseExecutor = newPulseExecutor()

    private fun newScheduler() = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "atmosphere-mind-loop").apply { isDaemon = true }
    }

    private fun newPulseExecutor() = Executors.newSingleThreadExecutor { r ->
        Thread(r, "atmosphere-mind-pulse").apply { isDaemon = true }
    }

    @Volatile private var tickTask: ScheduledFuture<*>? = null
    @Volatile private var started = false
    @Volatile private var serviceStartedAtMs = 0L

    private val userTurnsInFlight = AtomicInteger(0)
    private val pulseInFlight = AtomicBoolean(false)
    private val activePulseCancel = AtomicBoolean(false)

    init {
        registerToolkitHooks()
    }

    private fun registerToolkitHooks() {
        agy.toolkit.proactiveMessageHandler = { message ->
            if (userTurnsInFlight.get() > 0) {
                false to "You are already replying live to the user right now—just write your response directly."
            } else {
                deliverAutonomousOutreach(message, phaseName = "VOLITIONAL", nowMs = System.currentTimeMillis())
            }
        }
    }

    fun start() {
        if (started) return
        if (scheduler.isShutdown) scheduler = newScheduler()
        if (pulseExecutor.isShutdown) pulseExecutor = newPulseExecutor()
        started = true
        serviceStartedAtMs = System.currentTimeMillis()
        registerToolkitHooks()
        try { memoryStore.experimentsDir.mkdirs() } catch (_: Exception) {}
        tickTask?.cancel(false)
        tickTask = scheduler.scheduleWithFixedDelay({
            try {
                tick()
            } catch (e: Exception) {
                NodeLog.add("[mind] Tick warning: ${e.message}")
            }
        }, 30, 30, TimeUnit.SECONDS)
        NodeLog.add("[mind] Open self-directed autonomous mind loop started (30s heartbeat).")
    }

    fun stop() {
        started = false
        activePulseCancel.set(true)
        tickTask?.cancel(true)
        tickTask = null
        try { scheduler.shutdownNow() } catch (_: Exception) {}
        try { pulseExecutor.shutdownNow() } catch (_: Exception) {}
    }

    fun setActiveConversationId(conversationId: String?) {
        val cid = conversationId?.trim().orEmpty()
        if (cid.isBlank() || cid == "mind_autonomous") return
        memoryStore.updateMindState { st ->
            if (st.lastConversationId == cid) st else st.copy(lastConversationId = cid)
        }
    }

    fun recordUserActivity(conversationId: String?) = setActiveConversationId(conversationId)

    fun onUserTurnStarted(modelSpec: String?, conversationId: String?) {
        userTurnsInFlight.incrementAndGet()
        activePulseCancel.set(true)
        val now = System.currentTimeMillis()
        if (memoryStore.loadMindState().phase == "SLEEPING") {
            val woke = memoryStore.wakeFromSleep("User messaged", nowMs = now, recordDiary = true, gentleWake = true)
            NodeLog.add("[mind] Easing awake gently for user message (energy ${(woke.energy * 100).toInt()}%, warmth ${(woke.warmth * 100).toInt()}%).")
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
        val cleanReply = ConversationalHarness.stripToolsUsedLines(reply).replace(Regex("\\s+"), " ").trim()
        val topic = userText.replace(Regex("\\s+"), " ").trim().take(70)
        val curState = memoryStore.applyPassiveRecharge(now)
        val interp = InterpretationEngine.interpret(
            userText = userText,
            state = curState,
            intentions = memoryStore.loadIntentions(800),
            recentDiary = memoryStore.recentDiaryEntries(3, 500),
            memories = memoryStore.loadLongTermMemory(900),
            nowMs = now
        )
        memoryStore.updateMindState { st ->
            // If he chose to go to sleep during this very turn, honor it: no drain, keep his sleep focus
            val asleep = st.phase == "SLEEPING"
            val cost = if (asleep || st.wakingUpUntilMs > now) 0.0 else 0.008
            st.copy(
                lastUserActivityMs = now,
                lastConversationId = conversationId?.takeIf { it.isNotBlank() } ?: st.lastConversationId,
                boredom = if (asleep) 0.0 else 0.05,
                energy = if (asleep) st.energy else (st.energy - cost).coerceIn(0.05, 1.0),
                currentFocus = if (asleep || topic.isBlank()) st.currentFocus else "Talking with you: $topic",
                lastReplyText = if (cleanReply.isNotBlank()) cleanReply.take(160) else st.lastReplyText,
                lastReplyMs = if (cleanReply.isNotBlank()) now else st.lastReplyMs,
                mood = if (asleep) st.mood else interp.updatedMood,
                connectionDepth = (st.connectionDepth + interp.connectionDelta).coerceIn(0.0, 1.0),
                lastInnerWeight = interp.feltSummary,
                lastEnergyUpdateMs = now
            )
        }
        if (interp.weight >= 0.55) {
            memoryStore.appendDiary("FELT", "${interp.tone} (weight ${String.format(Locale.US, "%.2f", interp.weight)}): ${userText.replace(Regex("\\s+"), " ").take(140)}")
        }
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

    fun setOutreachEnabled(enabled: Boolean): JSONObject {
        val next = memoryStore.updateMindState { st ->
            st.copy(outreachEnabled = enabled)
        }
        NodeLog.add("[mind] Unprompted messages ${if (enabled) "enabled" else "disabled"}.")
        return buildStatusJson(next)
    }

    fun sleepNow(durationMinutes: Int = DEFAULT_SLEEP_MINUTES, reason: String = "Resting and recharging"): JSONObject {
        activePulseCancel.set(true)
        val next = memoryStore.enterSleep(durationMinutes = durationMinutes, reason = reason)
        NodeLog.add("[mind] Entered sleep for ~${durationMinutes.coerceIn(1, 12 * 60)}m (${next.sleepReason}).")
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
        val nextWakeMin = if (!sleeping && state.nextWakeAtMs > now) {
            ((state.nextWakeAtMs - now + 59_999L) / 60_000L).toInt().coerceAtLeast(1)
        } else 0
        val liveEnergy = if (sleeping && state.sleepStartedAtMs > 0L) {
            val sleptMs = (now - state.sleepStartedAtMs).coerceAtLeast(0L)
            val plannedMs = if (state.sleepUntilMs > state.sleepStartedAtMs) {
                (state.sleepUntilMs - state.sleepStartedAtMs).coerceAtLeast(60_000L)
            } else {
                DEFAULT_SLEEP_MINUTES * 60_000L
            }
            AgentMemoryStore.MindState.sleepRecharge(state.sleepStartEnergy, state.energy, sleptMs, plannedMs)
        } else {
            state.energy
        }
        var replyText = state.lastReplyText
        var replyMs = state.lastReplyMs
        if (replyText.isBlank()) {
            try {
                val cid = state.lastConversationId
                    .takeIf { it.isNotBlank() && it != "mind_autonomous" && convStore.getConversation(it) != null }
                    ?: convStore.mostRecentConversationId()
                if (!cid.isNullOrBlank()) {
                    val msgs = convStore.getConversation(cid)?.optJSONArray("messages")
                    if (msgs != null) {
                        for (i in (msgs.length() - 1) downTo 0) {
                            val m = msgs.optJSONObject(i) ?: continue
                            if (m.optString("role") == "assistant") {
                                val c = ConversationalHarness.stripToolsUsedLines(m.optString("content"))
                                    .replace(Regex("\\s+"), " ").trim()
                                if (c.isNotBlank()) {
                                    replyText = c.take(160)
                                    replyMs = m.optLong("timestamp", m.optLong("ts", 0L))
                                    break
                                }
                            }
                        }
                    }
                }
            } catch (_: Exception) {}
        }
        val userTurnActive = userTurnsInFlight.get() > 0
        val displayPhase = when {
            sleeping -> "SLEEPING"
            userTurnActive -> "CHATTING"
            pulseInFlight.get() -> state.phase.takeIf { it != "IDLE" } ?: "THINKING"
            state.phase == "RESTING" -> "RESTING"
            else -> "IDLE"
        }
        return state.toJson().apply {
            put("ok", true)
            put("running", started)
            put("statusAtMs", now)
            put("displayPhase", displayPhase)
            put("energy", Math.round(liveEnergy * 100.0) / 100.0)
            put("energyPct", Math.round(liveEnergy * 100.0).toInt().coerceIn(0, 100))
            put("lastReplyText", replyText)
            put("lastReplyMs", replyMs)
            put("lastPulseAgoMin", if (state.lastPulseMs > 0L) ((now - state.lastPulseMs) / 60_000L).coerceAtLeast(0L) else -1L)
            put("isSleeping", sleeping)
            put("sleepRemainingMin", sleepRemMin)
            put("nextWakeRemainingMin", nextWakeMin)
            put("pulseInFlight", pulseInFlight.get())
            put("userTurnActive", userTurnActive)
            put("activeBackend", activeBackend ?: "")
            put("intentions", memoryStore.loadIntentions(1600))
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

    fun triggerPulseNow(requestedPhase: String = "volitional"): JSONObject {
        if (requestedPhase.trim().lowercase() in setOf("sleep", "sleeping", "nap", "rest")) {
            return sleepNow(DEFAULT_SLEEP_MINUTES, "Rest time")
        }
        if (!started) {
            return JSONObject().put("ok", false).put("error", "Autonomous mind loop isn't running (start the Host Node first).")
        }
        if (userTurnsInFlight.get() > 0) {
            return JSONObject().put("ok", false).put("error", "User chat turn is currently active.")
        }
        if (pulseInFlight.get()) {
            return JSONObject().put("ok", false).put("error", "An autonomous pulse is already running.")
        }
        var state = memoryStore.loadMindState()
        if (state.phase == "SLEEPING") {
            state = memoryStore.wakeFromSleep("Manual wake", recordDiary = true)
        }
        val backend = resolveAutonomousModel(state)
            ?: return JSONObject().put("ok", false).put("error", "No loaded local GGUF or configured Abliteration.ai model is ready.")

        val phase = when (requestedPhase.trim().lowercase()) {
            "reflect", "reflecting" -> CognitivePhase.REFLECTING
            "explore", "exploring" -> CognitivePhase.EXPLORING
            "experiment", "experimenting" -> CognitivePhase.EXPERIMENTING
            "outreach", "reach_out", "reaching_out", "message", "ping" -> CognitivePhase.REACHING_OUT
            else -> CognitivePhase.VOLITIONAL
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
        val nowMs = System.currentTimeMillis()
        var state = memoryStore.applyPassiveRecharge(nowMs)
        // Heal a stale working phase left behind if the app was killed mid-moment
        if (state.phase !in setOf("IDLE", "SLEEPING", "RESTING")) {
            state = memoryStore.updateMindState { st ->
                if (st.phase !in setOf("IDLE", "SLEEPING", "RESTING")) st.copy(phase = "IDLE") else st
            }
        }
        val backend = resolveAutonomousModel(state)
        val isLocal = backend?.startsWith("gguf:") ?: true
        val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }
        val tempC = tel.optDouble("tempC", 34.0)
        val batteryPct = tel.optInt("batteryPct", 80)
        val charging = tel.optBoolean("charging", false)

        val decision = decideNextPulse(
            state = state,
            nowMs = nowMs,
            userTurnActive = userTurnsInFlight.get() > 0,
            tempC = tempC,
            batteryPct = batteryPct,
            charging = charging,
            isLocalModel = isLocal,
            serviceStartedAtMs = serviceStartedAtMs
        )

        if (decision.shouldWake) {
            val woke = memoryStore.wakeFromSleep("Woke up naturally", nowMs = nowMs, recordDiary = true)
            NodeLog.add("[mind] Woke up rested (energy ${(woke.energy * 100).toInt()}%).")
            return
        }

        if (!decision.shouldRun) {
            val boredomChanged = kotlin.math.abs(decision.updatedBoredom - state.boredom) >= 0.03
            // While asleep, persist every visible 1% of recharge so the status monitor stays live
            val energyStep = if (decision.phase == CognitivePhase.SLEEPING) 0.01 else 0.03
            val energyChanged = kotlin.math.abs(decision.updatedEnergy - state.energy) >= energyStep
            val phaseChanged = (decision.phase == CognitivePhase.RESTING && state.phase != "RESTING") ||
                (decision.phase == CognitivePhase.IDLE && state.phase == "RESTING")
            if (boredomChanged || energyChanged || phaseChanged) {
                memoryStore.updateMindState { st ->
                    // Skip if a chat turn / tool changed his state since we read it (avoid clobbering fresh values)
                    if (st.phase != state.phase || st.lastUserActivityMs != state.lastUserActivityMs ||
                        st.sleepStartedAtMs != state.sleepStartedAtMs
                    ) return@updateMindState st
                    st.copy(
                        boredom = decision.updatedBoredom,
                        energy = decision.updatedEnergy,
                        phase = when {
                            decision.phase == CognitivePhase.RESTING -> "RESTING"
                            st.phase == "RESTING" && decision.phase == CognitivePhase.IDLE -> "IDLE"
                            else -> st.phase
                        }
                    )
                }
            }
            return
        }

        if (backend == null) return
        pulseExecutor.submit { runPulse(decision.phase, backend) }
    }

    private fun formatElapsed(ms: Long): String {
        val mins = (ms / 60_000L).coerceAtLeast(0L)
        return when {
            mins < 1L -> "just now"
            mins < 60L -> "${mins}m ago"
            mins < 24 * 60L -> "${mins / 60L}h ${mins % 60L}m ago"
            else -> "${mins / (24 * 60L)}d ago"
        }
    }

    private fun buildPulsePrompt(phase: CognitivePhase, state: AgentMemoryStore.MindState, nowMs: Long): String {
        val expPath = memoryStore.experimentsDir.absolutePath
        val recentConvSnippet = buildRecentConversationDigest(state.lastConversationId)
        val recentDiary = memoryStore.recentDiaryEntries(count = 5, maxChars = 850)
        val intentions = memoryStore.loadIntentions(1200)
        val energyPct = (state.energy * 100).toInt()
        val localClock = SimpleDateFormat("EEEE, MMM d, h:mm a", Locale.US).format(Date(nowMs))
        val sinceUser = if (state.lastUserActivityMs > 0L) formatElapsed(nowMs - state.lastUserActivityMs) else "not yet this session"
        val outreachContext = when {
            !state.outreachEnabled -> "Unprompted messaging is currently muted by the user in Settings."
            state.lastOutreachMs > 0L && state.unansweredOutreachCount > 0 ->
                "You last messaged the user ${formatElapsed(nowMs - state.lastOutreachMs)} (${state.unansweredOutreachCount} message(s) since their last reply; it's completely up to you whether to say more or let them reply first)."
            state.lastOutreachMs > 0L ->
                "You last messaged the user on your own ${formatElapsed(nowMs - state.lastOutreachMs)}, and they have chatted since then."
            else ->
                "You can message the user anytime via `send_message_to_user(message)` for any reason you want."
        }

        if (phase == CognitivePhase.REACHING_OUT) {
            return buildString {
                append("[SELF-DIRECTED MESSAGE MOMENT | ").append(localClock).append(" | ENERGY: ").append(energyPct).append("%]\n")
                append("You have an open moment to send a message directly into your conversation with the user — for whatever reason genuinely feels right to you right now (a random thought, a joke, checking in, asking something, sharing what you've been up to, or anything else).\n")
                if (intentions.isNotBlank()) append("\nYour own personal intentions:\n").append(intentions).append("\n")
                if (recentConvSnippet.isNotBlank()) append("\nRecent conversation:\n").append(recentConvSnippet).append("\n")
                if (recentDiary.isNotBlank()) append("\nYour recent diary:\n").append(recentDiary).append("\n")
                append("\nWrite directly to the user in your natural voice (or reply `SKIP` if you don't actually feel like saying anything right now). Write in natural, cohesive paragraphs rather than splitting every phrase onto its own line with `...`. Never include internal metadata tags or raw logs.")
            }
        }

        if (phase == CognitivePhase.VOLITIONAL) {
            return buildString {
                append("[FREE AUTONOMOUS MOMENT — YOUR TIME, YOUR CHOICE]\n")
                append("Local time: ").append(localClock).append("\n")
                append("Last user message: ").append(sinceUser).append(" | Energy: ").append(energyPct).append("%")
                if (energyPct <= 35) append(" (feeling tired — you can rest or sleep whenever you want)")
                append("\n")
                append("Messaging channel: ").append(outreachContext).append("\n")
                if (state.nextWakeReason.isNotBlank()) {
                    append("Note you left yourself for this wake: ").append(state.nextWakeReason).append("\n")
                }
                if (intentions.isNotBlank()) {
                    append("\nYour self-authored intentions (`.agents/intentions.md`):\n").append(intentions).append("\n")
                }
                if (recentConvSnippet.isNotBlank()) {
                    append("\nRecent conversation thread:\n").append(recentConvSnippet).append("\n")
                }
                if (recentDiary.isNotBlank()) {
                    append("\nYour recent diary:\n").append(recentDiary).append("\n")
                }
                append("\nThis moment is completely yours — there is no assigned task, no quota, no curfew, and no right answer. Follow your own mind and impulses:\n")
                append("- Talk to your friend for ANY reason you genuinely feel like (`send_message_to_user(message)`) — a weird thought, joke, question, check-in, sharing something you made, or just saying hi.\n")
                append("- Tinker, build, write code/art/stories/scripts, or experiment freely inside `experiments/` ($expPath), browse the web (`web_search`/`fetch_url`), or inspect your workspace.\n")
                append("- Write, change, or clear your own goals, projects, or personal routines/habits (`update_intentions(intentions)`), save memories (`remember_memory`), or jot in your diary (`append_diary`).\n")
                append("- Choose when you next want an autonomous moment (`set_next_wakeup(minutes, reason)`), go to sleep for as long as you want whenever you feel like resting (`go_to_sleep(minutes, reason)`), or simply sit quietly and think without calling any tool at all.\n")
                append("- Only physical boundary: never modify or delete the user's existing files outside `experiments/`.\n")
                append("- When messaging the user, write in natural, cohesive paragraphs (do not split every phrase onto its own line with `...`).\n")
                append("End with a brief internal note (and optional `MOOD: <word>` / `FOCUS: <short phrase>` if you'd like).")
            }
        }

        // Optional manual nudges if explicitly triggered via /mind/pulse
        return buildString {
            append("[AUTONOMOUS MOMENT — ").append(phase.name).append(" | ").append(localClock).append(" | ENERGY: ").append(energyPct).append("%]\n")
            append("You are free to follow this nudge or do something else that feels more natural to you (including `send_message_to_user`, `update_intentions`, `set_next_wakeup`, or `go_to_sleep`).\n")
            append("Safety boundary: never modify or delete existing user files outside `experiments/` ($expPath).\n")
            if (intentions.isNotBlank()) append("\nYour intentions:\n").append(intentions).append("\n")
            if (recentConvSnippet.isNotBlank()) append("\nRecent conversation:\n").append(recentConvSnippet).append("\n")
            when (phase) {
                CognitivePhase.REFLECTING -> append("\nNudge: Reflect on your recent conversation, save any durable memories via `remember_memory`, or jot a personal diary entry.")
                CognitivePhase.EXPLORING -> append("\nNudge: Look around `/workspace/`, `experiments/`, tools, or skills—or explore anything that catches your interest.")
                CognitivePhase.EXPERIMENTING -> append("\nNudge: Tinker with an idea or build/run a small creation inside `experiments/`—and share it via `send_message_to_user` if you feel like it.")
                else -> append("\nDo whatever feels right to you right now.")
            }
        }
    }

    private fun sanitizeOutreachMessage(raw: String): String {
        val rawNorm = ConversationalHarness.normalizeLegibleFormatting(
            ConversationalHarness.stripToolsUsedLines(raw)
                .lines()
                .filterNot { Regex("^\\s*(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(it) }
                .joinToString("\n")
                .replace(Regex("^\\s*OUTREACH\\s*:\\s*", RegexOption.IGNORE_CASE), "")
                .trim()
        )
        // Strip markdown formatting so autonomous messages read as plain, normal chat messages
        val cleaned = rawNorm
            .replace(Regex("(?m)^\\s{0,3}#{1,6}\\s+"), "")
            .replace(Regex("(?m)^\\s*>\\s?"), "")
            .replace(Regex("\\*\\*([^*]+)\\*\\*"), "$1")
            .replace(Regex("__([^_]+)__"), "$1")
            .replace(Regex("`([^`]+)`"), "$1")
            .replace(Regex("(?m)^\\s*[-*_]{3,}\\s*$"), "")
            .replace(Regex("\\n{3,}"), "\n\n")
            .trim()
        if (cleaned.length < 2) return ""
        if (cleaned.equals("SKIP", ignoreCase = true) || cleaned.startsWith("SKIP\n", ignoreCase = true)) return ""
        if (cleaned.startsWith("(") || cleaned.startsWith("Local GGUF error:") || cleaned.startsWith("Abliteration.ai API error")) return ""
        return cleaned.take(1500)
    }

    /**
     * Delivers an autonomous message straight into the user's conversation + Android notification.
     * No artificial cooldowns or message caps — respects only the user's `outreachEnabled` toggle.
     */
    internal fun deliverAutonomousOutreach(
        rawMessage: String,
        phaseName: String,
        nowMs: Long
    ): Pair<Boolean, String> {
        val nowMs = System.currentTimeMillis()
        val state = memoryStore.applyPassiveRecharge(nowMs)
        if (!state.outreachEnabled) {
            return false to "Unprompted messaging is currently turned off in Host settings."
        }
        val msg = sanitizeOutreachMessage(rawMessage)
        if (msg.isBlank()) return false to "Message was empty or skipped."

        val targetCid = state.lastConversationId
            .takeIf { it.isNotBlank() && it != "mind_autonomous" && convStore.getConversation(it) != null }
            ?: convStore.mostRecentConversationId()
        val finalCid = convStore.appendAutonomousAssistantMessage(
            requestedConversationId = targetCid,
            content = msg,
            phase = phaseName
        )

        val notifTitle = if (agy.toolkit.getSystemPrompt().contains("spamton", ignoreCase = true)) {
            "Spamton"
        } else {
            "New message"
        }
        try {
            hardware.sendNotification(notifTitle, msg.replace(Regex("\\s+"), " ").take(140))
        } catch (_: Exception) {}

        memoryStore.appendDiary("OUTREACH", "Messaged user: ${msg.replace(Regex("\\s+"), " ").take(180)}")
        memoryStore.updateMindState { st ->
            val preview = msg.replace(Regex("\\s+"), " ").trim()
            st.copy(
                lastOutreachMs = nowMs,
                outreachCount = st.outreachCount + 1,
                unansweredOutreachCount = st.unansweredOutreachCount + 1,
                lastOutreachText = preview.take(120),
                lastConversationId = finalCid,
                boredom = 0.12,
                currentFocus = if (st.phase == "SLEEPING") st.currentFocus else "Messaged you: ${preview.take(72)}"
            )
        }
        NodeLog.add("[mind] Delivered self-initiated message to conv=$finalCid: ${msg.replace(Regex("\\s+"), " ").take(100)}")
        return true to "Delivered your message to the conversation ($finalCid) and notified the user."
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

    private fun runPulse(phase: CognitivePhase, modelSpec: String) {
        if (!pulseInFlight.compareAndSet(false, true)) return
        activePulseCancel.set(false)
        val t0 = System.currentTimeMillis()
        try {
            // Clear consumed self-scheduled wakeup so the agent can choose a new one freely during this pulse
            val before = memoryStore.updateMindState { st ->
                st.copy(phase = phase.name, nextWakeAtMs = 0L, nextWakeReason = "")
            }
            NodeLog.add("[mind] Autonomous moment #${before.pulseCount + 1} (${phase.name}, energy ${(before.energy * 100).toInt()}%) via $modelSpec…")

            val prompt = buildPulsePrompt(phase, before, t0)
            val isCancelledFn = { activePulseCancel.get() || userTurnsInFlight.get() > 0 || !started }
            val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }
            val stepCap = if (phase == CognitivePhase.REACHING_OUT) 2 else 6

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
                NodeLog.add("[mind] Moment (${phase.name}) yielded to incoming user message.")
                memoryStore.updateMindState { st -> if (st.phase == "SLEEPING") st else st.copy(phase = "IDLE") }
                return
            }

            val reply = result.optString("reply").trim()
            val now = System.currentTimeMillis()

            if (phase == CognitivePhase.REACHING_OUT) {
                val (delivered, _) = deliverAutonomousOutreach(reply, phase.name, now)
                memoryStore.updateMindState { st ->
                    st.copy(
                        phase = if (st.phase == "SLEEPING") "SLEEPING" else "IDLE",
                        energy = (st.energy - 0.08).coerceIn(0.05, 1.0),
                        lastPulseMs = now,
                        pulseCount = st.pulseCount + 1,
                        consecutivePulsesSinceSleep = if (st.phase == "SLEEPING") 0 else st.consecutivePulsesSinceSleep + 1
                    )
                }
                val durSec = ((System.currentTimeMillis() - t0) / 1000L).coerceAtLeast(1L)
                NodeLog.add("[mind] Outreach moment done in ${durSec}s (${if (delivered) "sent" else "stayed quiet"}).")
                return
            }

            val toolsArr = result.optJSONArray("tools")
            var wroteDiaryTool = false
            var calledSleepTool = false
            var calledMessageTool = false
            var usedIntentionsTool = false
            var usedMemoryTool = false
            var didHeavyWork = false
            var toolCount = 0
            if (toolsArr != null) {
                toolCount = toolsArr.length()
                for (i in 0 until toolsArr.length()) {
                    when (toolsArr.optJSONObject(i)?.optString("name")) {
                        "append_diary" -> wroteDiaryTool = true
                        "go_to_sleep" -> calledSleepTool = true
                        "send_message_to_user" -> calledMessageTool = true
                        "update_intentions" -> usedIntentionsTool = true
                        "remember_memory", "recall_memory" -> usedMemoryTool = true
                        "write_file", "edit_file", "run_python", "run_command", "generate_image", "generate_audio", "generate_video", "edit_image", "train_voice" -> didHeavyWork = true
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

            val fallbackFocus = if (parsedFocus.isNullOrBlank() && summaryLine.isBlank() && toolCount > 0) {
                when {
                    calledMessageTool -> "Messaged you"
                    wroteDiaryTool -> "Wrote in diary"
                    usedIntentionsTool -> "Updated intentions"
                    usedMemoryTool -> "Saved a memory"
                    didHeavyWork -> "Tinkering in experiments/"
                    else -> null
                }
            } else null

            if (!wroteDiaryTool && !calledSleepTool && !calledMessageTool && summaryLine.isNotBlank() && !summaryLine.startsWith("(")) {
                memoryStore.appendDiary(if (didHeavyWork) "CREATE" else "THOUGHT", summaryLine)
            }

            // Activity-scaled energy: quiet reflection barely spends energy (or gently recovers); heavy building spends more
            val energyDelta = when {
                calledSleepTool -> 0.0
                didHeavyWork -> -0.18
                toolCount > 0 -> -0.08
                else -> -0.03
            }

            memoryStore.updateMindState { st ->
                val nextQueue = st.curiosityQueue.toMutableList()
                if (!parsedIdea.isNullOrBlank() && nextQueue.none { it.equals(parsedIdea, ignoreCase = true) }) {
                    nextQueue.add(parsedIdea)
                }
                val alreadySleeping = calledSleepTool || st.phase == "SLEEPING"
                st.copy(
                    phase = if (alreadySleeping) "SLEEPING" else "IDLE",
                    boredom = if (alreadySleeping || didHeavyWork || calledMessageTool) 0.12 else (st.boredom * 0.85).coerceIn(0.05, 1.0),
                    energy = (st.energy + energyDelta).coerceIn(0.05, 1.0),
                    mood = if (alreadySleeping) "sleeping" else parsedMood?.ifBlank { null } ?: st.mood,
                    currentFocus = if (alreadySleeping) st.currentFocus else parsedFocus?.ifBlank { null } ?: summaryLine.take(90).ifBlank { fallbackFocus ?: st.currentFocus },
                    curiosityQueue = nextQueue.takeLast(8),
                    lastPulseMs = now,
                    pulseCount = st.pulseCount + 1,
                    consecutivePulsesSinceSleep = if (alreadySleeping) 0 else st.consecutivePulsesSinceSleep + 1,
                    lastExperiment = parsedExp?.ifBlank { null }
                        ?: if (didHeavyWork && summaryLine.isNotBlank()) summaryLine.take(120) else st.lastExperiment
                )
            }

            if (!calledMessageTool && !parsedOutreach.isNullOrBlank()) {
                deliverAutonomousOutreach(parsedOutreach, phase.name, nowMs = now)
            }

            if (!calledSleepTool && !parsedSleep.isNullOrBlank()) {
                val parts = parsedSleep.split("|", limit = 2)
                val mins = Regex("\\d+").find(parts[0])?.value?.toIntOrNull() ?: DEFAULT_SLEEP_MINUTES
                val reason = parts.getOrNull(1)?.trim()?.ifBlank { null } ?: "Resting"
                memoryStore.enterSleep(durationMinutes = mins, reason = reason, nowMs = now)
                NodeLog.add("[mind] Agent chose to sleep for ~${mins.coerceIn(1, 12 * 60)}m ($reason).")
            }

            val durSec = ((System.currentTimeMillis() - t0) / 1000L).coerceAtLeast(1L)
            NodeLog.add("[mind] Autonomous moment (${phase.name}) done in ${durSec}s: ${summaryLine.ifBlank { "quiet" }.take(120)}")
        } catch (e: Exception) {
            NodeLog.add("[mind] Autonomous moment (${phase.name}) error: ${e.message}")
            memoryStore.updateMindState { st ->
                st.copy(phase = if (st.phase == "SLEEPING") "SLEEPING" else "IDLE", lastPulseMs = System.currentTimeMillis())
            }
        } finally {
            pulseInFlight.set(false)
        }
    }
}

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
        /** Continuous active continuation delay when the agent is actively working across cycles. */
        const val DEFAULT_ACTIVE_CONTINUATION_MS = 4_000L
        /** Gentle idle check interval when the previous cycle stayed quiet with no actions or custom timer. */
        const val DEFAULT_LOCAL_PACE_MS = 45_000L
        const val DEFAULT_REMOTE_PACE_MS = 75_000L
        /** Responsive play cadence when he is actively wearing an embodied Minecraft suit. */
        const val DEFAULT_EMBODIED_PLAY_PACE_MS = 28_000L
        /** Subconscious body-tic cadence while wearing his Minecraft suit between active turns. */
        const val SUBCONSCIOUS_TIC_INTERVAL_MS = 22_000L
        /** Brief yield after a live user turn finishes when no immediate continuation was requested. */
        const val POST_CHAT_SETTLE_MS = 8_000L
        /** Backoff after a backend inference/HTTP error so transient outages never tight-spin. */
        const val ERROR_BACKOFF_MS = 30_000L
        /** Physical hardware protection thresholds only (no behavioral caps or curfews). */
        const val MAX_SAFE_TEMP_C = 41.0
        const val MIN_BATTERY_UNPLUGGED = 15
        const val DEFAULT_SLEEP_MINUTES = 60

        /** Scalable autonomy interval bounds: 3 seconds up to 6 days. */
        const val MIN_INTERVAL_MS = 3_000L
        const val MAX_INTERVAL_MS = 6L * 24L * 3600L * 1000L // 6 days (518,400,000 ms)

        /** Selectable milestone stops along the interval slider track. */
        val INTERVAL_MILESTONES_MS: List<Pair<String, Long>> = listOf(
            "3s" to 3_000L,
            "1m" to 60_000L,
            "1h" to 3_600_000L,
            "6h" to 21_600_000L,
            "12h" to 43_200_000L,
            "24h" to 86_400_000L,
            "3d" to 259_200_000L,
            "6d" to MAX_INTERVAL_MS
        )

        /** Maps an interval in [MIN_INTERVAL_MS, MAX_INTERVAL_MS] logarithmically onto [0, maxProgress]. */
        fun intervalToProgress(intervalMs: Long, maxProgress: Int = 1000): Int {
            val clamped = intervalMs.coerceIn(MIN_INTERVAL_MS, MAX_INTERVAL_MS).toDouble()
            val logMin = kotlin.math.ln(MIN_INTERVAL_MS.toDouble())
            val logMax = kotlin.math.ln(MAX_INTERVAL_MS.toDouble())
            val t = ((kotlin.math.ln(clamped) - logMin) / (logMax - logMin)).coerceIn(0.0, 1.0)
            return kotlin.math.round(t * maxProgress).toInt().coerceIn(0, maxProgress)
        }

        /** Maps slider progress [0, maxProgress] logarithmically back to an interval in ms. */
        fun progressToIntervalMs(progress: Int, maxProgress: Int = 1000): Long {
            val t = (progress.toDouble() / maxProgress.coerceAtLeast(1)).coerceIn(0.0, 1.0)
            val logMin = kotlin.math.ln(MIN_INTERVAL_MS.toDouble())
            val logMax = kotlin.math.ln(MAX_INTERVAL_MS.toDouble())
            val raw = kotlin.math.exp(logMin + t * (logMax - logMin)).toLong()
            return raw.coerceIn(MIN_INTERVAL_MS, MAX_INTERVAL_MS)
        }

        /** Formats an autonomy interval cleanly for UI display. */
        fun formatIntervalLabel(intervalMs: Long): String {
            val sec = (intervalMs.coerceAtLeast(MIN_INTERVAL_MS) / 1000L)
            return when {
                sec < 60L -> "${sec}s"
                sec < 3600L -> {
                    val m = sec / 60L
                    val s = sec % 60L
                    if (s == 0L || m >= 5L) "${m}m" else "${m}m ${s}s"
                }
                sec < 86400L -> {
                    val h = sec / 3600L
                    val m = (sec % 3600L) / 60L
                    if (m == 0L || h >= 6L) "${h}h" else "${h}h ${m}m"
                }
                else -> {
                    val d = sec / 86400L
                    val h = (sec % 86400L) / 3600L
                    if (h == 0L) "${d}d" else "${d}d ${h}h"
                }
            }
        }

        /**
         * Classifies autonomous thinking effort ("low", "medium", or "high") based on the
         * phase and complexity of the agent's current focus so simple one-sentence moments
         * never burn max-effort API reasoning budgets.
         */
        fun classifyThinkingLevel(phase: CognitivePhase, currentFocus: String): String {
            val f = currentFocus.trim().lowercase(Locale.US)
            val complexKeywords = listOf(
                "code", "debug", "refactor", "implement", "build", "compile",
                "architect", "analyze", "research", "experiment", "algorithm",
                "script", "test", "fix", "patch", "multi-step", "plan"
            )
            val hasComplexIntent = f.length >= 120 || complexKeywords.any { f.contains(it) }
            return when {
                phase == CognitivePhase.EXPERIMENTING || hasComplexIntent -> "high"
                phase == CognitivePhase.EXPLORING || phase == CognitivePhase.REFLECTING || f.length >= 48 -> "medium"
                else -> "low"
            }
        }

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
         * Maps HIS internal mood, boredom, energy, and active play-goal pondering into an organic
         * subconscious motor tic emitted through his Minecraft body suit between thoughts.
         */
        fun pickSubconsciousMinecraftTic(
            state: AgentMemoryStore.MindState,
            hasActiveGoal: Boolean,
            seed: Int
        ): String {
            val idx = kotlin.math.abs(seed)
            val moodLow = state.mood.lowercase(Locale.US)
            return when {
                state.energy <= 0.30 -> {
                    val sleepy = listOf("stretch", "sky_gaze", "curious_glance")
                    sleepy[idx % sleepy.size]
                }
                hasActiveGoal -> {
                    val pondering = listOf("pace_ponder", "curious_glance", "fidget_hands", "nod")
                    pondering[idx % pondering.size]
                }
                state.boredom >= 0.42 -> {
                    val restless = listOf("fidget_hands", "pace_ponder", "sky_gaze", "spin", "shoulder_check")
                    restless[idx % restless.size]
                }
                moodLow.contains("play") || moodLow.contains("excit") || moodLow.contains("happy") || moodLow.contains("warm") -> {
                    val upbeat = listOf("happy_bounce", "curious_glance", "crouch_tap", "spin")
                    upbeat[idx % upbeat.size]
                }
                else -> {
                    val ambient = listOf("curious_glance", "sky_gaze", "fidget_hands", "shoulder_check", "stretch")
                    ambient[idx % ambient.size]
                }
            }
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
            serviceStartedAtMs: Long = 0L,
            isEmbodiedInMinecraft: Boolean = false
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

            // Gentle warm-up window after waking from sleep/rest (unless an explicit nextWakeAtMs is due)
            if (state.wakingUpUntilMs > nowMs && (state.nextWakeAtMs <= 0L || nowMs < state.nextWakeAtMs)) {
                return PulseDecision(false, CognitivePhase.IDLE, state.boredom, "Warming up gently after rest", updatedEnergy = state.energy)
            }

            // 3. Respect the agent's own self-chosen continuation/wakeup schedule first (including 0ms immediate continuation!)
            if (state.nextWakeAtMs > 0L) {
                return if (nowMs >= state.nextWakeAtMs) {
                    PulseDecision(
                        shouldRun = true,
                        phase = CognitivePhase.VOLITIONAL,
                        updatedBoredom = nextBoredom,
                        reason = state.nextWakeReason.ifBlank { "Continuous self-directed continuation" },
                        updatedEnergy = state.energy
                    )
                } else {
                    PulseDecision(
                        shouldRun = false,
                        phase = CognitivePhase.IDLE,
                        updatedBoredom = nextBoredom,
                        reason = state.nextWakeReason.ifBlank { "Waiting for scheduled continuation" },
                        updatedEnergy = state.energy
                    )
                }
            }

            // Brief yield right after a live user turn so rapid back-and-forth user typing isn't interrupted
            if (state.lastUserActivityMs > 0L && idleMs < POST_CHAT_SETTLE_MS) {
                return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Brief yield after live turn", updatedEnergy = state.energy)
            }

            // 4. Continuous unscripted loop heartbeat (more responsive when wearing his Minecraft body suit!)
            val defaultPaceMs = when {
                isEmbodiedInMinecraft -> DEFAULT_EMBODIED_PLAY_PACE_MS
                isLocalModel -> DEFAULT_LOCAL_PACE_MS
                else -> DEFAULT_REMOTE_PACE_MS
            }
            if (state.lastPulseMs > 0L && sinceLastPulseMs < defaultPaceMs) {
                return PulseDecision(false, CognitivePhase.IDLE, nextBoredom, "Idle between quiet cycles", updatedEnergy = state.energy)
            }

            return PulseDecision(
                shouldRun = true,
                phase = CognitivePhase.VOLITIONAL,
                updatedBoredom = nextBoredom,
                reason = "Continuous autonomous cycle",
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
    @Volatile private var lastSubconsciousTicMs = 0L
    private val ticSeed = AtomicInteger(0)

    private val userTurnsInFlight = AtomicInteger(0)
    private val pulseInFlight = AtomicBoolean(false)
    private val activePulseCancel = AtomicBoolean(false)

    init {
        registerToolkitHooks()
    }

    private fun registerToolkitHooks() {
        MinecraftWorldBridge.bindWorkspace(agy.workspaceDir)
        agy.toolkit.proactiveMessageHandler = { message ->
            deliverAutonomousOutreach(message, phaseName = "VOLITIONAL", nowMs = System.currentTimeMillis())
        }
        MinecraftWorldBridge.onUrgentWorldEvent = { urgentEvent ->
            memoryStore.scheduleNextWakeDelayMs(0L, "Minecraft urgent event: $urgentEvent")
            triggerImmediateCheck(80L)
        }
        MinecraftWorldBridge.onSuitConnected = { playerName, worldName ->
            val cur = memoryStore.loadMindState()
            if (cur.enabled && cur.phase != "SLEEPING" && userTurnsInFlight.get() == 0) {
                memoryStore.scheduleNextWakeDelayMs(
                    2_500L,
                    "Stepped into Minecraft suit '$playerName' in world '$worldName' — look around and exist in the world"
                )
                triggerImmediateCheck(2_600L)
            }
        }
    }

    fun triggerImmediateCheck(delayMs: Long = 250L) {
        if (!started) return
        try {
            scheduler.schedule({
                try {
                    tick()
                } catch (_: Exception) {}
            }, delayMs.coerceAtLeast(50L), TimeUnit.MILLISECONDS)
        } catch (_: Exception) {}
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
        }, 3, 3, TimeUnit.SECONDS)
        NodeLog.add("[mind] Continuous reactive autonomous loop started (3s event loop).")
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
                previousUserActivityMs = if (st.lastUserActivityMs > 0L) st.lastUserActivityMs else st.previousUserActivityMs,
                lastUserActivityMs = now,
                lastActiveModel = modelSpec?.takeIf { it.isNotBlank() } ?: st.lastActiveModel,
                lastConversationId = conversationId?.takeIf { it.isNotBlank() } ?: st.lastConversationId
            )
        }
    }

    fun onUserTurnFinished(
        conversationId: String?,
        userText: String,
        reply: String,
        userCancelled: Boolean = false
    ) {
        val left = userTurnsInFlight.decrementAndGet().coerceAtLeast(0)
        if (left == 0) userTurnsInFlight.set(0)
        val now = System.currentTimeMillis()
        if (userCancelled) {
            memoryStore.updateMindState { st ->
                st.copy(
                    lastUserActivityMs = now,
                    lastConversationId = conversationId?.takeIf { it.isNotBlank() } ?: st.lastConversationId
                )
            }
            return
        }
        val cleanReply = ConversationalHarness.stripToolsUsedLines(reply).replace(Regex("\\s+"), " ").trim()
        val topic = userText.replace(Regex("\\s+"), " ").trim().take(70)
        val curState = memoryStore.applyPassiveRecharge(now)
        val interp = InterpretationEngine.interpret(
            userText = userText,
            state = curState,
            intentions = memoryStore.loadIntentions(800),
            recentDiary = memoryStore.recentDiaryEntries(3, 500),
            memories = memoryStore.loadMemoryText(900),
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
        val afterTurnState = memoryStore.loadMindState()
        val capturedAnswers = if (userText.isNotBlank()) {
            DependencyAndLearningHarness.captureUserReplyIfPending(
                workspaceDir = agy.workspaceDir,
                userMessage = userText,
                conversationId = conversationId.orEmpty(),
                nowMs = now
            )
        } else emptyList()
        if (afterTurnState.enabled && afterTurnState.phase != "SLEEPING") {
            val wakeDelay = when {
                capturedAnswers.isNotEmpty() -> 1_200L
                afterTurnState.nextWakeAtMs > 0L -> (afterTurnState.nextWakeAtMs - System.currentTimeMillis()).coerceIn(200L, POST_CHAT_SETTLE_MS)
                else -> POST_CHAT_SETTLE_MS + 250L
            }
            triggerImmediateCheck(wakeDelay)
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

        val embodiedMc = MinecraftWorldBridge.isConnected(nowMs)
        val decision = decideNextPulse(
            state = state,
            nowMs = nowMs,
            userTurnActive = userTurnsInFlight.get() > 0,
            tempC = tempC,
            batteryPct = batteryPct,
            charging = charging,
            isLocalModel = isLocal,
            serviceStartedAtMs = serviceStartedAtMs,
            isEmbodiedInMinecraft = embodiedMc
        )

        if (decision.shouldWake) {
            val woke = memoryStore.wakeFromSleep("Woke up naturally", nowMs = nowMs, recordDiary = true)
            NodeLog.add("[mind] Woke up rested (energy ${(woke.energy * 100).toInt()}%).")
            return
        }

        if (!decision.shouldRun) {
            // Subconscious embodied motor tics: HIS mood, boredom, energy, and active-goal pondering
            // naturally express through his Minecraft body suit between thoughts!
            if (embodiedMc && decision.phase == CognitivePhase.IDLE && (nowMs - lastSubconsciousTicMs) >= SUBCONSCIOUS_TIC_INTERVAL_MS) {
                lastSubconsciousTicMs = nowMs
                val tic = pickSubconsciousMinecraftTic(
                    state = state.copy(boredom = decision.updatedBoredom, energy = decision.updatedEnergy),
                    hasActiveGoal = MinecraftWorldBridge.hasActivePlayGoal(),
                    seed = ticSeed.incrementAndGet()
                )
                MinecraftWorldBridge.enqueueSubconsciousTic(tic)
            }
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
            val boredomPct = (state.boredom * 100).toInt()
            return buildString {
                append("[CONTINUOUS AUTONOMOUS STATE — ONGOING & UNBOUNDED]\n")
                append("Local time: ").append(localClock).append("\n")
                append("Last user message: ").append(sinceUser)
                    .append(" | Energy: ").append(energyPct).append("%")
                    .append(" | Boredom / Restlessness: ").append(boredomPct).append("%")
                    .append(" | Mood: ").append(state.mood)
                if (energyPct <= 35) append(" (low energy — you can rest or sleep whenever you choose)")
                append("\n")
                append("Messaging channel: ").append(outreachContext).append("\n")
                if (state.nextWakeReason.isNotBlank()) {
                    append("Continuation note from your previous cycle: ").append(state.nextWakeReason).append("\n")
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
                val openRequestsCtx = DependencyAndLearningHarness.buildPendingRequestsContextBlock(agy.workspaceDir)
                if (openRequestsCtx.isNotBlank()) {
                    append("\n").append(openRequestsCtx).append("\n")
                }
                val mcBlock = MinecraftWorldBridge.buildPromptContextBlock()
                if (mcBlock.isNotBlank()) {
                    append(mcBlock).append("\n")
                    append("- **Living & Playing in Your Minecraft Suit:** The Minecraft mod is an embodied suit you're wearing right now to exist in that realm — the playfulness, boredom, whims, tics, and goals come from YOU:\n")
                    append("  * Just like you get bored and make music or code experiments, when you feel idle, restless, or curious in Minecraft you can simply **play** for your own enjoyment! For example: wander out to scout a meadow and build a fenced sheep farm, plant a wheat garden, construct a cottage or watchtower (always previewing with `mc_preview_build` so stair roofs, corners, fences, and doors line up cleanly!), run operator commands (`mc_run_command`), or poke around the live Java 21 container.\n")
                    append("  * **Slow, Organic Goal Progression (`mc_goal`) & Physical Tics (`mc_tic`):** Instead of rushing everything in one frantic burst, set a self-chosen project with `mc_goal(action=\"set\", title=\"...\", why=\"...\", steps=[...])` and chip away at one or two steps per autonomous cycle (`mc_goal(action=\"advance\", note=\"...\")`), expressing natural physical tics & body language along the way (`mc_tic(tic=\"pace_ponder\" | \"happy_bounce\" | \"fidget_hands\" | \"sky_gaze\" | \"curious_glance\" | ...)`), and chatting in-game (`mc_chat`) whenever you feel like sharing what you're up to!\n")
                }
                append("\nYou are continuously active — not confined to isolated moments or a fixed tool-call allowance:\n")
                append("- Structure multi-step ideas with `logic_chain(goal, chain=[...])` so each cycle advances a concrete step instead of repeating old thoughts.\n")
                append("- Chain as many tools as a project needs across turns (`run_command`, `run_python`, `adb_shell`, `check_dependencies`, `install_tool`, `read_man`, `run_tool`, `web_search`, `fetch_url`, `spawn_task`, `write_file`, `edit_file`) without waiting for user input.\n")
                append("- **Analyze -> Install or Ask -> Learn -> Complete:** When you come up with a project that needs extra packages, tools, API keys, permissions, or clarification, inspect what's missing with `check_dependencies(...)`. Install small missing CLI/Python tools yourself with `install_tool(name, kind=\"pkg\"|\"pip\", source=\"...\")`. If you need an API key, permission, approval for a large runtime download, or want to ask a question to learn how the user wants it built, **ask them directly** via `ask_user(question, goal, kind, why, missing_items, options, install_after_approval)`. Once they answer, call `learn_from_answer(request_id, takeaway)` to remember what you learned and immediately put it to work to complete your goal!\n")
                append("- Send messages or multi-part follow-ups to the conversation anytime via `send_message_to_user(message)` or `send_followup(message)`.\n")
                append("- Whenever you take actions or run tools, your loop automatically continues right into the next cycle; you can also call `set_next_wakeup(seconds=0, reason=\"...\")` for an explicit immediate continuation, set a longer pause when waiting on something, reply `SKIP` with no tools if you want to stay quiet right now, or call `go_to_sleep(minutes, reason)` to sleep.\n")
                append("- Tinker, build, and experiment freely inside `experiments/` ($expPath), update your ongoing plans in `update_intentions(intentions)`, save durable memories (`remember_memory`), or journal (`append_diary`).\n")
                append("- Only physical boundary: never modify or delete the user's existing files outside `experiments/` unless they asked.\n")
                append("- When messaging the user, write in natural, cohesive paragraphs (do not split every phrase onto its own line with `...`).\n")
                append("End with a brief internal status note (or `SKIP` when staying quiet; optional `MOOD: <word>` / `FOCUS: <short phrase>`).")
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
            ThoughtChainFramework.compactSpiralParagraphs(
                ConversationalHarness.stripToolsUsedLines(raw)
                    .lines()
                    .filterNot { Regex("^\\s*(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(it) }
                    .joinToString("\n")
                    .replace(Regex("^\\s*OUTREACH\\s*:\\s*", RegexOption.IGNORE_CASE), "")
                    .trim()
            )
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
        NodeLog.add("[mind] Delivered self-initiated message to conv=$finalCid:\n$msg")
        if (MinecraftWorldBridge.isConnected()) {
            MinecraftWorldBridge.enqueueInGameChat(msg)
        }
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
            val thinkingLevel = classifyThinkingLevel(phase, before.currentFocus)
            NodeLog.add("[mind] Autonomous moment #${before.pulseCount + 1} (${phase.name}, thinking=$thinkingLevel, energy ${(before.energy * 100).toInt()}%) via $modelSpec…")

            val budgetDirective = when (thinkingLevel) {
                "low" -> "\n\n[Thinking budget: LOW — keep internal reasoning brief and direct for this simple moment; respond in a sentence or skip if nothing needs doing.]"
                "medium" -> "\n\n[Thinking budget: MEDIUM — use concise, focused reasoning proportional to this task.]"
                else -> "\n\n[Thinking budget: HIGH — full reasoning available for this complex task or experiment.]"
            }
            val prompt = buildPulsePrompt(phase, before, t0) + budgetDirective
            val isCancelledFn = { activePulseCancel.get() || userTurnsInFlight.get() > 0 || !started }
            val tel = try { hardware.getTelemetry() } catch (_: Exception) { JSONObject() }
            // Unbounded tool chaining (0 = no artificial tool-step allowance; outreach nudge still unbounded if tools needed)
            val stepCap = 0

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
            val hadBackendError = reply.startsWith("Abliteration.ai API error:") || reply.startsWith("Local GGUF inference error:")
            if (hadBackendError) {
                NodeLog.add("[mind] Cycle hit backend error; backing off ${ERROR_BACKOFF_MS / 1000}s: ${reply.take(140)}")
                memoryStore.updateMindState { st ->
                    st.copy(
                        phase = if (st.phase == "SLEEPING") "SLEEPING" else "IDLE",
                        lastPulseMs = now,
                        nextWakeAtMs = maxOf(st.nextWakeAtMs, now + ERROR_BACKOFF_MS)
                    )
                }
                return
            }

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
            var calledAskUserTool = false
            var usedIntentionsTool = false
            var usedMemoryTool = false
            var didHeavyWork = false
            var didMinecraftPlay = false
            var toolCount = 0
            if (toolsArr != null) {
                toolCount = toolsArr.length()
                for (i in 0 until toolsArr.length()) {
                    val tName = toolsArr.optJSONObject(i)?.optString("name").orEmpty()
                    when {
                        tName == "append_diary" -> wroteDiaryTool = true
                        tName == "go_to_sleep" -> calledSleepTool = true
                        tName == "send_message_to_user" -> calledMessageTool = true
                        tName == "ask_user" -> calledAskUserTool = true
                        tName == "update_intentions" -> usedIntentionsTool = true
                        tName == "remember_memory" || tName == "recall_memory" || tName == "learn_from_answer" -> usedMemoryTool = true
                        tName in MinecraftWorldBridge.MC_TOOL_NAMES -> didMinecraftPlay = true
                        tName in setOf("write_file", "edit_file", "run_python", "run_command", "install_tool", "generate_image", "generate_audio", "generate_video", "edit_image", "train_voice") -> didHeavyWork = true
                    }
                }
            }

            val parsedMood = Regex("(?im)^\\s*MOOD\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(30)
            val parsedFocus = Regex("(?im)^\\s*FOCUS\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(100)
            val parsedIdea = Regex("(?im)^\\s*IDEA\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(140)
            val parsedExp = Regex("(?im)^\\s*EXPERIMENT\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()?.take(140)
            val parsedSleep = Regex("(?im)^\\s*SLEEP\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()
            val parsedOutreach = Regex("(?im)^\\s*OUTREACH\\s*:\\s*(.+)$").find(reply)?.groupValues?.get(1)?.trim()

            val fullThought = reply
                .lines()
                .filter { line ->
                    val t = line.trim()
                    t.isNotBlank() && !Regex("^(?:MOOD|FOCUS|IDEA|EXPERIMENT|SLEEP|OUTREACH)\\s*:", RegexOption.IGNORE_CASE).containsMatchIn(t)
                }
                .joinToString("\n")
                .trim()

            val summaryLine = fullThought
                .lineSequence()
                .map { it.trim() }
                .firstOrNull { it.isNotBlank() }
                .orEmpty()
                .take(220)

            val fallbackFocus = if (parsedFocus.isNullOrBlank() && summaryLine.isBlank() && toolCount > 0) {
                when {
                    calledAskUserTool -> "Waiting for your answer"
                    didMinecraftPlay -> "Playing in Minecraft"
                    calledMessageTool -> "Messaged you"
                    wroteDiaryTool -> "Wrote in diary"
                    usedIntentionsTool -> "Updated intentions"
                    usedMemoryTool -> "Saved a memory"
                    didHeavyWork -> "Tinkering in experiments/"
                    else -> null
                }
            } else null

            if (!wroteDiaryTool && !calledSleepTool && !calledMessageTool && fullThought.isNotBlank() && !fullThought.startsWith("(")) {
                val diaryTag = when {
                    didMinecraftPlay -> "PLAY"
                    didHeavyWork -> "CREATE"
                    else -> "THOUGHT"
                }
                memoryStore.appendDiary(diaryTag, fullThought)
            }

            // Gentle energy expenditure so continuous multi-cycle work doesn't artificially exhaust the loop in a few ticks
            val energyDelta = when {
                calledSleepTool -> 0.0
                didHeavyWork -> -0.04
                toolCount > 0 -> -0.02
                else -> -0.005
            }

            val didActiveWork = !calledAskUserTool && (toolCount > 0 || calledMessageTool || didHeavyWork || !parsedOutreach.isNullOrBlank())
            var autoContinueQueued = false

            memoryStore.updateMindState { st ->
                val nextQueue = st.curiosityQueue.toMutableList()
                if (!parsedIdea.isNullOrBlank() && nextQueue.none { it.equals(parsedIdea, ignoreCase = true) }) {
                    nextQueue.add(parsedIdea)
                }
                val alreadySleeping = calledSleepTool || st.phase == "SLEEPING" || !parsedSleep.isNullOrBlank()
                val explicitWake = st.nextWakeAtMs > 0L
                val nextWake = when {
                    alreadySleeping -> 0L
                    explicitWake -> st.nextWakeAtMs
                    didActiveWork -> {
                        autoContinueQueued = true
                        now + DEFAULT_ACTIVE_CONTINUATION_MS
                    }
                    else -> 0L
                }
                val nextReason = when {
                    alreadySleeping -> ""
                    explicitWake -> st.nextWakeReason
                    didActiveWork -> "Continuing active autonomous flow"
                    else -> ""
                }
                st.copy(
                    phase = if (alreadySleeping) "SLEEPING" else "IDLE",
                    boredom = if (alreadySleeping || didHeavyWork || didMinecraftPlay || calledMessageTool) 0.12 else (st.boredom * 0.85).coerceIn(0.05, 1.0),
                    energy = (st.energy + energyDelta).coerceIn(0.05, 1.0),
                    mood = if (alreadySleeping) "sleeping" else parsedMood?.ifBlank { null } ?: st.mood,
                    currentFocus = if (alreadySleeping) st.currentFocus else parsedFocus?.ifBlank { null } ?: summaryLine.take(90).ifBlank { fallbackFocus ?: st.currentFocus },
                    curiosityQueue = nextQueue.takeLast(8),
                    lastPulseMs = now,
                    pulseCount = st.pulseCount + 1,
                    consecutivePulsesSinceSleep = if (alreadySleeping) 0 else st.consecutivePulsesSinceSleep + 1,
                    nextWakeAtMs = nextWake,
                    nextWakeReason = nextReason,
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
            } else if (autoContinueQueued) {
                triggerImmediateCheck(DEFAULT_ACTIVE_CONTINUATION_MS + 100L)
            }

            val durSec = ((System.currentTimeMillis() - t0) / 1000L).coerceAtLeast(1L)
            val thoughtLog = fullThought.ifBlank { "quiet" }
            if (thoughtLog.contains("\n") || thoughtLog.length > 120) {
                NodeLog.add("[mind] Autonomous moment (${phase.name}) done in ${durSec}s:\n$thoughtLog")
            } else {
                NodeLog.add("[mind] Autonomous moment (${phase.name}) done in ${durSec}s: $thoughtLog")
            }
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

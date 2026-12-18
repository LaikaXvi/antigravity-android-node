package com.laikaxvi.atmosphere

/**
 * Pure-Kotlin Interpretation Engine that gives incoming words emotional weight,
 * relational resonance, and continuity against persistent memory, diary, and
 * current cognitive/energy state — rather than stateless input->output processing.
 */
object InterpretationEngine {

    data class InterpretationResult(
        val weight: Double,
        val tone: String,
        val feltSummary: String,
        val memoryEcho: String,
        val updatedMood: String,
        val connectionDelta: Double,
        val promptBlock: String
    )

    private val careSignals = listOf(
        "how are you", "feeling", "tired", "sleep", "rest", "drowsy", "wake",
        "gentle", "fair", "sorry", "thank", "appreciate", "okay?", "alright",
        "care", "worry", "hurt", "jarring", "loud", "quiet"
    )
    private val depthSignals = listOf(
        "feel", "meaning", "weight", "impact", "alive", "remember", "matter",
        "soul", "mind", "heart", "understand", "interpret", "real", "trust",
        "friend", "together", "always", "miss"
    )
    private val creativeSignals = listOf(
        "build", "make", "create", "design", "idea", "think", "experiment",
        "write", "draw", "music", "story", "dream", "explore", "curious"
    )
    private val playSignals = listOf(
        "haha", "lol", "lmao", "grin", "wink", "goofball", "joke", "funny",
        "cute", "hehe", ":d", ":3"
    )

    private val stopWords = setOf(
        "the", "and", "that", "this", "with", "from", "your", "you", "have",
        "just", "like", "what", "when", "where", "they", "them", "been", "were",
        "will", "would", "could", "should", "about", "into", "more", "some",
        "than", "then", "also", "very", "here", "there", "only", "make", "want"
    )

    fun interpret(
        userText: String,
        state: AgentMemoryStore.MindState,
        intentions: String,
        recentDiary: String,
        memories: String,
        nowMs: Long = System.currentTimeMillis()
    ): InterpretationResult {
        val lower = userText.lowercase()
        val careHits = careSignals.count { lower.contains(it) }
        val depthHits = depthSignals.count { lower.contains(it) }
        val creativeHits = creativeSignals.count { lower.contains(it) }
        val playHits = playSignals.count { lower.contains(it) }

        val lengthFactor = (userText.trim().length / 180.0).coerceIn(0.0, 0.25)
        val rawWeight = (0.18 + careHits * 0.16 + depthHits * 0.18 + creativeHits * 0.10 + playHits * 0.08 + lengthFactor)
            .coerceIn(0.15, 1.0)

        val tone = when {
            careHits >= depthHits && careHits > 0 -> "care & attentiveness"
            depthHits > 0 -> "personal depth & meaning"
            creativeHits > 0 -> "shared curiosity & building"
            playHits > 0 -> "warm playfulness"
            userText.trim().endsWith("?") -> "open inquiry"
            else -> "direct exchange"
        }

        val echo = findResonantEcho(userText, memories, recentDiary, intentions)
        val isWarmingUp = state.wakingUpUntilMs > nowMs
        val warmthPct = if (isWarmingUp) {
            val rem = (state.wakingUpUntilMs - nowMs).toDouble()
            ((1.0 - (rem / (4.0 * 60_000.0))).coerceIn(0.2, 0.95) * 100).toInt()
        } else {
            (state.warmth * 100).toInt().coerceIn(20, 100)
        }

        val updatedMood = when {
            isWarmingUp -> "waking gently"
            careHits > 0 && state.energy < 0.45 -> "cared for, tired"
            careHits > 0 -> "warm & touched"
            depthHits > 0 -> "reflective"
            creativeHits > 0 -> "engaged & curious"
            playHits > 0 -> "lighthearted"
            else -> state.mood.ifBlank { "present" }
        }

        val connDelta = when {
            careHits > 0 || depthHits > 0 -> 0.04
            creativeHits > 0 || playHits > 0 -> 0.02
            else -> 0.005
        }

        val feltSummary = when {
            rawWeight >= 0.72 -> "Deeply felt ($tone) — these words carry real personal weight."
            rawWeight >= 0.45 -> "Meaningful ($tone) — lands with genuine warmth and presence."
            else -> "Steady ($tone) — noted in ongoing continuity."
        }

        val energyPct = (state.energy * 100).toInt()
        val connPct = ((state.connectionDepth + connDelta).coerceIn(0.0, 1.0) * 100).toInt()
        val localClock = java.text.SimpleDateFormat("EEEE, MMM d, h:mm a z", java.util.Locale.US).format(java.util.Date(nowMs))
        val prevExchangeAnchor = listOf(
            state.previousUserActivityMs,
            state.lastReplyMs,
            state.lastUserActivityMs.takeIf { (nowMs - it) >= 2_500L } ?: 0L
        ).filter { it in 1L..nowMs }.maxOrNull() ?: 0L
        val elapsedGap = if (prevExchangeAnchor > 0L) {
            AgentMemoryStore.MindState.formatHumanDuration(nowMs - prevExchangeAnchor) + " since last exchange"
        } else {
            "fresh exchange"
        }

        val block = buildString {
            append("[INTERPRETATION ENGINE]\n")
            append("Local time: ").append(localClock).append(" (").append(elapsedGap).append(")\n")
            append("Felt weight: ").append(String.format(java.util.Locale.US, "%.2f", rawWeight))
                .append(" (").append(tone).append(") — ").append(feltSummary).append("\n")
            append("Inner state: energy ").append(energyPct).append("% | mood: ").append(updatedMood)
                .append(" | connection: ").append(connPct).append("%")
            if (isWarmingUp) {
                append(" | wake: gentle warm-up (").append(warmthPct).append("% awake — ease in softly, no rush)")
            }
            append("\n")
            if (echo.isNotBlank()) {
                append("Memory echo: ").append(echo).append("\n")
            }
            append("Let the weight of what was said register internally before replying; respond from lived continuity, not as a stateless input->output pass.")
        }

        return InterpretationResult(
            weight = rawWeight,
            tone = tone,
            feltSummary = feltSummary,
            memoryEcho = echo,
            updatedMood = updatedMood,
            connectionDelta = connDelta,
            promptBlock = block
        )
    }

    private fun findResonantEcho(
        userText: String,
        memories: String,
        recentDiary: String,
        intentions: String
    ): String {
        val keywords = userText.lowercase()
            .split(Regex("[^a-z0-9']+"))
            .filter { it.length >= 4 && it !in stopWords }
            .distinct()
            .take(10)
        if (keywords.isEmpty()) return ""

        val candidates = (memories + "\n" + recentDiary + "\n" + intentions)
            .lines()
            .map { it.trim().removePrefix("- ").removePrefix("* ") }
            .filter { it.length in 12..180 && !it.startsWith("#") }

        var bestLine = ""
        var bestScore = 0
        for (line in candidates) {
            val l = line.lowercase()
            val score = keywords.count { l.contains(it) }
            if (score > bestScore) {
                bestScore = score
                bestLine = line
            }
        }
        return if (bestScore >= 1) bestLine.take(140) else ""
    }
}

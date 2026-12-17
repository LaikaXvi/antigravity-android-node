package com.laikaxvi.atmosphere

import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Pure (JVM-testable) formatter for the Host settings "Autonomous Mind & Continuous Memory" monitor.
 * Accepts the JSON from [AutonomousMindLoop.getStatusJson] (local or remote `/mind/status`) or an
 * offline on-disk snapshot, and renders a compact, accurate human-readable status.
 */
object MindStatusFormatter {

    fun format(st: JSONObject, nowMs: Long = System.currentTimeMillis()): String {
        if (!st.optBoolean("ok", false)) {
            val err = st.optString("error", "").ifBlank { "no status yet" }
            return "Status unavailable: $err\nSource: ${sourceLabel(st.optString("source"))}"
        }
        val storedPhase = st.optString("phase", "IDLE").ifBlank { "IDLE" }
        val sleeping = st.optBoolean("isSleeping", storedPhase == "SLEEPING")
        val phase = st.optString("displayPhase", "").ifBlank { if (sleeping) "SLEEPING" else storedPhase }
        val energyPct = if (st.has("energyPct")) st.optInt("energyPct") else (st.optDouble("energy", 1.0) * 100).toInt()
        val sleepRem = st.optInt("sleepRemainingMin", 0)
        val nextWakeRem = st.optInt("nextWakeRemainingMin", 0)
        val mood = st.optString("mood", "").trim()
        val pulses = st.optInt("pulseCount", 0)
        val lastPulseMs = st.optLong("lastPulseMs", 0L)
        val focus = oneLine(st.optString("currentFocus", "")).ifBlank { "Free & self-directed" }
        val intentions = oneLine(st.optString("intentions", "")).take(110)
        val lastReply = oneLine(st.optString("lastReplyText", "")).take(120)
        val lastReplyMs = st.optLong("lastReplyMs", 0L)
        val lastOut = oneLine(st.optString("lastOutreachText", "")).take(120)
        val lastOutMs = st.optLong("lastOutreachMs", 0L)
        val enabled = st.optBoolean("enabled", true)
        val statusAt = st.optLong("statusAtMs", nowMs).takeIf { it > 0L } ?: nowMs

        return buildString {
            append("State: ").append(phase)
            if (sleeping && sleepRem > 0) append(" (${sleepRem}m left)")
            else if (!sleeping && nextWakeRem > 0) append(" (next moment ~${nextWakeRem}m)")
            if (!enabled) append(" · loop paused")
            append(" · Energy: ").append(energyPct.coerceIn(0, 100)).append("%")
            append("\nMood: ").append(mood.ifBlank { "—" })
            append(" · Moments: ").append(pulses)
            if (lastPulseMs > 0L) append(" · last ").append(ago(nowMs - lastPulseMs))
            append("\nFocus: ").append(focus)
            if (intentions.isNotBlank()) append("\nIntentions: ").append(intentions)
            if (lastReply.isNotBlank() && lastReplyMs >= lastOutMs) {
                append("\nLast message")
                if (lastReplyMs > 0L) append(" (").append(ago(nowMs - lastReplyMs)).append(")")
                append(": ").append(lastReply)
                if (lastOut.isNotBlank()) {
                    append("\nLast unprompted message")
                    if (lastOutMs > 0L) append(" (").append(ago(nowMs - lastOutMs)).append(")")
                    append(": ").append(lastOut)
                }
            } else if (lastOut.isNotBlank()) {
                append("\nLast message (unprompted")
                if (lastOutMs > 0L) append(", ").append(ago(nowMs - lastOutMs))
                append("): ").append(lastOut)
                if (lastReply.isNotBlank()) {
                    append("\nLast reply")
                    if (lastReplyMs > 0L) append(" (").append(ago(nowMs - lastReplyMs)).append(")")
                    append(": ").append(lastReply)
                }
            } else if (lastReply.isNotBlank()) {
                append("\nLast message: ").append(lastReply)
            }
            append("\nSource: ").append(sourceLabel(st.optString("source")))
            append(" · updated ").append(SimpleDateFormat("HH:mm:ss", Locale.US).format(Date(statusAt)))
        }
    }

    fun sourceLabel(source: String): String = when (source) {
        "remote" -> "paired remote node"
        "local" -> "this phone's Host node"
        "offline" -> "saved snapshot (Host node not running)"
        else -> "unknown"
    }

    fun ago(deltaMs: Long): String {
        val secs = (deltaMs / 1000L).coerceAtLeast(0L)
        return when {
            secs < 45L -> "just now"
            secs < 3600L -> "${(secs + 30L) / 60L}m ago"
            secs < 86_400L -> "${secs / 3600L}h ${(secs % 3600L) / 60L}m ago"
            else -> "${secs / 86_400L}d ago"
        }
    }

    private fun oneLine(s: String): String = s.replace(Regex("\\s+"), " ").trim()
}

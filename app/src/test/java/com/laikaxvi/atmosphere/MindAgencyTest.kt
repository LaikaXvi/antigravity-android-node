package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/**
 * Covers the sleep-agency, energy and status-monitor fixes for the autonomous mind.
 */
class MindAgencyTest {

    private fun tempStore(): AgentMemoryStore =
        AgentMemoryStore(Files.createTempDirectory("mind-agency").toFile())

    @Test
    fun sleepRechargeDoesNotCompoundAcrossTicks() {
        // Started at 20%, halfway through the window -> 60%, no matter how often it was persisted
        val half = AgentMemoryStore.MindState.sleepRecharge(0.2, 0.2, 30 * 60_000L, 60 * 60_000L)
        assertEquals(0.6, half, 1e-9)
        val againWithPersisted = AgentMemoryStore.MindState.sleepRecharge(0.2, 0.55, 30 * 60_000L, 60 * 60_000L)
        assertEquals(0.6, againWithPersisted, 1e-9)
        // Never drops below what's already been recovered
        val keep = AgentMemoryStore.MindState.sleepRecharge(0.2, 0.9, 1 * 60_000L, 60 * 60_000L)
        assertEquals(0.9, keep, 1e-9)
        // Unknown start energy falls back to current
        val unknown = AgentMemoryStore.MindState.sleepRecharge(-1.0, 0.4, 60 * 60_000L, 60 * 60_000L)
        assertEquals(1.0, unknown, 1e-9)
    }

    @Test
    fun decideNextPulseRechargesFromSleepStartEnergy() {
        val now = 10_000_000L
        val st = AgentMemoryStore.MindState(
            phase = "SLEEPING",
            energy = 0.5,
            sleepStartEnergy = 0.2,
            sleepStartedAtMs = now - 30 * 60_000L,
            sleepUntilMs = now + 30 * 60_000L
        )
        val d = AutonomousMindLoop.decideNextPulse(st, now, false, 34.0, 80, false, true)
        assertFalse(d.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.SLEEPING, d.phase)
        assertEquals(0.6, d.updatedEnergy, 1e-9)
    }

    @Test
    fun goToSleepPersistsAndWakeRestoresEnergy() {
        val store = tempStore()
        store.saveMindState(AgentMemoryStore.MindState(energy = 0.2))
        val t0 = 1_000_000_000L
        val asleep = store.enterSleep(60, "tired", nowMs = t0)
        assertEquals("SLEEPING", asleep.phase)
        assertEquals(0.2, asleep.sleepStartEnergy, 1e-9)
        assertTrue(store.loadMindState().isSleeping(t0 + 1000))

        // Woken by a message 20 minutes in: at least half the deficit is restored
        val woke = store.wakeFromSleep("User messaged", nowMs = t0 + 20 * 60_000L, recordDiary = false)
        assertEquals("IDLE", woke.phase)
        assertEquals(0.6, woke.energy, 1e-6)
        assertEquals(-1.0, woke.sleepStartEnergy, 1e-9)

        // A full self-chosen sleep fully recharges
        store.saveMindState(woke.copy(energy = 0.3))
        store.enterSleep(30, "nap", nowMs = t0)
        val full = store.wakeFromSleep("Natural", nowMs = t0 + 30 * 60_000L, recordDiary = false)
        assertEquals(1.0, full.energy, 1e-9)
    }

    @Test
    fun mindStateJsonRoundTripsNewFields() {
        val st = AgentMemoryStore.MindState(sleepStartEnergy = 0.35, lastReplyText = "hello", lastReplyMs = 42L)
        val back = AgentMemoryStore.MindState.fromJson(st.toJson())
        assertEquals(0.35, back.sleepStartEnergy, 1e-9)
        assertEquals("hello", back.lastReplyText)
        assertEquals(42L, back.lastReplyMs)
        // Old files without the new keys still load
        val legacy = AgentMemoryStore.MindState.fromJson(JSONObject().put("energy", 0.4))
        assertEquals(-1.0, legacy.sleepStartEnergy, 1e-9)
    }

    @Test
    fun agencyToolsAreFilteredFromFullDefinitions() {
        val defs = JSONArray()
        for (n in listOf("read_file", "go_to_sleep", "run_command", "set_next_wakeup", "remember_memory")) {
            defs.put(JSONObject().put("type", "function").put("function", JSONObject().put("name", n)))
        }
        val agency = AgenticToolkit.filterToolDefinitions(defs, AgenticToolkit.AGENCY_TOOL_NAMES)
        val names = (0 until agency.length()).map { agency.getJSONObject(it).getJSONObject("function").getString("name") }
        assertEquals(listOf("go_to_sleep", "set_next_wakeup", "remember_memory"), names)
        assertTrue("go_to_sleep" in AgenticToolkit.AGENCY_TOOL_NAMES)
    }

    @Test
    fun lowEnergyContinuitySurvivesTruncationAndOffersRest() {
        val store = tempStore()
        store.saveMindState(AgentMemoryStore.MindState(energy = 0.3, mood = "tired"))
        repeat(12) { i -> store.rememberMemory("Facts", "A fairly long durable memory line number $i about many things and stuff") }
        val block = store.buildContinuityContextBlock(null, null, keptVerbatimCount = 0, maxChars = 600)
        assertTrue(block.contains("energy=30%"))
        assertTrue(block.contains("go_to_sleep"))
        val statePos = block.indexOf("Ongoing internal state")
        val memPos = block.indexOf("Long-term memory")
        assertTrue(statePos >= 0)
        assertTrue(memPos < 0 || statePos < memPos)

        // Rested: no rest nudge
        store.saveMindState(AgentMemoryStore.MindState(energy = 0.9))
        assertFalse(store.buildContinuityContextBlock(null, null, 0).contains("go_to_sleep"))
    }

    @Test
    fun statusFormatterShowsLiveFields() {
        val now = 2_000_000_000L
        val st = JSONObject()
            .put("ok", true)
            .put("phase", "SLEEPING")
            .put("displayPhase", "SLEEPING")
            .put("isSleeping", true)
            .put("sleepRemainingMin", 42)
            .put("energy", 0.63)
            .put("energyPct", 63)
            .put("mood", "sleeping")
            .put("pulseCount", 7)
            .put("lastPulseMs", now - 5 * 60_000L)
            .put("currentFocus", "Sleeping (tired)")
            .put("lastReplyText", "HELLO [[Friend]]")
            .put("lastReplyMs", now - 90_000L)
            .put("lastOutreachText", "ARE YOU STILL THERE")
            .put("lastOutreachMs", now - 3 * 3_600_000L)
            .put("statusAtMs", now)
            .put("source", "local")
        val text = MindStatusFormatter.format(st, now)
        assertTrue(text, text.contains("State: SLEEPING (42m left)"))
        assertTrue(text.contains("Energy: 63%"))
        assertTrue(text.contains("Moments: 7"))
        assertTrue(text.contains("last 5m ago"))
        assertTrue(text, text.contains("Focus: Sleeping (tired)"))
        assertTrue(text, text.contains("Last message (2m ago): HELLO [[Friend]]"))
        assertTrue(text, text.contains("Last unprompted message (3h 0m ago): ARE YOU STILL THERE"))
        assertTrue(text, text.contains("this phone's Host node"))

        // When unprompted outreach is newer than lastReplyMs, outreach appears first as Last message (unprompted, ...)
        val outreachNewer = JSONObject(st.toString()).put("lastOutreachMs", now - 30_000L)
        val outText = MindStatusFormatter.format(outreachNewer, now)
        assertTrue(outText, outText.contains("Last message (unprompted, just now): ARE YOU STILL THERE"))
        assertTrue(outText, outText.contains("Last reply (2m ago): HELLO [[Friend]]"))

        val err = MindStatusFormatter.format(JSONObject().put("ok", false).put("error", "Couldn't reach the paired node").put("source", "remote"), now)
        assertTrue(err.contains("Status unavailable: Couldn't reach the paired node"))
        assertTrue(err.contains("paired remote node"))
    }

    @Test
    fun formatterFallsBackToRawEnergyWhenPctMissing() {
        val text = MindStatusFormatter.format(JSONObject().put("ok", true).put("phase", "IDLE").put("energy", 0.41).put("source", "offline"))
        assertTrue(text.contains("Energy: 41%"))
        assertTrue(text.contains("saved snapshot"))
    }

    @Test
    fun sleepAndAgencyFallbackCallsParseCleanly() {
        val pyCalls = AgenticToolkit.parseFallbackToolCalls(
            "I am beat. go_to_sleep(45, \"low battery\")",
            allowBareJson = true
        )
        assertEquals(1, pyCalls.size)
        assertEquals("go_to_sleep", pyCalls[0].first)
        assertEquals(45, pyCalls[0].second.optInt("minutes"))
        assertEquals("low battery", pyCalls[0].second.optString("reason"))

        val prefixed = AgenticToolkit.parseFallbackToolCalls(
            "go_to_sleep: {\"duration\": \"30m\"}",
            allowBareJson = true
        )
        assertEquals(1, prefixed.size)
        assertEquals("go_to_sleep", prefixed[0].first)
        assertEquals(30, prefixed[0].second.optInt("minutes"))

        val xmlHours = AgenticToolkit.parseFallbackToolCalls(
            "<tool_call>{\"name\":\"sleep\",\"arguments\":{\"hours\":1.5,\"why\":\"resting\"}}</tool_call>",
            allowBareJson = false
        )
        assertEquals(1, xmlHours.size)
        assertEquals("go_to_sleep", xmlHours[0].first)
        assertEquals(90, xmlHours[0].second.optInt("minutes"))
        assertEquals("resting", xmlHours[0].second.optString("reason"))

        val fenced = AgenticToolkit.parseFallbackToolCalls(
            "```tool_call\n{\"name\":\"remember_memory\",\"arguments\":{\"category\":\"Prefs\",\"content\":\"Likes tea\"}}\n```",
            allowBareJson = false
        )
        assertEquals(1, fenced.size)
        assertEquals("remember_memory", fenced[0].first)
        assertEquals("Likes tea", fenced[0].second.optString("content"))

        assertTrue(AgenticToolkit.AGENCY_CALL_IN_TEXT_REGEX.containsMatchIn("go_to_sleep(30)"))
        assertTrue(AgenticToolkit.AGENCY_CALL_IN_TEXT_REGEX.containsMatchIn("remember_memory: {\"content\":\"x\"}"))
    }

    @Test
    fun conversationalHarnessTriggersToolsForSleepAndSensesRequests() {
        val ws = Files.createTempDirectory("harness-sleep").toFile()
        val sleepPlan = ConversationalHarness.analyze("you look exhausted, go to sleep for a bit", null, ws)
        assertTrue("go to sleep should request tools", sleepPlan.needsTools)

        val napPlan = ConversationalHarness.analyze("take a nap now", null, ws)
        assertTrue("take a nap should request tools", napPlan.needsTools)

        val memPlan = ConversationalHarness.analyze("call remember_memory to save my birthday", null, ws)
        assertTrue("remember_memory should request tools", memPlan.needsTools)
    }

    @Test
    fun immediateContinuationBypassesPostChatLockoutAndSupportsSubMinuteWake() {
        val store = tempStore()
        val now = 5_000_000L
        // Schedule an immediate (0ms) continuation right after a chat turn
        store.updateMindState { it.copy(lastUserActivityMs = now - 500L) }
        val scheduled = store.scheduleNextWakeDelayMs(0L, "continue multi-part work", nowMs = now)
        assertEquals(now, scheduled.nextWakeAtMs)

        val decision = AutonomousMindLoop.decideNextPulse(
            state = scheduled,
            nowMs = now,
            userTurnActive = false,
            tempC = 34.0,
            batteryPct = 80,
            charging = false,
            isLocalModel = false
        )
        assertTrue("Immediate continuation should run without post-chat settle delay", decision.shouldRun)
        assertEquals(AutonomousMindLoop.CognitivePhase.VOLITIONAL, decision.phase)

        // Sub-minute `seconds` normalization + `send_followup` parsing
        val normWake = AgenticToolkit.normalizeToolArgs("set_next_wakeup", JSONObject().put("seconds", 0).put("reason", "next step"))
        assertEquals(0, normWake.optInt("seconds", -1))

        assertEquals("send_followup", AgenticToolkit.canonicalToolName("send_followup"))
        assertEquals("send_followup", AgenticToolkit.canonicalToolName("followup_message"))
        assertTrue("send_followup" in AgenticToolkit.AGENCY_TOOL_NAMES)
        val fuCalls = AgenticToolkit.parseFallbackToolCalls(
            "send_followup: {\"message\": \"First half done, continuing now.\"}",
            allowBareJson = true
        )
        assertEquals(1, fuCalls.size)
        assertEquals("send_followup", fuCalls[0].first)
        assertEquals("First half done, continuing now.", fuCalls[0].second.optString("message"))
    }

    @Suppress("unused")
    private fun cleanup(dir: File) = dir.deleteRecursively()
}

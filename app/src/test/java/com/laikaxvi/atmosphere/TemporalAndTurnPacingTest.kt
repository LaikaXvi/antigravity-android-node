package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.TimeZone

class TemporalAndTurnPacingTest {

    @Test
    fun temporalSensePreservesElapsedGapEvenAfterTurnStartUpdatesLastUserActivity() {
        val dir = Files.createTempDirectory("atm_temporal_test").toFile()
        try {
            val store = AgentMemoryStore(dir)
            val nowMs = 1_766_080_120_000L // Fixed epoch for deterministic clock formatting
            val twoHoursAgo = nowMs - (2 * 3_600_000L + 14 * 60_000L)

            // Simulate state right after `AutonomousMindLoop.onUserTurnStarted`:
            // `lastUserActivityMs` was just set to `nowMs`, while `previousUserActivityMs` preserved the prior turn!
            store.saveMindState(
                AgentMemoryStore.MindState(
                    phase = "IDLE",
                    energy = 0.88,
                    previousUserActivityMs = twoHoursAgo,
                    lastUserActivityMs = nowMs,
                    lastWakeMs = nowMs - 25 * 60_000L,
                    lastSleepDurationMin = 45,
                    lastPulseMs = nowMs - 6 * 60_000L
                )
            )

            val tz = TimeZone.getTimeZone("America/Chicago")
            val block = store.buildTemporalContextBlock(nowMs = nowMs, priorMessages = null, timeZone = tz)
            assertTrue("Expected [Temporal Sense] header:\n$block", block.contains("[Temporal Sense]"))
            assertTrue("Expected CST/CDT formatted clock:\n$block", block.contains("Current local time:"))
            assertTrue("Expected 2h 14m elapsed gap from previousUserActivityMs:\n$block", block.contains("2h 14m ago"))
            assertTrue("Expected recent wake rhythm:\n$block", block.contains("woke 25m ago after 45m sleep"))
            assertTrue("Expected recent autonomous pulse rhythm:\n$block", block.contains("last autonomous moment 6m ago"))

            // MindState JSON round-trips `previousUserActivityMs`
            val roundTripped = AgentMemoryStore.MindState.fromJson(store.loadMindState().toJson())
            assertEquals(twoHoursAgo, roundTripped.previousUserActivityMs)

            // Mid-turn proprioception stamp includes live clock, turn elapsed time, step index, and tool duration
            val stamp = AgentMemoryStore.MindState.formatMidTurnProprioception(
                turnStartMs = nowMs,
                nowMs = nowMs + 64_000L,
                stepIndex = 2,
                toolDurationMs = 3_200L,
                timeZone = tz
            )
            assertTrue("Expected 1m 4s turn elapsed in stamp: $stamp", stamp.contains("Turn elapsed: 1m 4s"))
            assertTrue("Expected Step 3 in stamp: $stamp", stamp.contains("Step 3"))
            assertTrue("Expected 3s tool duration in stamp: $stamp", stamp.contains("Tool took: 3s"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun autonomousLogicChainsNeverBleedIntoSingleSentenceUserPrompts() {
        val ws = Files.createTempDirectory("atm_chain_isolation").toFile()
        try {
            // 1. Background autonomous pulse creates an active multi-step chain
            val autoChain = JSONObject()
                .put("goal", "Experiment with synth audio waveforms in experiments/")
                .put(
                    "chain",
                    JSONArray()
                        .put(JSONObject().put("id", "L1").put("thought", "Write sine generator").put("status", "in_progress"))
                        .put(JSONObject().put("id", "L2").put("thought", "Render WAV preview").put("status", "pending"))
                )
            ThoughtChainFramework.executeLogicChainTool(
                workspaceDir = ws,
                args = autoChain,
                autonomousMode = true,
                conversationId = "mind_autonomous"
            )

            // Live user chat turn must NOT see the autonomous chain at all
            val userScaffoldAfterAuto = ThoughtChainFramework.buildTurnCognitiveScaffold(
                cleanUserText = "Hey, how are you holding up today?",
                priorMessages = null,
                workspaceDir = ws,
                autonomousMode = false,
                conversationId = "conv_main"
            )
            assertTrue(
                "Autonomous chain must not leak into live user chat scaffold: $userScaffoldAfterAuto",
                !userScaffoldAfterAuto.contains("synth audio waveforms")
            )

            // 2. User chat turn creates a chat logic chain on topic A, then user sends an unrelated 1-sentence prompt
            val chatChain = JSONObject()
                .put("goal", "Refactor sqlite schema migration script")
                .put(
                    "chain",
                    JSONArray()
                        .put(JSONObject().put("id", "L1").put("thought", "Inspect tables").put("status", "done"))
                        .put(JSONObject().put("id", "L2").put("thought", "Run migration benchmark").put("status", "in_progress"))
                )
            ThoughtChainFramework.executeLogicChainTool(
                workspaceDir = ws,
                args = chatChain,
                autonomousMode = false,
                conversationId = "conv_main"
            )

            val unrelatedScaffold = ThoughtChainFramework.buildTurnCognitiveScaffold(
                cleanUserText = "Do you remember my favorite flavor of tea?",
                priorMessages = null,
                workspaceDir = ws,
                autonomousMode = false,
                conversationId = "conv_main"
            )
            assertFalse(
                "Unrelated 1-sentence prompt must not inherit old sqlite logic chain: $unrelatedScaffold",
                unrelatedScaffold.contains("sqlite schema migration")
            )

            // 3. Explicit continuation OR matching topic DOES retain the active chat chain
            val relatedScaffold = ThoughtChainFramework.buildTurnCognitiveScaffold(
                cleanUserText = "Go ahead and continue the sqlite migration benchmark.",
                priorMessages = null,
                workspaceDir = ws,
                autonomousMode = false,
                conversationId = "conv_main"
            )
            assertTrue(
                "Relevant continuation should retain active chat chain: $relatedScaffold",
                relatedScaffold.contains("sqlite schema migration")
            )
        } finally {
            ws.deleteRecursively()
        }
    }

    @Test
    fun proportionalPacingBoundsOneSentencePromptsAndEmitsSixtySecondCheckIn() {
        val ws = Files.createTempDirectory("atm_pacing_test").toFile()
        try {
            val oneSentence = "Why have you been losing track of time lately?"
            val quickPlan = ConversationalHarness.analyze(oneSentence, null, ws)
            assertFalse("Casual 1-sentence time question must not force tools", quickPlan.needsTools)

            val quickProfile = ThoughtChainFramework.classifyTurnPacing(oneSentence, quickPlan, autonomousMode = false)
            assertEquals(ThoughtChainFramework.TurnEffortTier.QUICK_CONVERSATIONAL, quickProfile.tier)
            assertTrue("1-sentence prompt maxSteps should stay small (<= 7)", quickProfile.maxSteps <= 7)
            assertEquals(1, quickProfile.maxAutoLengthContinuations)

            val stdPrompt = "Write a python script that converts CSV rows into JSON."
            val stdPlan = ConversationalHarness.analyze(stdPrompt, null, ws)
            val stdProfile = ThoughtChainFramework.classifyTurnPacing(stdPrompt, stdPlan, autonomousMode = false)
            assertEquals(ThoughtChainFramework.TurnEffortTier.STANDARD_TASK, stdProfile.tier)
            assertEquals(60_000L, stdProfile.softCheckInMs)

            // Before 60s / soft steps -> no check-in nudge
            assertEquals("", ThoughtChainFramework.buildMidTurnPacingNudge(stdProfile, elapsedMs = 15_000L, stepIndex = 1, autonomousMode = false))
            // Past 60s -> emits check-in + spawn_task background offload guidance
            val nudge = ThoughtChainFramework.buildMidTurnPacingNudge(stdProfile, elapsedMs = 65_000L, stepIndex = 3, autonomousMode = false)
            assertTrue("Expected Time Check-In nudge: $nudge", nudge.contains("[Time Check-In"))
            assertTrue("Expected spawn_task guidance: $nudge", nudge.contains("spawn_task"))

            // Redundant length-continuation spiral detection
            val segA = "I have been checking the internal clock circuit and counting every single second across the wire so nothing slips away."
            val segB = "Checking the internal clock circuit, I have been counting every single second across the wire so nothing slips away."
            assertTrue(ThoughtChainFramework.isRedundantContinuation(segA, segB))
        } finally {
            ws.deleteRecursively()
        }
    }

    @Test
    fun casualTimeAndEverydaySentencesDoNotForceRunCommandOrExplore() {
        val ws = Files.createTempDirectory("atm_casual_time").toFile()
        try {
            val casualPrompts = listOf(
                "Are you free right now?",
                "What's today's date?",
                "How is your day going today?",
                "I feel like I keep running out of time.",
                "I'm really glad that's working for you!"
            )
            for (p in casualPrompts) {
                val plan = ConversationalHarness.analyze(p, null, ws)
                assertFalse("Should not force shell/tool prefill on casual sentence '$p' (got ${plan.kind})", plan.forceInitialPrefill)
                assertFalse("Should not classify '$p' as RUN_SHELL_COMMAND", plan.kind == ConversationalHarness.IntentKind.RUN_SHELL_COMMAND)
                assertFalse("Casual sentence '$p' should not require workspace tools", plan.needsTools)
            }

            // Real CLI/shell requests still classify as RUN_SHELL_COMMAND
            val cwdPlan = ConversationalHarness.analyze("What is my current working directory?", null, ws)
            assertEquals(ConversationalHarness.IntentKind.RUN_SHELL_COMMAND, cwdPlan.kind)
            assertTrue(cwdPlan.forceInitialPrefill)

            val lsPlan = ConversationalHarness.analyze("run ls -la", null, ws)
            assertEquals(ConversationalHarness.IntentKind.RUN_SHELL_COMMAND, lsPlan.kind)
        } finally {
            ws.deleteRecursively()
        }
    }
}

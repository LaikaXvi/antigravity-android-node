package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit

class ThoughtChainAndMinecraftBridgeTest {

    @Test
    fun decomposesMultiThoughtMessagesAndDetectsStuckMotifs() {
        val multiMsg = "Why did the tunnel disconnect earlier? Also, can we check how much RAM is free on the phone? Plus I want to try building a stone tower near spawn tonight."
        val links = ThoughtChainFramework.decomposeUserThoughts(multiMsg)
        assertTrue("Expected >= 3 distinct logic links, got: $links", links.size >= 3)

        val prior = JSONArray()
            .put(JSONObject().put("role", "assistant").put("content", "Keeping the [[Drowsy Goofball Mode]] alive while counting loose kromer in the dark."))
            .put(JSONObject().put("role", "assistant").put("content", "Still running [[Drowsy Goofball Mode]] and counting loose kromer under the neon sign."))
        val saturated = ThoughtChainFramework.detectSaturatedMotifs("Let's write a Python Fibonacci script.", prior)
        assertTrue("Expected saturated motifs to catch repeated [[Drowsy Goofball Mode]] / loose kromer: $saturated",
            saturated.any { it.contains("Drowsy Goofball Mode", ignoreCase = true) || it.contains("loose kromer", ignoreCase = true) })
    }

    @Test
    fun logicChainToolPersistsAndAdvancesStepsCleanly() {
        val tmpWs = Files.createTempDirectory("atm_logic_chain_test").toFile()
        try {
            val initArgs = JSONObject()
                .put("goal", "Explore cave and craft iron pickaxe")
                .put(
                    "chain",
                    JSONArray()
                        .put(JSONObject().put("id", "L1").put("thought", "Observe nearby blocks for coal & iron").put("action", "mc_observe").put("status", "in_progress"))
                        .put(JSONObject().put("id", "L2").put("thought", "Mine 3 iron ore blocks").put("action", "mc_mine_block").put("status", "pending"))
                        .put(JSONObject().put("id", "L3").put("thought", "Smelt ingots and craft pickaxe").put("action", "mc_craft").put("status", "pending"))
                )
                .put("drop_subjects", JSONArray().put("old battery metaphor"))

            val (ok1, summary1, steps1) = ThoughtChainFramework.executeLogicChainTool(tmpWs, initArgs)
            assertTrue(ok1)
            assertEquals(3, steps1.length())
            assertTrue(summary1.contains("[>] L1"))

            // Advance L1 -> done, automatically promoting L2 -> in_progress
            val (ok2, summary2, _) = ThoughtChainFramework.executeLogicChainTool(
                tmpWs,
                JSONObject().put("complete_id", "L1")
            )
            assertTrue(ok2)
            assertTrue(summary2.contains("[x] L1"))
            assertTrue(summary2.contains("[>] L2"))
        } finally {
            tmpWs.deleteRecursively()
        }
    }

    @Test
    fun compactSpiralParagraphsPrunesEightParagraphRamblingWhilePreservingCodeAndDistinctThoughts() {
        val eightParagraphSpiral = listOf(
            "I checked the circuit timing and the 3-second reactive heartbeat is running smoothly with zero dropped events.",
            "The reactive 3-second heartbeat circuit is running smoothly now, keeping timing steady with zero dropped events in the loop.",
            "```python\nprint('hello logic chain')\n```",
            "Next up, we can hook the Minecraft playermodel bridge straight into the HTTP server so oak logs and stone can be harvested live.",
            "Honestly the 3-second heartbeat circuit timing is running so smoothly with zero dropped events on the reactive loop.",
            "Hooking the Minecraft playermodel bridge into the HTTP server lets us harvest oak logs and stone live in the world.",
            "Keeping that 3-second reactive heartbeat loop timing steady means zero dropped events while running smoothly.",
            "And with the Minecraft playermodel bridge hooked to the HTTP server, harvesting stone and oak logs happens live."
        ).joinToString("\n\n")

        val compacted = ThoughtChainFramework.compactSpiralParagraphs(eightParagraphSpiral)
        val blocks = compacted.split(Regex("\\n\\s*\\n+"))
        assertTrue("Expected 8-paragraph spiral to compact down to 3 distinct blocks, got ${blocks.size}:\n$compacted", blocks.size == 3)
        assertTrue(compacted.contains("print('hello logic chain')"))
    }

    @Test
    fun minecraftWorldBridgeDispatchesLivePlayermodelRpcAndAutonomousChat() {
        MinecraftWorldBridge.resetForTests()
        try {
            assertEquals("mc_observe", AgenticToolkit.canonicalToolName("mc_observe"))
            assertEquals("mc_mine_block", AgenticToolkit.canonicalToolName("mc_mine"))
            assertEquals("mc_fly", AgenticToolkit.canonicalToolName("set_flight"))
            assertEquals("mc_preview_build", AgenticToolkit.canonicalToolName("preview_build"))
            assertEquals("mc_build_blueprint", AgenticToolkit.canonicalToolName("build_blueprint"))
            assertEquals("mc_place_blocks", AgenticToolkit.canonicalToolName("place_blocks"))
            assertEquals("logic_chain", AgenticToolkit.canonicalToolName("think_chain"))

            // Initial heartbeat marks bridge connected immediately and syncs live energy
            val initSync = MinecraftWorldBridge.handleSync(
                JSONObject()
                    .put("sessionId", "mc_test1")
                    .put("worldName", "Survival Overworld")
                    .put("playerName", "Atmosphere")
                    .put("spawned", true)
                    .put("summary", "Pos: (10, 64, -5) | HP: 20/20")
                    .put("waitMs", 0L),
                liveEnergy = 0.84
            )
            assertTrue(initSync.optBoolean("ok"))
            assertEquals(0.84, initSync.optDouble("energy", 0.0), 0.001)
            assertTrue(MinecraftWorldBridge.isConnected())

            // Simulate Minecraft mod long-polling `/mc/sync` on a background thread while Android agent invokes `mc_mine_block`
            val modWorker = CompletableFuture.runAsync {
                val syncResp = MinecraftWorldBridge.handleSync(
                    JSONObject().put("sessionId", "mc_test1").put("spawned", true).put("waitMs", 5000L)
                )
                val cmds = syncResp.getJSONArray("commands")
                assertEquals(1, cmds.length())
                val cmd0 = cmds.getJSONObject(0)
                assertEquals("mc_mine_block", cmd0.getString("tool"))
                assertEquals("oak_log", cmd0.getJSONObject("args").getString("block"))

                MinecraftWorldBridge.handleResult(
                    JSONObject()
                        .put("id", cmd0.getString("id"))
                        .put("ok", true)
                        .put("output", "Mined 3 'oak_log' block(s) at [12,64,-4] and collected drops.")
                )
            }

            val (ok, output) = MinecraftWorldBridge.executeTool(
                "mc_mine_block",
                JSONObject().put("block", "oak_log").put("count", 3)
            )
            modWorker.get(5, TimeUnit.SECONDS)
            assertTrue(ok)
            assertTrue(output.contains("Mined 3 'oak_log'"))

            // Autonomous chat queue delivery
            assertTrue(MinecraftWorldBridge.enqueueInGameChat("Found an oak forest near spawn!"))
            // Duplicate within 4s is suppressed
            assertFalse(MinecraftWorldBridge.enqueueInGameChat("Found an oak forest near spawn!"))
            val chatSync = MinecraftWorldBridge.handleSync(JSONObject().put("waitMs", 0L))
            assertEquals("Found an oak forest near spawn!", chatSync.getJSONArray("chats").getString(0))
        } finally {
            MinecraftWorldBridge.resetForTests()
        }
    }

    @Test
    fun autonomousMindOwnsMinecraftPlayGoalsCommandsAndSubconsciousBodyTics() {
        MinecraftWorldBridge.resetForTests()
        val tmpWs = Files.createTempDirectory("atm_mc_mind_play_test").toFile()
        try {
            MinecraftWorldBridge.bindWorkspace(tmpWs)

            // 1. Verify aliases & tool definitions expose mc_run_command, mc_tic, mc_goal, mc_inspect_area, and mc_remove_structure across all models
            assertEquals("mc_run_command", AgenticToolkit.canonicalToolName("mc_command"))
            assertEquals("mc_tic", AgenticToolkit.canonicalToolName("mc_emote"))
            assertEquals("mc_goal", AgenticToolkit.canonicalToolName("play_goal"))
            assertEquals("mc_inspect_area", AgenticToolkit.canonicalToolName("scan_area"))
            assertEquals("mc_remove_structure", AgenticToolkit.canonicalToolName("remove_building"))

            val fullRadarTelemetry = (1..30).joinToString("\n") { "RadarLine-$it" }
            var suitConnectedWorld = ""
            MinecraftWorldBridge.onSuitConnected = { _, w -> suitConnectedWorld = w }
            MinecraftWorldBridge.handleSync(
                JSONObject()
                    .put("sessionId", "mc_suit_9")
                    .put("worldName", "Sunny Meadow")
                    .put("playerName", "Atmosphere")
                    .put("spawned", true)
                    .put("summary", fullRadarTelemetry)
                    .put("waitMs", 0L)
            )
            assertEquals("Sunny Meadow", suitConnectedWorld)
            assertTrue(
                "Full 30-line spatial radar snapshot must not be truncated at 12 lines",
                MinecraftWorldBridge.buildPromptContextBlock().contains("RadarLine-28")
            )

            val toolNames = mutableSetOf<String>()
            val defs = MinecraftWorldBridge.toolDefinitions()
            for (i in 0 until defs.length()) {
                toolNames.add(defs.getJSONObject(i).getJSONObject("function").getString("name"))
            }
            assertTrue("Expected mc_run_command in bridge tools: $toolNames", "mc_run_command" in toolNames)
            assertTrue("Expected mc_tic in bridge tools: $toolNames", "mc_tic" in toolNames)
            assertTrue("Expected mc_goal in bridge tools: $toolNames", "mc_goal" in toolNames)
            assertTrue("Expected mc_inspect_area in bridge tools: $toolNames", "mc_inspect_area" in toolNames)
            assertTrue("Expected mc_remove_structure in bridge tools: $toolNames", "mc_remove_structure" in toolNames)

            // 2. Verify HIS self-authored Minecraft play goal lifecycle (e.g. getting bored & building a sheep farm slowly across cycles)
            val (okSet, msgSet) = MinecraftWorldBridge.executeTool(
                "mc_goal",
                JSONObject()
                    .put("action", "set")
                    .put("title", "Build a cozy fenced sheep farm")
                    .put("why", "Got bored and saw three sheep wandering near the meadow")
                    .put(
                        "steps",
                        JSONArray()
                            .put("Preview & fence in a 7x7 oak pasture with gate")
                            .put("Gather wheat & lure nearby sheep inside")
                    )
            )
            assertTrue(okSet)
            assertTrue(msgSet.contains("[-> NEXT] Preview & fence in a 7x7 oak pasture with gate"))
            assertTrue(MinecraftWorldBridge.hasActivePlayGoal())
            assertTrue(MinecraftWorldBridge.buildPromptContextBlock().contains("Build a cozy fenced sheep farm"))

            val (okAdv1, msgAdv1) = MinecraftWorldBridge.executeTool(
                "mc_goal",
                JSONObject().put("action", "advance").put("note", "Built 7x7 oak fence pen with south gate")
            )
            assertTrue(okAdv1)
            assertTrue(msgAdv1.contains("[x] Preview & fence in a 7x7 oak pasture"))
            assertTrue(msgAdv1.contains("[-> NEXT] Gather wheat & lure nearby sheep inside"))

            val (okAdv2, msgAdv2) = MinecraftWorldBridge.executeTool(
                "mc_goal",
                JSONObject().put("action", "advance").put("note", "Two sheep happily inside the pen!")
            )
            assertTrue(okAdv2)
            assertTrue(msgAdv2.contains("Completed Minecraft play goal"))
            assertFalse(MinecraftWorldBridge.hasActivePlayGoal())
            assertTrue(MinecraftWorldBridge.activePlayGoalSummary().contains("Recently completed Minecraft projects: Build a cozy fenced sheep farm"))

            // 3. Verify HIS AutonomousMindLoop responsive embodied cadence & mood/boredom-driven subconscious tics
            val now = 1_000_000L
            val state = AgentMemoryStore.MindState(
                enabled = true,
                phase = "IDLE",
                energy = 0.85,
                boredom = 0.55,
                mood = "restless",
                lastPulseMs = now - 30_000L, // 30s ago: due when embodied (28s), not yet due when unembodied remote (75s)
                lastUserActivityMs = now - 120_000L
            )
            val unembodied = AutonomousMindLoop.decideNextPulse(
                state = state, nowMs = now, userTurnActive = false,
                tempC = 33.0, batteryPct = 85, charging = false, isLocalModel = false,
                isEmbodiedInMinecraft = false
            )
            assertFalse("Unembodied remote pace is 75s, so 30s should wait", unembodied.shouldRun)

            val embodied = AutonomousMindLoop.decideNextPulse(
                state = state, nowMs = now, userTurnActive = false,
                tempC = 33.0, batteryPct = 85, charging = false, isLocalModel = false,
                isEmbodiedInMinecraft = true
            )
            assertTrue("Embodied Minecraft suit pace is 28s, so 30s should wake him to play!", embodied.shouldRun)

            val restlessTic = AutonomousMindLoop.pickSubconsciousMinecraftTic(state, hasActiveGoal = false, seed = 1)
            assertTrue(restlessTic in setOf("fidget_hands", "pace_ponder", "sky_gaze", "spin", "shoulder_check"))
            assertTrue(MinecraftWorldBridge.enqueueSubconsciousTic(restlessTic))

            val syncWithTic = MinecraftWorldBridge.handleSync(JSONObject().put("waitMs", 0L))
            val cmds = syncWithTic.getJSONArray("commands")
            assertEquals(1, cmds.length())
            assertEquals("mc_tic", cmds.getJSONObject(0).getString("tool"))
            assertEquals(restlessTic, cmds.getJSONObject(0).getJSONObject("args").getString("tic"))
        } finally {
            MinecraftWorldBridge.onSuitConnected = null
            MinecraftWorldBridge.resetForTests()
            tmpWs.deleteRecursively()
        }
    }
}

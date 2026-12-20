package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class DependencyAndLearningHarnessTest {

    @Test
    fun aliasResolutionAndMultiPackageSplittingWorkForArchAndPip() {
        assertEquals("nodejs", DependencyAndLearningHarness.resolveArchPackageName("node"))
        assertEquals("ripgrep", DependencyAndLearningHarness.resolveArchPackageName("rg"))
        assertEquals("android-tools", DependencyAndLearningHarness.resolveArchPackageName("adb"))
        assertEquals("pillow", DependencyAndLearningHarness.resolvePipPackageName("PIL"))
        assertEquals("opencv-python", DependencyAndLearningHarness.resolvePipPackageName("cv2"))
        assertEquals("beautifulsoup4", DependencyAndLearningHarness.resolvePipPackageName("bs4"))
        assertTrue(DependencyAndLearningHarness.isLargeDownload("rust"))
        assertFalse(DependencyAndLearningHarness.isLargeDownload("jq"))

        assertEquals(
            listOf("ffmpeg", "yt-dlp", "jq"),
            DependencyAndLearningHarness.splitPackageSpecs("ffmpeg yt-dlp, jq; ffmpeg")
        )
    }

    @Test
    fun canonicalAliasesAndAgencyToolsIncludeAnalyzeAskLearnTools() {
        assertEquals("check_dependencies", AgenticToolkit.canonicalToolName("check_deps"))
        assertEquals("ask_user", AgenticToolkit.canonicalToolName("request_prerequisite"))
        assertEquals("ask_user", AgenticToolkit.canonicalToolName("ask_question"))
        assertEquals("learn_from_answer", AgenticToolkit.canonicalToolName("resolve_request"))
        assertTrue("ask_user" in AgenticToolkit.AGENCY_TOOL_NAMES)
        assertTrue("check_dependencies" in AgenticToolkit.AGENCY_TOOL_NAMES)
        assertTrue("learn_from_answer" in AgenticToolkit.AGENCY_TOOL_NAMES)
    }

    @Test
    fun diagnoseFailureAndExploreBriefGuideInstallOrAskInsteadOfForbiddingMissingTools() {
        val cliDiag = ConversationalHarness.diagnoseFailure(
            toolName = "run_command",
            args = JSONObject().put("command", "rg hello"),
            output = "/bin/sh: rg: command not found",
            attemptCount = 1
        )
        assertEquals(ConversationalHarness.FailureKind.MISSING_CLI, cliDiag.kind)
        assertTrue(
            "Expected install_tool(name=\"ripgrep\", kind=\"pkg\") guidance, got: ${cliDiag.repairGuidance}",
            cliDiag.repairGuidance.contains("ripgrep") && cliDiag.repairGuidance.contains("install_tool")
        )
        assertFalse(cliDiag.repairGuidance.contains("Do not invoke that missing binary directly"))

        val modDiag = ConversationalHarness.diagnoseFailure(
            toolName = "run_python",
            args = JSONObject().put("code", "import PIL"),
            output = "ModuleNotFoundError: No module named 'PIL'",
            attemptCount = 1
        )
        assertEquals(ConversationalHarness.FailureKind.MISSING_MODULE, modDiag.kind)
        assertTrue(modDiag.repairGuidance.contains("pillow") && modDiag.repairGuidance.contains("ask_user"))

        val brief = ConversationalHarness.buildExploreBrief(
            ConversationalHarness.ExploreReport(
                missingClis = listOf("node"),
                unavailableModules = listOf("cv2"),
                foreignRuntime = "Node.js"
            )
        )
        assertTrue(brief.contains("install_tool"))
        assertTrue(brief.contains("opencv-python"))
        assertTrue(brief.contains("ask_user"))
    }

    @Test
    fun analyzeDependenciesClassifiesReadyAutoInstallLargeAndUserPrerequisites() {
        val tmpWs = Files.createTempDirectory("atm_deps_probe_test").toFile()
        try {
            File(tmpWs, ".agents").mkdirs()
            File(tmpWs, ".agents/env").writeText("export HAVE_KEY=supersecret\n", Charsets.UTF_8)
            File(tmpWs, "requirements.txt").writeText("requests==2.32.0\npil>=10.0\n", Charsets.UTF_8)

            val args = JSONObject()
                .put("goal", "Build Spotify audio visualizer")
                .put("packages", JSONArray().put("ffmpeg").put("rg").put("rust"))
                .put("env_vars", JSONArray().put("HAVE_KEY").put("SPOTIFY_CLIENT_ID"))
                .put("permissions", JSONArray().put("shizuku").put("minecraft"))
                .put("manifest", "requirements.txt")

            val (_, report) = DependencyAndLearningHarness.analyzeDependencies(
                workspaceDir = tmpWs,
                args = args,
                shizukuStatus = JSONObject().put("ready", false),
                browserRelayConnected = false,
                minecraftConnected = true
            ) { cmd, _ ->
                val joined = cmd.joinToString(" ")
                when {
                    joined.contains("command -v") -> true to "OK:ffmpeg\nMISS:rg\nMISS:rust"
                    joined.contains("importlib.util") -> true to "OK:requests\nMISS:pil"
                    else -> true to ""
                }
            }

            assertTrue(report, report.contains("cli:ffmpeg"))
            assertTrue(report, report.contains("pip:requests"))
            assertTrue(report, report.contains("env:HAVE_KEY (configured)"))
            assertFalse("Must never leak secret value from .agents/env!", report.contains("supersecret"))
            assertTrue(report, report.contains("bridge:minecraft (CONNECTED)"))
            assertTrue(report, report.contains("ripgrep") && report.contains("kind=\"pkg\""))
            assertTrue(report, report.contains("pillow") && report.contains("kind=\"pip\""))
            assertTrue(report, report.contains("rust") && report.contains("large runtime download"))
            assertTrue(report, report.contains("SPOTIFY_CLIENT_ID"))
            assertTrue(report, report.contains("Shizuku raw ADB permission is not active"))
        } finally {
            tmpWs.deleteRecursively()
        }
    }

    @Test
    fun askLearnCompleteLifecycleCapturesUserReplyAndPersistsLearnedMemory() {
        val tmpWs = Files.createTempDirectory("atm_ask_learn_test").toFile()
        try {
            val memStore = AgentMemoryStore(tmpWs)
            val req = DependencyAndLearningHarness.createOrUpdateRequest(
                workspaceDir = tmpWs,
                goal = "Audio stem splitter",
                question = "Should I install ffmpeg's full audio toolchain or build a lightweight Python filter instead?",
                kind = "approval",
                missingItems = listOf("sox"),
                options = listOf("Install sox via Arch", "Use Python numpy filter"),
                why = "Need pitch-safe filtering for the synth project",
                installAfterApproval = listOf("sox"),
                conversationId = "conv_42",
                nowMs = 1_000_000L
            )
            val reqId = req.getString("id")

            // Deduplicating identical pending question returns same ID
            val dup = DependencyAndLearningHarness.createOrUpdateRequest(
                workspaceDir = tmpWs,
                goal = "Audio stem splitter",
                question = "Should I install ffmpeg's full audio toolchain or build a lightweight Python filter instead?",
                conversationId = "conv_42",
                nowMs = 1_001_000L
            )
            assertEquals(reqId, dup.getString("id"))

            val formatted = DependencyAndLearningHarness.formatQuestionForUser(req)
            assertTrue(formatted.contains("Missing prerequisites: sox"))
            assertTrue(formatted.contains("- Install sox via Arch"))

            val pendingBlock = DependencyAndLearningHarness.buildPendingRequestsContextBlock(tmpWs)
            assertTrue(pendingBlock.contains("Still awaiting user reply"))
            assertTrue(pendingBlock.contains(reqId))

            // User answers naturally in chat
            val matched = DependencyAndLearningHarness.captureUserReplyIfPending(
                workspaceDir = tmpWs,
                userMessage = "Go ahead and install sox — I want real pitch-safe audio filtering.",
                conversationId = "conv_42",
                nowMs = 1_010_000L
            )
            assertEquals(1, matched.size)
            assertEquals(reqId, matched[0].getString("id"))
            assertEquals("answered", matched[0].getString("status"))

            // Next turn sees the answered question and guidance to learn & act
            val answeredBlock = DependencyAndLearningHarness.buildPendingRequestsContextBlock(tmpWs)
            assertTrue(answeredBlock, answeredBlock.contains("User JUST answered your previous question(s)"))
            assertTrue(answeredBlock, answeredBlock.contains("Go ahead and install sox"))
            assertTrue(answeredBlock, answeredBlock.contains("learn_from_answer(request_id=\"$reqId\""))

            // Agent distills learned takeaway into persistent memory & resolves the request
            val (ok, msg) = DependencyAndLearningHarness.recordLearnedAnswer(
                workspaceDir = tmpWs,
                memoryStore = memStore,
                requestId = reqId,
                takeaway = "User prefers installing real audio CLI tools like sox over rough Python approximations for audio filtering.",
                category = "Preferences",
                nowMs = 1_020_000L
            )
            assertTrue(ok)
            assertTrue(msg.contains("resolved"))
            assertTrue(DependencyAndLearningHarness.buildPendingRequestsContextBlock(tmpWs).isEmpty())
            assertTrue(memStore.loadMemoryText().contains("prefers installing real audio CLI tools like sox"))
        } finally {
            tmpWs.deleteRecursively()
        }
    }
}

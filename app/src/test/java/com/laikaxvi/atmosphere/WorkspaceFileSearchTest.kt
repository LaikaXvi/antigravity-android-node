package com.laikaxvi.atmosphere

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class WorkspaceFileSearchTest {

    @Test
    fun searchWorkspaceFindsRootFileImmediatelyAndSkipsRootfsAndBinaries() {
        val ws = Files.createTempDirectory("ws-search-test").toFile()
        try {
            File(ws, "readme_spamton.txt").writeText("BIG SHOT notes in workspace root\n", Charsets.UTF_8)
            val allowedSkill = File(ws, ".agents/skills/demo").apply { mkdirs() }
            File(allowedSkill, "SKILL.md").writeText("demo skill body\n", Charsets.UTF_8)

            // Legacy container / model / binary trees that MUST NEVER be traversed or scanned
            val legacyRootfs = File(ws, ".agents/pkg/root/usr/include").apply { mkdirs() }
            File(legacyRootfs, "trap_header.h").writeText("BIG SHOT trap inside arch rootfs\n", Charsets.UTF_8)
            val modelsDir = File(ws, "models").apply { mkdirs() }
            File(modelsDir, "weights.gguf").writeBytes(byteArrayOf(0x47, 0x47, 0x55, 0x46, 0x00, 0x01, 0x02))
            File(ws, "binary_blob.dat").writeBytes(byteArrayOf(0x01, 0x00, 0x42, 0x49, 0x47))

            val t0 = System.currentTimeMillis()
            val (okName, outName) = WorkspaceFileSearch.searchWorkspace(ws, "readme_spamton")
            val elapsedMs = System.currentTimeMillis() - t0
            assertTrue(okName)
            assertTrue("Expected root filename hit in: $outName", outName.contains("[file] readme_spamton.txt"))
            assertTrue("Search should complete in well under 500ms (took ${elapsedMs}ms)", elapsedMs < 500L)

            val (okText, outText) = WorkspaceFileSearch.searchWorkspace(ws, "BIG SHOT")
            assertTrue(okText)
            assertTrue(outText.contains("readme_spamton.txt:1:"))
            assertFalse("Must never enter .agents/pkg/root: $outText", outText.contains("trap_header.h"))
            assertFalse("Must skip NUL-byte binary files: $outText", outText.contains("binary_blob.dat"))

            val listing = WorkspaceFileSearch.listWorkspaceDirectory(ws, recursive = true, maxDepth = 4)
            assertTrue(listing.contains("readme_spamton.txt"))
            assertFalse("Recursive list_dir must not enter .agents/pkg: $listing", listing.contains(".agents/pkg"))
            assertFalse("Recursive list_dir must not enter models/: $listing", listing.contains("weights.gguf"))
        } finally {
            ws.deleteRecursively()
        }
    }

    @Test
    fun conversationalMetaComplaintDoesNotFalseTriggerWorkspaceSearchTools() {
        val complaint = "installed an update to help you not lose 8 minutes on a one-command response, and you're hung searching for a file in the root of your workspace?"
        assertTrue(ConversationalHarness.isConversationalMetaRemark(complaint))
        assertFalse(ConversationalHarness.promptNeedsTools(complaint))
        val plan = ConversationalHarness.analyze(complaint)
        assertEquals(ConversationalHarness.IntentKind.PURE_CHAT, plan.kind)
        assertFalse(plan.needsTools)

        // Genuine workspace requests must STILL trigger tools normally
        val realSearch = "search for BIG SHOT across files in my workspace"
        assertFalse(ConversationalHarness.isConversationalMetaRemark(realSearch))
        assertTrue(ConversationalHarness.promptNeedsTools(realSearch))

        val realFind = "find config.py in the workspace"
        assertFalse(ConversationalHarness.isConversationalMetaRemark(realFind))
        assertTrue(ConversationalHarness.promptNeedsTools(realFind))
    }
}

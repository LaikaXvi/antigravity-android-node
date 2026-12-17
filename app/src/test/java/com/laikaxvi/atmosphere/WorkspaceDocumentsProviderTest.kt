package com.laikaxvi.atmosphere

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.FileNotFoundException

class WorkspaceDocumentsProviderTest {

    @get:Rule
    val tmpDir = TemporaryFolder()

    @Test
    fun docIdRoundTripAndSandboxTraversalBlocked() {
        val root = tmpDir.newFolder("workspace")
        val sub = File(root, "uploads/vocals.wav").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(32))
        }
        assertEquals(WorkspaceDocumentsProvider.ROOT_DOC_ID, WorkspaceDocumentsProvider.docIdFor(root, root))
        val id = WorkspaceDocumentsProvider.docIdFor(root, sub)
        assertEquals("workspace:uploads/vocals.wav", id)
        assertEquals(sub.canonicalFile, WorkspaceDocumentsProvider.resolveDocFile(root, id))

        try {
            WorkspaceDocumentsProvider.resolveDocFile(root, "workspace:../../etc/passwd")
            fail("Expected FileNotFoundException for path traversal")
        } catch (_: FileNotFoundException) {
            // expected
        }
    }

    @Test
    fun guessMimeTypeHandlesAudioAndCommonFormats() {
        val root = tmpDir.newFolder("mime_ws")
        val wav = File(root, "sample.wav").apply { createNewFile() }
        val mp3 = File(root, "clip.mp3").apply { createNewFile() }
        val dir = File(root, "subdir").apply { mkdirs() }
        assertTrue(WorkspaceDocumentsProvider.guessMimeType(wav).startsWith("audio/"))
        assertTrue(WorkspaceDocumentsProvider.guessMimeType(mp3).startsWith("audio/"))
        assertEquals("vnd.android.document/directory", WorkspaceDocumentsProvider.guessMimeType(dir))
    }
}

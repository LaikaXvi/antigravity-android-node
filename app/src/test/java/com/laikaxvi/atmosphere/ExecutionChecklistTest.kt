package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ExecutionChecklistTest {

    @Test
    fun dynamicAddStepsBracketsNewWorkAndAutoCompletesOnFinish() {
        val emissions = mutableListOf<JSONArray>()
        val cl = ExecutionChecklist { emissions.add(it) }

        // 1) Agent establishes initial execution checklist
        cl.applyToolUpdate(
            JSONObject().put(
                "steps",
                JSONArray()
                    .put(JSONObject().put("title", "Inspect failing service").put("status", "in_progress"))
                    .put(JSONObject().put("title", "Patch root cause").put("status", "pending"))
            )
        )
        assertTrue(cl.agentOwned)
        assertEquals(2, cl.size())

        // 2) Running a tool must NOT clobber or inject raw tool titles into an agent-owned checklist
        cl.onToolStart("Read Foo.kt")
        assertEquals(2, cl.size())
        assertEquals("Inspect failing service", cl.snapshot().getJSONObject(0).getString("title"))

        // 3) New additional steps emerge mid-task: complete current & bracket next-turn steps
        cl.applyToolUpdate(
            JSONObject()
                .put("complete_current", true)
                .put(
                    "add_steps",
                    JSONArray()
                        .put("Update schema migration")
                        .put("Run integration tests")
                        .put("Patch root cause") // duplicate should be ignored
                )
        )
        val mid = cl.snapshot()
        assertEquals(4, mid.length())
        assertEquals("done", mid.getJSONObject(0).getString("status"))
        assertEquals("in_progress", mid.getJSONObject(1).getString("status"))
        assertEquals("Update schema migration", mid.getJSONObject(2).getString("title"))
        assertEquals("pending", mid.getJSONObject(2).getString("status"))
        assertEquals("Run integration tests", mid.getJSONObject(3).getString("title"))

        // 4) As soon as the agent finishes, all remaining steps complete automatically
        cl.finalize(cancelled = false)
        val done = cl.snapshot()
        assertEquals(4, done.length())
        for (i in 0 until done.length()) {
            assertEquals("done", done.getJSONObject(i).getString("status"))
        }
        assertTrue(emissions.size >= 3)
    }

    @Test
    fun cancelledFinalizeDoesNotMarkUnfinishedStepsDone() {
        val cl = ExecutionChecklist()
        cl.applyToolUpdate(
            JSONObject().put(
                "add_steps",
                JSONArray()
                    .put("Investigate logs")
                    .put("Apply fix")
            )
        )
        cl.finalize(cancelled = true)
        val snap = cl.snapshot()
        assertEquals("skipped", snap.getJSONObject(0).getString("status"))
        assertEquals("pending", snap.getJSONObject(1).getString("status"))
    }

    @Test
    fun inlineBracketedNextStepsAreExtractedAndStrippedFromProse() {
        val raw = """
            Found another edge case in the parser.
            [NEXT_STEPS]
            - [x] Reproduce crash
            - Handle empty header
            - Re-run unit tests
            [/NEXT_STEPS]
            Continuing now.
        """.trimIndent()

        val (cleaned, extracted) = ExecutionChecklist.extractInlineBracketedSteps(raw)
        assertFalse(cleaned.contains("[NEXT_STEPS]"))
        assertTrue(cleaned.contains("Found another edge case"))
        assertTrue(cleaned.contains("Continuing now."))
        assertEquals(3, extracted.size)
        assertEquals("Reproduce crash" to "done", extracted[0])
        assertEquals("Handle empty header" to null, extracted[1])
        assertEquals("Re-run unit tests" to null, extracted[2])
    }
}

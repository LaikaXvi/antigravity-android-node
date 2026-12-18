package com.laikaxvi.atmosphere

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ShizukuRawShellTest {

    @Test
    fun normalizeAdbInvocationStripsPrefixAndSynthesizesDaemonQueries() {
        val (cmd1, syn1) = ShizukuShellManager.normalizeAdbInvocation("adb shell dumpsys battery")
        assertEquals("dumpsys battery", cmd1)
        assertNull(syn1)

        val (cmd2, syn2) = ShizukuShellManager.normalizeAdbInvocation("adb -d -s emulator-5554 shell pm list packages -3")
        assertEquals("pm list packages -3", cmd2)
        assertNull(syn2)

        val (cmd3, syn3) = ShizukuShellManager.normalizeAdbInvocation("adb devices -l")
        assertNull(cmd3)
        assertNotNull(syn3)
        assertTrue(syn3!!.contains("shizuku-local\tdevice"))

        val (cmd4, syn4) = ShizukuShellManager.normalizeAdbInvocation("adb logcat")
        assertEquals("logcat -d -t 200", cmd4)
        assertNull(syn4)

        val (cmd5, syn5) = ShizukuShellManager.normalizeAdbInvocation("getprop ro.build.fingerprint")
        assertEquals("getprop ro.build.fingerprint", cmd5)
        assertNull(syn5)
    }

    @Test
    fun canonicalAndNormalizedToolRoutingCoversShizukuAdbTools() {
        assertEquals("adb_shell", AgenticToolkit.canonicalToolName("adb_shell"))
        assertEquals("adb_shell", AgenticToolkit.canonicalToolName("shizuku_shell"))
        assertEquals("adb_shell", AgenticToolkit.canonicalToolName("raw_shell"))
        assertEquals("adb_shell", AgenticToolkit.canonicalToolName("rish"))
        assertEquals("shizuku_status", AgenticToolkit.canonicalToolName("shizuku_status"))
        assertEquals("shizuku_status", AgenticToolkit.canonicalToolName("adb_status"))

        val norm = AgenticToolkit.normalizeToolArgs(
            "adb_shell",
            JSONObject()
                .put("cmd", "pm list packages")
                .put("workdir", "/data/local/tmp")
                .put("timeout_ms", 12_000)
        )
        assertEquals("pm list packages", norm.optString("command"))
        assertEquals("/data/local/tmp", norm.optString("cwd"))
        assertEquals(12_000L, norm.optLong("timeoutMs"))
    }

    @Test
    fun userServiceExecAndStatefulInteractiveSessionLifecycle() {
        if (!File("/bin/sh").exists() && !File("/system/bin/sh").exists()) return

        val svc = ShizukuRawShellUserService()
        val idJson = JSONObject(svc.identityJson())
        assertTrue(idJson.optBoolean("ok"))

        // 1. Stateless raw command execution with custom env + stdin
        val execRes = JSONObject(
            svc.execJson(
                JSONObject()
                    .put("command", "read line; printf 'ECHO:%s:%s' \"\$ATM_TAG\" \"\$line\"")
                    .put("env", JSONObject().put("ATM_TAG", "SHIZUKU_RAW"))
                    .put("stdin", "hello_adb\n")
                    .put("timeoutMs", 5_000L)
                    .toString()
            )
        )
        assertTrue("exec failed: $execRes", execRes.optBoolean("ok"))
        assertEquals(0, execRes.optInt("exitCode"))
        assertEquals("ECHO:SHIZUKU_RAW:hello_adb", execRes.optString("stdout"))

        // 2. Timeout enforcement on hung commands
        val timeoutRes = JSONObject(
            svc.execJson(
                JSONObject()
                    .put("command", "sleep 5")
                    .put("timeoutMs", 300L)
                    .toString()
            )
        )
        assertFalse(timeoutRes.optBoolean("ok"))
        assertTrue(timeoutRes.optBoolean("timedOut"))

        // 3. Stateful interactive raw shell session preserving working directory & shell variables
        val openRes = JSONObject(
            svc.openSessionJson(
                JSONObject()
                    .put("initCommand", "SESSION_VAR=persistent_ok")
                    .toString()
            )
        )
        assertTrue("openSession failed: $openRes", openRes.optBoolean("ok"))
        val sid = openRes.optString("sessionId")
        assertTrue(sid.startsWith("shz_"))

        val writeRes = JSONObject(
            svc.writeSessionJson(
                JSONObject()
                    .put("sessionId", sid)
                    .put("command", "echo STATE:\$SESSION_VAR")
                    .put("waitMs", 1_500L)
                    .put("since", 0L)
                    .toString()
            )
        )
        assertTrue("writeSession failed: $writeRes", writeRes.optBoolean("ok"))
        var combined = writeRes.optString("output")
        var cursor = writeRes.optLong("nextSeq", 0L)
        if (!combined.contains("STATE:persistent_ok")) {
            val poll2 = JSONObject(
                svc.pollSessionJson(
                    JSONObject()
                        .put("sessionId", sid)
                        .put("since", cursor)
                        .put("waitMs", 1_500L)
                        .toString()
                )
            )
            combined += poll2.optString("output")
        }
        assertTrue("Expected stateful env output, got: $combined", combined.contains("STATE:persistent_ok"))

        val listRes = JSONObject(svc.listSessionsJson())
        assertEquals(1, listRes.optJSONArray("sessions")?.length() ?: 0)

        val closeRes = JSONObject(svc.closeSessionJson(sid))
        assertTrue(closeRes.optBoolean("ok"))
    }
}

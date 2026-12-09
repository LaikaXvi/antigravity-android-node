package com.laikaxvi.antigravitynode

import android.content.Context
import android.util.Base64
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import javax.crypto.Cipher
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

/**
 * Encrypted ntfy.sh relay client matching antigravity-slideout/background.js (`ag-browser-dom-*`).
 * Lets AblAgent, LocalGgufAgent, and agy CLI inspect and live-edit the user's active browser tab.
 */
class BrowserRelayClient(private val context: Context) {

    companion object {
        private const val NTFY_BASE = "https://ntfy.sh"
        private const val CHUNK_SIZE = 2800
        private val rng = SecureRandom()

        val BROWSER_TOOL_NAMES = setOf(
            "list_tabs", "read_page", "click_element", "type_text", "scroll_page",
            "navigate", "query_dom", "inspect_dom", "edit_dom", "undo_dom", "inject_css"
        )
    }

    private fun sha256(input: String): ByteArray {
        return MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
    }

    private fun sha256Hex(input: String): String {
        return sha256(input).joinToString("") { "%02x".format(it) }
    }

    private fun encrypt(key: SecretKeySpec, payload: JSONObject): String {
        val iv = ByteArray(12).also { rng.nextBytes(it) }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key, GCMParameterSpec(128, iv))
        val ct = cipher.doFinal(payload.toString().toByteArray(Charsets.UTF_8))
        val blob = ByteArray(iv.size + ct.size)
        System.arraycopy(iv, 0, blob, 0, iv.size)
        System.arraycopy(ct, 0, blob, iv.size, ct.size)
        return Base64.encodeToString(blob, Base64.NO_WRAP)
    }

    private fun decrypt(key: SecretKeySpec, b64: String): JSONObject {
        val blob = Base64.decode(b64.trim(), Base64.DEFAULT)
        if (blob.size < 28) throw IllegalArgumentException("Ciphertext too short")
        val iv = blob.copyOfRange(0, 12)
        val ct = blob.copyOfRange(12, blob.size)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, iv))
        val plain = cipher.doFinal(ct)
        return JSONObject(String(plain, Charsets.UTF_8))
    }

    fun executeTool(name: String, args: JSONObject, timeoutMs: Long = 16_000L): Pair<Boolean, String> {
        val token = NodeForegroundService.getOrCreateToken(context)
        if (token.isBlank()) return false to "Browser relay unavailable: node token not initialized."
        val key = SecretKeySpec(sha256("ag-browser-dom-key:$token"), "AES")
        val cmdTopic = "agb-" + sha256Hex("ag-browser-dom-cmd:$token").take(24)
        val resTopic = "agb-" + sha256Hex("ag-browser-dom-res:$token").take(24)
        val reqId = "req_" + UUID.randomUUID().toString().replace("-", "").take(12)

        val latch = CountDownLatch(1)
        val chunks = ConcurrentHashMap<Int, String>()
        var expectedTotal = -1
        var decryptedResult: JSONObject? = null
        var streamError: String? = null
        val streamReady = CountDownLatch(1)
        var resConnRef: HttpURLConnection? = null

        val listenerThread = Thread {
            try {
                val url = URL("$NTFY_BASE/$resTopic/json?since=now")
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    connectTimeout = 6_000
                    readTimeout = timeoutMs.toInt()
                    setRequestProperty("Accept", "application/x-ndjson")
                }
                resConnRef = conn
                conn.connect()
                streamReady.countDown()
                BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { br ->
                    while (latch.count > 0) {
                        val line = br.readLine() ?: break
                        val trimmed = line.trim()
                        if (trimmed.isEmpty()) continue
                        val msgJson = try { JSONObject(trimmed) } catch (_: Exception) { continue }
                        if (msgJson.optString("event") != "message") continue
                        val raw = msgJson.optString("message", "")
                        val parts = raw.split(":", limit = 4)
                        if (parts.size != 4 || parts[0] != reqId) continue
                        val idx = parts[1].toIntOrNull() ?: continue
                        val total = parts[2].toIntOrNull() ?: continue
                        if (total <= 0) continue
                        expectedTotal = total
                        chunks[idx] = parts[3]
                        if (chunks.size >= expectedTotal) {
                            val combined = (0 until expectedTotal).joinToString("") { chunks[it] ?: "" }
                            decryptedResult = decrypt(key, combined)
                            latch.countDown()
                            break
                        }
                    }
                }
            } catch (e: Exception) {
                if (latch.count > 0) streamError = e.message
                streamReady.countDown()
            }
        }.apply {
            isDaemon = true
            start()
        }

        try {
            streamReady.await(3_000L, TimeUnit.MILLISECONDS)
            val reqObj = JSONObject()
                .put("id", reqId)
                .put("name", name)
                .put("args", args)
            val enc = encrypt(key, reqObj)
            val total = maxOf(1, (enc.length + CHUNK_SIZE - 1) / CHUNK_SIZE)
            for (i in 0 until total) {
                val start = i * CHUNK_SIZE
                val end = minOf(enc.length, start + CHUNK_SIZE)
                val body = "$reqId:$i:$total:${enc.substring(start, end)}"
                val postConn = (URL("$NTFY_BASE/$cmdTopic").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 6_000
                    readTimeout = 8_000
                    setRequestProperty("Content-Type", "text/plain; charset=utf-8")
                }
                postConn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
                val code = postConn.responseCode
                postConn.disconnect()
                if (code !in 200..299) {
                    return false to "Browser relay publish failed (HTTP $code)."
                }
            }

            val got = latch.await(timeoutMs, TimeUnit.MILLISECONDS)
            if (!got || decryptedResult == null) {
                val errNote = streamError?.let { " ($it)" } ?: ""
                return false to "Browser extension did not respond within ${timeoutMs / 1000}s$errNote. Make sure the Antigravity Slideout extension is open and paired in Chrome."
            }
            val res = decryptedResult!!
            val ok = res.optBoolean("ok", true)
            val formatted = res.toString(2)
            val clipped = if (formatted.length > 20_000) formatted.take(20_000) + "\n… [truncated]" else formatted
            return ok to clipped
        } catch (e: Exception) {
            return false to "Browser relay error: ${e.message}"
        } finally {
            try { resConnRef?.disconnect() } catch (_: Exception) {}
            try { listenerThread.interrupt() } catch (_: Exception) {}
        }
    }
}

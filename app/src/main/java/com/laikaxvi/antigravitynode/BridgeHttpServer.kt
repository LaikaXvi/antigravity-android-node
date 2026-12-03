package com.laikaxvi.antigravitynode

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors

/**
 * Lightweight zero-dependency HTTP/1.1 + SSE bridge server implementing
 * /health, /models, /chat, /reset, and /reload for Antigravity Slide-Out.
 */
class BridgeHttpServer(
    private val port: Int,
    private val token: String,
    private val agy: AgyProcessManager
) {
    private val pool = Executors.newCachedThreadPool()
    @Volatile private var running = false
    private var serverSocket: ServerSocket? = null

    fun start() {
        if (running) return
        running = true
        val ss = ServerSocket(port, 50, InetAddress.getByName("0.0.0.0"))
        serverSocket = ss
        NodeLog.add("HTTP/SSE bridge listening on 0.0.0.0:$port")

        pool.submit {
            while (running) {
                try {
                    val client = ss.accept()
                    pool.submit { handleClient(client) }
                } catch (e: Exception) {
                    if (running) NodeLog.add("Accept error: ${e.message}")
                }
            }
        }
    }

    fun stop() {
        running = false
        try { serverSocket?.close() } catch (_: Exception) {}
        serverSocket = null
        agy.closeProcess()
        NodeLog.add("HTTP/SSE bridge stopped.")
    }

    private fun handleClient(socket: Socket) {
        socket.use { sock ->
            sock.soTimeout = 180_000
            val input = BufferedInputStream(sock.getInputStream())
            val out = BufferedOutputStream(sock.getOutputStream())

            val reqLine = readLine(input) ?: return
            val parts = reqLine.split(" ")
            if (parts.size < 2) return
            val method = parts[0].uppercase()
            val path = parts[1].substringBefore("?")

            val headers = mutableMapOf<String, String>()
            while (true) {
                val h = readLine(input) ?: break
                if (h.isEmpty()) break
                val colon = h.indexOf(':')
                if (colon > 0) {
                    headers[h.substring(0, colon).trim().lowercase()] =
                        h.substring(colon + 1).trim()
                }
            }

            if (method == "OPTIONS") {
                writeResponse(out, 204, "text/plain", ByteArray(0))
                return
            }

            if (path == "/health" && method == "GET") {
                val json = JSONObject().apply {
                    put("ok", true)
                    put("backend", "agy-android-node")
                    put("warm", agy.isWarm())
                    put("conversationId", agy.conversationId)
                }
                writeJson(out, 200, json)
                return
            }

            // All other endpoints require Bearer token
            if (token.isNotBlank() && headers["authorization"] != "Bearer $token") {
                writeJson(out, 401, JSONObject().put("ok", false).put("error", "Unauthorized"))
                return
            }

            val contentLen = headers["content-length"]?.toIntOrNull() ?: 0
            val bodyBytes = if (contentLen > 0) readExact(input, contentLen) else ByteArray(0)
            val bodyStr = String(bodyBytes, Charsets.UTF_8)

            try {
                when {
                    path == "/models" && method == "GET" -> {
                        val list = agy.listModels()
                        val arr = JSONArray()
                        for ((id, label) in list) {
                            arr.put(JSONObject().put("id", id).put("label", label))
                        }
                        writeJson(out, 200, JSONObject().put("ok", true).put("models", arr))
                    }
                    path == "/reset" && method == "POST" -> {
                        agy.closeProcess()
                        writeJson(out, 200, JSONObject().put("ok", true))
                    }
                    path == "/reload" && method == "POST" -> {
                        agy.closeProcess()
                        writeJson(out, 200, JSONObject().put("ok", true).put("reloaded", true))
                    }
                    path == "/chat" && method == "POST" -> {
                        handleChat(out, headers, bodyStr)
                    }
                    else -> {
                        writeJson(out, 404, JSONObject().put("ok", false).put("error", "Not found"))
                    }
                }
            } catch (e: Exception) {
                NodeLog.add("Request error ($path): ${e.message}")
                writeJson(out, 500, JSONObject().put("ok", false).put("error", e.message ?: "Internal error"))
            }
        }
    }

    private fun handleChat(out: BufferedOutputStream, headers: Map<String, String>, bodyStr: String) {
        val body = JSONObject(bodyStr)
        val messages = body.optJSONArray("messages")
        if (messages == null || messages.length() == 0) {
            writeJson(out, 400, JSONObject().put("ok", false).put("error", "No messages provided"))
            return
        }
        val lastUser = messages.getJSONObject(messages.length() - 1).optString("content")
        val ctx = body.optJSONObject("context")
        val prompt = if (ctx != null) {
            buildString {
                append("[Browser page context]\n")
                append("Title: ").append(ctx.optString("title")).append("\n")
                append("URL: ").append(ctx.optString("url")).append("\n")
                val sel = ctx.optString("selection")
                if (sel.isNotBlank()) append("Selection:\n").append(sel).append("\n")
                append("\n[User message]\n").append(lastUser)
            }
        } else {
            lastUser
        }
        val model = body.optString("model").takeIf { it.isNotBlank() }
        val wantsSse = (headers["accept"] ?: "").contains("text/event-stream", ignoreCase = true)

        if (wantsSse) {
            val header = buildString {
                append("HTTP/1.1 200 OK\r\n")
                append("Content-Type: text/event-stream; charset=utf-8\r\n")
                append("Cache-Control: no-cache\r\n")
                append("Connection: close\r\n")
                append("Access-Control-Allow-Origin: *\r\n")
                append("Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n")
                append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n")
            }
            out.write(header.toByteArray(Charsets.UTF_8))
            out.flush()

            val result = agy.runTurn(prompt, model) { ev ->
                val chunk = "data: ${ev}\n\n"
                out.write(chunk.toByteArray(Charsets.UTF_8))
                out.flush()
            }
            val doneChunk = "data: ${JSONObject().put("reply", result.optString("reply"))}\n\ndata: [DONE]\n\n"
            out.write(doneChunk.toByteArray(Charsets.UTF_8))
            out.flush()
        } else {
            val result = agy.runTurn(prompt, model) {}
            writeJson(out, 200, result)
        }
    }

    private fun writeJson(out: BufferedOutputStream, status: Int, json: JSONObject) {
        writeResponse(out, status, "application/json; charset=utf-8", json.toString().toByteArray(Charsets.UTF_8))
    }

    private fun writeResponse(out: BufferedOutputStream, status: Int, contentType: String, body: ByteArray) {
        val reason = when (status) {
            200 -> "OK"
            204 -> "No Content"
            400 -> "Bad Request"
            401 -> "Unauthorized"
            404 -> "Not Found"
            else -> "Internal Server Error"
        }
        val header = buildString {
            append("HTTP/1.1 $status $reason\r\n")
            append("Content-Type: $contentType\r\n")
            append("Content-Length: ${body.size}\r\n")
            append("Connection: close\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n")
            append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n")
        }
        out.write(header.toByteArray(Charsets.UTF_8))
        if (body.isNotEmpty()) out.write(body)
        out.flush()
    }

    private fun readLine(input: BufferedInputStream): String? {
        val baos = ByteArrayOutputStream()
        var prev = -1
        while (true) {
            val b = input.read()
            if (b == -1) return if (baos.size() == 0) null else String(baos.toByteArray(), Charsets.UTF_8)
            if (b == '\n'.code) {
                val arr = baos.toByteArray()
                val len = if (prev == '\r'.code && arr.isNotEmpty()) arr.size - 1 else arr.size
                return String(arr, 0, len, Charsets.UTF_8)
            }
            baos.write(b)
            prev = b
        }
    }

    private fun readExact(input: BufferedInputStream, len: Int): ByteArray {
        val buf = ByteArray(len)
        var read = 0
        while (read < len) {
            val n = input.read(buf, read, len - read)
            if (n <= 0) break
            read += n
        }
        return buf
    }
}

package com.laikaxvi.antigravitynode

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URLDecoder
import java.util.concurrent.Executors

/**
 * Zero-dependency HTTP/1.1 + SSE bridge server implementing:
 *   GET  /health, /models, /device, /clipboard, /files, /files/<relpath>
 *   POST /chat, /agy, /reset, /reload, /notify, /clipboard
 */
class BridgeHttpServer(
    private val port: Int,
    private val token: String,
    private val agy: AgyProcessManager,
    private val hardware: DeviceHardwareManager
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

    private fun parseQuery(query: String?): Map<String, String> {
        if (query.isNullOrBlank()) return emptyMap()
        val map = mutableMapOf<String, String>()
        for (pair in query.split("&")) {
            val eq = pair.indexOf('=')
            if (eq > 0) {
                val k = URLDecoder.decode(pair.substring(0, eq), "UTF-8")
                val v = URLDecoder.decode(pair.substring(eq + 1), "UTF-8")
                map[k] = v
            }
        }
        return map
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
            val fullTarget = parts[1]
            val path = fullTarget.substringBefore("?")
            val query = parseQuery(fullTarget.substringAfter("?", ""))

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

            if (path == "/pair" && method == "GET") {
                val html = """
                    <!doctype html>
                    <html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
                    <title>Pair Antigravity Node</title>
                    <style>
                      body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1115;color:#e6e8ec;font-family:system-ui,sans-serif;padding:20px}
                      .card{max-width:440px;width:100%;background:#161920;border:1px solid #252a35;border-radius:14px;padding:22px;display:flex;flex-direction:column;gap:12px}
                      h1{margin:0;font-size:18px}p{margin:0;color:#8e96a4;font-size:13px;line-height:1.5}
                      .mono{font-family:monospace;font-size:12px;background:#0a0c10;border:1px solid #252a35;border-radius:8px;padding:10px;word-break:break-all}
                      button{padding:10px 14px;border:none;border-radius:9px;background:#8ab4f8;color:#0f1115;font-weight:700;font-size:13.5px;cursor:pointer}
                    </style></head><body><div class="card">
                      <h1>Pair with Antigravity Node</h1>
                      <p>Copy the single pairing code below and paste it into the <b>Quick Pair</b> box in Antigravity Slide-Out Settings (or scan this page's QR from another Android Node).</p>
                      <div class="mono" id="codeBox">Reading pairing fragment…</div>
                      <button id="copyBtn">Copy Pairing Code</button>
                    </div><script>
                      const frag = (location.hash || "").replace(/^#/, "");
                      const code = frag ? "agpair://" + frag : "";
                      document.getElementById("codeBox").textContent = code || "Missing #fragment in URL.";
                      document.getElementById("copyBtn").onclick = () => {
                        if (!code) return;
                        navigator.clipboard.writeText(code).then(() => {
                          document.getElementById("copyBtn").textContent = "Copied! Paste into Slide-Out Quick Pair";
                        });
                      };
                    </script></body></html>
                """.trimIndent()
                writeResponse(out, 200, "text/html; charset=utf-8", html.toByteArray(Charsets.UTF_8))
                return
            }

            // Auth check: Bearer header OR ?token= query param (for <img src="/files/...">)
            val authed = token.isBlank() ||
                headers["authorization"] == "Bearer $token" ||
                query["token"] == token
            if (!authed) {
                writeJson(out, 401, JSONObject().put("ok", false).put("error", "Unauthorized"))
                return
            }

            val contentLen = headers["content-length"]?.toIntOrNull() ?: 0
            val bodyBytes = if (contentLen > 0) readExact(input, contentLen) else ByteArray(0)
            val bodyStr = String(bodyBytes, Charsets.UTF_8)

            try {
                when {
                    path == "/models" && method == "GET" -> {
                        val list = agy.listModels(force = query["refresh"] == "1")
                        val arr = JSONArray()
                        for ((id, label) in list) {
                            arr.put(JSONObject().put("id", id).put("label", label))
                        }
                        writeJson(out, 200, JSONObject().put("ok", true).put("models", arr))
                    }
                    path == "/device" && method == "GET" -> {
                        writeJson(out, 200, hardware.getTelemetry())
                    }
                    path == "/notify" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val id = hardware.sendNotification(
                            body.optString("title", "Antigravity Agent"),
                            body.optString("body", "")
                        )
                        writeJson(out, 200, JSONObject().put("ok", true).put("notificationId", id))
                    }
                    path == "/clipboard" && method == "GET" -> {
                        writeJson(out, 200, JSONObject().put("ok", true).put("text", hardware.getClipboard()))
                    }
                    path == "/clipboard" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val ok = hardware.setClipboard(body.optString("text", ""))
                        writeJson(out, 200, JSONObject().put("ok", ok))
                    }
                    path == "/files" && method == "GET" -> {
                        writeJson(out, 200, listWorkspaceFiles())
                    }
                    path.startsWith("/files/") && method == "GET" -> {
                        val rel = URLDecoder.decode(path.removePrefix("/files/"), "UTF-8")
                        serveWorkspaceFile(out, rel)
                    }
                    path == "/agy" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val argsArr = body.optJSONArray("args")
                        val argsList = mutableListOf<String>()
                        if (argsArr != null) {
                            for (i in 0 until argsArr.length()) argsList.add(argsArr.getString(i))
                        }
                        val output = agy.runDirectCli(argsList)
                        writeJson(out, 200, JSONObject().put("ok", true).put("output", output))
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

    private fun listWorkspaceFiles(): JSONObject {
        val root = agy.workspaceDir.canonicalFile
        val items = JSONArray()
        val files = root.walkTopDown()
            .onEnter { dir -> !dir.name.startsWith(".") && dir.name != "__pycache__" }
            .filter { it.isFile }
            .sortedByDescending { it.lastModified() }
            .take(150)

        for (f in files) {
            val rel = f.canonicalFile.relativeTo(root).path.replace('\\', '/')
            val mime = guessMime(f.name)
            items.put(JSONObject().apply {
                put("path", rel)
                put("name", f.name)
                put("size", f.length())
                put("modified", f.lastModified())
                put("mime", mime)
                put("isImage", mime.startsWith("image/"))
            })
        }
        return JSONObject().put("ok", true).put("files", items)
    }

    private fun serveWorkspaceFile(out: BufferedOutputStream, relPath: String) {
        val root = agy.workspaceDir.canonicalFile
        val target = File(root, relPath).canonicalFile
        if (!target.path.startsWith(root.path) || !target.exists() || !target.isFile) {
            writeJson(out, 404, JSONObject().put("ok", false).put("error", "File not found"))
            return
        }
        val bytes = target.readBytes()
        writeResponse(out, 200, guessMime(target.name), bytes)
    }

    private fun guessMime(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "png" -> "image/png"
        "jpg", "jpeg" -> "image/jpeg"
        "webp" -> "image/webp"
        "gif" -> "image/gif"
        "svg" -> "image/svg+xml"
        "json" -> "application/json; charset=utf-8"
        "md", "txt", "py", "kt", "js", "ts", "css", "sh", "log" -> "text/plain; charset=utf-8"
        "html", "htm" -> "text/html; charset=utf-8"
        else -> "application/octet-stream"
    }

    private fun handleChat(out: BufferedOutputStream, headers: Map<String, String>, bodyStr: String) {
        val body = JSONObject(bodyStr)
        val messages = body.optJSONArray("messages")
        if (messages == null || messages.length() == 0) {
            writeJson(out, 400, JSONObject().put("ok", false).put("error", "No messages provided"))
            return
        }
        val lastUser = messages.getJSONObject(messages.length() - 1).optString("content")

        // Support direct `/agy <subcommand>` right from chat or slide-out
        if (lastUser.trim().startsWith("/agy ") || lastUser.trim() == "/agy") {
            val rawArgs = lastUser.trim().removePrefix("/agy").trim()
            val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
            val cliOut = agy.runDirectCli(argsList)
            val reply = "```text\n$cliOut\n```"
            val wantsSse = (headers["accept"] ?: "").contains("text/event-stream", ignoreCase = true)
            if (wantsSse) {
                writeSseHeaders(out)
                out.write("data: ${JSONObject().put("reply", reply)}\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                out.flush()
            } else {
                writeJson(out, 200, JSONObject().put("ok", true).put("reply", reply))
            }
            return
        }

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
        val reqCid = body.optString("conversationId").takeIf { it.isNotBlank() }
        val wantsSse = (headers["accept"] ?: "").contains("text/event-stream", ignoreCase = true)

        if (wantsSse) {
            writeSseHeaders(out)
            val result = agy.runTurn(prompt, model, reqCid) { ev ->
                val chunk = "data: ${ev}\n\n"
                out.write(chunk.toByteArray(Charsets.UTF_8))
                out.flush()
            }
            val doneObj = JSONObject()
                .put("reply", result.optString("reply"))
                .put("conversationId", result.optString("conversationId"))
            val doneChunk = "data: ${doneObj}\n\ndata: [DONE]\n\n"
            out.write(doneChunk.toByteArray(Charsets.UTF_8))
            out.flush()
        } else {
            val result = agy.runTurn(prompt, model, reqCid) {}
            writeJson(out, 200, result)
        }
    }

    private fun writeSseHeaders(out: BufferedOutputStream) {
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

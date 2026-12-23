package com.laikaxvi.atmosphere

import android.os.Build
import android.os.SystemClock
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URLDecoder
import java.security.SecureRandom
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Zero-dependency HTTP/1.1 + SSE bridge server implementing:
 *   GET  /health, /node-info, /models, /device, /clipboard, /files, /files/<relpath>, /pair, /p/<ticket>
 *   POST /chat, /agy, /reset, /reload, /notify, /clipboard, /pair-ticket
 */
class BridgeHttpServer(
    private val port: Int,
    private val token: String,
    private val agy: AgyProcessManager,
    private val hardware: DeviceHardwareManager
) {
    private data class PairTicket(
        val id: String,
        val expiresAtMs: Long,
        val remainingUses: AtomicInteger = AtomicInteger(5)
    )

    private val pool = Executors.newCachedThreadPool()
    private val bindLock = Any()
    private val pairTickets = ConcurrentHashMap<String, PairTicket>()
    private val ticketRandom = SecureRandom()
    internal val convStore = NodeConversationStore(agy.workspaceDir.parentFile ?: agy.workspaceDir)
    internal val accountStore = NodeAccountStore(agy.workspaceDir.parentFile ?: agy.workspaceDir)
    internal val localGguf = LocalGgufManager(agy.appContext, agy.workspaceDir)
    internal val ggufAgent = LocalGgufAgent(agy, localGguf)
    internal val ablAgent = AblAgent(agy, localGguf)
    internal val mindLoop = AutonomousMindLoop(agy, hardware, localGguf, ggufAgent, ablAgent, convStore)
    @Volatile private var running = false
    @Volatile private var serverSocket: ServerSocket? = null

    private fun mintPairTicket(): PairTicket {
        val now = System.currentTimeMillis()
        pairTickets.entries.removeIf { it.value.expiresAtMs < now || it.value.remainingUses.get() <= 0 }
        val alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        val id = buildString(10) {
            repeat(10) { append(alphabet[ticketRandom.nextInt(alphabet.length)]) }
        }
        val ticket = PairTicket(id = id, expiresAtMs = now + 15 * 60_000L)
        pairTickets[id] = ticket
        return ticket
    }

    private fun openServerSocket(): ServerSocket {
        return ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress("0.0.0.0", port), 50)
        }
    }

    fun start() {
        if (running) return
        running = true
        synchronized(bindLock) {
            serverSocket = openServerSocket()
        }
        NodeLog.add("HTTP/SSE bridge listening on 0.0.0.0:$port")
        mindLoop.start()

        pool.submit {
            while (running) {
                val ss = synchronized(bindLock) {
                    val cur = serverSocket
                    if (cur != null && !cur.isClosed) cur
                    else {
                        try {
                            openServerSocket().also {
                                serverSocket = it
                                NodeLog.add("HTTP/SSE bridge rebound on 0.0.0.0:$port")
                            }
                        } catch (e: Exception) {
                            NodeLog.add("Rebind error: ${e.message}")
                            null
                        }
                    }
                }
                if (ss == null) {
                    try { Thread.sleep(1500) } catch (_: InterruptedException) { break }
                    continue
                }
                try {
                    val client = ss.accept()
                    pool.submit { handleClient(client) }
                } catch (e: Exception) {
                    if (running) {
                        NodeLog.add("Accept error: ${e.message}; verifying listener…")
                        synchronized(bindLock) {
                            if (serverSocket === ss) {
                                try { ss.close() } catch (_: Exception) {}
                                serverSocket = null
                            }
                        }
                        try { Thread.sleep(500) } catch (_: InterruptedException) { break }
                    }
                }
            }
        }
    }

    /**
     * Ensures the listening socket is healthy after Android network transitions.
     */
    fun ensureListening() {
        if (!running) return
        synchronized(bindLock) {
            val cur = serverSocket
            if (cur == null || cur.isClosed) {
                try {
                    serverSocket = openServerSocket()
                    NodeLog.add("HTTP/SSE bridge listener restored on 0.0.0.0:$port")
                } catch (e: Exception) {
                    NodeLog.add("Listener restore warning: ${e.message}")
                }
            }
        }
    }

    fun stop() {
        running = false
        mindLoop.stop()
        synchronized(bindLock) {
            try { serverSocket?.close() } catch (_: Exception) {}
            serverSocket = null
        }
        agy.toolkit.shizukuShell.unbindService(removeDaemon = false)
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
            try {
                sock.tcpNoDelay = true
                sock.keepAlive = true
                sock.soTimeout = 30_000
            } catch (_: Exception) {}

            val input = BufferedInputStream(sock.getInputStream())
            val out = BufferedOutputStream(sock.getOutputStream())

            val reqLine = try { readLine(input) } catch (_: Exception) { null } ?: return
            val parts = reqLine.split(" ")
            if (parts.size < 2) return
            val method = parts[0].uppercase()
            val fullTarget = parts[1]
            val path = fullTarget.substringBefore("?")
            val query = parseQuery(fullTarget.substringAfter("?", ""))

            val headers = mutableMapOf<String, String>()
            while (true) {
                val h = try { readLine(input) } catch (_: Exception) { null } ?: break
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
                val mindState = agy.toolkit.memoryStore.loadMindState()
                val (bgCount, bgTitle) = agy.toolkit.backgroundTasks.activeSummary()
                val statusLabel = when {
                    agy.isBusy -> if (mindState.currentFocus.isNotBlank()) "Working: ${mindState.currentFocus}" else "Thinking…"
                    bgCount > 0 -> "Running ${bgCount} task${if (bgCount > 1) "s" else ""}: $bgTitle"
                    mindState.phase == "SLEEPING" -> "Sleeping"
                    mindState.phase == "RESTING" -> "Resting"
                    mindState.wakingUpUntilMs > System.currentTimeMillis() -> "Waking gently"
                    mindState.phase != "IDLE" && mindState.currentFocus.isNotBlank() -> mindState.currentFocus
                    mindState.currentFocus.isNotBlank() -> mindState.currentFocus
                    else -> "Ready"
                }
                val json = JSONObject().apply {
                    put("ok", true)
                    put("backend", "agy-android-node")
                    put("nodeId", convStore.nodeId)
                    put("nodeTag", convStore.nodeTag)
                    val friendlyName = "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}".trim()
                        .ifBlank { "Android World" }
                    put("nodeName", friendlyName)
                    put("agentStatus", statusLabel)
                    put("currentFocus", mindState.currentFocus)
                    put("phase", mindState.phase)
                    put("activeTaskCount", bgCount)
                    put("activeTaskTitle", bgTitle)
                    put("warm", agy.isWarm())
                    put("busy", agy.isBusy)
                    put("conversationId", agy.conversationId)
                    put("supportsHistoryResume", true)
                    val shzReady = agy.toolkit.shizukuShell.isBinderAlive() && agy.toolkit.shizukuShell.isPermissionGranted()
                    put("shizukuReady", shzReady)
                    put("shizukuPrivilege", agy.toolkit.shizukuShell.privilegeLabel())
                    put("uptimeSec", SystemClock.elapsedRealtime() / 1000)
                    val bearer = headers["authorization"]
                        ?.takeIf { it.startsWith("Bearer ", ignoreCase = true) }
                        ?.substring(7)
                        ?.trim()
                        .orEmpty()
                    if (token.isNotBlank() && bearer == token) {
                        put("tunnelStatus", NodeForegroundService.tunnelStatus)
                        val liveTunnel = NodeForegroundService.currentTunnelUrl
                            ?.trim()
                            ?.removeSuffix("/")
                            ?.takeIf { it.startsWith("https://") }
                        if (!liveTunnel.isNullOrBlank()) {
                            put("publicEndpointUrl", if (liveTunnel.endsWith("/chat")) liveTunnel else "$liveTunnel/chat")
                        }
                        NodeForegroundService.reachableLanEndpoint()?.let { put("lanEndpointUrl", it) }
                    }
                }
                writeJson(out, 200, json)
                return
            }

            if (path == "/tasks" && method == "GET") {
                writeJson(out, 200, JSONObject().put("ok", true).put("tasks", agy.toolkit.backgroundTasks.listTasks()))
                return
            }

            if (path == "/pair" && method == "GET") {
                val html = """
                    <!doctype html>
                    <html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
                    <title>Pair Atmosphere</title>
                    <style>
                      body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1115;color:#e6e8ec;font-family:system-ui,sans-serif;padding:20px}
                      .card{max-width:440px;width:100%;background:#161920;border:1px solid #252a35;border-radius:14px;padding:22px;display:flex;flex-direction:column;gap:12px}
                      h1{margin:0;font-size:18px}p{margin:0;color:#8e96a4;font-size:13px;line-height:1.5}
                      .mono{font-family:monospace;font-size:12px;background:#0a0c10;border:1px solid #252a35;border-radius:8px;padding:10px;word-break:break-all}
                      button{padding:10px 14px;border:none;border-radius:9px;background:#8ab4f8;color:#0f1115;font-weight:700;font-size:13.5px;cursor:pointer}
                    </style></head><body><div class="card">
                      <h1>Pair with Atmosphere</h1>
                      <p>Copy the single pairing code below and paste it into the <b>Quick Pair</b> box in Atmosphere Slide-Out Settings (or scan this page's QR from another Android Node).</p>
                      <div class="mono" id="codeBox">Reading pairing fragment…</div>
                      <button id="copyBtn">Copy Pairing Code</button>
                    </div><script>
                      const frag = (location.hash || "").replace(/^#/, "");
                      const code = frag ? "atmpair://" + frag : "";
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

            if (path.startsWith("/p/") && method == "GET") {
                val tid = path.removePrefix("/p/").trim()
                val ticket = pairTickets[tid]
                val now = System.currentTimeMillis()
                if (ticket == null || ticket.expiresAtMs < now || ticket.remainingUses.get() <= 0) {
                    if (tid.isNotEmpty()) pairTickets.remove(tid)
                    val wantsJson = (headers["accept"] ?: "").contains("application/json", ignoreCase = true) ||
                        query["format"] == "json"
                    if (wantsJson) {
                        writeJson(out, 410, JSONObject().put("ok", false).put("error", "Pairing code expired"))
                    } else {
                        val expiredHtml = "<!doctype html><html><body style='background:#0f1115;color:#e6e8ec;font-family:system-ui;display:grid;place-items:center;min-height:100vh'><div style='max-width:400px;text-align:center'><h2>Pairing Code Expired</h2><p style='color:#8e96a4'>Generate a fresh 6-character code on your Atmosphere.</p></div></body></html>"
                        writeResponse(out, 410, "text/html; charset=utf-8", expiredHtml.toByteArray(Charsets.UTF_8))
                    }
                    return
                }
                val left = ticket.remainingUses.decrementAndGet()
                if (left <= 0) pairTickets.remove(tid)

                val ep = NodeForegroundService.currentEndpoint()
                val lanEp = NodeForegroundService.reachableLanEndpoint()
                val nodeName = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifBlank { "Android Node" }
                val wantsJson = (headers["accept"] ?: "").contains("application/json", ignoreCase = true) ||
                    query["format"] == "json"
                if (wantsJson) {
                    val json = JSONObject().apply {
                        put("ok", true)
                        put("url", ep)
                        put("token", token)
                        put("name", nodeName)
                        if (!lanEp.isNullOrBlank() && lanEp != ep) put("lanUrl", lanEp)
                    }
                    writeJson(out, 200, json)
                } else {
                    val pairCode = PairingHelper.buildPairCode(ep, token, nodeName, lanEp)
                    val html = """
                        <!doctype html>
                        <html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
                        <title>Pair Atmosphere</title>
                        <style>
                          body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0f1115;color:#e6e8ec;font-family:system-ui,sans-serif;padding:20px}
                          .card{max-width:440px;width:100%;background:#161920;border:1px solid #252a35;border-radius:14px;padding:22px;display:flex;flex-direction:column;gap:12px}
                          h1{margin:0;font-size:18px}p{margin:0;color:#8e96a4;font-size:13px;line-height:1.5}
                          .mono{font-family:monospace;font-size:12px;background:#0a0c10;border:1px solid #252a35;border-radius:8px;padding:10px;word-break:break-all}
                          button{padding:10px 14px;border:none;border-radius:9px;background:#8ab4f8;color:#0f1115;font-weight:700;font-size:13.5px;cursor:pointer}
                        </style></head><body><div class="card">
                          <h1>Pair with Atmosphere</h1>
                          <p>Copy the pairing code below and paste it into <b>Quick Pair</b> in Atmosphere Slide-Out or another Android Node client.</p>
                          <div class="mono" id="codeBox"></div>
                          <button id="copyBtn">Copy Pairing Code</button>
                        </div><script>
                          const code = ${JSONObject.quote(pairCode)};
                          document.getElementById("codeBox").textContent = code;
                          document.getElementById("copyBtn").onclick = () => {
                            navigator.clipboard.writeText(code).then(() => {
                              document.getElementById("copyBtn").textContent = "Copied! Paste into Quick Pair";
                            });
                          };
                        </script></body></html>
                    """.trimIndent()
                    writeResponse(out, 200, "text/html; charset=utf-8", html.toByteArray(Charsets.UTF_8))
                }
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

            val contentLenLong = headers["content-length"]?.toLongOrNull() ?: 0L
            // Streaming binary upload route: write straight to disk without buffering into RAM
            if ((method == "PUT" && path.startsWith("/files/")) || (method == "POST" && path == "/files/upload")) {
                val rawRel = if (method == "PUT") {
                    path.removePrefix("/files/").replace("+", "%2B")
                } else {
                    (query["path"] ?: headers["x-file-path"] ?: "").replace("+", "%2B")
                }
                val rel = try { URLDecoder.decode(rawRel, "UTF-8") } catch (_: Exception) { rawRel }
                val maxStreamBytes = 250L * 1024L * 1024L
                if (contentLenLong < 0L || contentLenLong > maxStreamBytes) {
                    writeJson(out, 413, JSONObject().put("ok", false).put("error", "File too large (max 250 MB)"))
                    return
                }
                try { sock.soTimeout = 180_000 } catch (_: Exception) {}
                val (code, resp) = streamUploadWorkspaceFile(rel, input, contentLenLong)
                writeJson(out, code, resp)
                return
            }

            if (contentLenLong > 48L * 1024L * 1024L) {
                writeJson(out, 413, JSONObject().put("ok", false).put("error", "Request payload too large (use PUT /files/<path> for files up to 250 MB)"))
                return
            }
            val contentLen = contentLenLong.toInt()
            if (contentLen > 1024 * 1024) {
                try { sock.soTimeout = 120_000 } catch (_: Exception) {}
            }
            val bodyBytes = if (contentLen > 0) readExact(input, contentLen) else ByteArray(0)
            val bodyStr = String(bodyBytes, Charsets.UTF_8)

            // Once the full request is read, disable read timeout so long SSE responses stay open
            try { sock.soTimeout = 0 } catch (_: Exception) {}

            val headersSent = AtomicBoolean(false)
            try {
                // Paired Bearer token requests work directly (like agy CLI) without requiring slide-out SSO.
                // Optional X-Atmosphere-Session is still accepted when provided by a signed-in client.
                when {
                    path == "/pair-ticket" && method == "POST" -> {
                        val ticket = mintPairTicket()
                        val ep = NodeForegroundService.currentEndpoint()
                        val base = ep.removeSuffix("/chat").removeSuffix("/")
                        val json = JSONObject().apply {
                            put("ok", true)
                            put("ticketId", ticket.id)
                            put("ticketUrl", "$base/p/${ticket.id}")
                            put("endpoint", ep)
                            put("expiresInSec", 900)
                        }
                        writeJson(out, 200, json)
                    }
                    path == "/node-info" && method == "GET" -> {
                        val json = JSONObject().apply {
                            put("ok", true)
                            put("name", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
                            put("endpoint", NodeForegroundService.currentEndpoint())
                            put("lanEndpoint", NodeForegroundService.lanEndpoint())
                            put("tunnelUrl", NodeForegroundService.currentTunnelUrl ?: "")
                            put("warm", agy.isWarm())
                            put("busy", agy.isBusy)
                            put("conversationId", agy.conversationId)
                        }
                        writeJson(out, 200, json)
                    }
                    path == "/models" && method == "GET" -> {
                        val list = agy.listModels(force = query["refresh"] == "1")
                        val arr = JSONArray()
                        for ((id, label) in list) {
                            arr.put(JSONObject().put("id", id).put("label", label))
                        }
                        if (localGguf.isAblConfigured()) {
                            val ablList = localGguf.ablModels.ifEmpty { listOf("abliterated-model") }
                            for (mId in ablList) {
                                arr.put(
                                    JSONObject()
                                        .put("id", "abl:$mId")
                                        .put("label", "Abliteration · $mId")
                                        .put("abl", true)
                                )
                            }
                        }
                        for (g in localGguf.discoverModels()) {
                            arr.put(
                                JSONObject()
                                    .put("id", g.id)
                                    .put("label", "Local GGUF · ${g.name} (${localGguf.formatSize(g.sizeBytes)})")
                                    .put("localGguf", true)
                            )
                        }
                        writeJson(out, 200, JSONObject().put("ok", true).put("models", arr))
                    }
                    path == "/gguf/models" && method == "GET" -> {
                        writeJson(
                            out,
                            200,
                            localGguf.statusJson()
                                .put("systemPrompt", agy.toolkit.getSystemPrompt())
                                .put("defaultSystemPrompt", AgenticToolkit.DEFAULT_SYSTEM_PROMPT)
                                .put("isCustomSystemPrompt", agy.toolkit.hasCustomSystemPrompt())
                        )
                    }
                    path == "/proot/status" && method == "GET" -> {
                        val term = agy.toolkit.terminal
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("prootAvailable", term.isProotAvailable())
                                .put("realRootfsInstalled", term.isRealRootfsInstalled())
                        )
                    }
                    path == "/proot/bootstrap" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val force = body.optBoolean("force", false)
                        val res = agy.toolkit.terminal.repairContainer(forceRebootstrap = force)
                        writeJson(out, if (res.optBoolean("ok")) 200 else 500, res)
                    }
                    (path == "/shizuku/status" || path == "/adb/status") && method == "GET" -> {
                        writeJson(out, 200, agy.toolkit.shizukuShell.getStatusJson())
                    }
                    (path == "/shizuku/permission" || path == "/adb/permission") && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        if (body.optBoolean("openManager", false)) {
                            val opened = agy.toolkit.shizukuShell.openManagerApp()
                            val st = agy.toolkit.shizukuShell.getStatusJson().put("openedManager", opened)
                            writeJson(out, if (opened) 200 else 404, st)
                        } else {
                            val waitMs = body.optLong("waitMs", 15_000L)
                            val res = agy.toolkit.shizukuShell.requestPermissionBlocking(waitMs)
                            writeJson(out, if (res.optBoolean("ok")) 200 else 409, res)
                        }
                    }
                    (path == "/shizuku/exec" || path == "/adb/shell") && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val res = agy.toolkit.shizukuShell.execRaw(body)
                        val httpCode = when {
                            res.optBoolean("ok") -> 200
                            res.has("shizuku") -> 503
                            res.has("exitCode") && res.optInt("exitCode", -1) >= 0 -> 200
                            else -> 500
                        }
                        writeJson(out, httpCode, res)
                    }
                    (path == "/shizuku/session/open" || path == "/adb/session/open") && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val res = agy.toolkit.shizukuShell.openSession(body)
                        writeJson(out, if (res.optBoolean("ok")) 200 else 503, res)
                    }
                    (path == "/shizuku/sessions" || path == "/adb/sessions") && method == "GET" -> {
                        val res = agy.toolkit.shizukuShell.listSessions()
                        writeJson(out, if (res.optBoolean("ok")) 200 else 503, res)
                    }
                    (path == "/shizuku/session/write" || path == "/adb/session/write") && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val res = agy.toolkit.shizukuShell.writeSession(body)
                        writeJson(out, if (res.optBoolean("ok")) 200 else 400, res)
                    }
                    (path == "/shizuku/session/poll" || path == "/adb/session/poll") && (method == "GET" || method == "POST") -> {
                        val req = if (method == "POST" && bodyStr.isNotBlank()) {
                            JSONObject(bodyStr)
                        } else {
                            JSONObject()
                                .put("sessionId", query["sessionId"].orEmpty().ifBlank { query["id"].orEmpty() })
                                .put("since", query["since"]?.toLongOrNull() ?: 0L)
                                .put("waitMs", query["waitMs"]?.toLongOrNull() ?: 0L)
                        }
                        val res = agy.toolkit.shizukuShell.pollSession(req)
                        writeJson(out, if (res.optBoolean("ok")) 200 else 404, res)
                    }
                    (path == "/shizuku/session/close" || path == "/adb/session/close") && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val sid = body.optString("sessionId", body.optString("id", ""))
                        val res = agy.toolkit.shizukuShell.closeSession(sid)
                        writeJson(out, if (res.optBoolean("ok")) 200 else 404, res)
                    }
                    path == "/system-prompt" && method == "GET" -> {
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("systemPrompt", agy.toolkit.getSystemPrompt())
                                .put("defaultSystemPrompt", AgenticToolkit.DEFAULT_SYSTEM_PROMPT)
                                .put("isCustomSystemPrompt", agy.toolkit.hasCustomSystemPrompt())
                        )
                    }
                    path == "/system-prompt" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val nextPrompt = body.optString("systemPrompt", "")
                        agy.toolkit.setSystemPrompt(nextPrompt)
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("systemPrompt", agy.toolkit.getSystemPrompt())
                                .put("defaultSystemPrompt", AgenticToolkit.DEFAULT_SYSTEM_PROMPT)
                                .put("isCustomSystemPrompt", agy.toolkit.hasCustomSystemPrompt())
                        )
                    }
                    path == "/gguf/prompt" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val nextPrompt = body.optString("systemPrompt", "")
                        agy.toolkit.setSystemPrompt(nextPrompt)
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("systemPrompt", agy.toolkit.getSystemPrompt())
                                .put("defaultSystemPrompt", AgenticToolkit.DEFAULT_SYSTEM_PROMPT)
                                .put("isCustomSystemPrompt", agy.toolkit.hasCustomSystemPrompt())
                        )
                    }
                    path == "/gguf/load" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val spec = body.optString("path").ifBlank { body.optString("id") }
                        val ctx = if (body.has("ctxSize")) body.optInt("ctxSize") else null
                        val threads = if (body.has("threads")) body.optInt("threads") else null
                        if (body.has("gpuOffload")) {
                            localGguf.gpuOffloadEnabled = body.optBoolean("gpuOffload", false)
                        }
                        if (body.has("engineBackend")) {
                            val eng = body.optString("engineBackend", "atmosphere-engine").lowercase()
                            if (eng in setOf("atmosphere-engine", "llama.cpp")) {
                                localGguf.engineBackend = eng
                            }
                        }
                        if (body.has("perfProfile")) {
                            localGguf.perfProfile = body.optString("perfProfile", "auto").lowercase()
                        }
                        val tel = hardware.getTelemetry()
                        val (ok, msg) = localGguf.ensureModelLoaded(
                            modelSpec = spec,
                            ctxSize = ctx,
                            threads = threads,
                            tempC = tel.optDouble("tempC", 34.0),
                            batteryPct = tel.optInt("batteryPct", 80),
                            charging = tel.optBoolean("charging", false)
                        )
                        writeJson(
                            out,
                            if (ok) 200 else 400,
                            localGguf.statusJson().put("ok", ok).put("message", msg)
                        )
                    }
                    path == "/gguf/profile" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val prof = body.optString("perfProfile", "auto").lowercase()
                        if (prof in setOf("auto", "eco", "balanced", "turbo")) {
                            localGguf.perfProfile = prof
                        }
                        if (body.has("gpuOffload")) {
                            localGguf.gpuOffloadEnabled = body.optBoolean("gpuOffload", false)
                        }
                        if (body.has("engineBackend")) {
                            val eng = body.optString("engineBackend", "atmosphere-engine").lowercase()
                            if (eng in setOf("atmosphere-engine", "llama.cpp")) {
                                localGguf.engineBackend = eng
                            }
                        }
                        // If a model is currently loaded, reload with the new profile/GPU setting immediately
                        val curPath = localGguf.loadedModelPath
                        if (!curPath.isNullOrBlank()) {
                            localGguf.unload()
                            val tel = hardware.getTelemetry()
                            localGguf.ensureModelLoaded(
                                modelSpec = curPath,
                                tempC = tel.optDouble("tempC", 34.0),
                                batteryPct = tel.optInt("batteryPct", 80),
                                charging = tel.optBoolean("charging", false)
                            )
                        }
                        writeJson(out, 200, localGguf.statusJson())
                    }
                    path == "/gguf/unload" && method == "POST" -> {
                        localGguf.unload()
                        writeJson(out, 200, localGguf.statusJson())
                    }
                    path == "/abl/config" && method == "POST" -> {
                        val hostHdr = headers["host"].orEmpty().lowercase()
                        val isDirectLoopback = sock.inetAddress.isLoopbackAddress &&
                            !headers.containsKey("cf-ray") &&
                            !headers.containsKey("cf-connecting-ip") &&
                            !headers.containsKey("x-forwarded-for") &&
                            (hostHdr.startsWith("127.0.0.1") || hostHdr.startsWith("localhost") || hostHdr.startsWith("[::1]"))
                        if (!isDirectLoopback) {
                            writeJson(
                                out,
                                403,
                                JSONObject()
                                    .put("ok", false)
                                    .put("error", "Abliteration.ai API key can only be configured on the node device (Settings → Host this world).")
                            )
                        } else {
                            val body = JSONObject(bodyStr.ifBlank { "{}" })
                            val (ok, msg) = localGguf.configureAbl(
                                rawKey = body.optString("apiKey", ""),
                                rawBaseUrl = body.optString("baseUrl", ""),
                                disconnect = body.optBoolean("disconnect", false)
                            )
                            writeJson(
                                out,
                                if (ok) 200 else 400,
                                localGguf.statusJson().put("ok", ok).put("message", msg)
                            )
                        }
                    }
                    path == "/gguf/rpc/worker" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val enable = body.optBoolean("enabled", !localGguf.isRpcWorkerRunning())
                        val (ok, msg) = if (enable) {
                            localGguf.startRpcWorker()
                        } else {
                            localGguf.stopRpcWorker()
                            true to "RPC worker stopped"
                        }
                        writeJson(
                            out,
                            if (ok) 200 else 400,
                            localGguf.statusJson().put("ok", ok).put("message", msg)
                        )
                    }
                    path == "/gguf/rpc/peers" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val saved = localGguf.setRpcPeers(body.optString("peers", ""))
                        val curPath = localGguf.loadedModelPath
                        if (!curPath.isNullOrBlank()) {
                            localGguf.unload()
                            val tel = hardware.getTelemetry()
                            localGguf.ensureModelLoaded(
                                modelSpec = curPath,
                                tempC = tel.optDouble("tempC", 34.0),
                                batteryPct = tel.optInt("batteryPct", 80),
                                charging = tel.optBoolean("charging", false)
                            )
                        }
                        writeJson(out, 200, localGguf.statusJson().put("ok", true).put("rpcPeers", saved))
                    }
                    path == "/proposals" && method == "GET" -> {
                        writeJson(out, 200, JSONObject().put("ok", true).put("proposals", agy.toolkit.listProposals()))
                    }
                    path == "/proposals/decide" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (code, resp) = agy.toolkit.decideProposal(
                            body.optString("id"),
                            body.optString("decision")
                        )
                        writeJson(out, code, resp)
                    }
                    path == "/mind/status" && method == "GET" -> {
                        writeJson(out, 200, mindLoop.getStatusJson())
                    }
                    path == "/mind/toggle" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        var resp = mindLoop.getStatusJson()
                        if (body.has("enabled")) {
                            resp = mindLoop.setEnabled(body.optBoolean("enabled", true))
                        }
                        if (body.has("outreachEnabled")) {
                            resp = mindLoop.setOutreachEnabled(body.optBoolean("outreachEnabled", true))
                        }
                        writeJson(out, 200, resp)
                    }
                    path == "/mind/sleep" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val mins = body.optInt("minutes", AutonomousMindLoop.DEFAULT_SLEEP_MINUTES)
                        val reason = body.optString("reason", "Resting and recharging").ifBlank { "Resting and recharging" }
                        writeJson(out, 200, mindLoop.sleepNow(mins, reason))
                    }
                    path == "/mind/wake" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val reason = body.optString("reason", "Woken up").ifBlank { "Woken up" }
                        writeJson(out, 200, mindLoop.wakeNow(reason))
                    }
                    path == "/mind/pulse" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val phase = body.optString("phase", "volitional")
                        val resp = mindLoop.triggerPulseNow(phase)
                        writeJson(out, if (resp.optBoolean("ok")) 200 else 409, resp)
                    }
                    path == "/mind/memory" && method == "GET" -> {
                        val mem = JSONObject().apply {
                            put("ok", true)
                            put("memory", agy.toolkit.memoryStore.loadMemoryText(16_000))
                            put("intentions", agy.toolkit.memoryStore.loadIntentions(4_000))
                            put("diary", agy.toolkit.memoryStore.recentDiaryEntries(60, 16_000))
                        }
                        writeJson(out, 200, mem)
                    }
                    path == "/device" && method == "GET" -> {
                        writeJson(out, 200, hardware.getTelemetry())
                    }
                    path == "/notify" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val id = hardware.sendNotification(
                            body.optString("title", "Atmosphere Agent"),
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
                    path == "/file" && (method == "GET" || method == "HEAD") -> {
                        val absPath = query["path"] ?: ""
                        val asDl = query["download"] == "1" || query["download"] == "true"
                        serveAbsoluteFile(out, absPath, headers["range"], headOnly = method == "HEAD", asDownload = asDl)
                    }
                    path == "/files" && method == "GET" -> {
                        val incHidden = query["includeHidden"] == "1" || query["includeHidden"] == "true"
                        writeJson(out, 200, listWorkspaceFiles(incHidden))
                    }
                    path == "/files/mkdir" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (code, resp) = mkdirWorkspaceDir(body.optString("path"))
                        writeJson(out, code, resp)
                    }
                    path == "/files/move" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (code, resp) = moveWorkspaceFile(body.optString("from"), body.optString("to"))
                        writeJson(out, code, resp)
                    }
                    path == "/files/metadata" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val hasTitle = body.has("title") && !body.isNull("title")
                        val (code, resp) = updateAudioMetadata(
                            relPath = body.optString("path"),
                            artist = body.optString("artist"),
                            title = if (hasTitle) body.optString("title") else null
                        )
                        writeJson(out, code, resp)
                    }
                    path == "/files/zip" && method == "GET" -> {
                        val rel = query["path"] ?: ""
                        serveWorkspaceZip(out, rel)
                    }
                    path.startsWith("/files/") && (method == "GET" || method == "HEAD") -> {
                        val rawRel = path.removePrefix("/files/").replace("+", "%2B")
                        val rel = URLDecoder.decode(rawRel, "UTF-8")
                        val asDl = query["download"] == "1" || query["download"] == "true"
                        serveWorkspaceFile(out, rel, headers["range"], headOnly = method == "HEAD", asDownload = asDl)
                    }
                    path.startsWith("/files/") && method == "DELETE" -> {
                        val rawRel = path.removePrefix("/files/").replace("+", "%2B")
                        val rel = URLDecoder.decode(rawRel, "UTF-8")
                        val (code, resp) = deleteWorkspaceFile(rel)
                        writeJson(out, code, resp)
                    }
                    path == "/auth/register" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (code, resp) = accountStore.register(
                            rawUsername = body.optString("username"),
                            password = body.optString("password"),
                            email = body.optString("email"),
                            preferredColor = body.optString("color"),
                            preferredAvatar = body.optString("avatar"),
                            preferredClientId = body.optString("clientId"),
                            preferredTag = body.optString("tag"),
                            initialSettings = body.optJSONObject("settings")
                        )
                        if (code == 200) {
                            resp.optJSONObject("account")?.let { acc ->
                                convStore.parseSender(
                                    JSONObject()
                                        .put("id", acc.optString("id"))
                                        .put("tag", acc.optString("tag"))
                                        .put("name", acc.optString("displayName"))
                                        .put("color", acc.optString("color"))
                                        .put("avatar", acc.optString("avatar"))
                                )?.let { convStore.upsertUser(it, overwriteAvatar = true) }
                            }
                        }
                        writeJson(out, code, resp)
                    }
                    path == "/auth/login" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val identifier = body.optString("email").ifBlank {
                            body.optString("username").ifBlank { body.optString("identifier") }
                        }
                        val (code, resp) = accountStore.login(
                            rawIdentifier = identifier,
                            password = body.optString("password")
                        )
                        if (code == 200) {
                            resp.optJSONObject("account")?.let { acc ->
                                convStore.parseSender(
                                    JSONObject()
                                        .put("id", acc.optString("id"))
                                        .put("tag", acc.optString("tag"))
                                        .put("name", acc.optString("displayName"))
                                        .put("color", acc.optString("color"))
                                        .put("avatar", acc.optString("avatar"))
                                )?.let { convStore.upsertUser(it, overwriteAvatar = true) }
                            }
                        }
                        writeJson(out, code, resp)
                    }
                    path == "/auth/check-username" && method == "GET" -> {
                        val candidate = query["username"].orEmpty().trim()
                        val excludeId = query["excludeId"].orEmpty().trim()
                        val available = accountStore.isUsernameAvailable(candidate, excludeId)
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("available", available)
                        )
                    }
                    path == "/auth/firebase-sync" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val sessionTok = headers["x-atmosphere-session"]
                            ?.takeIf { it.isNotBlank() }
                            ?: body.optString("idToken")
                        val hasAvatarField = body.has("avatar")
                        val (code, resp) = accountStore.syncFirebaseAccount(
                            idTokenRaw = sessionTok,
                            requestedUsername = body.optString("username"),
                            strictClaim = body.optBoolean("strictClaim", false),
                            preferredColor = body.optString("color"),
                            preferredAvatar = if (hasAvatarField) body.optString("avatar", "") else null,
                            settingsPatch = body.optJSONObject("settings")
                        )
                        if (code == 200) {
                            resp.optJSONObject("account")?.let { acc ->
                                convStore.parseSender(
                                    JSONObject()
                                        .put("id", acc.optString("id"))
                                        .put("tag", acc.optString("tag"))
                                        .put("name", acc.optString("displayName"))
                                        .put("color", acc.optString("color"))
                                        .put("avatar", acc.optString("avatar"))
                                )?.let { convStore.upsertUser(it, overwriteAvatar = hasAvatarField) }
                            }
                        }
                        writeJson(out, code, resp)
                    }
                    path == "/auth/me" && method == "GET" -> {
                        val sessionTok = headers["x-atmosphere-session"]
                        val acc = accountStore.getSessionAccount(sessionTok)
                        if (acc == null) {
                            writeJson(out, 401, JSONObject().put("ok", false).put("error", "Not signed in"))
                        } else {
                            writeJson(out, 200, JSONObject().put("ok", true).put("account", acc))
                        }
                    }
                    path == "/auth/logout" && method == "POST" -> {
                        val sessionTok = headers["x-atmosphere-session"]
                        accountStore.logout(sessionTok)
                        writeJson(out, 200, JSONObject().put("ok", true))
                    }
                    path == "/auth/settings" && method == "POST" -> {
                        val sessionTok = headers["x-atmosphere-session"]
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val hasAvatarField = body.has("avatar")
                        val (code, resp) = accountStore.updateSettings(
                            sessionToken = sessionTok,
                            settingsPatch = body.optJSONObject("settings"),
                            newColor = body.optString("color"),
                            newAvatar = if (hasAvatarField) body.optString("avatar", "") else null
                        )
                        if (code == 200) {
                            resp.optJSONObject("account")?.let { acc ->
                                convStore.parseSender(
                                    JSONObject()
                                        .put("id", acc.optString("id"))
                                        .put("tag", acc.optString("tag"))
                                        .put("name", acc.optString("displayName"))
                                        .put("color", acc.optString("color"))
                                        .put("avatar", acc.optString("avatar"))
                                )?.let { convStore.upsertUser(it, overwriteAvatar = hasAvatarField) }
                            }
                        }
                        writeJson(out, code, resp)
                    }
                    path == "/auth/accounts" && method == "GET" -> {
                        writeJson(out, 200, JSONObject().put("ok", true).put("accounts", accountStore.listAccounts()))
                    }
                    path == "/auth/role" && method == "POST" -> {
                        val sessionTok = headers["x-atmosphere-session"]
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (code, resp) = accountStore.setAccountRole(
                            actorSessionToken = sessionTok,
                            targetAccountId = body.optString("accountId"),
                            newRoleRaw = body.optString("role"),
                            groupsArr = body.optJSONArray("groups")
                        )
                        writeJson(out, code, resp)
                    }
                    path == "/typing" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val cid = body.optString("conversationId", body.optString("id", "")).trim()
                        val isTyping = body.optBoolean("isTyping", true)
                        val sender = convStore.parseSender(body.optJSONObject("sender") ?: body)
                        if (cid.isBlank() || sender == null) {
                            writeJson(out, 400, JSONObject().put("ok", false).put("error", "Missing conversationId or sender"))
                        } else {
                            convStore.upsertUser(sender)
                            convStore.setTyping(cid, sender, isTyping)
                            writeJson(
                                out,
                                200,
                                JSONObject()
                                    .put("ok", true)
                                    .put("typing", convStore.getTyping(cid, excludeUserId = sender.id))
                            )
                        }
                    }
                    path == "/typing" && method == "GET" -> {
                        val cid = query["conversationId"].orEmpty().ifBlank { query["id"].orEmpty() }.trim()
                        val excludeId = query["exclude"].orEmpty().trim()
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("typing", convStore.getTyping(cid, excludeUserId = excludeId))
                        )
                    }
                    path == "/users" && method == "GET" -> {
                        writeJson(
                            out,
                            200,
                            JSONObject()
                                .put("ok", true)
                                .put("nodeId", convStore.nodeId)
                                .put("nodeTag", convStore.nodeTag)
                                .put("users", convStore.listUsers())
                        )
                    }
                    path == "/users/profile" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val sender = convStore.parseSender(body)
                        if (sender == null) {
                            writeJson(out, 400, JSONObject().put("ok", false).put("error", "Missing user name or id"))
                        } else {
                            val saved = convStore.upsertUser(sender, overwriteAvatar = body.has("avatar"))
                            writeJson(out, 200, JSONObject().put("ok", true).put("user", saved))
                        }
                    }
                    path.startsWith("/users/") && method == "DELETE" -> {
                        val sessionTok = headers["x-atmosphere-session"]
                        if (!accountStore.hasPermission(sessionTok, "manage_users")) {
                            writeJson(
                                out,
                                403,
                                JSONObject().put("ok", false).put("error", "Forbidden: Developer account required to remove users.")
                            )
                        } else {
                            val uid = URLDecoder.decode(path.removePrefix("/users/"), "UTF-8").trim()
                            val deleted = convStore.deleteUser(uid)
                            writeJson(out, 200, JSONObject().put("ok", true).put("deleted", deleted))
                        }
                    }
                    path == "/conversations" && method == "GET" -> {
                        val activeCid = agy.conversationId
                        val json = JSONObject().apply {
                            put("ok", true)
                            put("activeConversationId", activeCid ?: JSONObject.NULL)
                            put("busy", agy.isBusy)
                            put("nodeName", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
                            put("conversations", convStore.listSummaries(activeCid))
                        }
                        writeJson(out, 200, json)
                    }
                    path.startsWith("/conversations/") && method == "GET" -> {
                        val cid = URLDecoder.decode(path.removePrefix("/conversations/"), "UTF-8").trim()
                        val conv = convStore.getConversation(cid)
                        if (conv == null) {
                            writeJson(out, 404, JSONObject().put("ok", false).put("error", "Conversation not found"))
                        } else {
                            writeJson(out, 200, JSONObject().put("ok", true).put("conversation", conv))
                        }
                    }
                    path.startsWith("/conversations/") && method == "DELETE" -> {
                        val cid = URLDecoder.decode(path.removePrefix("/conversations/"), "UTF-8").trim()
                        val deleted = convStore.deleteConversation(cid)
                        writeJson(out, 200, JSONObject().put("ok", true).put("deleted", deleted))
                    }
                    path == "/conversations/create" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val title = body.optString("title", "").trim()
                        val folder = body.optString("folder", "").trim()
                        val created = convStore.createConversation(title, folder)
                        writeJson(out, 200, JSONObject().put("ok", true).put("conversation", created))
                    }
                    path == "/conversations/rename" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val cid = body.optString("conversationId", body.optString("id", "")).trim()
                        val title = body.optString("title", "").trim()
                        val ok = cid.isNotBlank() && title.isNotBlank() && convStore.renameConversation(cid, title)
                        writeJson(out, if (ok) 200 else 400, JSONObject().put("ok", ok))
                    }
                    path == "/conversations/folder" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val cid = body.optString("conversationId", body.optString("id", "")).trim()
                        val folder = body.optString("folder", "").trim()
                        val ok = cid.isNotBlank() && convStore.setConversationFolder(cid, folder)
                        writeJson(out, if (ok) 200 else 400, JSONObject().put("ok", ok))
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
                    path == "/browser/tool" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val toolName = body.optString("name", "").trim()
                        val toolArgs = body.optJSONObject("args") ?: JSONObject()
                        if (toolName.isBlank()) {
                            writeJson(out, 400, JSONObject().put("ok", false).put("error", "Missing tool name"))
                        } else {
                            val (ok, output) = agy.toolkit.browserRelay.executeTool(toolName, toolArgs)
                            writeJson(out, if (ok) 200 else 502, JSONObject().put("ok", ok).put("output", output))
                        }
                    }
                    path == "/image/generate" && method == "POST" -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val (ok, output) = agy.toolkit.multimodal.executeTool("generate_image", body)
                        writeJson(out, if (ok) 200 else 502, JSONObject().put("ok", ok).put("output", output))
                    }
                    method == "POST" && path in setOf("/vision/inspect", "/image/edit", "/voice/speak", "/voice/transcribe", "/voice/train", "/senses/tool") -> {
                        val body = JSONObject(bodyStr.ifBlank { "{}" })
                        val toolName = when (path) {
                            "/vision/inspect" -> "inspect_image"
                            "/image/edit" -> "edit_image"
                            "/voice/speak" -> "speak"
                            "/voice/transcribe" -> "transcribe_audio"
                            "/voice/train" -> "train_voice"
                            else -> SensesToolkit.canonicalAlias(body.optString("name")) ?: body.optString("name")
                        }
                        val toolArgs = if (path == "/senses/tool") (body.optJSONObject("args") ?: JSONObject()) else body
                        val (ok, output) = agy.toolkit.senses.executeTool(toolName, toolArgs)
                        writeJson(out, if (ok) 200 else 502, JSONObject().put("ok", ok).put("tool", toolName).put("output", output))
                    }
                    path == "/voice/profile" && method == "GET" -> {
                        val v = agy.toolkit.senses.voice
                        val p = v.loadProfile()
                        writeJson(out, 200, JSONObject().put("ok", true).put("profile", p.toJson())
                            .put("summary", p.describe()).put("autoSpeak", v.autoSpeak)
                            .put("samples", JSONArray().apply { v.sampleFiles().forEach { put(it.name) } })
                            .put("sttAvailable", v.sttAvailable()))
                    }
                    path == "/reset" && method == "POST" -> {
                        agy.closeProcess(preserveConversation = false)
                        writeJson(out, 200, JSONObject().put("ok", true))
                    }
                    path == "/reload" && method == "POST" -> {
                        agy.closeProcess(preserveConversation = true)
                        writeJson(out, 200, JSONObject().put("ok", true).put("reloaded", true))
                    }
                    path == "/mc/status" && method == "GET" -> {
                        writeJson(out, 200, MinecraftWorldBridge.getStatusJson())
                    }
                    (path == "/mc/sync" || path == "/mc/poll") && method == "POST" -> {
                        val reqObj = if (bodyStr.isBlank()) JSONObject() else JSONObject(bodyStr)
                        val liveEnergy = mindLoop.getStatusJson().optDouble("energy", 1.0)
                        writeJson(out, 200, MinecraftWorldBridge.handleSync(reqObj, liveEnergy))
                    }
                    path == "/mc/result" && method == "POST" -> {
                        val reqObj = if (bodyStr.isBlank()) JSONObject() else JSONObject(bodyStr)
                        writeJson(out, 200, MinecraftWorldBridge.handleResult(reqObj))
                    }
                    path == "/mc/event" && method == "POST" -> {
                        val reqObj = if (bodyStr.isBlank()) JSONObject() else JSONObject(bodyStr)
                        writeJson(out, 200, MinecraftWorldBridge.handleEvent(reqObj))
                    }
                    path == "/chat" && method == "POST" -> {
                        handleChat(out, headers, bodyStr, headersSent)
                    }
                    else -> {
                        writeJson(out, 404, JSONObject().put("ok", false).put("error", "Not found"))
                    }
                }
            } catch (e: IOException) {
                // Client disconnected mid-request/response
                NodeLog.add("Client socket closed ($path): ${e.message}")
            } catch (e: Exception) {
                NodeLog.add("Request error ($path): ${e.message}")
                if (!headersSent.get()) {
                    try {
                        writeJson(out, 500, JSONObject().put("ok", false).put("error", e.message ?: "Internal error"))
                    } catch (_: Exception) {}
                } else {
                    try {
                        val errObj = JSONObject().put("delta", "Error: ${e.message ?: "Internal error"}")
                        out.write("data: $errObj\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                        out.flush()
                    } catch (_: Exception) {}
                }
            }
        }
    }

    private val videoProbeCache = ConcurrentHashMap<String, Boolean>()

    private fun hasVideoData(f: File): Boolean {
        val len = f.length()
        if (len <= 0L) return false
        val key = "${f.absolutePath}:$len:${f.lastModified()}"
        videoProbeCache[key]?.let { return it }
        val result = try {
            val extractor = android.media.MediaExtractor()
            try {
                extractor.setDataSource(f.absolutePath)
                var sawVideo = false
                var sawTrack = false
                for (i in 0 until extractor.trackCount) {
                    sawTrack = true
                    val trackMime = extractor.getTrackFormat(i)
                        .getString(android.media.MediaFormat.KEY_MIME)
                        ?.lowercase() ?: ""
                    if (trackMime.startsWith("video/")) {
                        sawVideo = true
                        break
                    }
                }
                if (sawTrack) sawVideo else false
            } finally {
                try { extractor.release() } catch (_: Exception) {}
            }
        } catch (_: Exception) {
            true
        }
        if (videoProbeCache.size > 1000) videoProbeCache.clear()
        videoProbeCache[key] = result
        return result
    }

    private fun audioMimeForContainer(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "webm" -> "audio/webm"
        "mp4", "m4v", "mov" -> "audio/mp4"
        "ogv" -> "audio/ogg"
        "mkv" -> "audio/x-matroska"
        else -> "audio/mpeg"
    }

    private val audioMetaCache = ConcurrentHashMap<String, Pair<String, String>>()
    private val audioMetaLock = Any()

    private fun audioMetaFile(): File = File(agy.workspaceDir, ".agents/audio_metadata.json")

    private fun readAudioMetadataMap(): JSONObject = synchronized(audioMetaLock) {
        val f = audioMetaFile()
        if (!f.exists()) return JSONObject()
        return try {
            JSONObject(f.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            JSONObject()
        }
    }

    private fun saveAudioMetadataMap(obj: JSONObject) = synchronized(audioMetaLock) {
        try {
            val f = audioMetaFile()
            f.parentFile?.mkdirs()
            val tmp = File(f.parentFile, "${f.name}.tmp")
            tmp.writeText(obj.toString(2), Charsets.UTF_8)
            if (!tmp.renameTo(f)) {
                f.writeText(obj.toString(2), Charsets.UTF_8)
                tmp.delete()
            }
        } catch (_: Exception) {}
    }

    private fun probeAudioTags(f: File): Pair<String, String> {
        val len = f.length()
        if (len <= 0L) return "" to ""
        val key = "${f.absolutePath}:$len:${f.lastModified()}"
        audioMetaCache[key]?.let { return it }
        val result = try {
            val mmr = android.media.MediaMetadataRetriever()
            try {
                mmr.setDataSource(f.absolutePath)
                val artist = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_ARTIST)?.trim().orEmpty()
                val title = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_TITLE)?.trim().orEmpty()
                artist to title
            } finally {
                try { mmr.release() } catch (_: Exception) {}
            }
        } catch (_: Exception) {
            "" to ""
        }
        if (audioMetaCache.size > 1000) audioMetaCache.clear()
        audioMetaCache[key] = result
        return result
    }

    private fun listWorkspaceFiles(includeHidden: Boolean = false): JSONObject {
        val root = agy.workspaceDir.canonicalFile
        val rootPath = root.path
        val items = JSONArray()
        val sidecarMeta = readAudioMetadataMap()
        val files = root.walkTopDown()
            .onEnter { dir ->
                if (dir == root) return@onEnter true
                val name = dir.name
                if (name == "__pycache__" || name == ".git" || name == "node_modules") return@onEnter false
                val relDir = try { dir.canonicalFile.relativeTo(root).path.replace('\\', '/') } catch (_: Exception) { name }
                if (relDir == ".agents/pkg/root" || relDir.startsWith(".agents/pkg/root/")) return@onEnter false
                includeHidden || !name.startsWith(".")
            }
            .filter { it.isFile && (includeHidden || !it.name.startsWith(".")) }
            .sortedByDescending { it.lastModified() }
            .take(500)

        for (f in files) {
            val rel = f.canonicalFile.relativeTo(root).path.replace('\\', '/')
            var mime = guessMime(f.name)
            val isImage = mime.startsWith("image/")
            var isVideo = mime.startsWith("video/")
            var isAudio = mime.startsWith("audio/")
            if (isVideo && !hasVideoData(f)) {
                isVideo = false
                isAudio = true
                mime = audioMimeForContainer(f.name)
            }
            val category = when {
                isImage -> "image"
                isAudio -> "audio"
                isVideo -> "video"
                mime.startsWith("text/") || mime.contains("json") || mime.contains("xml") || mime.contains("javascript") -> "code"
                mime == "application/pdf" -> "document"
                else -> "file"
            }
            val dir = if (rel.contains('/')) rel.substringBeforeLast('/') else ""
            var artist = ""
            var title = ""
            if (isAudio) {
                val sc = sidecarMeta.optJSONObject(rel)
                val (probedArtist, probedTitle) = probeAudioTags(f)
                artist = if (sc != null && sc.has("artist")) sc.optString("artist", "").trim() else probedArtist
                title = if (sc != null && sc.has("title")) sc.optString("title", "").trim() else probedTitle
            }
            items.put(JSONObject().apply {
                put("path", rel)
                put("name", f.name)
                put("dir", dir)
                put("size", f.length())
                put("modified", f.lastModified())
                put("mime", mime)
                put("isImage", isImage)
                put("isAudio", isAudio)
                put("isVideo", isVideo)
                put("category", category)
                if (artist.isNotEmpty()) put("artist", artist)
                if (title.isNotEmpty()) put("title", title)
            })
        }
        val dirs = JSONArray()
        val seenDirs = linkedSetOf<String>()
        root.walkTopDown()
            .onEnter { dir ->
                if (dir == root) return@onEnter true
                val name = dir.name
                if (name == "__pycache__" || name == ".git" || name == "node_modules") return@onEnter false
                val relDir = try { dir.canonicalFile.relativeTo(root).path.replace('\\', '/') } catch (_: Exception) { name }
                if (relDir == ".agents/pkg/root" || relDir.startsWith(".agents/pkg/root/")) return@onEnter false
                val ok = includeHidden || !name.startsWith(".")
                if (ok && seenDirs.size < 200) seenDirs.add(relDir)
                ok
            }
            .forEach { _ -> }
        for (d in seenDirs.sorted()) dirs.put(d)
        return JSONObject()
            .put("ok", true)
            .put("workspace", rootPath)
            .put("dirs", dirs)
            .put("files", items)
    }

    private fun moveWorkspaceFile(fromRelRaw: String, toRelRaw: String): Pair<Int, JSONObject> {
        val root = agy.workspaceDir.canonicalFile
        val fromClean = fromRelRaw.replace('\\', '/').trim().trimStart('/').trimEnd('/')
        val toClean = toRelRaw.replace('\\', '/').trim().trimStart('/').trimEnd('/')
        if (fromClean.isBlank() || toClean.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing source or destination path")
        }
        val src = try { File(root, fromClean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid source path")
        }
        val dst = try { File(root, toClean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid destination path")
        }
        if (src == root || !src.path.startsWith(root.path + File.separator) ||
            dst == root || !dst.path.startsWith(root.path + File.separator)
        ) {
            return 403 to JSONObject().put("ok", false).put("error", "Access denied")
        }
        if (!src.exists()) {
            return 404 to JSONObject().put("ok", false).put("error", "Source not found")
        }
        if (src.path == dst.path) {
            return 200 to JSONObject().put("ok", true).put("from", fromClean).put("to", toClean)
        }
        if (src.isDirectory && dst.path.startsWith(src.path + File.separator)) {
            return 400 to JSONObject().put("ok", false).put("error", "Cannot move a folder into itself")
        }
        if (dst.exists() && !src.path.equals(dst.path, ignoreCase = true)) {
            return 409 to JSONObject().put("ok", false).put("error", "Destination already exists")
        }
        dst.parentFile?.mkdirs()
        val moved = if (src.renameTo(dst)) {
            true
        } else {
            try {
                if (src.isDirectory) {
                    src.copyRecursively(dst, overwrite = false) && src.deleteRecursively()
                } else {
                    src.copyTo(dst, overwrite = false)
                    src.delete()
                }
            } catch (_: Exception) {
                false
            }
        }
        if (!moved) {
            return 500 to JSONObject().put("ok", false).put("error", "Failed to move or rename item")
        }
        // Migrate sidecar audio metadata keys for moved file or directory
        try {
            val meta = readAudioMetadataMap()
            var metaChanged = false
            val newMeta = JSONObject()
            val prefix = "$fromClean/"
            val keys = meta.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val v = meta.get(k)
                when {
                    k == fromClean -> {
                        newMeta.put(toClean, v)
                        metaChanged = true
                    }
                    k.startsWith(prefix) -> {
                        newMeta.put("$toClean/${k.removePrefix(prefix)}", v)
                        metaChanged = true
                    }
                    else -> newMeta.put(k, v)
                }
            }
            if (metaChanged) saveAudioMetadataMap(newMeta)
        } catch (_: Exception) {}
        audioMetaCache.clear()
        val finalTo = try { dst.canonicalFile.relativeTo(root).path.replace('\\', '/') } catch (_: Exception) { toClean }
        return 200 to JSONObject().put("ok", true).put("from", fromClean).put("to", finalTo)
    }

    private fun updateAudioMetadata(relPath: String, artist: String, title: String? = null): Pair<Int, JSONObject> {
        val root = agy.workspaceDir.canonicalFile
        val clean = relPath.replace('\\', '/').trim().trimStart('/')
        if (clean.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing path")
        }
        val target = try { File(root, clean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid path")
        }
        if (target == root || !target.path.startsWith(root.path + File.separator)) {
            return 403 to JSONObject().put("ok", false).put("error", "Access denied")
        }
        if (!target.exists() || !target.isFile) {
            return 404 to JSONObject().put("ok", false).put("error", "Audio file not found")
        }
        val cleanArtist = artist.trim()
        val cleanTitle = title?.trim()

        // 1. Best-effort lossless container tag update via bundled native ARM64 libffmpeg.so
        var embedded = false
        try {
            val ffmpegBin = File(agy.appContext.applicationInfo.nativeLibraryDir, "libffmpeg.so")
            val ext = target.extension.lowercase()
            if (ffmpegBin.exists() && ext in setOf("mp3", "m4a", "mp4", "aac", "ogg", "opus", "flac", "wav", "webm", "mkv", "mka")) {
                val tmpOut = File(target.parentFile, ".meta_${System.currentTimeMillis()}_${target.name}")
                val cmd = mutableListOf(
                    ffmpegBin.absolutePath,
                    "-y", "-hide_banner", "-loglevel", "error",
                    "-i", target.absolutePath,
                    "-map", "0",
                    "-c", "copy",
                    "-map_metadata", "0",
                    "-metadata", "artist=$cleanArtist"
                )
                if (cleanTitle != null) {
                    cmd.add("-metadata")
                    cmd.add("title=$cleanTitle")
                }
                if (ext in setOf("mp4", "m4a")) {
                    cmd.add("-movflags")
                    cmd.add("+faststart")
                }
                cmd.add(tmpOut.absolutePath)
                val pb = ProcessBuilder(cmd).redirectErrorStream(true)
                pb.environment().remove("LD_LIBRARY_PATH")
                val proc = pb.start()
                val done = proc.waitFor(20, java.util.concurrent.TimeUnit.SECONDS)
                if (done && proc.exitValue() == 0 && tmpOut.exists() && tmpOut.length() > 0L) {
                    if (tmpOut.renameTo(target)) {
                        embedded = true
                    } else {
                        tmpOut.copyTo(target, overwrite = true)
                        tmpOut.delete()
                        embedded = true
                    }
                } else {
                    try { proc.destroyForcibly() } catch (_: Exception) {}
                    try { tmpOut.delete() } catch (_: Exception) {}
                }
            }
        } catch (_: Exception) {}

        // 2. Always persist in workspace sidecar metadata store so every format displays immediately
        val meta = readAudioMetadataMap()
        val entry = meta.optJSONObject(clean) ?: JSONObject()
        entry.put("artist", cleanArtist)
        if (cleanTitle != null) entry.put("title", cleanTitle)
        meta.put(clean, entry)
        saveAudioMetadataMap(meta)
        audioMetaCache.clear()

        return 200 to JSONObject()
            .put("ok", true)
            .put("path", clean)
            .put("artist", cleanArtist)
            .put("title", entry.optString("title", ""))
            .put("embedded", embedded)
    }

    private fun deleteWorkspaceFile(relPath: String): Pair<Int, JSONObject> {
        val root = agy.workspaceDir.canonicalFile
        val clean = relPath.trim().trimStart('/')
        if (clean.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing path")
        }
        val target = try { File(root, clean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid path")
        }
        if (target == root || !target.path.startsWith(root.path + File.separator)) {
            return 403 to JSONObject().put("ok", false).put("error", "Access denied")
        }
        if (!target.exists()) {
            return 404 to JSONObject().put("ok", false).put("error", "File not found")
        }
        val deleted = if (target.isDirectory) target.deleteRecursively() else target.delete()
        if (deleted) {
            try {
                val meta = readAudioMetadataMap()
                val prefix = "$clean/"
                val toDrop = mutableListOf<String>()
                val keys = meta.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    if (k == clean || k.startsWith(prefix)) toDrop.add(k)
                }
                if (toDrop.isNotEmpty()) {
                    for (k in toDrop) meta.remove(k)
                    saveAudioMetadataMap(meta)
                }
            } catch (_: Exception) {}
            audioMetaCache.clear()
        }
        return if (deleted) {
            200 to JSONObject().put("ok", true).put("deleted", clean)
        } else {
            500 to JSONObject().put("ok", false).put("error", "Failed to delete file")
        }
    }

    private fun streamUploadWorkspaceFile(
        relPath: String,
        input: BufferedInputStream,
        contentLen: Long
    ): Pair<Int, JSONObject> {
        val root = agy.workspaceDir.canonicalFile
        val clean = relPath.trim().replace('\\', '/').trimStart('/')
        if (clean.isBlank() || clean.endsWith("/")) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing target file path")
        }
        val target = try { File(root, clean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid path")
        }
        if (target == root || !target.path.startsWith(root.path + File.separator)) {
            return 403 to JSONObject().put("ok", false).put("error", "Access denied")
        }
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, ".upload_${System.nanoTime()}_${target.name}.tmp")
        return try {
            var remaining = contentLen
            var written = 0L
            val buf = ByteArray(64 * 1024)
            java.io.FileOutputStream(tmp).use { fos ->
                while (remaining > 0L) {
                    val want = minOf(buf.size.toLong(), remaining).toInt()
                    val n = input.read(buf, 0, want)
                    if (n <= 0) break
                    fos.write(buf, 0, n)
                    remaining -= n.toLong()
                    written += n.toLong()
                }
            }
            if (remaining > 0L) {
                tmp.delete()
                return 400 to JSONObject().put("ok", false).put("error", "Upload truncated ($written / $contentLen bytes)")
            }
            if (target.exists() && target.isDirectory) {
                tmp.delete()
                return 400 to JSONObject().put("ok", false).put("error", "Target is a directory")
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            val finalRel = target.canonicalFile.relativeTo(root).path.replace('\\', '/')
            200 to JSONObject()
                .put("ok", true)
                .put("path", finalRel)
                .put("name", target.name)
                .put("size", target.length())
                .put("mime", guessMime(target.name))
        } catch (e: Exception) {
            runCatching { tmp.delete() }
            500 to JSONObject().put("ok", false).put("error", e.message ?: "Upload failed")
        }
    }

    private fun mkdirWorkspaceDir(relPath: String): Pair<Int, JSONObject> {
        val root = agy.workspaceDir.canonicalFile
        val clean = relPath.trim().replace('\\', '/').trim('/')
        if (clean.isBlank()) {
            return 400 to JSONObject().put("ok", false).put("error", "Missing folder path")
        }
        val target = try { File(root, clean).canonicalFile } catch (_: Exception) {
            return 400 to JSONObject().put("ok", false).put("error", "Invalid folder path")
        }
        if (target == root || !target.path.startsWith(root.path + File.separator)) {
            return 403 to JSONObject().put("ok", false).put("error", "Access denied")
        }
        if (target.exists() && !target.isDirectory) {
            return 400 to JSONObject().put("ok", false).put("error", "A file already exists at that path")
        }
        if (!target.exists() && !target.mkdirs()) {
            return 500 to JSONObject().put("ok", false).put("error", "Failed to create folder")
        }
        val finalRel = target.canonicalFile.relativeTo(root).path.replace('\\', '/')
        return 200 to JSONObject().put("ok", true).put("path", finalRel)
    }

    private fun serveWorkspaceZip(out: BufferedOutputStream, relPath: String) {
        val root = agy.workspaceDir.canonicalFile
        val cleanRel = relPath.trim().trimStart('/', '\\')
        val target = if (cleanRel.isEmpty()) root else File(root, cleanRel).canonicalFile
        if ((target != root && !target.path.startsWith(root.path + File.separator)) || !target.exists() || !target.isDirectory) {
            writeJson(out, 404, JSONObject().put("ok", false).put("error", "Folder not found"))
            return
        }
        val safeName = (if (target == root) "workspace" else target.name.trimStart('.').ifBlank { "folder" })
            .replace(Regex("[^A-Za-z0-9._-]"), "_") + ".zip"
        val tmpZip = File.createTempFile("atm-export-", ".zip", agy.appContext.cacheDir)
        try {
            java.util.zip.ZipOutputStream(java.io.BufferedOutputStream(java.io.FileOutputStream(tmpZip), 64 * 1024)).use { zos ->
                target.walkTopDown().onFail { _, _ -> }.forEach { f ->
                    if (!f.isFile) return@forEach
                    val canon = try { f.canonicalFile } catch (_: Exception) { return@forEach }
                    if (!canon.path.startsWith(target.path + File.separator)) return@forEach
                    val rel = try { canon.relativeTo(target).path.replace(File.separatorChar, '/') } catch (_: Exception) { return@forEach }
                    val prefix = if (target == root) "" else "${target.name}/"
                    zos.putNextEntry(java.util.zip.ZipEntry("$prefix$rel"))
                    try {
                        f.inputStream().use { inp -> inp.copyTo(zos, 64 * 1024) }
                    } finally {
                        zos.closeEntry()
                    }
                }
            }
            val header = buildString {
                append("HTTP/1.1 200 OK\r\n")
                append("Content-Type: application/zip\r\n")
                append("Content-Disposition: attachment; filename=\"$safeName\"\r\n")
                append("Content-Length: ${tmpZip.length()}\r\n")
                append("Access-Control-Allow-Origin: *\r\n")
                append("Connection: close\r\n\r\n")
            }
            out.write(header.toByteArray(Charsets.UTF_8))
            tmpZip.inputStream().use { inp -> inp.copyTo(out, 64 * 1024) }
            out.flush()
        } catch (e: Exception) {
            try { writeJson(out, 500, JSONObject().put("ok", false).put("error", e.message ?: "ZIP failed")) } catch (_: Exception) { }
        } finally {
            try { tmpZip.delete() } catch (_: Exception) { }
        }
    }

    private fun serveWorkspaceFile(
        out: BufferedOutputStream,
        relPath: String,
        rangeHeader: String? = null,
        headOnly: Boolean = false,
        asDownload: Boolean = false
    ) {
        val root = agy.workspaceDir.canonicalFile
        val target = File(root, relPath).canonicalFile
        if (!target.path.startsWith(root.path + File.separator) || !target.exists() || !target.isFile) {
            writeJson(out, 404, JSONObject().put("ok", false).put("error", "File not found"))
            return
        }
        streamFileWithRanges(out, target, rangeHeader, headOnly, asDownload)
    }

    private fun serveAbsoluteFile(
        out: BufferedOutputStream,
        rawPath: String,
        rangeHeader: String? = null,
        headOnly: Boolean = false,
        asDownload: Boolean = false
    ) {
        val clean = rawPath.trim().removePrefix("file://").substringBefore("#")
        if (clean.isBlank()) {
            writeJson(out, 400, JSONObject().put("ok", false).put("error", "Missing path"))
            return
        }
        val appRoot = (agy.workspaceDir.parentFile ?: agy.workspaceDir).canonicalFile
        val extRoot = android.os.Environment.getExternalStorageDirectory().canonicalFile
        val candidate = if (clean.startsWith("/")) File(clean) else File(agy.workspaceDir, clean)
        val target = try { candidate.canonicalFile } catch (_: Exception) {
            writeJson(out, 400, JSONObject().put("ok", false).put("error", "Invalid path"))
            return
        }
        val allowed = target.path.startsWith(appRoot.path) || target.path.startsWith(extRoot.path)
        if (!allowed || !target.exists() || !target.isFile) {
            writeJson(out, 404, JSONObject().put("ok", false).put("error", "File not found"))
            return
        }
        streamFileWithRanges(out, target, rangeHeader, headOnly, asDownload)
    }

    private fun streamFileWithRanges(
        out: BufferedOutputStream,
        target: File,
        rangeHeader: String? = null,
        headOnly: Boolean = false,
        asDownload: Boolean = false
    ) {
        val totalLen = target.length()
        val mime = guessMime(target.name)
        var start = 0L
        var end = (totalLen - 1L).coerceAtLeast(0L)
        var isPartial = false

        if (!rangeHeader.isNullOrBlank() && rangeHeader.startsWith("bytes=") && totalLen > 0) {
            val spec = rangeHeader.removePrefix("bytes=").substringBefore(",").trim()
            val dash = spec.indexOf('-')
            if (dash >= 0) {
                val sStr = spec.substring(0, dash).trim()
                val eStr = spec.substring(dash + 1).trim()
                if (sStr.isNotEmpty()) {
                    start = sStr.toLongOrNull()?.coerceIn(0L, totalLen - 1L) ?: 0L
                    end = eStr.toLongOrNull()?.coerceIn(start, totalLen - 1L) ?: (totalLen - 1L)
                    isPartial = true
                } else if (eStr.isNotEmpty()) {
                    val suffix = eStr.toLongOrNull() ?: 0L
                    if (suffix > 0) {
                        start = (totalLen - suffix).coerceAtLeast(0L)
                        end = totalLen - 1L
                        isPartial = true
                    }
                }
            }
        }

        val contentLen = if (totalLen == 0L) 0L else (end - start + 1L)
        val safeDlName = target.name.replace("\"", "_").replace("\r", "").replace("\n", "")
        val header = buildString {
            append(if (isPartial) "HTTP/1.1 206 Partial Content\r\n" else "HTTP/1.1 200 OK\r\n")
            append("Content-Type: $mime\r\n")
            if (asDownload) {
                append("Content-Disposition: attachment; filename=\"$safeDlName\"\r\n")
            }
            append("Accept-Ranges: bytes\r\n")
            if (isPartial) {
                append("Content-Range: bytes $start-$end/$totalLen\r\n")
            }
            append("Content-Length: $contentLen\r\n")
            append("Cache-Control: no-cache\r\n")
            append("Connection: close\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Headers: Content-Type, Authorization, Accept, Range, X-Atmosphere-Session, X-File-Path\r\n")
            append("Access-Control-Expose-Headers: Content-Range, Accept-Ranges, Content-Length, Content-Disposition\r\n")
            append("Access-Control-Allow-Methods: GET, HEAD, POST, PUT, DELETE, OPTIONS\r\n\r\n")
        }
        out.write(header.toByteArray(Charsets.UTF_8))
        if (!headOnly && contentLen > 0L) {
            java.io.RandomAccessFile(target, "r").use { raf ->
                raf.seek(start)
                val buf = ByteArray(16384)
                var remaining = contentLen
                while (remaining > 0L) {
                    val toRead = minOf(buf.size.toLong(), remaining).toInt()
                    val n = raf.read(buf, 0, toRead)
                    if (n <= 0) break
                    out.write(buf, 0, n)
                    remaining -= n
                }
            }
        }
        out.flush()
    }

    private fun guessMime(name: String): String = when (name.substringAfterLast('.', "").lowercase()) {
        "png" -> "image/png"
        "jpg", "jpeg" -> "image/jpeg"
        "webp" -> "image/webp"
        "avif" -> "image/avif"
        "gif" -> "image/gif"
        "svg" -> "image/svg+xml"
        "bmp" -> "image/bmp"
        "ico" -> "image/x-icon"
        "heic", "heif" -> "image/heic"
        "tif", "tiff" -> "image/tiff"
        "mp3" -> "audio/mpeg"
        "wav" -> "audio/wav"
        "m4a", "aac" -> "audio/mp4"
        "ogg", "opus" -> "audio/ogg"
        "weba" -> "audio/webm"
        "flac" -> "audio/flac"
        "amr" -> "audio/amr"
        "aif", "aiff" -> "audio/aiff"
        "wma" -> "audio/x-ms-wma"
        "mid", "midi" -> "audio/midi"
        "mka" -> "audio/x-matroska"
        "mp4", "m4v" -> "video/mp4"
        "mov" -> "video/quicktime"
        "webm" -> "video/webm"
        "ogv" -> "video/ogg"
        "mkv" -> "video/x-matroska"
        "avi" -> "video/x-msvideo"
        "3gp" -> "video/3gpp"
        "pdf" -> "application/pdf"
        "json" -> "application/json; charset=utf-8"
        "csv" -> "text/csv; charset=utf-8"
        "xml" -> "application/xml; charset=utf-8"
        "md", "txt", "py", "kt", "js", "ts", "css", "sh", "log", "yml", "yaml", "java", "c", "cpp", "h", "rs", "go" -> "text/plain; charset=utf-8"
        "html", "htm" -> "text/html; charset=utf-8"
        else -> "application/octet-stream"
    }

    private fun isTextLikeAttachment(mime: String, name: String): Boolean {
        val m = mime.lowercase()
        if (m.startsWith("text/") || m.contains("json") || m.contains("xml") || m.contains("javascript") || m.contains("yaml")) return true
        val ext = name.substringAfterLast('.', "").lowercase()
        return ext in setOf("txt", "md", "json", "csv", "py", "js", "ts", "tsx", "jsx", "kt", "java", "c", "cpp", "h", "go", "rs", "sh", "bat", "ps1", "html", "htm", "css", "xml", "yaml", "yml", "toml", "ini", "cfg", "log", "sql", "gradle", "kts")
    }

    private fun saveAndFormatAttachments(attachments: JSONArray?): String {
        if (attachments == null || attachments.length() == 0) return ""
        val root = agy.workspaceDir.canonicalFile
        val uploadsDir = File(root, "uploads").apply { mkdirs() }
        val sb = StringBuilder("[Attached files]\n")
        val stamp = System.currentTimeMillis()
        for (i in 0 until attachments.length()) {
            val att = attachments.optJSONObject(i) ?: continue
            val rawName = att.optString("name", "file_${i + 1}").ifBlank { "file_${i + 1}" }
            val safeName = rawName.replace(Regex("[^A-Za-z0-9._-]"), "_").take(80)
            val mime = att.optString("mimeType", "").ifBlank { guessMime(rawName) }
            val dataB64 = att.optString("dataBase64", "")
            var textContent = att.optString("textContent", "")
            val preRel = att.optString("workspacePath", "").trim().replace('\\', '/').trimStart('/')

            val preFile = if (preRel.isNotBlank()) {
                try {
                    val f = File(root, preRel).canonicalFile
                    if (f.path.startsWith(root.path + File.separator) && f.exists() && f.isFile) f else null
                } catch (_: Exception) { null }
            } else null

            val targetFile = preFile ?: File(uploadsDir, "${stamp}_${i}_$safeName")
            var writtenSize = if (preFile != null) preFile.length() else att.optLong("size", 0L)
            try {
                if (preFile != null) {
                    if (textContent.isBlank() && isTextLikeAttachment(mime, rawName) && preFile.length() <= 40_000L) {
                        textContent = preFile.readText(Charsets.UTF_8)
                    }
                } else if (dataB64.isNotBlank()) {
                    val bytes = Base64.decode(dataB64, Base64.DEFAULT)
                    targetFile.writeBytes(bytes)
                    writtenSize = bytes.size.toLong()
                    if (textContent.isBlank() && isTextLikeAttachment(mime, rawName) && bytes.size <= 40_000) {
                        textContent = String(bytes, Charsets.UTF_8)
                    }
                } else if (textContent.isNotBlank()) {
                    val bytes = textContent.toByteArray(Charsets.UTF_8)
                    targetFile.writeBytes(bytes)
                    writtenSize = bytes.size.toLong()
                }
            } catch (e: Exception) {
                NodeLog.add("[upload] Failed to save $rawName: ${e.message}")
            }

            val relPath = try {
                targetFile.canonicalFile.relativeTo(root).path.replace('\\', '/')
            } catch (_: Exception) {
                "uploads/${targetFile.name}"
            }
            sb.append("- File: ").append(rawName)
                .append(" (").append(mime).append(", ").append(writtenSize).append(" bytes)\n")
                .append("  Saved path: ").append(targetFile.absolutePath)
                .append(" (workspace relative: ").append(relPath).append(")\n")
            if (textContent.isNotBlank()) {
                val snippet = if (textContent.length > 24_000) textContent.take(24_000) + "\n… [truncated; read full file from saved path]" else textContent
                sb.append("  Content:\n```\n").append(snippet).append("\n```\n")
            } else {
                val perceived = if (targetFile.exists()) agy.toolkit.senses.perceiveAttachment(targetFile) else ""
                if (perceived.isNotBlank()) {
                    sb.append("  What you perceive in it (auto-analysis — form your own observations from this):\n")
                    perceived.lines().forEach { sb.append("    ").append(it).append("\n") }
                    if (ImageProcessor.isImageFile(rawName, mime)) {
                        sb.append("  Tip: use inspect_image(path, question) for a focused look, or edit_image to modify it.\n")
                    }
                } else {
                    sb.append("  Note: Binary/media attachment saved on disk — inspect or process this file at the saved path with your tools (e.g. inspect_image, transcribe_audio, or Python).\n")
                }
            }
        }
        sb.append("\n")
        return sb.toString()
    }

    private fun handleChat(
        out: BufferedOutputStream,
        headers: Map<String, String>,
        bodyStr: String,
        headersSent: AtomicBoolean
    ) {
        val body = JSONObject(bodyStr)
        var messages = body.optJSONArray("messages")
        if ((messages == null || messages.length() == 0) && body.optString("prompt", "").isNotBlank()) {
            messages = JSONArray().put(
                JSONObject()
                    .put("role", "user")
                    .put("content", body.optString("prompt"))
            )
        }
        if (messages == null || messages.length() == 0) {
            writeJson(out, 400, JSONObject().put("ok", false).put("error", "No messages provided"))
            return
        }
        val lastUser = messages.getJSONObject(messages.length() - 1).optString("content")
        val reqCidEarly = body.optString("conversationId").takeIf { it.isNotBlank() }
        val storedConvMsgs = reqCidEarly?.let { convStore.getConversation(it)?.optJSONArray("messages") }
        val priorMessages = if (messages.length() > 1) {
            val storedList = mutableListOf<JSONObject>()
            if (storedConvMsgs != null) {
                for (si in 0 until storedConvMsgs.length()) {
                    storedConvMsgs.optJSONObject(si)?.let { storedList.add(it) }
                }
            }
            var searchCursor = 0
            JSONArray().apply {
                for (i in 0 until messages.length() - 1) {
                    val mCopy = JSONObject(messages.getJSONObject(i).toString())
                    val hasTs = mCopy.optLong("createdAt", mCopy.optLong("timestamp", mCopy.optLong("ts", 0L))) > 0L
                    if (!hasTs && storedList.isNotEmpty()) {
                        val mRole = mCopy.optString("role")
                        val mContent = mCopy.optString("content").trim()
                        val matchIdx = (searchCursor until storedList.size).firstOrNull { idx ->
                            val s = storedList[idx]
                            s.optString("role") == mRole && s.optString("content").trim() == mContent
                        }
                        if (matchIdx != null) {
                            val sTs = storedList[matchIdx].optLong("createdAt", storedList[matchIdx].optLong("completedAt", 0L))
                            if (sTs > 0L) mCopy.put("createdAt", sTs)
                            searchCursor = matchIdx + 1
                        }
                    }
                    put(mCopy)
                }
            }
        } else if (storedConvMsgs != null && storedConvMsgs.length() > 0) {
            JSONArray(storedConvMsgs.toString())
        } else null

        // Support direct `/agy <subcommand>` right from chat or slide-out
        if (lastUser.trim().startsWith("/agy ") || lastUser.trim() == "/agy") {
            val rawArgs = lastUser.trim().removePrefix("/agy").trim()
            val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
            val cliOut = agy.runDirectCli(argsList)
            val reply = "```text\n$cliOut\n```"
            val wantsSse = (headers["accept"] ?: "").contains("text/event-stream", ignoreCase = true)
            if (wantsSse) {
                headersSent.set(true)
                writeSseHeaders(out)
                out.write("data: ${JSONObject().put("reply", reply)}\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                out.flush()
            } else {
                writeJson(out, 200, JSONObject().put("ok", true).put("reply", reply))
            }
            return
        }

        val ctx = body.optJSONObject("context")
        val ctxSel = ctx?.optString("selection").orEmpty().trim()
        val ctxUrl = ctx?.optString("url").orEmpty().trim()
        val isSelfChatUrl = ctxUrl.endsWith("/chat") || ctxUrl.contains("/chat?") || ctxUrl.contains("/chat#")
        val includeBrowserCtx = ctx != null && (ctxSel.isNotBlank() || (ctxUrl.isNotBlank() && !isSelfChatUrl))
        val attachmentsPrefix = saveAndFormatAttachments(body.optJSONArray("attachments"))
        val prompt = buildString {
            if (includeBrowserCtx && ctx != null) {
                append("[Browser page context]\n")
                append("Title: ").append(ctx.optString("title")).append("\n")
                append("URL: ").append(ctxUrl).append("\n")
                if (ctxSel.isNotBlank()) append("Selection:\n").append(ctxSel).append("\n")
                append("\n")
            }
            if (attachmentsPrefix.isNotEmpty()) {
                append(attachmentsPrefix)
            }
            if (includeBrowserCtx || attachmentsPrefix.isNotEmpty()) {
                append("[User message]\n")
            }
            append(lastUser.ifBlank { "Please inspect the attached file(s)." })
        }
        val sender = convStore.enrichSender(convStore.parseSender(body.optJSONObject("sender")))
        val explicitGroup = body.optBoolean("isGroup", false)
        val isGroup = true
        val triggerAgent = body.optBoolean("triggerAgent", true)
        val explicitModel = body.optString("model").takeIf { it.isNotBlank() }
        val model = explicitModel ?: run {
            val activeFromMind = mindLoop.getStatusJson().optString("activeBackend", "").trim()
            when {
                activeFromMind.isNotEmpty() -> activeFromMind
                localGguf.isAblConfigured() -> {
                    val m = localGguf.ablModels.firstOrNull()?.takeIf { it.isNotBlank() } ?: "abliterated-model"
                    "abl:$m"
                }
                localGguf.isRunning() && !localGguf.loadedModelName.isNullOrBlank() -> "gguf:${localGguf.loadedModelName}"
                else -> null
            }
        }
        val reqCid = body.optString("conversationId").takeIf { it.isNotBlank() }
        val wantsSse = (headers["accept"] ?: "").contains("text/event-stream", ignoreCase = true)

        // Human-to-human group message (no AI turn triggered unless @agy mentioned or auto-reply is on)
        if (!triggerAgent) {
            val savedCid = convStore.appendUserOnlyMessage(reqCid, lastUser, sender, priorMessages)
            if (wantsSse) {
                headersSent.set(true)
                writeSseHeaders(out)
                val doneObj = JSONObject()
                    .put("ok", true)
                    .put("skippedAgent", true)
                    .put("conversationId", savedCid)
                out.write("data: $doneObj\n\ndata: [DONE]\n\n".toByteArray(Charsets.UTF_8))
                out.flush()
            } else {
                writeJson(out, 200, JSONObject().put("ok", true).put("skippedAgent", true).put("conversationId", savedCid))
            }
            return
        }

        val existingParticipants = reqCid?.let { convStore.getConversation(it)?.optJSONArray("participants")?.length() } ?: 0
        val promptWithSender = if ((explicitGroup || existingParticipants > 1) && sender != null && sender.name.isNotBlank()) {
            "[From ${sender.name}]: $prompt"
        } else {
            prompt
        }
        val turnKey = convStore.startTurn(reqCid, lastUser, priorMessages, sender = sender, isGroup = isGroup)
        mindLoop.onUserTurnStarted(model, reqCid)
        var finishedCid: String? = reqCid
        var finishedReply = ""
        var turnWasCancelled = false
        try {
        if (wantsSse) {
            headersSent.set(true)
            writeSseHeaders(out)
            val writeLock = Any()
            val disconnected = AtomicBoolean(false)

            fun writeSseRaw(text: String) {
                if (disconnected.get()) return
                synchronized(writeLock) {
                    if (disconnected.get()) return
                    try {
                        out.write(text.toByteArray(Charsets.UTF_8))
                        out.flush()
                    } catch (_: IOException) {
                        disconnected.set(true)
                    }
                }
            }

            // Send initial keepalive comment immediately so Cloudflare/proxies mark the stream active
            writeSseRaw(": connected\n\n")

            val isAblModel = model != null && model.startsWith("abl:")
            val useLocalGguf = model != null && model.startsWith("gguf:")
            val result = when {
                isAblModel -> {
                    ablAgent.runTurn(
                        prompt = promptWithSender,
                        modelSpec = model!!,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        isCancelled = { disconnected.get() },
                        onHeartbeat = { writeSseRaw(": keepalive\n\n") },
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                            writeSseRaw("data: $ev\n\n")
                        }
                    )
                }
                useLocalGguf -> {
                    val tel = hardware.getTelemetry()
                    ggufAgent.runTurn(
                        prompt = promptWithSender,
                        modelSpec = model!!,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        tempC = tel.optDouble("tempC", 34.0),
                        batteryPct = tel.optInt("batteryPct", 80),
                        charging = tel.optBoolean("charging", false),
                        isCancelled = { disconnected.get() },
                        onHeartbeat = { writeSseRaw(": keepalive\n\n") },
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                            writeSseRaw("data: $ev\n\n")
                        }
                    )
                }
                else -> {
                    agy.runTurn(
                        prompt = promptWithSender,
                        model = model,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        isCancelled = { disconnected.get() },
                        onHeartbeat = { writeSseRaw(": keepalive\n\n") },
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                            writeSseRaw("data: $ev\n\n")
                        }
                    )
                }
            }

            finishedCid = result.optString("conversationId").ifBlank { reqCid }
            finishedReply = result.optString("reply")
            val wasCancelled = disconnected.get()
            turnWasCancelled = wasCancelled
            convStore.finishTurn(
                turnKey = turnKey,
                finalConversationId = finishedCid,
                userText = lastUser,
                reply = finishedReply,
                tools = result.optJSONArray("tools"),
                priorMessages = priorMessages,
                sender = sender,
                isGroup = isGroup,
                phases = result.optJSONArray("phases"),
                steps = result.optJSONArray("steps"),
                userCancelled = wasCancelled
            )

            if (!wasCancelled) {
                val doneObj = JSONObject()
                    .put("reply", finishedReply)
                    .put("conversationId", result.optString("conversationId"))
                writeSseRaw("data: $doneObj\n\ndata: [DONE]\n\n")
            }
        } else {
            val isAblModel = model != null && model.startsWith("abl:")
            val useLocalGguf = model != null && model.startsWith("gguf:")
            val result = when {
                isAblModel -> {
                    ablAgent.runTurn(
                        prompt = promptWithSender,
                        modelSpec = model!!,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        isCancelled = { false },
                        onHeartbeat = {},
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                        }
                    )
                }
                useLocalGguf -> {
                    ggufAgent.runTurn(
                        prompt = promptWithSender,
                        modelSpec = model!!,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        isCancelled = { false },
                        onHeartbeat = {},
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                        }
                    )
                }
                else -> {
                    agy.runTurn(
                        prompt = promptWithSender,
                        model = model,
                        requestedConversationId = reqCid,
                        priorMessages = priorMessages,
                        isCancelled = { false },
                        onHeartbeat = {},
                        onEvent = { ev ->
                            val fText = ev.optString("followup", "").trim()
                            if (fText.isNotEmpty()) {
                                convStore.appendAutonomousAssistantMessage(reqCid, fText, "FOLLOWUP")
                            }
                            convStore.updateLiveTurn(turnKey, ev)
                        }
                    )
                }
            }
            finishedCid = result.optString("conversationId").ifBlank { reqCid }
            finishedReply = result.optString("reply")
            convStore.finishTurn(
                turnKey = turnKey,
                finalConversationId = finishedCid,
                userText = lastUser,
                reply = finishedReply,
                tools = result.optJSONArray("tools"),
                priorMessages = priorMessages,
                sender = sender,
                isGroup = isGroup,
                phases = result.optJSONArray("phases"),
                steps = result.optJSONArray("steps")
            )
            writeJson(out, 200, result)
        }
        } finally {
            mindLoop.onUserTurnFinished(finishedCid, lastUser, finishedReply, userCancelled = turnWasCancelled)
        }
    }

    private fun writeSseHeaders(out: BufferedOutputStream) {
        val header = buildString {
            append("HTTP/1.1 200 OK\r\n")
            append("Content-Type: text/event-stream; charset=utf-8\r\n")
            append("Cache-Control: no-cache\r\n")
            append("X-Accel-Buffering: no\r\n")
            append("Connection: close\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Headers: Content-Type, Authorization, Accept, X-Atmosphere-Session, X-File-Path\r\n")
            append("Access-Control-Allow-Methods: GET, HEAD, POST, PUT, DELETE, OPTIONS\r\n\r\n")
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
            403 -> "Forbidden"
            404 -> "Not Found"
            410 -> "Gone"
            413 -> "Payload Too Large"
            else -> "Internal Server Error"
        }
        val header = buildString {
            append("HTTP/1.1 $status $reason\r\n")
            append("Content-Type: $contentType\r\n")
            append("Content-Length: ${body.size}\r\n")
            append("Connection: close\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Headers: Content-Type, Authorization, Accept, X-Atmosphere-Session, X-File-Path\r\n")
            append("Access-Control-Allow-Methods: GET, HEAD, POST, PUT, DELETE, OPTIONS\r\n\r\n")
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

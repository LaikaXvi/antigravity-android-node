package com.laikaxvi.antigravitynode

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.File
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class AgyProcessManager(private val context: Context) {

    private val lock = Any()
    private val stderrExecutor = Executors.newCachedThreadPool()

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libagy.so")

    val homeDir: File = File(context.filesDir, "home").apply { mkdirs() }
    val tmpDir: File = File(context.filesDir, "tmp").apply { mkdirs() }
    val workspaceDir: File = File(context.filesDir, "workspace").apply { mkdirs() }

    private var proc: Process? = null
    private var writer: BufferedWriter? = null
    private var reader: BufferedReader? = null
    private var activeModel: String? = null
    @Volatile var conversationId: String? = null
        private set

    private var cachedModels: List<Pair<String, String>>? = null

    fun isWarm(): Boolean = proc?.isAlive == true

    private fun buildEnv(pb: ProcessBuilder) {
        val env = pb.environment()
        env["HOME"] = homeDir.absolutePath
        env["XDG_CONFIG_HOME"] = File(homeDir, ".config").apply { mkdirs() }.absolutePath
        env["XDG_CACHE_HOME"] = File(homeDir, ".cache").apply { mkdirs() }.absolutePath
        env["XDG_DATA_HOME"] = File(homeDir, ".local/share").apply { mkdirs() }.absolutePath
        env["TMPDIR"] = tmpDir.absolutePath
        env["TERM"] = "dumb"
    }

    fun closeProcess() {
        synchronized(lock) {
            try { writer?.close() } catch (_: Exception) {}
            try { reader?.close() } catch (_: Exception) {}
            proc?.let { p ->
                try {
                    p.destroy()
                    if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
                } catch (_: Exception) {}
            }
            proc = null
            writer = null
            reader = null
            activeModel = null
            conversationId = null
        }
    }

    private fun ensureProcess(requestedModel: String?): Process {
        val target = requestedModel?.takeIf { it.isNotBlank() && it != "default" }
        val current = proc
        if (current != null && current.isAlive && activeModel == target) {
            return current
        }

        closeProcess()
        if (!binaryFile.exists()) {
            throw IllegalStateException("Native libagy.so not found at ${binaryFile.absolutePath}")
        }

        val cmd = mutableListOf(
            binaryFile.absolutePath,
            "--input-format", "stream-json",
            "--output-format", "stream-json"
        )
        if (target != null) {
            cmd.add("--model")
            cmd.add(target)
        }

        val pb = ProcessBuilder(cmd)
        pb.directory(workspaceDir)
        buildEnv(pb)

        NodeLog.add("Spawning libagy.so (model=${target ?: "default"})")
        val started = pb.start()
        proc = started
        activeModel = target
        writer = BufferedWriter(OutputStreamWriter(started.outputStream, Charsets.UTF_8))
        reader = BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8))

        // Drain stderr continuously to prevent pipe buffer deadlock
        stderrExecutor.submit {
            try {
                BufferedReader(InputStreamReader(started.errorStream, Charsets.UTF_8)).use { err ->
                    while (true) {
                        val line = err.readLine() ?: break
                        if (line.isNotBlank()) NodeLog.add("[agy] $line")
                    }
                }
            } catch (_: Exception) {}
        }

        // Read initial init line
        try {
            val initLine = reader?.readLine()?.trim()
            if (initLine != null && initLine.startsWith("{")) {
                val obj = JSONObject(initLine)
                obj.optString("conversation_id").takeIf { it.isNotBlank() }?.let {
                    conversationId = it
                }
            }
        } catch (e: Exception) {
            NodeLog.add("Init read note: ${e.message}")
        }

        return started
    }

    fun listModels(force: Boolean = false): List<Pair<String, String>> {
        if (!force) cachedModels?.let { return it }
        if (!binaryFile.exists()) return emptyList()

        val pb = ProcessBuilder(binaryFile.absolutePath, "models")
        pb.directory(workspaceDir)
        buildEnv(pb)
        val p = pb.start()
        val out = BufferedReader(InputStreamReader(p.inputStream, Charsets.UTF_8)).use { it.readText() }
        p.waitFor(20, TimeUnit.SECONDS)

        val result = mutableListOf<Pair<String, String>>()
        for (raw in out.lines()) {
            val line = raw.trim()
            val tab = line.indexOf('\t')
            if (tab > 0) {
                val id = line.substring(0, tab).trim()
                val label = line.substring(tab + 1).trim()
                if (id.isNotEmpty() && label.isNotEmpty()) result.add(id to label)
            }
        }
        if (result.isNotEmpty()) cachedModels = result
        return result
    }

    private var authPty: PtyProcess? = null
    private var authWriter: BufferedWriter? = null

    /**
     * Launches `libagy.so` inside a real Android PTY (/dev/ptmx) with NO arguments so its
     * interactive TUI renders the Google Sign-In OAuth URL and opens Chrome on the phone.
     */
    fun triggerAuthFlow(onUrl: (String) -> Unit, onDone: (String) -> Unit) {
        stderrExecutor.submit {
            try {
                if (!binaryFile.exists()) {
                    onDone("libagy.so missing from APK")
                    return@submit
                }
                try { authPty?.destroy() } catch (_: Exception) {}

                val envMap = HashMap(System.getenv())
                envMap["HOME"] = homeDir.absolutePath
                envMap["XDG_CONFIG_HOME"] = File(homeDir, ".config").apply { mkdirs() }.absolutePath
                envMap["XDG_CACHE_HOME"] = File(homeDir, ".cache").apply { mkdirs() }.absolutePath
                envMap["XDG_DATA_HOME"] = File(homeDir, ".local/share").apply { mkdirs() }.absolutePath
                envMap["TMPDIR"] = tmpDir.absolutePath
                envMap["TERM"] = "xterm-256color"
                envMap["BROWSER"] = "echo"
                envMap["NO_COLOR"] = "1"
                val envp = envMap.entries.map { "${it.key}=${it.value}" }.toTypedArray()

                val authLog = File(tmpDir, "agy-auth.log")
                val argv = arrayOf(binaryFile.absolutePath, "--log-file", authLog.absolutePath)
                val pty = PtyProcess.spawn(binaryFile.absolutePath, argv, envp, workspaceDir.absolutePath)
                    ?: run {
                        onDone("Failed to allocate PTY (/dev/ptmx).")
                        return@submit
                    }

                authPty = pty
                authWriter = BufferedWriter(OutputStreamWriter(pty.outputStream, Charsets.UTF_8))
                NodeLog.add("[auth] PTY started (pid=${pty.pid}).")

                val ansiRegex = Regex("\u001B\\[[;\\d?]*[ -/]*[@-~]|\u001B\\][^\u0007]*\u0007")
                val urlRegex = Regex("https://[A-Za-z0-9._~:/?#\\[\\]@!$&'()*+,;=%-]+")
                var openedUrl = false

                BufferedReader(InputStreamReader(pty.inputStream, Charsets.UTF_8)).use { r ->
                    val buf = CharArray(4096)
                    val pending = StringBuilder()
                    while (true) {
                        val n = try { r.read(buf) } catch (_: Exception) { -1 }
                        if (n <= 0) break
                        val clean = ansiRegex.replace(String(buf, 0, n), "")
                            .replace("\r", "\n")
                        pending.append(clean)

                        var nl = pending.indexOf('\n')
                        while (nl >= 0) {
                            val line = pending.substring(0, nl).trim()
                            pending.delete(0, nl + 1)
                            if (line.isNotBlank()) NodeLog.add("[auth] $line")
                            if (!openedUrl) {
                                urlRegex.find(line)?.value?.let { url ->
                                    if (url.contains("accounts.google.com") && url.contains("client_id=")) {
                                        openedUrl = true
                                        NodeLog.add("[auth] Opening full OAuth URL (${url.length} chars)…")
                                        onUrl(url)
                                    }
                                }
                            }
                            nl = pending.indexOf('\n')
                        }
                        if (pending.isNotEmpty() && !pending.contains("https://")) {
                            val partial = pending.toString().trim()
                            if (partial.isNotBlank()) NodeLog.add("[auth] $partial")
                            pending.setLength(0)
                        }
                    }
                }
                val code = pty.waitFor()
                authPty = null
                authWriter = null
                onDone(if (code == 0) "Auth session finished." else "Auth exited ($code).")
            } catch (e: Exception) {
                onDone("Auth error: ${e.message}")
            }
        }
    }

    fun sendAuthInput(text: String) {
        stderrExecutor.submit {
            try {
                authWriter?.let { w ->
                    w.write(text)
                    w.write("\r")
                    w.flush()
                    NodeLog.add("[auth] Sent input to PTY.")
                } ?: NodeLog.add("[auth] No active auth PTY.")
            } catch (e: Exception) {
                NodeLog.add("[auth] Send failed: ${e.message}")
            }
        }
    }

    fun formatAction(name: String, args: JSONObject?): String {
        val n = name.lowercase()
        val rawPath = args?.optString("Path")?.ifBlank { null }
            ?: args?.optString("TargetFile")?.ifBlank { null }
            ?: args?.optString("path")?.ifBlank { null }
            ?: ""
        val base = rawPath.substringAfterLast('/').substringAfterLast('\\')
        return when (n) {
            "view_file", "read_file" -> if (base.isNotEmpty()) "Reading $base" else "Reading file…"
            "write_to_file", "write_file" -> if (base.isNotEmpty()) "Writing $base" else "Writing file…"
            "replace_file_content", "multi_replace_file_content", "edit_file" ->
                if (base.isNotEmpty()) "Editing $base" else "Editing file…"
            "run_command" -> "Running command…"
            "search_web" -> "Searching the web…"
            "list_dir", "find_by_name", "grep_search" -> "Searching workspace…"
            else -> "Working on ${n.replace('_', ' ')}…"
        }
    }

    fun runTurn(
        prompt: String,
        model: String?,
        onEvent: (JSONObject) -> Unit
    ): JSONObject {
        synchronized(lock) {
            ensureProcess(model)
            val w = writer ?: throw IllegalStateException("agy stdin unavailable")
            val r = reader ?: throw IllegalStateException("agy stdout unavailable")

            val inputObj = JSONObject().apply {
                put("event", "user")
                put("message", JSONObject().put("content", prompt))
            }
            w.write(inputObj.toString())
            w.newLine()
            w.flush()

            onEvent(JSONObject().put("status", "Thinking…"))

            val deltas = StringBuilder()
            val toolsArr = JSONArray()
            var finalResponse = ""
            var resultError = ""

            while (true) {
                val rawLine = r.readLine()
                if (rawLine == null) {
                    closeProcess()
                    break
                }
                val line = rawLine.trim()
                if (!line.startsWith("{") || !line.endsWith("}")) continue

                val ev = try { JSONObject(line) } catch (_: Exception) { continue }
                ev.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }

                when (ev.optString("event")) {
                    "step_update" -> {
                        val su = ev.optJSONObject("step_update") ?: continue
                        su.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }
                        val delta = su.optString("text_delta")
                        if (delta.isNotEmpty()) {
                            deltas.append(delta)
                            onEvent(JSONObject().put("delta", delta))
                        }
                        if (su.optString("step_type") == "tool") {
                            val tinfo = su.optJSONObject("tool_info")
                            val tname = su.optString("tool_name").ifBlank {
                                tinfo?.optString("name") ?: "tool"
                            }
                            val targs = tinfo?.optJSONObject("parameters") ?: JSONObject()
                            val label = formatAction(tname, targs)
                            when (su.optString("state").uppercase()) {
                                "ACTIVE" -> {
                                    onEvent(JSONObject().put("status", label))
                                    onEvent(JSONObject().put("tool", JSONObject().apply {
                                        put("name", tname)
                                        put("label", label)
                                        put("args", targs)
                                        put("status", "running")
                                    }))
                                }
                                "DONE" -> {
                                    val tOut = (tinfo?.optString("output") ?: "").take(2000)
                                    val toolObj = JSONObject().apply {
                                        put("name", tname)
                                        put("label", label)
                                        put("args", targs)
                                        put("output", tOut)
                                        put("status", "done")
                                    }
                                    toolsArr.put(toolObj)
                                    onEvent(JSONObject().put("tool", toolObj))
                                    onEvent(JSONObject().put("status", "Working…"))
                                }
                            }
                        }
                    }
                    "result" -> {
                        val res = ev.optJSONObject("result")
                        if (res != null) {
                            res.optString("conversation_id").takeIf { it.isNotBlank() }?.let { conversationId = it }
                            finalResponse = res.optString("response").trim()
                            resultError = res.optString("error").trim()
                        }
                        break
                    }
                }
            }

            val reply = when {
                finalResponse.isNotEmpty() -> finalResponse
                deltas.isNotEmpty() -> deltas.toString().trim()
                resultError.isNotEmpty() -> "Error: $resultError"
                else -> "(No text response returned.)"
            }

            return JSONObject().apply {
                put("ok", true)
                put("reply", reply)
                put("tools", toolsArr)
                put("conversationId", conversationId)
            }
        }
    }
}

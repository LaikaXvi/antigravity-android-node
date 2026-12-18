package com.laikaxvi.atmosphere

import android.content.Context
import android.os.Build
import android.os.Process
import android.system.Os
import androidx.annotation.Keep
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.system.exitProcess

/**
 * Privileged Shizuku `UserService` running in a dedicated `app_process` as ADB `shell` (UID 2000)
 * or `root` (UID 0). Provides both stateless raw command execution and stateful interactive
 * raw ADB shell sessions over Binder IPC.
 */
@Keep
class ShizukuRawShellUserService @Keep constructor() : IRawShellService.Stub() {

    @Keep
    constructor(@Suppress("UNUSED_PARAMETER") context: Context) : this()

    companion object {
        // Keep inline Binder JSON payloads well below Android's 1 MB Binder transaction ceiling.
        private const val MAX_INLINE_STREAM_BYTES = 192 * 1024
        private const val MAX_SESSION_CHUNKS = 512
        private const val MAX_SESSION_BUFFER_BYTES = 256 * 1024
        private const val DEFAULT_SYSTEM_PATH =
            "/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:" +
                "/system_ext/bin:/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin:/data/local/tmp"
    }

    private data class OutputChunk(
        val seq: Long,
        val stream: String,
        val data: String,
        val ts: Long
    )

    private class RawShellSession(
        val id: String,
        val process: java.lang.Process,
        val initialCwd: String,
        val createdAtMs: Long = System.currentTimeMillis()
    ) {
        val lock = Object()
        val seqGen = AtomicLong(0L)
        val chunks = ArrayDeque<OutputChunk>()
        var bufferedBytes: Int = 0
        val closed = AtomicBoolean(false)
        @Volatile var lastActivityMs: Long = createdAtMs
        @Volatile var exitCode: Int? = null

        fun appendChunk(stream: String, text: String) {
            if (text.isEmpty()) return
            synchronized(lock) {
                val seq = seqGen.incrementAndGet()
                val byteLen = text.toByteArray(Charsets.UTF_8).size
                chunks.addLast(OutputChunk(seq, stream, text, System.currentTimeMillis()))
                bufferedBytes += byteLen
                while (chunks.size > MAX_SESSION_CHUNKS || (bufferedBytes > MAX_SESSION_BUFFER_BYTES && chunks.size > 1)) {
                    val removed = chunks.removeFirst()
                    bufferedBytes = (bufferedBytes - removed.data.toByteArray(Charsets.UTF_8).size).coerceAtLeast(0)
                }
                lastActivityMs = System.currentTimeMillis()
                lock.notifyAll()
            }
        }

        fun markExited(code: Int) {
            synchronized(lock) {
                exitCode = code
                closed.set(true)
                lastActivityMs = System.currentTimeMillis()
                lock.notifyAll()
            }
        }
    }

    private val ioPool = Executors.newCachedThreadPool()
    private val sessions = ConcurrentHashMap<String, RawShellSession>()

    private fun privilegeName(uid: Int): String = when (uid) {
        0 -> "root"
        2000 -> "shell"
        else -> "uid_$uid"
    }

    private fun resolveShellBinary(requested: String?): String {
        val req = requested?.trim().orEmpty()
        if (req.isNotEmpty()) return req
        return if (File("/system/bin/sh").exists()) "/system/bin/sh" else "/bin/sh"
    }

    private fun defaultWorkingDir(requested: String?): File {
        val req = requested?.trim().orEmpty()
        if (req.isNotEmpty()) {
            val f = File(req)
            if (f.exists() && f.isDirectory) return f
        }
        val tmp = File("/data/local/tmp")
        if (tmp.exists() && tmp.isDirectory && tmp.canRead()) return tmp
        val jvmTmp = System.getProperty("java.io.tmpdir")?.let { File(it) }
        if (jvmTmp != null && jvmTmp.exists() && jvmTmp.isDirectory) return jvmTmp
        return File("/")
    }

    private fun buildBaseEnv(extra: JSONObject?): MutableMap<String, String> {
        val uid = Process.myUid()
        val map = LinkedHashMap<String, String>()
        map.putAll(System.getenv())
        val existingPath = map["PATH"].orEmpty()
        map["PATH"] = if (existingPath.isBlank()) DEFAULT_SYSTEM_PATH else "$DEFAULT_SYSTEM_PATH:$existingPath"
        map["USER"] = privilegeName(uid)
        map["LOGNAME"] = privilegeName(uid)
        if (map["HOME"].isNullOrBlank()) {
            map["HOME"] = if (uid == 0) "/data/local/tmp" else "/data/local/tmp"
        }
        if (map["TMPDIR"].isNullOrBlank()) {
            map["TMPDIR"] = "/data/local/tmp"
        }
        map["TERM"] = map["TERM"]?.takeIf { it.isNotBlank() } ?: "xterm-256color"
        if (extra != null) {
            val keys = extra.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                if (k.isNotBlank() && !extra.isNull(k)) {
                    map[k] = extra.optString(k, "")
                }
            }
        }
        return map
    }

    override fun destroy() {
        for ((_, s) in sessions) {
            try { s.process.destroyForcibly() } catch (_: Throwable) {}
        }
        sessions.clear()
        ioPool.shutdownNow()
        exitProcess(0)
    }

    override fun identityJson(): String {
        val uid = Process.myUid()
        val pid = Process.myPid()
        val euid = try { Os.geteuid() } catch (_: Throwable) { uid }
        val gid = try { Os.getgid() } catch (_: Throwable) { -1 }
        val seCtx = try {
            File("/proc/self/attr/current").takeIf { it.canRead() }
                ?.readBytes()
                ?.toString(Charsets.UTF_8)
                ?.trimEnd('\u0000', '\n', '\r')
                .orEmpty()
        } catch (_: Throwable) { "" }
        return JSONObject()
            .put("ok", true)
            .put("uid", uid)
            .put("euid", euid)
            .put("gid", gid)
            .put("pid", pid)
            .put("user", privilegeName(uid))
            .put("isRoot", uid == 0)
            .put("isAdbShell", uid == 2000 || uid == 0)
            .put("selinuxContext", seCtx)
            .put("sdkInt", Build.VERSION.SDK_INT)
            .put("abi", Build.SUPPORTED_ABIS?.firstOrNull().orEmpty())
            .put("activeSessions", sessions.size)
            .toString()
    }

    override fun execJson(requestJson: String?): String {
        val startedMs = System.currentTimeMillis()
        return try {
            val req = JSONObject(requestJson?.takeIf { it.isNotBlank() } ?: "{}")
            val command = req.optString("command", "").trim()
            val argvArr = req.optJSONArray("argv")
            val argv = mutableListOf<String>()
            if (argvArr != null && argvArr.length() > 0) {
                for (i in 0 until argvArr.length()) {
                    argv.add(argvArr.optString(i, ""))
                }
            } else if (command.isNotEmpty()) {
                val shellBin = resolveShellBinary(req.optString("shell", ""))
                argv.add(shellBin)
                argv.add("-c")
                argv.add(command)
            } else {
                return JSONObject()
                    .put("ok", false)
                    .put("error", "Missing 'command' or 'argv'")
                    .toString()
            }

            val cwd = defaultWorkingDir(req.optString("cwd", ""))
            val timeoutMs = req.optLong("timeoutMs", 30_000L).coerceIn(250L, 300_000L)
            val mergeStderr = req.optBoolean("mergeStderr", false)
            val stdinStr = if (req.has("stdin") && !req.isNull("stdin")) req.optString("stdin", "") else null
            val outPath = req.optString("outputFile", "").trim()
            val maxInline = req.optInt("maxBytes", MAX_INLINE_STREAM_BYTES).coerceIn(4096, MAX_INLINE_STREAM_BYTES)

            val pb = ProcessBuilder(argv)
                .directory(cwd)
                .redirectErrorStream(mergeStderr)
            val env = pb.environment()
            env.clear()
            env.putAll(buildBaseEnv(req.optJSONObject("env")))

            val proc = pb.start()

            if (stdinStr != null) {
                ioPool.submit {
                    try {
                        proc.outputStream.use { os ->
                            if (stdinStr.isNotEmpty()) {
                                os.write(stdinStr.toByteArray(Charsets.UTF_8))
                                os.flush()
                            }
                        }
                    } catch (_: Throwable) {}
                }
            } else {
                try { proc.outputStream.close() } catch (_: Throwable) {}
            }

            val outFile = if (outPath.isNotEmpty()) {
                try {
                    File(outPath).also { it.parentFile?.mkdirs() }
                } catch (_: Throwable) { null }
            } else null

            data class StreamCapture(val text: String, val totalBytes: Long, val truncated: Boolean)

            fun drainStream(ins: InputStream, mirrorFile: File?): java.util.concurrent.Future<StreamCapture> {
                return ioPool.submit<StreamCapture> {
                    val mem = ByteArrayOutputStream(minOf(maxInline, 16384))
                    var total = 0L
                    var trunc = false
                    val fos = if (mirrorFile != null) {
                        try { FileOutputStream(mirrorFile) } catch (_: Throwable) { null }
                    } else null
                    try {
                        val buf = ByteArray(8192)
                        while (true) {
                            val n = try { ins.read(buf) } catch (_: Throwable) { -1 }
                            if (n <= 0) break
                            total += n
                            fos?.write(buf, 0, n)
                            val rem = maxInline - mem.size()
                            if (rem > 0) {
                                val toCopy = minOf(rem, n)
                                mem.write(buf, 0, toCopy)
                                if (toCopy < n) trunc = true
                            } else {
                                trunc = true
                            }
                        }
                    } finally {
                        try { fos?.flush(); fos?.close() } catch (_: Throwable) {}
                        try { ins.close() } catch (_: Throwable) {}
                    }
                    StreamCapture(mem.toString("UTF-8"), total, trunc)
                }
            }

            val stdoutFuture = drainStream(proc.inputStream, outFile)
            val stderrFuture = if (!mergeStderr) drainStream(proc.errorStream, null) else null

            val finished = proc.waitFor(timeoutMs, TimeUnit.MILLISECONDS)
            val timedOut = !finished
            if (timedOut) {
                try { proc.destroy() } catch (_: Throwable) {}
                if (!proc.waitFor(300, TimeUnit.MILLISECONDS)) {
                    try { proc.destroyForcibly() } catch (_: Throwable) {}
                }
            }

            val outCap = try { stdoutFuture.get(1500, TimeUnit.MILLISECONDS) } catch (_: Throwable) {
                StreamCapture("", 0L, false)
            }
            val errCap = try { stderrFuture?.get(1500, TimeUnit.MILLISECONDS) } catch (_: Throwable) { null }
            val exitCode = if (finished) proc.exitValue() else -1
            val durationMs = (System.currentTimeMillis() - startedMs).coerceAtLeast(0L)
            val uid = Process.myUid()

            val combined = buildString {
                if (outCap.text.isNotEmpty()) append(outCap.text)
                if (errCap != null && errCap.text.isNotEmpty()) {
                    if (isNotEmpty() && !endsWith("\n")) append("\n")
                    append(errCap.text)
                }
                if (outCap.truncated || (errCap?.truncated == true)) {
                    if (isNotEmpty() && !endsWith("\n")) append("\n")
                    append("… [output truncated at $maxInline bytes")
                    if (outFile != null) append("; full output written to ${outFile.absolutePath}")
                    append("]")
                }
            }

            JSONObject()
                .put("ok", finished && exitCode == 0)
                .put("exitCode", exitCode)
                .put("timedOut", timedOut)
                .put("durationMs", durationMs)
                .put("uid", uid)
                .put("user", privilegeName(uid))
                .put("cwd", cwd.absolutePath)
                .put("stdout", outCap.text)
                .put("stderr", errCap?.text.orEmpty())
                .put("output", combined)
                .put("stdoutBytes", outCap.totalBytes)
                .put("stderrBytes", errCap?.totalBytes ?: 0L)
                .put("truncated", outCap.truncated || (errCap?.truncated == true))
                .apply {
                    if (outFile != null) put("outputFile", outFile.absolutePath)
                }
                .toString()
        } catch (t: Throwable) {
            JSONObject()
                .put("ok", false)
                .put("exitCode", -1)
                .put("error", "${t.javaClass.simpleName}: ${t.message}")
                .put("durationMs", (System.currentTimeMillis() - startedMs).coerceAtLeast(0L))
                .toString()
        }
    }

    override fun openSessionJson(requestJson: String?): String {
        return try {
            val req = JSONObject(requestJson?.takeIf { it.isNotBlank() } ?: "{}")
            val shellBin = resolveShellBinary(req.optString("shell", ""))
            val cwd = defaultWorkingDir(req.optString("cwd", ""))
            val mergeStderr = req.optBoolean("mergeStderr", true)
            val initCmd = req.optString("initCommand", "").trim()

            val pb = ProcessBuilder(listOf(shellBin))
                .directory(cwd)
                .redirectErrorStream(mergeStderr)
            val env = pb.environment()
            env.clear()
            env.putAll(buildBaseEnv(req.optJSONObject("env")))

            val proc = pb.start()
            val sessionId = "shz_" + UUID.randomUUID().toString().replace("-", "").take(12)
            val session = RawShellSession(
                id = sessionId,
                process = proc,
                initialCwd = cwd.absolutePath
            )
            sessions[sessionId] = session

            fun attachReader(ins: InputStream, streamName: String) {
                ioPool.submit {
                    val buf = ByteArray(4096)
                    try {
                        while (true) {
                            val n = ins.read(buf)
                            if (n <= 0) break
                            session.appendChunk(streamName, String(buf, 0, n, Charsets.UTF_8))
                        }
                    } catch (_: Throwable) {
                    } finally {
                        try { ins.close() } catch (_: Throwable) {}
                    }
                }
            }

            attachReader(proc.inputStream, "stdout")
            if (!mergeStderr) {
                attachReader(proc.errorStream, "stderr")
            }
            ioPool.submit {
                val code = try { proc.waitFor() } catch (_: Throwable) { -1 }
                session.markExited(code)
            }

            if (initCmd.isNotEmpty()) {
                proc.outputStream.write((initCmd + "\n").toByteArray(Charsets.UTF_8))
                proc.outputStream.flush()
            }

            val uid = Process.myUid()
            JSONObject()
                .put("ok", true)
                .put("sessionId", sessionId)
                .put("uid", uid)
                .put("user", privilegeName(uid))
                .put("cwd", cwd.absolutePath)
                .put("shell", shellBin)
                .put("createdAt", session.createdAtMs)
                .toString()
        } catch (t: Throwable) {
            JSONObject()
                .put("ok", false)
                .put("error", "${t.javaClass.simpleName}: ${t.message}")
                .toString()
        }
    }

    override fun writeSessionJson(requestJson: String?): String {
        return try {
            val req = JSONObject(requestJson?.takeIf { it.isNotBlank() } ?: "{}")
            val sid = req.optString("sessionId", req.optString("id", "")).trim()
            val session = sessions[sid]
                ?: return JSONObject().put("ok", false).put("error", "Session not found: $sid").toString()

            val signal = req.optString("signal", "").trim().uppercase()
            if (signal == "KILL" || signal == "SIGTERM" || signal == "SIGKILL") {
                try {
                    if (signal == "SIGKILL" || signal == "KILL") session.process.destroyForcibly()
                    else session.process.destroy()
                } catch (_: Throwable) {}
                return JSONObject().put("ok", true).put("sessionId", sid).put("signaled", signal).toString()
            }

            if (!session.process.isAlive) {
                return JSONObject()
                    .put("ok", false)
                    .put("sessionId", sid)
                    .put("alive", false)
                    .put("exitCode", session.exitCode ?: -1)
                    .put("error", "Session already exited")
                    .toString()
            }

            val out = session.process.outputStream
            when (signal) {
                "SIGINT", "CTRL_C", "INT" -> {
                    out.write(byteArrayOf(0x03))
                    out.flush()
                }
                "EOF", "CTRL_D" -> {
                    try { out.close() } catch (_: Throwable) {}
                }
                else -> {
                    val rawInput = req.optString("input", req.optString("command", ""))
                    val addNewline = req.optBoolean("newline", !req.has("input") && req.has("command"))
                    val payload = if (addNewline && !rawInput.endsWith("\n")) "$rawInput\n" else rawInput
                    out.write(payload.toByteArray(Charsets.UTF_8))
                    out.flush()
                }
            }
            session.lastActivityMs = System.currentTimeMillis()

            val waitMs = req.optLong("waitMs", 0L).coerceIn(0L, 15_000L)
            if (waitMs > 0L) {
                val since = req.optLong("since", 0L)
                return pollInternal(session, since, waitMs)
            }

            JSONObject()
                .put("ok", true)
                .put("sessionId", sid)
                .put("alive", session.process.isAlive)
                .put("latestSeq", session.seqGen.get())
                .toString()
        } catch (t: Throwable) {
            JSONObject()
                .put("ok", false)
                .put("error", "${t.javaClass.simpleName}: ${t.message}")
                .toString()
        }
    }

    override fun pollSessionJson(requestJson: String?): String {
        return try {
            val req = JSONObject(requestJson?.takeIf { it.isNotBlank() } ?: "{}")
            val sid = req.optString("sessionId", req.optString("id", "")).trim()
            val session = sessions[sid]
                ?: return JSONObject().put("ok", false).put("error", "Session not found: $sid").toString()
            val since = req.optLong("since", 0L).coerceAtLeast(0L)
            val waitMs = req.optLong("waitMs", 0L).coerceIn(0L, 25_000L)
            pollInternal(session, since, waitMs)
        } catch (t: Throwable) {
            JSONObject()
                .put("ok", false)
                .put("error", "${t.javaClass.simpleName}: ${t.message}")
                .toString()
        }
    }

    private fun pollInternal(session: RawShellSession, sinceSeq: Long, waitMs: Long): String {
        val deadline = System.currentTimeMillis() + waitMs
        val collected = mutableListOf<OutputChunk>()
        var nextSeq = sinceSeq
        var alive: Boolean
        var exit: Int?

        synchronized(session.lock) {
            while (true) {
                val hasNew = session.chunks.any { it.seq > sinceSeq }
                if (hasNew || session.closed.get() || waitMs <= 0L) break
                val rem = deadline - System.currentTimeMillis()
                if (rem <= 0L) break
                try { session.lock.wait(rem) } catch (_: InterruptedException) { break }
            }
            var bytes = 0
            for (c in session.chunks) {
                if (c.seq > sinceSeq) {
                    val b = c.data.toByteArray(Charsets.UTF_8).size
                    if (bytes + b > MAX_INLINE_STREAM_BYTES && collected.isNotEmpty()) break
                    collected.add(c)
                    bytes += b
                    nextSeq = c.seq
                }
            }
            if (collected.isEmpty()) {
                nextSeq = maxOf(sinceSeq, session.seqGen.get())
            }
            alive = session.process.isAlive && !session.closed.get()
            exit = session.exitCode
        }

        val combined = StringBuilder()
        val arr = JSONArray()
        for (c in collected) {
            combined.append(c.data)
            arr.put(
                JSONObject()
                    .put("seq", c.seq)
                    .put("stream", c.stream)
                    .put("data", c.data)
                    .put("ts", c.ts)
            )
        }

        return JSONObject()
            .put("ok", true)
            .put("sessionId", session.id)
            .put("alive", alive)
            .put("exitCode", exit ?: JSONObject.NULL)
            .put("nextSeq", nextSeq)
            .put("output", combined.toString())
            .put("chunks", arr)
            .toString()
    }

    override fun closeSessionJson(sessionId: String?): String {
        val sid = sessionId?.trim().orEmpty()
        val session = sessions.remove(sid)
            ?: return JSONObject().put("ok", false).put("error", "Session not found: $sid").toString()
        try {
            session.process.destroy()
            if (!session.process.waitFor(250, TimeUnit.MILLISECONDS)) {
                session.process.destroyForcibly()
            }
        } catch (_: Throwable) {}
        session.markExited(session.exitCode ?: -1)
        return JSONObject()
            .put("ok", true)
            .put("sessionId", sid)
            .put("closed", true)
            .toString()
    }

    override fun listSessionsJson(): String {
        val arr = JSONArray()
        for ((_, s) in sessions.entries.sortedBy { it.value.createdAtMs }) {
            arr.put(
                JSONObject()
                    .put("sessionId", s.id)
                    .put("alive", s.process.isAlive && !s.closed.get())
                    .put("exitCode", s.exitCode ?: JSONObject.NULL)
                    .put("cwd", s.initialCwd)
                    .put("createdAt", s.createdAtMs)
                    .put("lastActivityAt", s.lastActivityMs)
                    .put("latestSeq", s.seqGen.get())
            )
        }
        return JSONObject()
            .put("ok", true)
            .put("uid", Process.myUid())
            .put("user", privilegeName(Process.myUid()))
            .put("sessions", arr)
            .toString()
    }
}

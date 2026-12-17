package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.Future

/**
 * Manages asynchronous child-process and background worker tasks so the agent
 * can delegate long-running work without blocking the primary conversational thread.
 */
class BackgroundTaskManager(
    private val workspaceDir: File,
    private val onTaskCompleted: ((title: String, status: String, summary: String) -> Unit)? = null
) {
    data class TaskEntry(
        val id: String,
        val title: String,
        val kind: String, // "shell" | "worker"
        val startedAtMs: Long,
        @Volatile var completedAtMs: Long = 0L,
        @Volatile var status: String = "running", // running | done | failed | cancelled
        @Volatile var exitCode: Int = -1,
        @Volatile var process: Process? = null,
        @Volatile var future: Future<*>? = null,
        val outputBuf: StringBuilder = StringBuilder()
    ) {
        fun appendOutput(chunk: String) {
            synchronized(outputBuf) {
                outputBuf.append(chunk)
                if (outputBuf.length > 16_000) {
                    outputBuf.delete(0, outputBuf.length - 16_000)
                }
            }
        }

        fun snapshotOutput(tailChars: Int = 4000): String = synchronized(outputBuf) {
            val s = outputBuf.toString()
            if (s.length <= tailChars) s else s.takeLast(tailChars)
        }

        fun toJson(includeOutput: Boolean = true): JSONObject = JSONObject().apply {
            put("taskId", id)
            put("title", title)
            put("kind", kind)
            put("status", status)
            put("startedAtMs", startedAtMs)
            if (completedAtMs > 0L) put("completedAtMs", completedAtMs)
            if (exitCode >= 0) put("exitCode", exitCode)
            if (includeOutput) put("output", snapshotOutput())
        }
    }

    private val exec = Executors.newCachedThreadPool()
    private val tasks = ConcurrentHashMap<String, TaskEntry>()

    fun spawnShellTask(title: String, command: String): JSONObject {
        val id = "task-" + UUID.randomUUID().toString().take(8)
        val cleanTitle = title.trim().ifBlank { command.trim().take(40) }.ifBlank { "Background command" }
        val entry = TaskEntry(
            id = id,
            title = cleanTitle,
            kind = "shell",
            startedAtMs = System.currentTimeMillis()
        )
        tasks[id] = entry
        entry.future = exec.submit {
            try {
                val pb = ProcessBuilder("sh", "-c", command)
                    .directory(workspaceDir)
                    .redirectErrorStream(true)
                val proc = pb.start()
                entry.process = proc
                BufferedReader(InputStreamReader(proc.inputStream, Charsets.UTF_8)).use { r ->
                    val buf = CharArray(2048)
                    while (true) {
                        val n = r.read(buf)
                        if (n <= 0) break
                        entry.appendOutput(String(buf, 0, n))
                    }
                }
                val code = proc.waitFor()
                entry.exitCode = code
                entry.completedAtMs = System.currentTimeMillis()
                if (entry.status == "running") {
                    entry.status = if (code == 0) "done" else "failed"
                }
                onTaskCompleted?.invoke(cleanTitle, entry.status, entry.snapshotOutput(300))
            } catch (e: Exception) {
                if (entry.status == "running") {
                    entry.status = "failed"
                    entry.appendOutput("\nError: ${e.message}")
                }
                entry.completedAtMs = System.currentTimeMillis()
                onTaskCompleted?.invoke(cleanTitle, entry.status, e.message ?: "error")
            }
        }
        return JSONObject().apply {
            put("ok", true)
            put("taskId", id)
            put("title", cleanTitle)
            put("kind", "shell")
            put("status", "running")
        }
    }

    fun spawnWorkerTask(title: String, work: () -> String): JSONObject {
        val id = "task-" + UUID.randomUUID().toString().take(8)
        val cleanTitle = title.trim().ifBlank { "Background worker" }
        val entry = TaskEntry(
            id = id,
            title = cleanTitle,
            kind = "worker",
            startedAtMs = System.currentTimeMillis()
        )
        tasks[id] = entry
        entry.future = exec.submit {
            try {
                val result = work()
                entry.appendOutput(result)
                entry.exitCode = 0
                entry.completedAtMs = System.currentTimeMillis()
                if (entry.status == "running") entry.status = "done"
                onTaskCompleted?.invoke(cleanTitle, entry.status, result.take(300))
            } catch (e: Exception) {
                if (entry.status == "running") {
                    entry.status = "failed"
                    entry.appendOutput("Error: ${e.message}")
                }
                entry.completedAtMs = System.currentTimeMillis()
                onTaskCompleted?.invoke(cleanTitle, entry.status, e.message ?: "error")
            }
        }
        return JSONObject().apply {
            put("ok", true)
            put("taskId", id)
            put("title", cleanTitle)
            put("kind", "worker")
            put("status", "running")
        }
    }

    fun getTask(taskId: String): JSONObject? = tasks[taskId.trim()]?.toJson(includeOutput = true)

    fun listTasks(): JSONArray {
        val arr = JSONArray()
        tasks.values
            .sortedByDescending { it.startedAtMs }
            .take(25)
            .forEach { arr.put(it.toJson(includeOutput = false)) }
        return arr
    }

    fun cancelTask(taskId: String): JSONObject {
        val entry = tasks[taskId.trim()]
            ?: return JSONObject().put("ok", false).put("error", "Task not found: $taskId")
        entry.status = "cancelled"
        entry.completedAtMs = System.currentTimeMillis()
        try { entry.process?.destroyForcibly() } catch (_: Exception) {}
        try { entry.future?.cancel(true) } catch (_: Exception) {}
        return JSONObject().put("ok", true).put("taskId", entry.id).put("status", "cancelled")
    }

    fun activeSummary(): Pair<Int, String> {
        val running = tasks.values.filter { it.status == "running" }.sortedByDescending { it.startedAtMs }
        return running.size to (running.firstOrNull()?.title ?: "")
    }
}

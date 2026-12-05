package com.laikaxvi.antigravitynode

import android.content.Context
import android.os.Environment
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Discovers on-disk GGUF models (internal workspace/models + external storage Download/Models)
 * and manages the bundled native ARM64 Bionic llama-server binary (libllama_server.so) on
 * 127.0.0.1:8767 for offline, on-device LLM inference.
 */
class LocalGgufManager(
    private val context: Context,
    private val workspaceDir: File
) {
    data class GgufModelInfo(
        val id: String,
        val name: String,
        val path: String,
        val sizeBytes: Long
    )

    private val lock = Any()
    private val logExecutor = Executors.newCachedThreadPool()
    private var serverProcess: Process? = null
    @Volatile var loadedModelPath: String? = null
        private set
    @Volatile var loadedModelName: String? = null
        private set
    @Volatile var lastError: String? = null
        private set

    val port: Int = 8767
    val baseUrl: String get() = "http://127.0.0.1:$port"

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libllama_server.so")

    val internalModelsDir: File = File(workspaceDir, "models").apply { mkdirs() }

    fun searchDirectories(): List<File> {
        val dirs = mutableListOf(internalModelsDir)
        try {
            val ext = Environment.getExternalStorageDirectory()
            dirs.add(File(ext, "Download"))
            dirs.add(File(ext, "Models"))
            dirs.add(File(ext, "Antigravity/models"))
            dirs.add(File(ext, "Documents/models"))
        } catch (_: Exception) {}
        return dirs
    }

    fun isBinaryAvailable(): Boolean = binaryFile.exists() && binaryFile.canExecute()

    fun isRunning(): Boolean {
        val p = serverProcess ?: return false
        return try {
            p.isAlive
        } catch (_: Exception) {
            false
        }
    }

    fun discoverModels(): List<GgufModelInfo> {
        val found = LinkedHashMap<String, GgufModelInfo>()
        for (dir in searchDirectories()) {
            if (!dir.exists() || !dir.isDirectory) continue
            try {
                dir.walkTopDown()
                    .maxDepth(3)
                    .filter { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) && it.length() > 1024 * 1024 }
                    .forEach { f ->
                        val canon = try { f.canonicalPath } catch (_: Exception) { f.absolutePath }
                        if (!found.containsKey(canon)) {
                            found[canon] = GgufModelInfo(
                                id = "gguf:$canon",
                                name = f.name,
                                path = canon,
                                sizeBytes = f.length()
                            )
                        }
                    }
            } catch (_: Exception) {
                // Ignore unreadable external directories if storage permission not granted yet
            }
        }
        return found.values.sortedBy { it.name.lowercase() }
    }

    fun resolveModelPath(modelSpec: String): File? {
        val raw = modelSpec.removePrefix("gguf:").trim()
        if (raw.isBlank()) return null
        val direct = File(raw)
        if (direct.exists() && direct.isFile) return direct
        val inInternal = File(internalModelsDir, raw)
        if (inInternal.exists() && inInternal.isFile) return inInternal
        return discoverModels().firstOrNull {
            it.name.equals(raw, ignoreCase = true) || it.path == raw
        }?.let { File(it.path) }
    }

    fun formatSize(bytes: Long): String {
        val gb = bytes / (1024.0 * 1024.0 * 1024.0)
        if (gb >= 1.0) return String.format("%.2f GB", gb)
        val mb = bytes / (1024.0 * 1024.0)
        return String.format("%.0f MB", mb)
    }

    @Volatile var gpuOffloadEnabled: Boolean = false
    @Volatile var loadedBackend: String = "CPU (KleidiAI)"
        private set

    fun statusJson(): JSONObject {
        val models = JSONArray()
        for (m in discoverModels()) {
            models.put(JSONObject().apply {
                put("id", m.id)
                put("name", m.name)
                put("path", m.path)
                put("sizeBytes", m.sizeBytes)
                put("sizeLabel", formatSize(m.sizeBytes))
                put("loaded", isRunning() && loadedModelPath == m.path)
            })
        }
        val dirs = JSONArray()
        for (d in searchDirectories()) dirs.put(d.absolutePath)
        return JSONObject().apply {
            put("ok", true)
            put("binaryAvailable", isBinaryAvailable())
            put("running", isRunning())
            put("loadedModelPath", loadedModelPath ?: JSONObject.NULL)
            put("loadedModelName", loadedModelName ?: JSONObject.NULL)
            put("loadedBackend", loadedBackend)
            put("gpuOffloadEnabled", gpuOffloadEnabled)
            put("lastError", lastError ?: JSONObject.NULL)
            put("models", models)
            put("searchDirs", dirs)
        }
    }

    fun ensureModelLoaded(
        modelSpec: String,
        ctxSize: Int = 2048,
        threads: Int = (Runtime.getRuntime().availableProcessors().coerceIn(2, 3)),
        gpuLayers: Int = if (gpuOffloadEnabled) 16 else 0,
        onProgress: ((String) -> Unit)? = null
    ): Pair<Boolean, String> {
        val file = resolveModelPath(modelSpec)
            ?: return false to "GGUF model not found on disk: $modelSpec"
        if (!isBinaryAvailable()) {
            return false to "Local GGUF engine binary (libllama_server.so) is not bundled in this build."
        }
        val targetPath = try { file.canonicalPath } catch (_: Exception) { file.absolutePath }

        synchronized(lock) {
            if (isRunning() && loadedModelPath == targetPath && checkHealth()) {
                return true to targetPath
            }
            val attempts = if (gpuLayers > 0) listOf(gpuLayers, 0) else listOf(0)
            for (ngl in attempts) {
                stopLocked()
                lastError = null
                val modeLabel = if (ngl > 0) "Vulkan GPU ($ngl layers)" else "CPU (KleidiAI)"
                onProgress?.invoke("Loading ${file.name} on $modeLabel…")
                NodeLog.add("[gguf] Starting llama-server for ${file.name} (ctx=$ctxSize, threads=$threads, ngl=$ngl)")

                try {
                    val tGen = threads.coerceIn(1, 4).toString()
                    val tBatch = (threads + 1).coerceIn(2, 4).toString()
                    val cmd = mutableListOf(
                        binaryFile.absolutePath,
                        "--model", targetPath,
                        "--host", "127.0.0.1",
                        "--port", port.toString(),
                        "--ctx-size", ctxSize.coerceIn(1024, 8192).toString(),
                        "--threads", tGen,
                        "--threads-batch", tBatch,
                        "--batch-size", "256",
                        "--ubatch-size", "128",
                        "--n-gpu-layers", ngl.toString(),
                        "--prio", "-1",
                        "--no-warmup",
                        "--parallel", "1",
                        "--jinja"
                    )
                    if (ngl == 0) {
                        cmd.add("--device")
                        cmd.add("none")
                    }
                    val pb = ProcessBuilder(cmd)
                    pb.directory(workspaceDir)
                    pb.redirectErrorStream(true)
                    val env = pb.environment()
                    val nativeDir = context.applicationInfo.nativeLibraryDir
                    env["LD_LIBRARY_PATH"] = listOfNotNull(nativeDir, env["LD_LIBRARY_PATH"]).joinToString(":")
                    if (ngl == 0) {
                        env["GGML_VK_VISIBLE_DEVICES"] = ""
                    } else {
                        // Prevent Adreno 650/660 Vulkan driver SIGSEGV on cooperative matrix extensions
                        env["GGML_VK_DISABLE_COOPMAT"] = "1"
                        env["GGML_VK_DISABLE_COOPMAT2"] = "1"
                    }
                    val proc = pb.start()
                    serverProcess = proc
                    loadedModelPath = targetPath
                    loadedModelName = file.name
                    loadedBackend = modeLabel

                    logExecutor.execute {
                        try {
                            proc.inputStream.bufferedReader(Charsets.UTF_8).forEachLine { line ->
                                if (line.isNotBlank()) {
                                    NodeLog.add("[gguf] ${line.take(220)}")
                                }
                            }
                        } catch (_: Exception) {}
                    }

                    val deadline = System.currentTimeMillis() + 90_000L
                    var exitedEarly = false
                    while (System.currentTimeMillis() < deadline) {
                        if (!proc.isAlive) {
                            val code = try { proc.exitValue() } catch (_: Exception) { -1 }
                            lastError = "llama-server ($modeLabel) exited early (code $code)."
                            NodeLog.add("[gguf] $lastError")
                            exitedEarly = true
                            break
                        }
                        if (checkHealth()) {
                            NodeLog.add("[gguf] Model ready on $modeLabel: ${file.name}")
                            return true to targetPath
                        }
                        Thread.sleep(450)
                    }
                    if (exitedEarly && ngl > 0) {
                        NodeLog.add("[gguf] Falling back from Vulkan GPU to CPU (KleidiAI)…")
                        continue
                    }
                    if (!exitedEarly) {
                        lastError = "Timed out waiting for llama-server to load ${file.name}."
                    }
                    stopLocked()
                    return false to (lastError ?: "Failed to load model")
                } catch (e: Exception) {
                    lastError = "Failed to launch llama-server: ${e.message}"
                    stopLocked()
                    if (ngl > 0) continue
                    return false to (lastError ?: "Launch error")
                }
            }
            return false to (lastError ?: "Failed to load model")
        }
    }

    private fun checkHealth(): Boolean {
        return try {
            val conn = (URL("$baseUrl/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 1000
                readTimeout = 1000
            }
            val code = conn.responseCode
            conn.disconnect()
            code == 200
        } catch (_: Exception) {
            false
        }
    }

    fun unload() {
        synchronized(lock) {
            stopLocked()
        }
    }

    private fun stopLocked() {
        val p = serverProcess
        serverProcess = null
        loadedModelPath = null
        loadedModelName = null
        if (p != null) {
            try {
                p.destroy()
                if (!p.waitFor(2, java.util.concurrent.TimeUnit.SECONDS)) {
                    p.destroyForcibly()
                }
            } catch (_: Exception) {}
        }
    }
}

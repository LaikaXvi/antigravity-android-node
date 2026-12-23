package com.laikaxvi.atmosphere

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Environment
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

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
    private val rpcLock = Any()
    private val logExecutor = Executors.newCachedThreadPool()
    private var serverProcess: Process? = null
    private var rpcWorkerProcess: Process? = null
    @Volatile var loadedModelPath: String? = null
        private set
    @Volatile var loadedModelName: String? = null
        private set
    @Volatile var lastError: String? = null
        private set
    @Volatile var lastRpcError: String? = null
        private set

    @Volatile var ablApiKey: String = ""
        private set
    @Volatile var ablBaseUrl: String = "https://api.abliteration.ai/v1"
        private set
    @Volatile var ablModels: List<String> = emptyList()
        private set

    val port: Int = 8767
    val rpcPort: Int = 50052
    val baseUrl: String get() = "http://127.0.0.1:$port"
    val udsSocketPath: String get() = File(context.filesDir, "atmosphere_engine.sock").absolutePath
    @Volatile var udsActive: Boolean = false
        private set

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libllama_server.so")
    val agyEngineFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libatmosphere_engine.so")
    val rpcBinaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "librpc_server.so")
    private val rpcPeersFile: File
        get() = File(workspaceDir, ".agents/rpc_peers.txt")
    private val lastGgufFile: File
        get() = File(workspaceDir, ".agents/last_gguf.txt")
    private val ablConfigFile: File
        get() = File(context.noBackupFilesDir ?: context.filesDir, "abl_config.json")
    private val legacyWorkspaceAblConfigFile: File
        get() = File(workspaceDir, ".agents/abl_config.json")
    private val prewarmAttempted = AtomicBoolean(false)

    var moeTopKCap: Int
        get() = context.getSharedPreferences("atmosphere_node_prefs", Context.MODE_PRIVATE)
            .getInt("moe_top_k_cap", 0).coerceIn(0, 32)
        set(value) {
            context.getSharedPreferences("atmosphere_node_prefs", Context.MODE_PRIVATE)
                .edit().putInt("moe_top_k_cap", value.coerceIn(0, 32)).apply()
        }

    init {
        loadAblConfig()
    }

    fun isAblConfigured(): Boolean = ablApiKey.isNotBlank()

    private fun loadAblConfig() {
        try {
            val source = when {
                ablConfigFile.exists() -> ablConfigFile
                legacyWorkspaceAblConfigFile.exists() -> legacyWorkspaceAblConfigFile
                else -> return
            }
            val obj = JSONObject(source.readText(Charsets.UTF_8))
            val k = obj.optString("apiKey", "").trim()
            val b = obj.optString("baseUrl", "https://api.abliteration.ai/v1").trim().trimEnd('/')
            val arr = obj.optJSONArray("models")
            val list = mutableListOf<String>()
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    arr.optString(i).trim().takeIf { it.isNotBlank() }?.let { list.add(it) }
                }
            }
            if (k.isNotBlank()) {
                ablApiKey = k
                ablBaseUrl = if (b.startsWith("http://", true) || b.startsWith("https://", true)) b else "https://api.abliteration.ai/v1"
                ablModels = if (list.isNotEmpty()) list else listOf("abliterated-model")
                // Migrate legacy workspace key out of agent-accessible .agents/ into private noBackupFilesDir
                if (source == legacyWorkspaceAblConfigFile) {
                    writePrivateAblConfig(obj)
                    try { legacyWorkspaceAblConfigFile.delete() } catch (_: Exception) {}
                }
            }
        } catch (_: Exception) {}
    }

    private fun writePrivateAblConfig(payload: JSONObject) {
        ablConfigFile.parentFile?.mkdirs()
        ablConfigFile.writeText(payload.toString(), Charsets.UTF_8)
        try {
            android.system.Os.chmod(ablConfigFile.absolutePath, 384) // 0600 owner rw only
        } catch (_: Throwable) {}
    }

    fun configureAbl(rawKey: String, rawBaseUrl: String = "", disconnect: Boolean = false): Pair<Boolean, String> {
        val cleanBase = rawBaseUrl.trim().trimEnd('/').ifBlank { ablBaseUrl.ifBlank { "https://api.abliteration.ai/v1" } }
        if (disconnect) {
            ablApiKey = ""
            ablBaseUrl = "https://api.abliteration.ai/v1"
            ablModels = emptyList()
            try { if (ablConfigFile.exists()) ablConfigFile.delete() } catch (_: Exception) {}
            try { if (legacyWorkspaceAblConfigFile.exists()) legacyWorkspaceAblConfigFile.delete() } catch (_: Exception) {}
            return true to "Abliteration.ai API disconnected"
        }
        val cleanKey = rawKey.trim().ifBlank { ablApiKey.trim() }
        if (cleanKey.isBlank()) {
            return false to "Enter an Abliteration.ai API key first."
        }
        if (!cleanBase.startsWith("http://", true) && !cleanBase.startsWith("https://", true)) {
            return false to "Base URL must start with https:// or http://"
        }
        return try {
            val conn = (URL("$cleanBase/models").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 8000
                readTimeout = 8000
                setRequestProperty("Authorization", "Bearer $cleanKey")
                setRequestProperty("Accept", "application/json")
            }
            val code = conn.responseCode
            val body = if (code in 200..299) {
                conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            } else {
                conn.errorStream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            }
            conn.disconnect()
            if (code == 401 || code == 403) {
                return false to "Invalid Abliteration.ai API key (HTTP $code)"
            }
            if (code !in 200..299) {
                return false to "Abliteration.ai /models failed (HTTP $code): ${body.take(120)}"
            }
            val parsed = try { JSONObject(body) } catch (_: Exception) { JSONObject() }
            val dataArr = parsed.optJSONArray("data")
            val models = mutableListOf<String>()
            if (dataArr != null) {
                for (i in 0 until dataArr.length()) {
                    val id = dataArr.optJSONObject(i)?.optString("id", "")?.trim().orEmpty()
                    if (id.isNotBlank()) models.add(id)
                }
            }
            if (models.isEmpty()) models.add("abliterated-model")
            ablApiKey = cleanKey
            ablBaseUrl = cleanBase
            ablModels = models
            val mArr = JSONArray()
            for (m in models) mArr.put(m)
            writePrivateAblConfig(
                JSONObject()
                    .put("apiKey", cleanKey)
                    .put("baseUrl", cleanBase)
                    .put("models", mArr)
            )
            try { if (legacyWorkspaceAblConfigFile.exists()) legacyWorkspaceAblConfigFile.delete() } catch (_: Exception) {}
            NodeLog.add("[abl] Connected to $cleanBase (${models.size} model(s): ${models.joinToString(", ")})")
            true to "Connected (${models.size} model(s): ${models.first()})"
        } catch (e: Exception) {
            false to "Could not reach $cleanBase: ${e.message}"
        }
    }

    private fun recordLastLoadedModel(path: String) {
        try {
            lastGgufFile.parentFile?.mkdirs()
            lastGgufFile.writeText(path, Charsets.UTF_8)
        } catch (_: Exception) {}
    }

    /**
     * Disabled: local models must never auto-load on app startup.
     * Models are loaded on demand when explicitly selected/loaded or when sending a local chat turn.
     */
    fun triggerBackgroundPrewarm() {
        // Intentionally no-op: no local model should automatically load on startup.
    }

    // Engine backend selector: "atmosphere-engine" (custom zero-copy C++20) or "llama.cpp"
    @Volatile var engineBackend: String = "atmosphere-engine"

    fun isAgyEngineAvailable(): Boolean = agyEngineFile.exists() && agyEngineFile.canExecute()
    fun isRpcAvailable(): Boolean = rpcBinaryFile.exists() && rpcBinaryFile.canExecute()

    fun isRpcWorkerRunning(): Boolean {
        val p = rpcWorkerProcess ?: return false
        return try { p.isAlive } catch (_: Exception) { false }
    }

    fun getRpcWorkerAddr(): String {
        val lan = try {
            NodeForegroundService.lanEndpoint()
                .removePrefix("http://")
                .removePrefix("https://")
                .substringBefore("/")
                .substringBefore(":")
        } catch (_: Exception) { "" }
        val ip = lan.ifBlank { "127.0.0.1" }
        return "$ip:$rpcPort"
    }

    fun getRpcPeers(): String {
        return try {
            if (rpcPeersFile.exists()) rpcPeersFile.readText(Charsets.UTF_8).trim() else ""
        } catch (_: Exception) { "" }
    }

    fun setRpcPeers(raw: String): String {
        val cleaned = raw.split(',', '\n', ' ')
            .map { it.trim() }
            .filter { it.isNotBlank() && it.contains(':') }
            .distinct()
            .joinToString(",")
        try {
            if (cleaned.isBlank()) {
                if (rpcPeersFile.exists()) rpcPeersFile.delete()
            } else {
                rpcPeersFile.parentFile?.mkdirs()
                rpcPeersFile.writeText(cleaned, Charsets.UTF_8)
            }
        } catch (_: Exception) {}
        return cleaned
    }

    fun startRpcWorker(): Pair<Boolean, String> {
        if (!isRpcAvailable()) {
            val msg = "librpc_server.so not found in ${context.applicationInfo.nativeLibraryDir}"
            lastRpcError = msg
            return false to msg
        }
        synchronized(rpcLock) {
            if (isRpcWorkerRunning()) {
                lastRpcError = null
                return true to "Worker ACTIVE at ${getRpcWorkerAddr()}"
            }
            stopRpcWorkerLocked()
            lastRpcError = null
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val mi = ActivityManager.MemoryInfo()
            if (am != null) am.getMemoryInfo(mi)
            // Expose a conservative GPU/RAM budget on the worker phone (max 1.8 GB so 6 GB phones never trip lmkd)
            val safeMb = if (mi.availMem > 0L) {
                ((mi.availMem - 1_600_000_000L) / (1024L * 1024L)).coerceIn(1024L, 1800L)
            } else 1400L

            val rpcCacheDir = File(workspaceDir, ".cache/rpc").apply { mkdirs() }
            // Enable -c (local UFS flash tensor cache) so reloads take ~3-5s instead of re-transferring over Wi-Fi
            val attempts = listOf(
                listOf(rpcBinaryFile.absolutePath, "-H", "0.0.0.0", "-p", rpcPort.toString(), "-m", safeMb.toString(), "-c"),
                listOf(rpcBinaryFile.absolutePath, "-H", "0.0.0.0", "-p", rpcPort.toString(), "-m", safeMb.toString()),
                listOf(rpcBinaryFile.absolutePath, "-H", "0.0.0.0", "-p", rpcPort.toString(), "-c"),
                listOf(rpcBinaryFile.absolutePath, "-H", "0.0.0.0", "-p", rpcPort.toString())
            )
            var lastDiag = ""
            for (cmd in attempts) {
                try {
                    val pb = ProcessBuilder(cmd)
                    pb.directory(workspaceDir)
                    pb.redirectErrorStream(true)
                    val env = pb.environment()
                    val nativeDir = context.applicationInfo.nativeLibraryDir
                    env["LD_LIBRARY_PATH"] = listOfNotNull(
                        nativeDir, "/vendor/lib64", "/system/vendor/lib64", env["LD_LIBRARY_PATH"]
                    ).joinToString(":")
                    env["GGML_BACKEND_PATH"] = nativeDir
                    env["GGML_OPENCL_ADRENO_E17_QUIRKS"] = "1"
                    env["HOME"] = workspaceDir.absolutePath
                    env["LLAMA_CACHE"] = rpcCacheDir.absolutePath
                    val proc = pb.start()
                    rpcWorkerProcess = proc
                    val outBuf = StringBuffer()
                    logExecutor.execute {
                        try {
                            proc.inputStream.bufferedReader(Charsets.UTF_8).forEachLine { line ->
                                if (line.isNotBlank()) {
                                    if (outBuf.length < 400) outBuf.append(line.take(140)).append(" | ")
                                    NodeLog.add("[rpc] ${line.take(220)}")
                                }
                            }
                        } catch (_: Exception) {}
                    }
                    Thread.sleep(700)
                    if (proc.isAlive) {
                        val addr = getRpcWorkerAddr()
                        lastRpcError = null
                        NodeLog.add("[rpc] GPU Cluster Worker ready at $addr (budget=${safeMb} MB)")
                        return true to "Worker ACTIVE: $addr (${safeMb} MB)"
                    }
                    val code = try { proc.exitValue() } catch (_: Exception) { -1 }
                    rpcWorkerProcess = null
                    lastDiag = "RPC worker exited (code $code): ${outBuf.toString().trim().take(200)}"
                    NodeLog.add("[rpc] $lastDiag")
                } catch (e: Exception) {
                    rpcWorkerProcess = null
                    lastDiag = "Failed to launch RPC worker: ${e.message}"
                }
            }
            lastRpcError = lastDiag.ifBlank { "RPC worker failed to start." }
            return false to lastRpcError!!
        }
    }

    fun stopRpcWorker() {
        synchronized(rpcLock) {
            stopRpcWorkerLocked()
        }
    }

    private fun stopRpcWorkerLocked() {
        val p = rpcWorkerProcess
        rpcWorkerProcess = null
        if (p != null) {
            try {
                p.destroy()
                if (!p.waitFor(2, java.util.concurrent.TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
    }

    val internalModelsDir: File = File(workspaceDir, "models").apply { mkdirs() }

    /**
     * True only when raw-path access to shared storage is actually usable.
     * On targetSdk >= 30 (scoped storage) READ/WRITE_EXTERNAL_STORAGE are no-ops
     * for Download/Models/etc.; the File API works iff the user has granted
     * MANAGE_EXTERNAL_STORAGE ("All files access") in system Settings.
     * Returns false on pre-R devices without the legacy read permission.
     * Note: this does NOT cover SAF grants — a content:// Uri grant does not
     * make the underlying /storage/... path openable by the native engine,
     * which mmap()s a real path. SAF-picked files must be copied into
     * [internalModelsDir] (see MainActivity.importGgufModels) to be loadable.
     */
    fun hasExternalStorageAccess(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Environment.isExternalStorageManager()
        } else {
            context.checkSelfPermission(android.Manifest.permission.READ_EXTERNAL_STORAGE) ==
                PackageManager.PERMISSION_GRANTED
        }
    }

    fun searchDirectories(): List<File> {
        val dirs = mutableListOf(internalModelsDir)
        try {
            val ext = Environment.getExternalStorageDirectory()
            dirs.add(File(ext, "Download"))
            dirs.add(File(ext, "Models"))
            dirs.add(File(ext, "Atmosphere/models"))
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
            if (!dir.canRead()) {
                // Scoped storage: exists but FUSE/MediaProvider denies the raw path
                // (no All Files Access). Say so instead of silently reporting "0 found".
                if (dir != internalModelsDir) {
                    NodeLog.add("[gguf] Cannot read ${dir.absolutePath} " +
                        "(hasExternalStorageAccess=${hasExternalStorageAccess()}); " +
                        "grant All Files Access or import the .gguf via SAF into workspace/models/")
                }
                continue
            }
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

    @Volatile var gpuOffloadEnabled: Boolean = true
    @Volatile var perfProfile: String = "auto" // auto | eco | balanced | turbo
    @Volatile var loadedBackend: String = "CPU (KleidiAI)"
        private set

    fun hasAdrenoOpenCL(): Boolean {
        return File("/vendor/lib64/libOpenCL.so").exists() ||
            File("/system/vendor/lib64/libOpenCL.so").exists()
    }
    @Volatile var lastCoreMask: String = ""
        private set
    @Volatile var lastEffectiveProfile: String = "balanced"
        private set
    @Volatile var lastGpuBudgetMb: Int = 0
        private set
    @Volatile var lastBenchmarkText: String = ""
        private set

    data class PerfTuning(
        val effectiveProfile: String,
        val threadsGen: Int,
        val threadsBatch: Int,
        val pollLevel: Int,
        val batchSize: Int,
        val ubatchSize: Int,
        val ctxSize: Int,
        val prio: Int
    )

    /**
     * Reads /sys/devices/system/cpu/cpuN/cpufreq/cpuinfo_max_freq to find the fastest
     * performance/prime cores on big.LITTLE Android SoCs (Snapdragon 865/888, Tensor, Dimensity)
     * and returns a hex bitmask pinning llama-server to the top [count] cores while leaving
     * efficiency cores (and 1 fast core when possible) free for Android UI.
     */
    private fun computePerfCoreMask(count: Int, reservePrimeForUi: Boolean = false): String? {
        return try {
            val totalCores = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)
            val freqs = (0 until totalCores).map { idx ->
                val f = File("/sys/devices/system/cpu/cpu$idx/cpufreq/cpuinfo_max_freq")
                val khz = if (f.exists()) f.readText().trim().toLongOrNull() ?: 0L else 0L
                idx to khz
            }
            if (freqs.all { it.second == 0L }) return null
            val minKhz = freqs.minOf { it.second }
            val maxKhz = freqs.maxOf { it.second }
            // Never pin background inference onto LITTLE cores when big/prime cores exist:
            // keep LITTLE cores free for Android FUSE MediaProvider & kswapd0, and reserve the Prime core for UI.
            val perfOnly = if (maxKhz > minKhz) {
                freqs.filter { it.second > minKhz }.sortedByDescending { it.second }
            } else {
                freqs.sortedByDescending { it.second }
            }
            val pool = if (reservePrimeForUi && perfOnly.size >= 4) perfOnly.drop(1) else perfOnly
            val chosen = pool.take(count.coerceIn(1, pool.size))
            var mask = 0L
            for ((idx, _) in chosen) {
                mask = mask or (1L shl idx)
            }
            if (mask == 0L) null else "0x" + mask.toString(16)
        } catch (_: Exception) {
            null
        }
    }

    fun resolveTuning(tempC: Double? = null, batteryPct: Int? = null, charging: Boolean = false): PerfTuning {
        val eff = when (perfProfile.lowercase()) {
            "turbo" -> "turbo"
            "eco" -> "eco"
            "balanced" -> "balanced"
            else -> {
                // tempC is BATTERY temperature: 41C is normal-warm under sustained
                // load, so the old >=41C eco trigger locked AUTO into 2-thread eco
                // after the first long turn (slower -> hotter -> still eco).
                // Eco is now a genuinely-hot/low-battery state only.
                val hot = (tempC ?: 34.0) >= 45.0
                val warm = (tempC ?: 34.0) >= 42.0
                val lowBat = !charging && (batteryPct ?: 80) <= 15
                when {
                    hot || lowBat -> "eco"
                    warm -> "balanced"
                    else -> "turbo"
                }
            }
        }
        return when (eff) {
            // Keep poll=0 so BridgeHttpServer & cloudflared stay responsive; boost prio=2 for turbo/balanced decode
            // Turbo uses ALL cores: decode GEMV is memory-bandwidth bound, and
            // big-core-only pinning (the old hard cap of 4 threads) left the
            // LITTLE cluster's streaming bandwidth unused. Balanced keeps the
            // perf-core set; eco stays minimal.
            "turbo" -> PerfTuning("turbo", threadsGen = allCores(), threadsBatch = allCores(), pollLevel = 0, batchSize = 512, ubatchSize = 512, ctxSize = 2048, prio = 2)
            "eco" -> PerfTuning("eco", threadsGen = 3, threadsBatch = 4, pollLevel = 0, batchSize = 256, ubatchSize = 256, ctxSize = 1536, prio = -1)
            else -> PerfTuning("balanced", threadsGen = 4, threadsBatch = 4, pollLevel = 0, batchSize = 512, ubatchSize = 256, ctxSize = 2048, prio = 2)
        }
    }

    private fun allCores(): Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(2)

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
        val ablArr = JSONArray()
        for (m in ablModels) ablArr.put(m)
        return JSONObject().apply {
            put("ok", true)
            put("binaryAvailable", isBinaryAvailable() || isAgyEngineAvailable())
            put("agyEngineAvailable", isAgyEngineAvailable())
            put("engineBackend", engineBackend)
            put("ablConfigured", isAblConfigured())
            put("ablBaseUrl", ablBaseUrl)
            put("ablModels", ablArr)
            put("ablKeyHint", if (ablApiKey.length >= 4) "••••${ablApiKey.takeLast(4)}" else "")
            put("running", isRunning())
            put("loadedModelPath", loadedModelPath ?: JSONObject.NULL)
            put("loadedModelName", loadedModelName ?: JSONObject.NULL)
            put("loadedBackend", loadedBackend)
            put("perfProfile", perfProfile)
            put("effectiveProfile", lastEffectiveProfile)
            put("coreMask", lastCoreMask)
            put("gpuBudgetMb", lastGpuBudgetMb)
            put("lastBenchmark", lastBenchmarkText)
            put("gpuOffloadEnabled", gpuOffloadEnabled)
            put("rpcAvailable", isRpcAvailable())
            put("rpcWorkerRunning", isRpcWorkerRunning())
            put("rpcWorkerAddr", getRpcWorkerAddr())
            put("rpcPeers", getRpcPeers())
            put("lastRpcError", lastRpcError ?: JSONObject.NULL)
            put("lastError", lastError ?: JSONObject.NULL)
            put("models", models)
            put("searchDirs", dirs)
        }
    }

    /**
     * Reads live Android RAM and computes a safe OpenCL GPU layer offload plan.
     * On unified-RAM Android phones, OpenCL allocates pinned, unswappable DMA-BUF memory;
     * blindly requesting ngl=99 for a 4.8 GB 8B model on an 8 GB phone trips Android lmkd
     * and kills the entire app before llama-server can fall back. Hybrid offload keeps pinned
     * GPU buffers within budget while leaving remaining layers in reclaimable CPU mmap cache.
     */
    private fun computeGpuLayerPlan(modelBytes: Long, requestedNgl: Int): Pair<List<Int>, String> {
        if (requestedNgl <= 0) return listOf(0) to "cpu-only"
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        if (am != null) am.getMemoryInfo(mi)
        val availBytes = mi.availMem
        val totalBytes = mi.totalMem
        if (availBytes <= 0L || totalBytes <= 0L) {
            return if (modelBytes > 3_500_000_000L) listOf(14, 0) to "hybrid-default"
            else listOf(requestedNgl, 0) to "full-default"
        }

        // Reserve 1.8 GB headroom for Android + WebView + KV cache + OpenCL scratchpad on large models,
        // and cap pinned OpenCL DMA-BUF to 26% of total RAM for >3.2 GB solo models (38% for smaller models).
        val isLargeSolo = modelBytes > 3_200_000_000L
        val reserveBytes = if (isLargeSolo) 1_800_000_000L else 1_500_000_000L
        val maxPinnedByTotal = (totalBytes * if (isLargeSolo) 0.26 else 0.38).toLong()
        val safeGpuBytes = minOf((availBytes - reserveBytes).coerceAtLeast(0L), maxPinnedByTotal)
        val availGb = String.format("%.2f", availBytes / 1_073_741_824.0)
        val totalGb = String.format("%.1f", totalBytes / 1_073_741_824.0)
        val budgetGb = String.format("%.2f", safeGpuBytes / 1_073_741_824.0)

        if (modelBytes <= safeGpuBytes) {
            return listOf(requestedNgl, 0) to "full (avail=${availGb}G/${totalGb}G, gpuBudget=${budgetGb}G)"
        }
        if (safeGpuBytes >= 900_000_000L) {
            // Estimate layer count (7B-9B ≈ 36 layers, 3B-4B ≈ 28 layers) and offload only what fits safely
            val estLayers = if (modelBytes >= 3_800_000_000L) 36 else 28
            val hybridNgl = ((safeGpuBytes.toDouble() / modelBytes.toDouble()) * estLayers)
                .toInt()
                .coerceIn(6, if (isLargeSolo) 12 else estLayers - 6)
            return listOf(hybridNgl, 0) to "hybrid ${hybridNgl}L (avail=${availGb}G/${totalGb}G, gpuBudget=${budgetGb}G)"
        }
        return listOf(0) to "cpu-mmap (avail=${availGb}G/${totalGb}G, gpuBudget=${budgetGb}G)"
    }

    fun ensureModelLoaded(
        modelSpec: String,
        ctxSize: Int? = null,
        threads: Int? = null,
        gpuLayers: Int = if (gpuOffloadEnabled && hasAdrenoOpenCL()) 99 else 0,
        tempC: Double? = null,
        batteryPct: Int? = null,
        charging: Boolean = false,
        onProgress: ((String) -> Unit)? = null
    ): Pair<Boolean, String> {
        val file = resolveModelPath(modelSpec)
            ?: return false to "GGUF model not found on disk: $modelSpec"
        if (!isBinaryAvailable() && !isAgyEngineAvailable()) {
            return false to "No local GGUF engine binary found in this build."
        }
        val targetPath = try { file.canonicalPath } catch (_: Exception) { file.absolutePath }
        val tuning = resolveTuning(tempC, batteryPct, charging)
        val rpcPeers = getRpcPeers()
        val hasRpcCluster = rpcPeers.isNotBlank()
        val useAgyEngine = engineBackend == "atmosphere-engine" && isAgyEngineAvailable() && !hasRpcCluster
        val isLargeModel = file.length() > 3_200_000_000L
        val isLargeSolo = isLargeModel && !hasRpcCluster
        // Large models previously got ctx=1024, which (with the engine's old
        // token-splice compaction) cut the ~2k-token system prompt in half.
        // KV cache grows lazily to tokens actually used, so 2048 costs RAM
        // only when the conversation really gets that long. Eco keeps 1024.
        val effCtx = (ctxSize ?: if (isLargeModel && tuning.effectiveProfile != "eco") 2048 else if (isLargeModel) 1024 else tuning.ctxSize).coerceIn(1024, 8192)
        val effBatch = if (isLargeModel) 128 else tuning.batchSize
        val effUbatch = if (isLargeModel) 128 else tuning.ubatchSize
        val totalCores = allCores()
        val effGenThreads = (threads ?: tuning.threadsGen).coerceIn(1, totalCores)
        val effBatchThreads = tuning.threadsBatch.coerceIn(effGenThreads, totalCores)
        // Turbo: no perf-core mask (engine pins 1:1 to all cores itself).
        // Balanced/eco keep the perf-only mask to leave LITTLE cores for UI.
        val coreMask = if (tuning.effectiveProfile == "turbo") null else computePerfCoreMask(effBatchThreads)

        synchronized(lock) {
            // Never reload an already-loaded model just because Auto temp fluctuated by 1 degree
            if (isRunning() && loadedModelPath == targetPath && checkHealth()) {
                return true to targetPath
            }
            if (useAgyEngine) {
                stopLocked()
                lastError = null
                val amAgy = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                val memAgy = ActivityManager.MemoryInfo()
                amAgy?.getMemoryInfo(memAgy)
                val isLargeMoeAgy = file.length() >= 15L * 1024L * 1024L * 1024L ||
                    file.name.contains("A3B", ignoreCase = true) ||
                    file.name.contains("MoE", ignoreCase = true) ||
                    file.name.contains("Qwen4", ignoreCase = true)
                val (agyNgl, planNote) = if (isLargeMoeAgy) {
                    0 to "zero-copy-moe-neon (avail=${memAgy.availMem / (1024 * 1024)}MB)"
                } else if (gpuLayers > 0 && hasAdrenoOpenCL() && memAgy.availMem >= 1_900_000_000L) {
                    34 to "coexec-wq+wup (avail=${memAgy.availMem / (1024 * 1024)}MB)"
                } else {
                    val (gpuPlan, pNote) = computeGpuLayerPlan(file.length(), gpuLayers)
                    (gpuPlan.firstOrNull() ?: 0) to pNote
                }
                // Threads follow the resolved profile (turbo = all cores,
                // balanced = 4 perf, eco = 2). Was hard-coded 4 for every
                // profile, silently capping turbo well below the ceiling.
                val agyThreads = effGenThreads
                // Turbo GPU budget: half of RAM above a 1.5 GB system floor,
                // capped at 2.5 GB. The engine's old fixed 900 MB cap left
                // most wq/w_up pairs unuploaded on 12 GB devices. Balanced
                // keeps the engine default (no arg).
                val agyGpuBudgetMb = if (tuning.effectiveProfile == "turbo" && agyNgl > 0) {
                    val availMb = (memAgy.availMem / (1024L * 1024L)).toInt()
                    (((availMb - 1500).coerceAtLeast(0)) / 2).coerceIn(0, 2500)
                } else 0
                lastGpuBudgetMb = agyGpuBudgetMb
                val agyMask = if (tuning.effectiveProfile == "turbo") null
                    else computePerfCoreMask(agyThreads, reservePrimeForUi = (tuning.effectiveProfile == "eco")) ?: coreMask
                val modeLabel = if (agyNgl > 0) {
                    "atmosphere-engine v0.3 (Hybrid Adreno ${agyNgl}L + NEON)"
                } else {
                    "atmosphere-engine v0.3 (Zero-Copy NEON · ${tuning.effectiveProfile})"
                }
                onProgress?.invoke("Loading ${file.name} on $modeLabel…")
                NodeLog.add("[atmosphere-engine] Starting libatmosphere_engine.so for ${file.name} (ctx=$effCtx, t=$agyThreads, ngl=$agyNgl, plan=$planNote, mask=${agyMask ?: "auto"})")
                val kvDir = File(workspaceDir, ".agents/kv").apply { mkdirs() }
                try {
                    val cmd = mutableListOf(
                        agyEngineFile.absolutePath,
                        "--model", targetPath,
                        "--host", "127.0.0.1",
                        "--port", port.toString(),
                        "--uds", udsSocketPath,
                        "--ctx-size", effCtx.toString(),
                        "--threads", agyThreads.toString(),
                        "--gpu-layers", agyNgl.toString(),
                        "--kv-dir", kvDir.absolutePath
                    )
                    if (agyGpuBudgetMb > 0) {
                        cmd.add("--gpu-budget-mb")
                        cmd.add(agyGpuBudgetMb.toString())
                    }
                    if (agyMask != null) {
                        cmd.add("--cpu-mask")
                        cmd.add(agyMask)
                    }
                    if (tuning.prio > 0) {
                        cmd.add("--prio")
                        cmd.add(tuning.prio.toString())
                    }
                    val topKCap = moeTopKCap
                    if (topKCap > 0) {
                        cmd.add("--moe-top-k")
                        cmd.add(topKCap.toString())
                    }
                    val pb = ProcessBuilder(cmd)
                    pb.directory(workspaceDir)
                    pb.redirectErrorStream(true)
                    val env = pb.environment()
                    val nativeDir = context.applicationInfo.nativeLibraryDir
                    env["LD_LIBRARY_PATH"] = listOfNotNull(
                        nativeDir, "/vendor/lib64", "/system/vendor/lib64", env["LD_LIBRARY_PATH"]
                    ).joinToString(":")
                    val proc = pb.start()
                    serverProcess = proc
                    loadedModelPath = targetPath
                    loadedModelName = file.name
                    loadedBackend = modeLabel
                    lastEffectiveProfile = tuning.effectiveProfile
                    lastCoreMask = coreMask ?: "auto"
                    val progressRef = AtomicReference(onProgress)
                    val lastProgressAt = AtomicReference(System.currentTimeMillis())
                    logExecutor.execute {
                        try {
                            proc.inputStream.bufferedReader(Charsets.UTF_8).forEachLine { line ->
                                if (line.isNotBlank()) {
                                    NodeLog.add("[atmosphere-engine] ${line.take(220)}")
                                    val cb = progressRef.get()
                                    if (cb != null) {
                                        val msg = when {
                                            line.contains("loading ") -> "Mapping ${formatSize(file.length())} GGUF weights (${file.name})…"
                                            line.contains("Backend benchmark") -> "Benchmarking GPU vs NEON CPU kernels…"
                                            line.contains("Normal readahead mmap") -> "Initializing KV cache & scratchpads…"
                                            line.contains("Ready!") -> "Model ready · binding local engine port $port…"
                                            else -> null
                                        }
                                        if (msg != null) {
                                            lastProgressAt.set(System.currentTimeMillis())
                                            cb.invoke(msg)
                                        }
                                    }
                                }
                            }
                        } catch (_: Exception) {}
                    }
                    try {
                        val loadStartMs = System.currentTimeMillis()
                        // Scale the wait with model size: the engine now runs
                        // its GPU parity benchmark (min-of-3 timings + pass-B
                        // uploads) during load, and a 4-8B model on a warm or
                        // eco-throttled phone can legitimately need well over
                        // the old flat 60s — which made the harness kill a
                        // healthy engine and fall back to llama.cpp. Mirrors
                        // the 90-300s budgets of the llama.cpp path below.
                        val loadTimeoutMs = when {
                            file.length() > 3_200_000_000L -> 180_000L
                            file.length() > 1_500_000_000L -> 120_000L
                            else -> 90_000L
                        }
                        val deadline = loadStartMs + loadTimeoutMs
                        while (System.currentTimeMillis() < deadline) {
                            if (!proc.isAlive) {
                                val code = try { proc.exitValue() } catch (_: Exception) { -1 }
                                lastError = "atmosphere-engine exited early (code $code); falling back to llama.cpp…"
                                NodeLog.add("[atmosphere-engine] $lastError")
                                stopLocked()
                                break
                            }
                            if (checkHealth()) {
                                udsActive = File(udsSocketPath).exists()
                                NodeLog.add("[atmosphere-engine] Model ready (zero-copy mmap, uds=$udsActive): ${file.name}")
                                recordLastLoadedModel(targetPath)
                                return true to targetPath
                            }
                            val now = System.currentTimeMillis()
                            if (now - lastProgressAt.get() > 1500L) {
                                lastProgressAt.set(now)
                                val elapsedSec = ((now - loadStartMs) / 1000L).coerceAtLeast(1L)
                                progressRef.get()?.invoke("Starting engine for ${file.name} (${elapsedSec}s)…")
                            }
                            Thread.sleep(250)
                        }
                        if (proc.isAlive) {
                            lastError = "atmosphere-engine timed out after ${loadTimeoutMs / 1000}s waiting for health; falling back to llama.cpp…"
                            NodeLog.add("[atmosphere-engine] $lastError")
                        }
                    } finally {
                        progressRef.set(null)
                    }
                } catch (e: Exception) {
                    NodeLog.add("[atmosphere-engine] Launch error: ${e.message}; falling back to llama.cpp")
                    stopLocked()
                }
            }
            val (attempts, planNote) = if (hasRpcCluster) {
                // On 8 GB + 6 GB phones, 24 layers across both Adreno GPUs (~1.8G + ~1.3G) + 12 clean mmap layers
                // stays safely below both phones' lmkd limits while keeping GPU acceleration high
                val clusterNgl = if (isLargeModel) 24 else 99
                listOf(clusterNgl, 0) to "rpc-cluster ${clusterNgl}L ($rpcPeers)"
            } else {
                computeGpuLayerPlan(file.length(), gpuLayers)
            }
            NodeLog.add("[gguf] RAM-aware GPU plan for ${file.name} (${formatSize(file.length())}): $planNote -> attempts=$attempts")
            for (ngl in attempts) {
                stopLocked()
                lastError = null
                val peerCount = if (hasRpcCluster) rpcPeers.split(',').count { it.isNotBlank() } else 0
                val modeLabel = when {
                    hasRpcCluster && ngl > 0 -> "Adreno Cluster (Local + $peerCount peer${if (peerCount == 1) "" else "s"})"
                    ngl >= 99 -> "Adreno OpenCL GPU"
                    ngl > 0 -> "Adreno OpenCL (${ngl}L hybrid) + KleidiAI"
                    else -> "CPU (KleidiAI · ${tuning.effectiveProfile})"
                }
                onProgress?.invoke("Loading ${file.name} on $modeLabel…")
                NodeLog.add("[gguf] Starting llama-server for ${file.name} (profile=${tuning.effectiveProfile}, largeSolo=$isLargeSolo, rpc=${if (hasRpcCluster) rpcPeers else "none"}, ctx=$effCtx, batch=$effBatch/$effUbatch, t=$effGenThreads/$effBatchThreads, mask=${coreMask ?: "auto"}, poll=${tuning.pollLevel}, ngl=$ngl)")

                try {
                    val isGemma3 = file.name.contains("gemma-3", ignoreCase = true) ||
                        file.name.contains("gemma3", ignoreCase = true)
                    val isLargeMoe = file.length() >= 15L * 1024L * 1024L * 1024L ||
                        file.name.contains("A3B", ignoreCase = true) ||
                        file.name.contains("MoE", ignoreCase = true)
                    val cmd = mutableListOf(
                        binaryFile.absolutePath,
                        "--model", targetPath,
                        "--host", "127.0.0.1",
                        "--port", port.toString(),
                        "--ctx-size", effCtx.toString(),
                        "--threads", effGenThreads.toString(),
                        "--threads-batch", effBatchThreads.toString(),
                        "--batch-size", effBatch.toString(),
                        "--ubatch-size", effUbatch.toString(),
                        "--poll", tuning.pollLevel.toString(),
                        "--n-gpu-layers", ngl.toString(),
                        "--prio", tuning.prio.toString(),
                        "--no-warmup",
                        "--parallel", "1",
                        "--jinja",
                        "--no-reasoning-preserve"
                    )
                    if (isLargeMoe) {
                        // Keep 256 routed MoE experts in clean mmap/CPU instead of pinning GBs of cold experts in Adreno VRAM
                        cmd.add("--cpu-moe")
                    }
                    if (hasRpcCluster && ngl > 0) {
                        cmd.addAll(listOf("--rpc", rpcPeers))
                    }
                    if (isLargeModel) {
                        // Keep CPU layers in clean, reclaimable file-backed mmap instead of KleidiAI anonymous heap repack
                        cmd.add("--no-repack")
                    }
                    if (isGemma3 && ngl > 0) {
                        // Gemma-3 was trained in BF16 (range 3.4e38) and overflows FP16 (max 65504) on Adreno OpenCL;
                        // force FP32 KV cache and disable FP16 flash-attn to prevent NaN/multilingual gibberish.
                        cmd.addAll(listOf("--cache-type-k", "f32", "--cache-type-v", "f32", "--flash-attn", "off"))
                    } else if (isLargeModel) {
                        // Ultra-low KV cache footprint for 7B-8B models on 6-8 GB Android phones
                        cmd.addAll(listOf("--cache-type-k", "q4_0", "--cache-type-v", "q4_0"))
                    } else if (hasRpcCluster) {
                        cmd.addAll(listOf("--cache-type-k", "q8_0", "--cache-type-v", "q8_0"))
                    }
                    if (coreMask != null) {
                        cmd.add("--cpu-mask")
                        cmd.add(coreMask)
                        cmd.add("--cpu-strict")
                        cmd.add("1")
                    }
                    if (ngl == 0) {
                        cmd.addAll(listOf("--device", "none", "--flash-attn", "on"))
                    }
                    val pb = ProcessBuilder(cmd)
                    pb.directory(workspaceDir)
                    pb.redirectErrorStream(true)
                    val env = pb.environment()
                    val nativeDir = context.applicationInfo.nativeLibraryDir
                    env["LD_LIBRARY_PATH"] = listOfNotNull(
                        nativeDir,
                        "/vendor/lib64",
                        "/system/vendor/lib64",
                        env["LD_LIBRARY_PATH"]
                    ).joinToString(":")
                    env["GGML_BACKEND_PATH"] = nativeDir
                    if (ngl > 0) {
                        env["GGML_OPENCL_ADRENO_E17_QUIRKS"] = "1"
                    }
                    val proc = pb.start()
                    serverProcess = proc
                    loadedModelPath = targetPath
                    loadedModelName = file.name
                    loadedBackend = modeLabel
                    lastEffectiveProfile = tuning.effectiveProfile
                    lastCoreMask = coreMask ?: "auto"

                    logExecutor.execute {
                        try {
                            proc.inputStream.bufferedReader(Charsets.UTF_8).forEachLine { line ->
                                if (line.isNotBlank()) {
                                    NodeLog.add("[gguf] ${line.take(220)}")
                                }
                            }
                        } catch (_: Exception) {}
                    }

                    val loadTimeoutMs = when {
                        hasRpcCluster -> 300_000L // Streaming ~2.4 GB of weights over Wi-Fi to RPC worker can take 90–180s
                        isLargeSolo -> 180_000L
                        else -> 90_000L
                    }
                    val startMs = System.currentTimeMillis()
                    val deadline = startMs + loadTimeoutMs
                    var lastProgressTick = startMs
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
                            recordLastLoadedModel(targetPath)
                            return true to targetPath
                        }
                        val now = System.currentTimeMillis()
                        if (now - lastProgressTick >= 10_000L) {
                            val sec = ((now - startMs) / 1000L).toInt()
                            val msg = if (hasRpcCluster) {
                                "Streaming weights to $modeLabel (${sec}s)…"
                            } else {
                                "Loading ${file.name} on $modeLabel (${sec}s)…"
                            }
                            onProgress?.invoke(msg)
                            lastProgressTick = now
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

    /**
     * On-device benchmark: fixed short prompt, streaming request, measures
     * time-to-first-token (load + prefill) and decode throughput. Loads the
     * first discovered model if nothing is resident. Result is cached in
     * [lastBenchmarkText] and mirrored to NodeLog + statusJson so the actual
     * tok/s ceiling of this device/model/profile is visible instead of guessed.
     * Token count is estimated from streamed delta chunks (one per piece).
     */
    fun benchmark(): String {
        try {
            if (!isRunning()) {
                val first = discoverModels().firstOrNull()
                    ?: return "Benchmark: no .gguf model found".also { lastBenchmarkText = it }
                val (ok, msg) = ensureModelLoaded(first.path)
                if (!ok) return "Benchmark: model load failed: $msg".also { lastBenchmarkText = it }
            }
            val req = JSONObject().apply {
                put("model", loadedModelName ?: "local-gguf")
                put("messages", JSONArray()
                    .put(JSONObject().put("role", "user").put("content", "Count slowly from 1 to 60, putting each number on its own line. Output only the numbers.")))
                put("temperature", 0.0)
                put("max_tokens", 96)
                put("stream", true)
            }
            val conn = (URL("$baseUrl/v1/chat/completions").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 15_000
                readTimeout = 120_000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "text/event-stream")
            }
            val t0 = System.nanoTime()
            conn.outputStream.use { it.write(req.toString().toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            if (code !in 200..299) {
                val err = conn.errorStream?.bufferedReader()?.readText().orEmpty()
                conn.disconnect()
                return "Benchmark failed (HTTP $code): ${err.take(160)}".also { lastBenchmarkText = it }
            }
            var firstTokenMs = -1L
            var chunks = 0
            var chars = 0
            conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    if (!line.startsWith("data:")) continue
                    val payload = line.removePrefix("data:").trim()
                    if (payload.isEmpty() || payload == "[DONE]") break
                    val chunk = try { JSONObject(payload) } catch (_: Exception) { continue }
                    val delta = chunk.optJSONArray("choices")?.optJSONObject(0)?.optJSONObject("delta") ?: continue
                    val text = delta.optString("content", "")
                    if (text.isNotEmpty()) {
                        if (firstTokenMs < 0) firstTokenMs = (System.nanoTime() - t0) / 1_000_000L
                        chunks++
                        chars += text.length
                    }
                }
            }
            conn.disconnect()
            val totalMs = (System.nanoTime() - t0) / 1_000_000L
            val decodeMs = if (firstTokenMs >= 0) (totalMs - firstTokenMs).coerceAtLeast(1L) else totalMs
            val tps = if (chunks > 0) chunks * 1000.0 / decodeMs.toDouble() else 0.0
            val txt = "Benchmark (${loadedModelName ?: "?"}, $lastEffectiveProfile, gpuBudget=${lastGpuBudgetMb}MB): " +
                "TTFT ${"%.2f".format(firstTokenMs.coerceAtLeast(0) / 1000.0)}s · " +
                "$chunks tok / ${"%.1f".format(decodeMs / 1000.0)}s decode ≈ ${"%.1f".format(tps)} tok/s · total ${"%.1f".format(totalMs / 1000.0)}s"
            lastBenchmarkText = txt
            NodeLog.add("[gguf] $txt")
            return txt
        } catch (e: Exception) {
            val txt = "Benchmark failed: ${e.message}"
            lastBenchmarkText = txt
            NodeLog.add("[gguf] $txt")
            return txt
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
        udsActive = false
        try { File(udsSocketPath).delete() } catch (_: Exception) {}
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

package com.laikaxvi.atmosphere

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import org.json.JSONArray
import org.json.JSONObject
import rikka.shizuku.Shizuku
import rikka.shizuku.ShizukuProvider
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Backend raw-access ADB shell manager powered by Shizuku (`UID 2000` ADB shell or `UID 0` root).
 *
 * Bridges:
 *  - Privileged `ShizukuRawShellUserService` (`IRawShellService` AIDL) over Binder IPC
 *  - Reflection fallback to `Shizuku.newProcess` during cold UserService startup
 *  - Stateless raw command execution (`/shizuku/exec`, `/adb/shell`, `adb_shell` agent tool, `adb`/`rish` shims)
 *  - Stateful interactive shell sessions (`/shizuku/session/{open,write,poll,close}`, `/shizuku/sessions`)
 */
class ShizukuShellManager(private val context: Context) {

    companion object {
        const val SHIZUKU_MANAGER_PKG = ShizukuProvider.MANAGER_APPLICATION_ID
        private const val USER_SERVICE_VERSION = 1
        private const val USER_SERVICE_TAG = "atmosphere_raw_shell"
        private const val USER_SERVICE_PROCESS_SUFFIX = "shizuku_raw_shell"

        /**
         * Normalizes common `adb ...` invocations into direct on-device ADB shell commands or
         * synthetic ADB daemon responses when running locally via Shizuku.
         */
        fun normalizeAdbInvocation(rawCommand: String): Pair<String?, String?> {
            val trimmed = rawCommand.trim()
            if (trimmed.isEmpty()) return "" to null
            val adbPrefix = Regex("^adb(?:\\s+-(?:d|e|s\\s+\\S+))*\\s+(.+)$", RegexOption.DOT_MATCHES_ALL)
                .matchEntire(trimmed)
                ?.groupValues
                ?.get(1)
                ?.trim()
                ?: return trimmed to null

            return when {
                adbPrefix.equals("devices", ignoreCase = true) ||
                    adbPrefix.startsWith("devices ", ignoreCase = true) -> {
                    val mfr = Build.MANUFACTURER ?: "android"
                    val mdl = Build.MODEL ?: "device"
                    val model = "${mfr}_$mdl".replace(Regex("\\s+"), "_")
                    null to "List of devices attached\nshizuku-local\tdevice product:$model model:$mdl transport_id:1\n"
                }
                adbPrefix.equals("get-state", ignoreCase = true) -> null to "device\n"
                adbPrefix.equals("get-serialno", ignoreCase = true) -> null to "shizuku-local\n"
                adbPrefix.equals("version", ignoreCase = true) || adbPrefix.equals("--version", ignoreCase = true) ->
                    null to "Android Debug Bridge (Atmosphere Shizuku Raw-Access Shell Bridge 1.0)\n"
                adbPrefix.equals("shell", ignoreCase = true) ->
                    "id && uname -a" to null
                adbPrefix.startsWith("shell ", ignoreCase = true) ->
                    adbPrefix.substring(6).trim() to null
                adbPrefix.startsWith("install ", ignoreCase = true) -> {
                    val rest = adbPrefix.substring(8).trim()
                    "pm install $rest" to null
                }
                adbPrefix.startsWith("uninstall ", ignoreCase = true) -> {
                    val rest = adbPrefix.substring(10).trim()
                    "pm uninstall $rest" to null
                }
                adbPrefix.startsWith("logcat", ignoreCase = true) -> {
                    val hasDump = adbPrefix.contains("-d") || adbPrefix.contains("-t ")
                    (if (hasDump) adbPrefix else "$adbPrefix -d -t 200") to null
                }
                adbPrefix.startsWith("tcpip ", ignoreCase = true) ->
                    null to "Shizuku raw-access shell is already connected locally at ADB UID 2000 (no tcpip daemon restart required).\n"
                else -> adbPrefix to null
            }
        }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val ioPool = Executors.newCachedThreadPool()
    private val bindLock = Any()
    private val permReqSeq = AtomicInteger(7100)
    private val pendingPermLatches = ConcurrentHashMap<Int, Pair<CountDownLatch, AtomicBoolean>>()
    private val listenersRegistered = AtomicBoolean(false)

    @Volatile private var remoteService: IRawShellService? = null
    @Volatile private var bindingLatch: CountDownLatch? = null
    @Volatile private var lastBindError: String = ""

    private val userServiceArgs: Shizuku.UserServiceArgs by lazy {
        val pkgVersion = try {
            val pInfo = context.packageManager.getPackageInfo(context.packageName, 0)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) pInfo.longVersionCode.toInt() else @Suppress("DEPRECATION") pInfo.versionCode
        } catch (_: Throwable) {
            USER_SERVICE_VERSION
        }
        Shizuku.UserServiceArgs(ComponentName(context.packageName, ShizukuRawShellUserService::class.java.name))
            .daemon(false)
            .processNameSuffix(USER_SERVICE_PROCESS_SUFFIX)
            .tag(USER_SERVICE_TAG)
            .version(maxOf(USER_SERVICE_VERSION, pkgVersion))
            .debuggable(false)
    }

    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            if (binder != null && binder.pingBinder()) {
                remoteService = IRawShellService.Stub.asInterface(binder)
                lastBindError = ""
                NodeLog.add("[shizuku] Privileged raw-access shell UserService connected")
            }
            bindingLatch?.countDown()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            remoteService = null
            NodeLog.add("[shizuku] Privileged raw-access shell UserService disconnected")
        }
    }

    private val binderReceivedListener = Shizuku.OnBinderReceivedListener {
        NodeLog.add("[shizuku] Binder received (uid=${safeUid()}, v=${safeVersion()})")
        if (isPermissionGranted()) {
            ioPool.submit { ensureServiceBound(4_000L) }
        }
    }

    private val binderDeadListener = Shizuku.OnBinderDeadListener {
        remoteService = null
        NodeLog.add("[shizuku] Shizuku server binder died")
    }

    private val permissionResultListener = Shizuku.OnRequestPermissionResultListener { requestCode, grantResult ->
        val granted = grantResult == PackageManager.PERMISSION_GRANTED
        NodeLog.add("[shizuku] Permission result (req=$requestCode): granted=$granted")
        pendingPermLatches.remove(requestCode)?.let { (latch, resultRef) ->
            resultRef.set(granted)
            latch.countDown()
        }
        if (granted) {
            ioPool.submit { ensureServiceBound(5_000L) }
        }
    }

    init {
        registerListenersIfPossible()
    }

    private fun registerListenersIfPossible() {
        if (!listenersRegistered.compareAndSet(false, true)) return
        try {
            Shizuku.addBinderReceivedListenerSticky(binderReceivedListener)
            Shizuku.addBinderDeadListener(binderDeadListener)
            Shizuku.addRequestPermissionResultListener(permissionResultListener)
        } catch (_: Throwable) {
            // Safe no-op under host JVM unit tests where Android Looper/Binder stubs return defaults
        }
    }

    fun isManagerInstalled(): Boolean {
        return try {
            context.packageManager.getPackageInfo(SHIZUKU_MANAGER_PKG, 0)
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun isBinderAlive(): Boolean = try {
        Shizuku.pingBinder()
    } catch (_: Throwable) {
        false
    }

    fun isPermissionGranted(): Boolean {
        if (!isBinderAlive()) return false
        return try {
            if (Shizuku.isPreV11()) false
            else Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED
        } catch (_: Throwable) {
            false
        }
    }

    fun shouldShowRationale(): Boolean = try {
        isBinderAlive() && Shizuku.shouldShowRequestPermissionRationale()
    } catch (_: Throwable) {
        false
    }

    private fun safeUid(): Int = try {
        if (isBinderAlive()) Shizuku.getUid() else -1
    } catch (_: Throwable) {
        -1
    }

    private fun safeVersion(): Int = try {
        if (isBinderAlive()) Shizuku.getVersion() else -1
    } catch (_: Throwable) {
        -1
    }

    private fun safeSelinuxContext(): String = try {
        if (isBinderAlive()) Shizuku.getSELinuxContext().orEmpty() else ""
    } catch (_: Throwable) {
        ""
    }

    fun privilegeLabel(uid: Int = safeUid()): String = when (uid) {
        0 -> "root"
        2000 -> "adb_shell"
        -1 -> "offline"
        else -> "uid_$uid"
    }

    fun openManagerApp(): Boolean {
        return try {
            val launch = context.packageManager.getLaunchIntentForPackage(SHIZUKU_MANAGER_PKG)
                ?: return false
            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(launch)
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun requestPermissionBlocking(waitMs: Long = 15_000L): JSONObject {
        registerListenersIfPossible()
        if (!isBinderAlive()) {
            val installed = isManagerInstalled()
            return JSONObject()
                .put("ok", false)
                .put("installed", installed)
                .put("binderAlive", false)
                .put("granted", false)
                .put(
                    "error",
                    if (installed) {
                        "Shizuku service is not running. Open the Shizuku app and start Wireless Debugging (or start via ADB)."
                    } else {
                        "Shizuku app ($SHIZUKU_MANAGER_PKG) is not installed on this device."
                    }
                )
        }
        if (isPermissionGranted()) {
            ensureServiceBound(4_000L)
            return getStatusJson().put("ok", true)
        }
        if (shouldShowRationale()) {
            return getStatusJson()
                .put("ok", false)
                .put("error", "Shizuku permission was denied with 'Don't ask again'. Enable Atmosphere inside the Shizuku Manager app.")
        }

        val code = permReqSeq.incrementAndGet()
        val latch = CountDownLatch(1)
        val grantedRef = AtomicBoolean(false)
        pendingPermLatches[code] = latch to grantedRef
        try {
            mainHandler.post {
                try {
                    Shizuku.requestPermission(code)
                } catch (t: Throwable) {
                    lastBindError = t.message ?: t.javaClass.simpleName
                    latch.countDown()
                }
            }
            if (waitMs > 0L) {
                latch.await(waitMs.coerceIn(500L, 60_000L), TimeUnit.MILLISECONDS)
            }
        } catch (_: InterruptedException) {
        } finally {
            pendingPermLatches.remove(code)
        }

        val nowGranted = grantedRef.get() || isPermissionGranted()
        if (nowGranted) {
            ensureServiceBound(5_000L)
        }
        return getStatusJson()
            .put("ok", nowGranted)
            .put("promptDispatched", true)
            .apply {
                if (!nowGranted) {
                    put("message", "Permission dialog dispatched on device; tap 'Allow' in Shizuku.")
                }
            }
    }

    fun ensureServiceBound(timeoutMs: Long = 6_000L): IRawShellService? {
        if (!isBinderAlive() || !isPermissionGranted()) return null
        remoteService?.let { existing ->
            if (try { existing.asBinder().pingBinder() } catch (_: Throwable) { false }) {
                return existing
            }
            remoteService = null
        }

        val latch: CountDownLatch
        var shouldBind = false
        synchronized(bindLock) {
            remoteService?.let { existing ->
                if (try { existing.asBinder().pingBinder() } catch (_: Throwable) { false }) {
                    return existing
                }
                remoteService = null
            }
            val activeLatch = bindingLatch
            if (activeLatch != null && activeLatch.count > 0L) {
                latch = activeLatch
            } else {
                latch = CountDownLatch(1)
                bindingLatch = latch
                shouldBind = true
            }
        }

        if (shouldBind) {
            mainHandler.post {
                try {
                    Shizuku.bindUserService(userServiceArgs, serviceConnection)
                } catch (t: Throwable) {
                    lastBindError = "${t.javaClass.simpleName}: ${t.message}"
                    NodeLog.add("[shizuku] bindUserService failed: $lastBindError")
                    latch.countDown()
                }
            }
        }

        try {
            latch.await(timeoutMs.coerceIn(500L, 20_000L), TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {}

        return remoteService?.takeIf {
            try { it.asBinder().pingBinder() } catch (_: Throwable) { false }
        }
    }

    fun unbindService(removeDaemon: Boolean = false) {
        try {
            if (isBinderAlive()) {
                Shizuku.unbindUserService(userServiceArgs, serviceConnection, removeDaemon)
            }
        } catch (_: Throwable) {}
        remoteService = null
    }

    fun getStatusJson(): JSONObject {
        val installed = isManagerInstalled()
        val alive = isBinderAlive()
        val granted = isPermissionGranted()
        val uid = safeUid()
        val svc = remoteService?.takeIf {
            try { it.asBinder().pingBinder() } catch (_: Throwable) { false }
        }
        val identity = if (svc != null) {
            try { JSONObject(svc.identityJson()) } catch (_: Throwable) { null }
        } else null

        val readyHint = when {
            !installed && !alive -> "Install Shizuku ($SHIZUKU_MANAGER_PKG) and start Wireless Debugging to enable raw ADB shell access."
            !alive -> "Shizuku is installed but not running. Open Shizuku and tap Start (Wireless Debugging or ADB)."
            !granted -> "Shizuku is running (UID $uid). Grant Atmosphere permission via Settings → Host this world or POST /shizuku/permission."
            else -> "Ready — raw ADB shell active as ${privilegeLabel(uid)} (UID $uid)."
        }

        return JSONObject()
            .put("ok", true)
            .put("installed", installed)
            .put("managerPackage", SHIZUKU_MANAGER_PKG)
            .put("binderAlive", alive)
            .put("granted", granted)
            .put("ready", alive && granted)
            .put("shouldShowRationale", shouldShowRationale())
            .put("serverUid", uid)
            .put("privilege", privilegeLabel(uid))
            .put("serverVersion", safeVersion())
            .put("selinuxContext", safeSelinuxContext())
            .put("serviceBound", svc != null)
            .put("hint", readyHint)
            .apply {
                if (lastBindError.isNotBlank()) put("lastBindError", lastBindError)
                if (identity != null) put("serviceIdentity", identity)
                put(
                    "endpoints",
                    JSONArray()
                        .put("GET  /shizuku/status")
                        .put("POST /shizuku/permission")
                        .put("POST /shizuku/exec")
                        .put("POST /shizuku/session/open")
                        .put("GET  /shizuku/sessions")
                        .put("POST /shizuku/session/write")
                        .put("GET  /shizuku/session/poll")
                        .put("POST /shizuku/session/close")
                )
            }
    }

    private fun notReadyErrorJson(): JSONObject {
        val st = getStatusJson()
        return JSONObject()
            .put("ok", false)
            .put("exitCode", -1)
            .put("error", st.optString("hint", "Shizuku raw-access shell is not ready."))
            .put("shizuku", st)
    }

    /**
     * Fallback execution via `Shizuku.newProcess` reflection if `UserService` is still spinning up.
     */
    private fun execViaReflectionFallback(
        command: String,
        cwdPath: String?,
        envObj: JSONObject?,
        stdinStr: String?,
        timeoutMs: Long
    ): JSONObject? {
        return try {
            val m = Shizuku::class.java.getDeclaredMethod(
                "newProcess",
                Array<String>::class.java,
                Array<String>::class.java,
                String::class.java
            )
            m.isAccessible = true
            val envList = if (envObj != null && envObj.length() > 0) {
                val merged = LinkedHashMap<String, String>(System.getenv())
                val keys = envObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    if (!envObj.isNull(k)) merged[k] = envObj.optString(k, "")
                }
                merged.entries.map { "${it.key}=${it.value}" }.toTypedArray()
            } else null

            val dir = cwdPath?.trim()?.takeIf { it.isNotEmpty() && File(it).isDirectory }
            val started = System.currentTimeMillis()
            val proc = m.invoke(null, arrayOf("/system/bin/sh", "-c", command), envList, dir) as? Process
                ?: return null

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

            val outFuture = ioPool.submit<String> {
                val baos = ByteArrayOutputStream()
                val buf = ByteArray(8192)
                proc.inputStream.use { ins ->
                    while (true) {
                        val n = ins.read(buf)
                        if (n <= 0) break
                        if (baos.size() < 192 * 1024) baos.write(buf, 0, minOf(n, 192 * 1024 - baos.size()))
                    }
                }
                baos.toString("UTF-8")
            }
            val errFuture = ioPool.submit<String> {
                val baos = ByteArrayOutputStream()
                val buf = ByteArray(8192)
                proc.errorStream.use { ins ->
                    while (true) {
                        val n = ins.read(buf)
                        if (n <= 0) break
                        if (baos.size() < 192 * 1024) baos.write(buf, 0, minOf(n, 192 * 1024 - baos.size()))
                    }
                }
                baos.toString("UTF-8")
            }

            val finished = proc.waitFor(timeoutMs, TimeUnit.MILLISECONDS)
            if (!finished) {
                try { proc.destroy() } catch (_: Throwable) {}
            }
            val stdout = try { outFuture.get(1000, TimeUnit.MILLISECONDS) } catch (_: Throwable) { "" }
            val stderr = try { errFuture.get(1000, TimeUnit.MILLISECONDS) } catch (_: Throwable) { "" }
            val code = if (finished) proc.exitValue() else -1
            val uid = safeUid()
            val combined = buildString {
                if (stdout.isNotEmpty()) append(stdout)
                if (stderr.isNotEmpty()) {
                    if (isNotEmpty() && !endsWith("\n")) append("\n")
                    append(stderr)
                }
            }
            JSONObject()
                .put("ok", finished && code == 0)
                .put("exitCode", code)
                .put("timedOut", !finished)
                .put("durationMs", (System.currentTimeMillis() - started).coerceAtLeast(0L))
                .put("uid", uid)
                .put("user", privilegeLabel(uid))
                .put("transport", "shizuku_remote_process")
                .put("stdout", stdout)
                .put("stderr", stderr)
                .put("output", combined)
        } catch (_: Throwable) {
            null
        }
    }

    fun execRaw(request: JSONObject): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) {
            return notReadyErrorJson()
        }

        val reqCopy = JSONObject(request.toString())
        val normalizeAdb = reqCopy.optBoolean("normalizeAdb", true)
        val rawCmd = reqCopy.optString("command", "").trim()
        if (normalizeAdb && rawCmd.isNotEmpty() && reqCopy.optJSONArray("argv") == null) {
            val (normalizedCmd, syntheticOut) = normalizeAdbInvocation(rawCmd)
            if (syntheticOut != null) {
                val uid = safeUid()
                return JSONObject()
                    .put("ok", true)
                    .put("exitCode", 0)
                    .put("timedOut", false)
                    .put("durationMs", 0L)
                    .put("uid", uid)
                    .put("user", privilegeLabel(uid))
                    .put("stdout", syntheticOut)
                    .put("stderr", "")
                    .put("output", syntheticOut)
            }
            if (normalizedCmd != null) {
                reqCopy.put("command", normalizedCmd)
            }
        }

        val timeoutMs = reqCopy.optLong("timeoutMs", 30_000L).coerceIn(250L, 300_000L)
        reqCopy.put("timeoutMs", timeoutMs)

        // Attempt 1: Privileged UserService daemon
        for (attempt in 1..2) {
            val svc = ensureServiceBound(if (attempt == 1) 6_000L else 4_000L)
            if (svc != null) {
                try {
                    val rawResp = svc.execJson(reqCopy.toString())
                    return JSONObject(rawResp).put("transport", "shizuku_user_service")
                } catch (t: Throwable) {
                    remoteService = null
                    lastBindError = "${t.javaClass.simpleName}: ${t.message}"
                }
            }
        }

        // Attempt 2: Direct ShizukuRemoteProcess reflection fallback
        val cmdForFallback = reqCopy.optString("command", "")
        if (cmdForFallback.isNotEmpty()) {
            execViaReflectionFallback(
                command = cmdForFallback,
                cwdPath = reqCopy.optString("cwd", ""),
                envObj = reqCopy.optJSONObject("env"),
                stdinStr = if (reqCopy.has("stdin") && !reqCopy.isNull("stdin")) reqCopy.optString("stdin", "") else null,
                timeoutMs = timeoutMs
            )?.let { return it }
        }

        return JSONObject()
            .put("ok", false)
            .put("exitCode", -1)
            .put(
                "error",
                "Failed to bind Shizuku raw-access UserService" +
                    if (lastBindError.isNotBlank()) ": $lastBindError" else "."
            )
    }

    fun openSession(request: JSONObject = JSONObject()): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) return notReadyErrorJson()
        val svc = ensureServiceBound(6_000L)
            ?: return JSONObject().put("ok", false).put("error", "Shizuku UserService failed to bind: $lastBindError")
        return try {
            JSONObject(svc.openSessionJson(request.toString()))
        } catch (t: Throwable) {
            remoteService = null
            JSONObject().put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
    }

    fun writeSession(request: JSONObject): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) return notReadyErrorJson()
        val svc = ensureServiceBound(5_000L)
            ?: return JSONObject().put("ok", false).put("error", "Shizuku UserService not bound")
        return try {
            JSONObject(svc.writeSessionJson(request.toString()))
        } catch (t: Throwable) {
            remoteService = null
            JSONObject().put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
    }

    fun pollSession(request: JSONObject): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) return notReadyErrorJson()
        val svc = ensureServiceBound(5_000L)
            ?: return JSONObject().put("ok", false).put("error", "Shizuku UserService not bound")
        return try {
            JSONObject(svc.pollSessionJson(request.toString()))
        } catch (t: Throwable) {
            remoteService = null
            JSONObject().put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
    }

    fun closeSession(sessionId: String): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) return notReadyErrorJson()
        val svc = ensureServiceBound(4_000L)
            ?: return JSONObject().put("ok", false).put("error", "Shizuku UserService not bound")
        return try {
            JSONObject(svc.closeSessionJson(sessionId))
        } catch (t: Throwable) {
            remoteService = null
            JSONObject().put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
    }

    fun listSessions(): JSONObject {
        if (!isBinderAlive() || !isPermissionGranted()) return notReadyErrorJson()
        val svc = ensureServiceBound(4_000L)
            ?: return JSONObject().put("ok", false).put("error", "Shizuku UserService not bound")
        return try {
            JSONObject(svc.listSessionsJson())
        } catch (t: Throwable) {
            remoteService = null
            JSONObject().put("ok", false).put("error", "${t.javaClass.simpleName}: ${t.message}")
        }
    }
}

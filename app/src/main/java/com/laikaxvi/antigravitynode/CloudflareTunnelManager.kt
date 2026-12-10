package com.laikaxvi.antigravitynode

import android.content.Context
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Manages libcloudflared.so with support for both:
 *  - Persistent Cloudflare Named Tunnels (`tunnel run --token <token>`)
 *  - Zero-config Quick Tunnels (`tunnel --url http://127.0.0.1:<port>`)
 * Includes automatic exponential-backoff reconnects AND an end-to-end HTTP /health
 * watchdog that detects zombie / half-open tunnels after Android Wi-Fi/cellular switches
 * or Doze windows and recycles cloudflared automatically without restarting the host node.
 */
class CloudflareTunnelManager(private val context: Context) {

    private val executor = Executors.newSingleThreadExecutor()
    private val watchdogExec = Executors.newSingleThreadScheduledExecutor()
    @Volatile private var watchdogTask: ScheduledFuture<*>? = null
    @Volatile private var networkCheckTask: ScheduledFuture<*>? = null
    @Volatile private var verifyTask: ScheduledFuture<*>? = null
    @Volatile private var warmupRefreshTask: ScheduledFuture<*>? = null

    @Volatile private var wantedRunning = false
    @Volatile private var proc: Process? = null
    @Volatile private var currentPort: Int = NodeForegroundService.PORT
    @Volatile private var procStartedAtMs: Long = 0L

    private val sessionSeq = AtomicInteger(0)
    private val activeConnections = AtomicInteger(0)
    private val consecutiveHealthFailures = AtomicInteger(0)

    @Volatile var publicUrl: String? = null
        private set

    @Volatile var isConnected: Boolean = false
        private set

    @Volatile var status: String = "stopped"
        private set

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libcloudflared.so")

    fun start(
        port: Int,
        namedToken: String = "",
        customHostname: String = "",
        refreshOnFirstStart: Boolean = false,
        onStateChanged: (String?, String) -> Unit
    ) {
        stop()
        if (!binaryFile.exists()) {
            status = "error"
            NodeLog.add("[tunnel] libcloudflared.so not found in APK.")
            onStateChanged(null, "error")
            return
        }

        val mySession = sessionSeq.incrementAndGet()
        currentPort = port
        wantedRunning = true
        consecutiveHealthFailures.set(0)
        status = if (refreshOnFirstStart) "refreshing" else "starting"
        onStateChanged(null, status)

        val useNamed = namedToken.isNotBlank()
        val normalizedHost = customHostname.trim().removeSuffix("/").let { h ->
            when {
                h.isBlank() -> ""
                h.startsWith("http://") || h.startsWith("https://") -> h
                else -> "https://$h"
            }
        }

        startWatchdog()

        executor.submit {
            var backoffMs = 2000L
            var pendingInitialRefresh = refreshOnFirstStart

            while (wantedRunning && sessionSeq.get() == mySession) {
                val isWarmupPass = pendingInitialRefresh
                val skipBackoff = AtomicBoolean(false)
                try {
                    val cmd = if (useNamed) {
                        listOf(
                            binaryFile.absolutePath,
                            "tunnel",
                            "--no-autoupdate",
                            "--protocol", "http2",
                            "run",
                            "--token", namedToken.trim()
                        )
                    } else {
                        listOf(
                            binaryFile.absolutePath,
                            "tunnel",
                            "--url", "http://127.0.0.1:$port",
                            "--protocol", "http2",
                            "--no-autoupdate"
                        )
                    }

                    val pb = ProcessBuilder(cmd)
                    pb.redirectErrorStream(true)
                    val home = File(context.filesDir, "home").apply { mkdirs() }
                    pb.environment()["HOME"] = home.absolutePath

                    NodeLog.add(
                        when {
                            isWarmupPass -> "[tunnel] Initializing tunnel (will auto-refresh on first start)…"
                            useNamed -> "[tunnel] Starting persistent Cloudflare Named Tunnel…"
                            else -> "[tunnel] Starting Cloudflare Quick Tunnel…"
                        }
                    )

                    status = if (isWarmupPass) "refreshing" else "starting"
                    onStateChanged(null, status)

                    activeConnections.set(0)
                    consecutiveHealthFailures.set(0)
                    verifyTask?.cancel(false)
                    verifyTask = null
                    warmupRefreshTask?.cancel(false)
                    warmupRefreshTask = null

                    procStartedAtMs = System.currentTimeMillis()
                    val started = pb.start()
                    proc = started
                    val urlRegex = Regex("https://[a-z0-9]+-[a-z0-9-]+\\.trycloudflare\\.com")

                    var pendingUrl: String? = if (useNamed && normalizedHost.isNotBlank()) normalizedHost else null
                    val verificationStarted = AtomicBoolean(false)
                    val warmupTriggered = AtomicBoolean(false)

                    fun triggerWarmupRecycle() {
                        if (!isWarmupPass || !warmupTriggered.compareAndSet(false, true)) return
                        pendingInitialRefresh = false
                        skipBackoff.set(true)
                        NodeLog.add("[tunnel] First start: refreshing tunnel for a clean endpoint…")
                        status = "refreshing"
                        onStateChanged(null, "refreshing")
                        recycleProcess(started)
                    }

                    if (isWarmupPass) {
                        // Safety cap so the initial warmup refresh never stalls longer than 5s
                        warmupRefreshTask = watchdogExec.schedule({
                            if (wantedRunning && sessionSeq.get() == mySession && proc === started) {
                                triggerWarmupRecycle()
                            }
                        }, 5, TimeUnit.SECONDS)
                    }

                    fun maybeVerifyAndPublish() {
                        if (isWarmupPass) return
                        if (activeConnections.get() <= 0) return
                        val candidate = pendingUrl
                        if (candidate.isNullOrBlank()) {
                            // Named tunnel with no custom hostname configured: mark connected directly
                            if (useNamed && verificationStarted.compareAndSet(false, true)) {
                                isConnected = true
                                status = "live"
                                onStateChanged(null, "live")
                            }
                            return
                        }
                        if (!verificationStarted.compareAndSet(false, true)) return
                        status = "verifying"
                        onStateChanged(null, "verifying")
                        verifyTask?.cancel(false)
                        verifyTask = watchdogExec.schedule({
                            if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                            var verified = false
                            for (attempt in 1..5) {
                                if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                                if (probeHealth("$candidate/health", 7_000)) {
                                    verified = true
                                    break
                                }
                                if (attempt < 5) {
                                    try { Thread.sleep(1500L) } catch (_: InterruptedException) { return@schedule }
                                }
                            }
                            if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                            if (verified) {
                                publicUrl = candidate
                                isConnected = true
                                consecutiveHealthFailures.set(0)
                                status = "live"
                                NodeLog.add("[tunnel] Live & verified: $candidate/chat")
                                onStateChanged(candidate, "live")
                            } else if (probeHealth("http://127.0.0.1:$currentPort/health", 4_000)) {
                                NodeLog.add("[tunnel] Tunnel endpoint failed health verification; refreshing…")
                                isConnected = false
                                publicUrl = null
                                status = "refreshing"
                                onStateChanged(null, "refreshing")
                                recycleProcess(started)
                            } else {
                                // Local bridge temporarily busy; publish candidate so watchdog monitors it
                                publicUrl = candidate
                                isConnected = true
                                status = "live"
                                NodeLog.add("[tunnel] Live: $candidate/chat")
                                onStateChanged(candidate, "live")
                            }
                        }, 2000L, TimeUnit.MILLISECONDS)
                    }

                    BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8)).use { r ->
                        while (wantedRunning && sessionSeq.get() == mySession) {
                            val line = r.readLine() ?: break
                            if (!useNamed) {
                                val match = urlRegex.find(line)?.value
                                if (match != null && !match.contains("://api.")) {
                                    if (isWarmupPass) {
                                        triggerWarmupRecycle()
                                        break
                                    } else if (pendingUrl != match) {
                                        pendingUrl = match
                                        backoffMs = 2000L
                                        NodeLog.add("[tunnel] Endpoint assigned: $match (waiting for edge registration…)")
                                        maybeVerifyAndPublish()
                                    }
                                }
                            }
                            if (line.contains("Registered tunnel connection")) {
                                val count = activeConnections.incrementAndGet()
                                consecutiveHealthFailures.set(0)
                                backoffMs = 2000L
                                if (isWarmupPass) {
                                    triggerWarmupRecycle()
                                    break
                                }
                                if (count == 1) {
                                    NodeLog.add("[tunnel] Connected to Cloudflare edge; verifying endpoint…")
                                }
                                maybeVerifyAndPublish()
                            } else if (line.contains("Unregistered tunnel connection")) {
                                val remaining = activeConnections.updateAndGet { (it - 1).coerceAtLeast(0) }
                                if (remaining == 0 && !isWarmupPass) {
                                    isConnected = false
                                    NodeLog.add("[tunnel] All edge connections dropped; verifying tunnel…")
                                    onNetworkChanged()
                                }
                            } else if (line.contains("ERR ") || line.contains("failed")) {
                                if (!isWarmupPass) NodeLog.add("[tunnel] $line")
                            }
                        }
                    }

                    warmupRefreshTask?.cancel(false)
                    warmupRefreshTask = null
                    verifyTask?.cancel(false)
                    verifyTask = null

                    val code = started.waitFor()
                    isConnected = false
                    activeConnections.set(0)
                    if (isWarmupPass) {
                        pendingInitialRefresh = false
                        skipBackoff.set(true)
                    }
                    if (wantedRunning && sessionSeq.get() == mySession) {
                        if (skipBackoff.get()) {
                            publicUrl = null
                            continue
                        }
                        NodeLog.add("[tunnel] Disconnected (exit $code); reconnecting in ${backoffMs / 1000}s…")
                        status = "reconnecting"
                        if (!useNamed) {
                            publicUrl = null
                            onStateChanged(null, "reconnecting")
                        } else {
                            onStateChanged(publicUrl, "reconnecting")
                        }
                        Thread.sleep(backoffMs)
                        backoffMs = (backoffMs * 2).coerceAtMost(30_000L)
                    }
                } catch (e: Exception) {
                    isConnected = false
                    activeConnections.set(0)
                    if (isWarmupPass) pendingInitialRefresh = false
                    if (wantedRunning && sessionSeq.get() == mySession) {
                        NodeLog.add("[tunnel] Error: ${e.message}; retrying in ${backoffMs / 1000}s…")
                        status = "reconnecting"
                        onStateChanged(null, "reconnecting")
                        try { Thread.sleep(backoffMs) } catch (_: InterruptedException) { break }
                        backoffMs = (backoffMs * 2).coerceAtMost(30_000L)
                    }
                }
            }
        }
    }

    /**
     * Called by NodeForegroundService when Android switches Wi-Fi/cellular or regains connectivity.
     * Schedules a fast end-to-end tunnel probe to recycle stale HTTP/2 streams immediately.
     */
    fun onNetworkChanged() {
        if (!wantedRunning) return
        networkCheckTask?.cancel(false)
        networkCheckTask = watchdogExec.schedule({
            runWatchdogProbe(fastRecycle = true)
        }, 4, TimeUnit.SECONDS)
    }

    private fun startWatchdog() {
        watchdogTask?.cancel(false)
        watchdogTask = watchdogExec.scheduleWithFixedDelay({
            runWatchdogProbe(fastRecycle = false)
        }, 45, 45, TimeUnit.SECONDS)
    }

    private fun probeHealth(urlStr: String, timeoutMs: Int): Boolean {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                useCaches = false
                setRequestProperty("Cache-Control", "no-cache")
                setRequestProperty("Connection", "close")
            }
            conn.responseCode in 200..299
        } catch (_: Exception) {
            false
        } finally {
            try { conn?.disconnect() } catch (_: Exception) {}
        }
    }

    private fun runWatchdogProbe(fastRecycle: Boolean) {
        if (!wantedRunning) return
        val p = proc ?: return
        if (!p.isAlive) return

        val ageMs = System.currentTimeMillis() - procStartedAtMs
        // Give a freshly started cloudflared process 30s to register before probing
        if (ageMs < 30_000L) return

        // If cloudflared never established any edge connection within 60s, recycle it
        if (activeConnections.get() <= 0 && ageMs >= 60_000L) {
            NodeLog.add("[tunnel] Watchdog: no active edge connections after ${ageMs / 1000}s; recycling cloudflared…")
            recycleCurrentProcess()
            return
        }

        val url = publicUrl ?: return
        // Only blame the tunnel if the local HTTP bridge itself is alive
        if (!probeHealth("http://127.0.0.1:$currentPort/health", 4_000)) return

        val reachable = probeHealth("$url/health", 10_000)
        if (reachable) {
            consecutiveHealthFailures.set(0)
            isConnected = true
            return
        }

        val fails = consecutiveHealthFailures.incrementAndGet()
        val threshold = if (fastRecycle) 2 else 3
        NodeLog.add("[tunnel] Watchdog: public health probe failed ($fails/$threshold)")
        if (fails >= threshold) {
            consecutiveHealthFailures.set(0)
            isConnected = false
            NodeLog.add("[tunnel] Watchdog: stale/zombie tunnel detected; restarting cloudflared…")
            recycleCurrentProcess()
        }
    }

    private fun recycleProcess(target: Process?) {
        target?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
    }

    private fun recycleCurrentProcess() {
        recycleProcess(proc)
    }

    fun stop() {
        sessionSeq.incrementAndGet()
        wantedRunning = false
        isConnected = false
        publicUrl = null
        status = "stopped"
        activeConnections.set(0)
        consecutiveHealthFailures.set(0)
        watchdogTask?.cancel(false)
        watchdogTask = null
        networkCheckTask?.cancel(false)
        networkCheckTask = null
        verifyTask?.cancel(false)
        verifyTask = null
        warmupRefreshTask?.cancel(false)
        warmupRefreshTask = null
        recycleProcess(proc)
        proc = null
    }
}

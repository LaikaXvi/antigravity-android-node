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

    @Volatile private var wantedRunning = false
    @Volatile private var proc: Process? = null
    @Volatile private var currentPort: Int = NodeForegroundService.PORT
    @Volatile private var procStartedAtMs: Long = 0L

    private val activeConnections = AtomicInteger(0)
    private val consecutiveHealthFailures = AtomicInteger(0)

    @Volatile var publicUrl: String? = null
        private set

    @Volatile var isConnected: Boolean = false
        private set

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libcloudflared.so")

    fun start(
        port: Int,
        namedToken: String = "",
        customHostname: String = "",
        onStateChanged: (String?) -> Unit
    ) {
        stop()
        if (!binaryFile.exists()) {
            NodeLog.add("[tunnel] libcloudflared.so not found in APK.")
            return
        }

        currentPort = port
        wantedRunning = true
        consecutiveHealthFailures.set(0)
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
            while (wantedRunning) {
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
                        if (useNamed) "[tunnel] Starting persistent Cloudflare Named Tunnel…"
                        else "[tunnel] Starting Cloudflare Quick Tunnel…"
                    )

                    if (useNamed && normalizedHost.isNotBlank()) {
                        publicUrl = normalizedHost
                        onStateChanged(normalizedHost)
                    }

                    activeConnections.set(0)
                    consecutiveHealthFailures.set(0)
                    procStartedAtMs = System.currentTimeMillis()
                    val started = pb.start()
                    proc = started
                    val urlRegex = Regex("https://[a-z0-9]+-[a-z0-9-]+\\.trycloudflare\\.com")

                    BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8)).use { r ->
                        while (wantedRunning) {
                            val line = r.readLine() ?: break
                            if (!useNamed) {
                                val match = urlRegex.find(line)?.value
                                if (match != null && !match.contains("://api.") && publicUrl != match) {
                                    publicUrl = match
                                    backoffMs = 2000L
                                    NodeLog.add("[tunnel] Live: $match/chat")
                                    onStateChanged(match)
                                }
                            }
                            if (line.contains("Registered tunnel connection")) {
                                val count = activeConnections.incrementAndGet()
                                isConnected = true
                                consecutiveHealthFailures.set(0)
                                backoffMs = 2000L
                                if (count == 1) {
                                    NodeLog.add("[tunnel] Connected to Cloudflare edge.")
                                }
                                onStateChanged(publicUrl)
                            } else if (line.contains("Unregistered tunnel connection")) {
                                val remaining = activeConnections.updateAndGet { (it - 1).coerceAtLeast(0) }
                                if (remaining == 0) {
                                    isConnected = false
                                    NodeLog.add("[tunnel] All edge connections dropped; verifying tunnel…")
                                    onNetworkChanged()
                                }
                            } else if (line.contains("ERR ") || line.contains("failed")) {
                                NodeLog.add("[tunnel] $line")
                            }
                        }
                    }

                    val code = started.waitFor()
                    isConnected = false
                    activeConnections.set(0)
                    if (wantedRunning) {
                        NodeLog.add("[tunnel] Disconnected (exit $code); reconnecting in ${backoffMs / 1000}s…")
                        if (!useNamed) {
                            publicUrl = null
                            onStateChanged(null)
                        }
                        Thread.sleep(backoffMs)
                        backoffMs = (backoffMs * 2).coerceAtMost(30_000L)
                    }
                } catch (e: Exception) {
                    isConnected = false
                    activeConnections.set(0)
                    if (wantedRunning) {
                        NodeLog.add("[tunnel] Error: ${e.message}; retrying in ${backoffMs / 1000}s…")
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

    private fun recycleCurrentProcess() {
        proc?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
    }

    fun stop() {
        wantedRunning = false
        isConnected = false
        publicUrl = null
        activeConnections.set(0)
        consecutiveHealthFailures.set(0)
        watchdogTask?.cancel(false)
        watchdogTask = null
        networkCheckTask?.cancel(false)
        networkCheckTask = null
        proc?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
        proc = null
    }
}

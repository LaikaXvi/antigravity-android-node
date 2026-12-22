package com.laikaxvi.atmosphere

import android.content.Context
import android.os.Build
import android.os.PowerManager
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
 * Includes automatic first-start tunnel refresh, Doze/screen-off-safe health checks
 * (never killing a live Quick Tunnel due to throttled outbound screen-off probes),
 * and automatic edge-connection recovery.
 */
class CloudflareTunnelManager(private val context: Context) {

    private val executor = Executors.newSingleThreadExecutor()
    private val watchdogExec = Executors.newScheduledThreadPool(2)
    @Volatile private var watchdogTask: ScheduledFuture<*>? = null
    @Volatile private var networkCheckTask: ScheduledFuture<*>? = null
    @Volatile private var verifyTask: ScheduledFuture<*>? = null
    @Volatile private var warmupRefreshTask: ScheduledFuture<*>? = null

    @Volatile private var wantedRunning = false
    @Volatile private var proc: Process? = null
    @Volatile private var currentPort: Int = NodeForegroundService.PORT
    @Volatile private var procStartedAtMs: Long = 0L
    @Volatile private var allConnectionsLostAtMs: Long = 0L
    @Volatile private var isNamedMode: Boolean = false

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

    private fun isScreenOffOrDoze(): Boolean {
        return try {
            val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return false
            val doze = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) pm.isDeviceIdleMode else false
            doze || !pm.isInteractive
        } catch (_: Exception) {
            false
        }
    }

    fun start(
        port: Int,
        namedToken: String = "",
        customHostname: String = "",
        refreshOnFirstStart: Boolean = false,
        onCandidateRegistered: ((String) -> Unit)? = null,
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
        allConnectionsLostAtMs = 0L
        status = if (refreshOnFirstStart) "refreshing" else "starting"
        onStateChanged(null, status)

        val useNamed = namedToken.isNotBlank()
        isNamedMode = useNamed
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
            val verifyRecycles = AtomicInteger(0)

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
                            "--edge-ip-version", "4",
                            "--retries", "10",
                            "run",
                            "--token", namedToken.trim()
                        )
                    } else {
                        listOf(
                            binaryFile.absolutePath,
                            "tunnel",
                            "--url", "http://127.0.0.1:$port",
                            "--protocol", "http2",
                            "--edge-ip-version", "4",
                            "--retries", "10",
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
                    allConnectionsLostAtMs = 0L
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
                        // Safety cap so the initial warmup refresh never stalls longer than 3s
                        warmupRefreshTask = watchdogExec.schedule({
                            if (wantedRunning && sessionSeq.get() == mySession && proc === started) {
                                triggerWarmupRecycle()
                            }
                        }, 3, TimeUnit.SECONDS)
                    }

                    fun publishLive(candidate: String, verifiedLabel: Boolean) {
                        publicUrl = candidate
                        isConnected = true
                        consecutiveHealthFailures.set(0)
                        allConnectionsLostAtMs = 0L
                        status = "live"
                        NodeLog.add(
                            if (verifiedLabel) "[tunnel] Live & verified: $candidate/chat"
                            else "[tunnel] Live: $candidate/chat"
                        )
                        onStateChanged(candidate, "live")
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

                        // When screen is off / Doze is active, publish directly after edge registration
                        // so Doze-throttled probes never loop-kill cloudflared. Always run DoH + health
                        // verification while awake (even after a recycle) so unpropagated URLs never publish.
                        if (isScreenOffOrDoze()) {
                            publishLive(candidate, verifiedLabel = false)
                            return
                        }

                        status = "verifying"
                        onStateChanged(null, "verifying")
                        verifyTask?.cancel(false)
                        verifyTask = watchdogExec.schedule({
                            if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                            if (isScreenOffOrDoze()) {
                                publishLive(candidate, verifiedLabel = false)
                                return@schedule
                            }
                            // Wait for BOTH global public DoH resolvers (dns.google + cloudflare-dns.com) to resolve
                            // brand-new *.trycloudflare.com BEFORE probing or publishing the beacon/pairing code —
                            // otherwise paired PCs hit NXDOMAIN on their first fetch and cache it for 5+ minutes!
                            if (!useNamed && candidate.contains(".trycloudflare.com")) {
                                val host = try { URL(candidate).host } catch (_: Exception) { "" }
                                if (host.isNotBlank()) {
                                    for (dnsAttempt in 1..15) {
                                        if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                                        if (isScreenOffOrDoze()) {
                                            publishLive(candidate, verifiedLabel = false)
                                            return@schedule
                                        }
                                        val gOk = probeDohARecord("https://dns.google/resolve?name=$host&type=A", 3_500)
                                        val cfOk = probeDohARecord("https://cloudflare-dns.com/dns-query?name=$host&type=A", 3_500)
                                        if (gOk && cfOk) {
                                            try { Thread.sleep(2000L) } catch (_: InterruptedException) { return@schedule }
                                            break
                                        }
                                        try { Thread.sleep(1500L) } catch (_: InterruptedException) { return@schedule }
                                    }
                                }
                            }
                            var verified = false
                            for (attempt in 1..4) {
                                if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                                if (isScreenOffOrDoze()) {
                                    publishLive(candidate, verifiedLabel = false)
                                    return@schedule
                                }
                                if (probeHealth("$candidate/health", 5_000)) {
                                    verified = true
                                    break
                                }
                                if (attempt < 4) {
                                    try { Thread.sleep(1500L) } catch (_: InterruptedException) { return@schedule }
                                }
                            }
                            if (!wantedRunning || sessionSeq.get() != mySession || proc !== started) return@schedule
                            if (verified) {
                                publishLive(candidate, verifiedLabel = true)
                            } else if (!isScreenOffOrDoze() && verifyRecycles.incrementAndGet() <= 1 &&
                                probeHealth("http://127.0.0.1:$currentPort/health", 4_000)
                            ) {
                                NodeLog.add("[tunnel] Tunnel endpoint failed health verification; refreshing once…")
                                isConnected = false
                                publicUrl = null
                                status = "refreshing"
                                onStateChanged(null, "refreshing")
                                recycleProcess(started)
                            } else {
                                // Publish registered tunnel rather than recycle-looping
                                publishLive(candidate, verifiedLabel = false)
                            }
                        }, 800L, TimeUnit.MILLISECONDS)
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
                                allConnectionsLostAtMs = 0L
                                backoffMs = 2000L
                                if (isWarmupPass) {
                                    triggerWarmupRecycle()
                                    break
                                }
                                if (count == 1) {
                                    if (publicUrl != null) {
                                        isConnected = true
                                        NodeLog.add("[tunnel] Reconnected to Cloudflare edge.")
                                    } else {
                                        NodeLog.add("[tunnel] Connected to Cloudflare edge; verifying endpoint…")
                                    }
                                }
                                maybeVerifyAndPublish()
                            } else if (line.contains("Unregistered tunnel connection")) {
                                val remaining = activeConnections.updateAndGet { (it - 1).coerceAtLeast(0) }
                                if (remaining == 0 && !isWarmupPass) {
                                    isConnected = false
                                    if (allConnectionsLostAtMs == 0L) {
                                        allConnectionsLostAtMs = System.currentTimeMillis()
                                    }
                                    NodeLog.add("[tunnel] Edge connections dropped; waiting for cloudflared auto-reconnect…")
                                    // For Named Tunnels (stable hostname), schedule a fast check when screen is on.
                                    // For Quick Tunnels, let cloudflared reconnect on the SAME URL instead of rotating it.
                                    if (useNamed && !isScreenOffOrDoze()) {
                                        onNetworkChanged()
                                    }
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
     * Schedules a fast end-to-end tunnel probe to detect 530/1033 or dropped edge connections.
     */
    fun onNetworkChanged() {
        if (!wantedRunning) return
        if (isScreenOffOrDoze() && activeConnections.get() > 0) return
        networkCheckTask?.cancel(false)
        networkCheckTask = watchdogExec.schedule({
            runWatchdogProbe(fastRecycle = true)
        }, 6, TimeUnit.SECONDS)
    }

    private fun startWatchdog() {
        watchdogTask?.cancel(false)
        watchdogTask = watchdogExec.scheduleWithFixedDelay({
            runWatchdogProbe(fastRecycle = false)
        }, 45, 45, TimeUnit.SECONDS)
    }

    private enum class ProbeResult {
        OK,
        TUNNEL_DEAD_530,
        UNREACHABLE
    }

    private fun probeHealthStatus(urlStr: String, timeoutMs: Int): ProbeResult {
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
            val code = conn.responseCode
            when {
                code in 200..299 -> ProbeResult.OK
                code == 530 -> ProbeResult.TUNNEL_DEAD_530
                else -> ProbeResult.UNREACHABLE
            }
        } catch (_: Exception) {
            ProbeResult.UNREACHABLE
        } finally {
            try { conn?.disconnect() } catch (_: Exception) {}
        }
    }

    private fun probeHealth(urlStr: String, timeoutMs: Int): Boolean =
        probeHealthStatus(urlStr, timeoutMs) == ProbeResult.OK

    private fun probeDohARecord(dohUrl: String, timeoutMs: Int): Boolean {
        var conn: HttpURLConnection? = null
        return try {
            val url = URL(dohUrl)
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                useCaches = false
                setRequestProperty("Accept", "application/dns-json")
                setRequestProperty("Connection", "close")
            }
            if (conn.responseCode !in 200..299) return false
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            body.contains("\"Status\":0") && body.contains("\"Answer\"")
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

        val now = System.currentTimeMillis()
        val ageMs = now - procStartedAtMs
        // Give a freshly started cloudflared process 30s to register before probing
        if (ageMs < 30_000L) return

        val screenOffOrDoze = isScreenOffOrDoze()
        val activeConns = activeConnections.get()

        // While screen is off or Doze is active, outbound Java HTTP probes can be throttled by Android
        // and cause false-positive timeouts. Rely on cloudflared's own edge connection counter, and
        // recycle BOTH Named and Quick tunnels if 0 connections persist for >= 90s (prevents stuck 1033).
        if (screenOffOrDoze) {
            consecutiveHealthFailures.set(0)
            if (activeConns <= 0) {
                val lostForMs = if (allConnectionsLostAtMs > 0L) now - allConnectionsLostAtMs else ageMs
                if (lostForMs >= 90_000L) {
                    NodeLog.add("[tunnel] Watchdog: 0 edge connections while idle for ${lostForMs / 1000}s; recycling cloudflared…")
                    recycleCurrentProcess()
                }
            }
            return
        }

        // If cloudflared has 0 active edge connections for an extended period, recycle it
        if (activeConns <= 0) {
            val lostForMs = if (allConnectionsLostAtMs > 0L) now - allConnectionsLostAtMs else ageMs
            val limitMs = if (isNamedMode) 45_000L else 60_000L
            if (lostForMs >= limitMs) {
                NodeLog.add("[tunnel] Watchdog: no active edge connections for ${lostForMs / 1000}s; recycling cloudflared…")
                recycleCurrentProcess()
            }
            return
        }

        val url = publicUrl ?: return
        // Only blame the tunnel if the local HTTP bridge itself is alive
        if (!probeHealth("http://127.0.0.1:$currentPort/health", 4_000)) return

        val probe = probeHealthStatus("$url/health", 10_000)
        if (probe == ProbeResult.OK) {
            consecutiveHealthFailures.set(0)
            isConnected = true
            return
        }

        // For Quick Tunnels, NEVER kill cloudflared on transient network timeouts/errors —
        // ONLY recycle when Cloudflare's edge explicitly responds HTTP 530 (Error 1033: dead tunnel).
        if (!isNamedMode && probe != ProbeResult.TUNNEL_DEAD_530) {
            consecutiveHealthFailures.set(0)
            return
        }

        val fails = consecutiveHealthFailures.incrementAndGet()
        val threshold = when {
            probe == ProbeResult.TUNNEL_DEAD_530 -> if (fastRecycle) 1 else 2
            fastRecycle -> 2
            else -> 3
        }
        val reason = if (probe == ProbeResult.TUNNEL_DEAD_530) "HTTP 530 (Error 1033)" else "probe failed"
        NodeLog.add("[tunnel] Watchdog: $reason ($fails/$threshold)")
        if (fails >= threshold) {
            consecutiveHealthFailures.set(0)
            isConnected = false
            NodeLog.add("[tunnel] Watchdog: dead/zombie tunnel detected ($reason); restarting cloudflared…")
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
        allConnectionsLostAtMs = 0L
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

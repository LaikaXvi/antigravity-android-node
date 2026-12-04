package com.laikaxvi.antigravitynode

import android.content.Context
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Manages libcloudflared.so with support for both:
 *  - Persistent Cloudflare Named Tunnels (`tunnel run --token <token>`)
 *  - Zero-config Quick Tunnels (`tunnel --url http://127.0.0.1:<port>`)
 * Automatically reconnects with exponential backoff on Wi-Fi/cellular drops.
 */
class CloudflareTunnelManager(private val context: Context) {

    private val executor = Executors.newSingleThreadExecutor()
    @Volatile private var wantedRunning = false
    @Volatile private var proc: Process? = null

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

        wantedRunning = true
        val useNamed = namedToken.isNotBlank()
        val normalizedHost = customHostname.trim().removeSuffix("/").let { h ->
            when {
                h.isBlank() -> ""
                h.startsWith("http://") || h.startsWith("https://") -> h
                else -> "https://$h"
            }
        }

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
                                isConnected = true
                                backoffMs = 2000L
                                NodeLog.add("[tunnel] Connected to Cloudflare edge.")
                                onStateChanged(publicUrl)
                            } else if (line.contains("ERR ") || line.contains("failed")) {
                                NodeLog.add("[tunnel] $line")
                            }
                        }
                    }

                    val code = started.waitFor()
                    isConnected = false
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
                    if (wantedRunning) {
                        NodeLog.add("[tunnel] Error: ${e.message}; retrying in ${backoffMs / 1000}s…")
                        try { Thread.sleep(backoffMs) } catch (_: InterruptedException) { break }
                        backoffMs = (backoffMs * 2).coerceAtMost(30_000L)
                    }
                }
            }
        }
    }

    fun stop() {
        wantedRunning = false
        isConnected = false
        publicUrl = null
        proc?.let { p ->
            try {
                p.destroy()
                if (!p.waitFor(2, TimeUnit.SECONDS)) p.destroyForcibly()
            } catch (_: Exception) {}
        }
        proc = null
    }
}

package com.laikaxvi.antigravitynode

import android.content.Context
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class CloudflareTunnelManager(private val context: Context) {

    private val executor = Executors.newSingleThreadExecutor()
    private var proc: Process? = null

    @Volatile var publicUrl: String? = null
        private set

    val binaryFile: File
        get() = File(context.applicationInfo.nativeLibraryDir, "libcloudflared.so")

    fun start(port: Int, onUrlReady: (String) -> Unit) {
        stop()
        if (!binaryFile.exists()) {
            NodeLog.add("[tunnel] libcloudflared.so not found in APK.")
            return
        }

        executor.submit {
            try {
                val pb = ProcessBuilder(
                    binaryFile.absolutePath,
                    "tunnel",
                    "--url", "http://127.0.0.1:$port",
                    "--protocol", "http2",
                    "--no-autoupdate"
                )
                pb.redirectErrorStream(true)
                val home = File(context.filesDir, "home").apply { mkdirs() }
                pb.environment()["HOME"] = home.absolutePath

                NodeLog.add("[tunnel] Starting Cloudflare HTTPS tunnel…")
                val started = pb.start()
                proc = started

                val urlRegex = Regex("https://[a-z0-9]+-[a-z0-9-]+\\.trycloudflare\\.com")
                BufferedReader(InputStreamReader(started.inputStream, Charsets.UTF_8)).use { r ->
                    while (true) {
                        val line = r.readLine() ?: break
                        val match = urlRegex.find(line)?.value
                        if (match != null && !match.contains("://api.") && publicUrl == null) {
                            publicUrl = match
                            NodeLog.add("[tunnel] Live: $match/chat")
                            onUrlReady(match)
                        } else if (line.contains("ERR ") || line.contains("Registered tunnel connection") || line.contains("trycloudflare.com")) {
                            NodeLog.add("[tunnel] $line")
                        }
                    }
                }
            } catch (e: Exception) {
                NodeLog.add("[tunnel] Error: ${e.message}")
            }
        }
    }

    fun stop() {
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

package com.laikaxvi.antigravitynode

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.webkit.JavascriptInterface
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private lateinit var agyManager: AgyProcessManager
    private lateinit var hardwareManager: DeviceHardwareManager
    private val consoleExec = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var webReady = false

    private val consoleListener: (AgyConsoleHandler.Line) -> Unit = { line ->
        runOnUiThread {
            pushConsoleLine(line)
            pushNativeState()
        }
    }

    private val periodicRefresh = object : Runnable {
        override fun run() {
            pushNativeState()
            mainHandler.postDelayed(this, 5000)
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.parseColor("#0F1115")
        window.navigationBarColor = Color.parseColor("#0F1115")

        agyManager = AgyProcessManager(this)
        hardwareManager = DeviceHardwareManager(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 100)
        }

        // Auto-start the node service so the chat UI works immediately on open
        if (!NodeForegroundService.isRunning) {
            ContextCompat.startForegroundService(
                this,
                Intent(this, NodeForegroundService::class.java)
            )
        }

        webView = WebView(this).apply {
            setBackgroundColor(Color.parseColor("#0F1115"))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            addJavascriptInterface(AndroidNodeBridge(), "AndroidNode")
            webViewClient = object : WebViewClient() {
                override fun onPageFinished(view: WebView?, url: String?) {
                    webReady = true
                    pushNativeState()
                    for (line in AgyConsoleHandler.snapshot()) {
                        pushConsoleLine(line)
                    }
                }
            }
            loadUrl("file:///android_asset/app.html")
        }
        setContentView(webView)
    }

    override fun onStart() {
        super.onStart()
        AgyConsoleHandler.subscribe(consoleListener)
        mainHandler.post(periodicRefresh)
    }

    override fun onStop() {
        mainHandler.removeCallbacks(periodicRefresh)
        AgyConsoleHandler.unsubscribe(consoleListener)
        super.onStop()
    }

    private fun pushConsoleLine(line: AgyConsoleHandler.Line) {
        if (!webReady) return
        val jsHtml = JSONObject.quote(line.html)
        val jsCls = JSONObject.quote(line.cssClass)
        webView.evaluateJavascript("window.appendConsoleLine($jsHtml, $jsCls);", null)
    }

    private fun pushNativeState() {
        if (!webReady) return
        val tel = hardwareManager.getTelemetry()
        tel.put("port", NodeForegroundService.PORT)
        tel.put("token", NodeForegroundService.getOrCreateToken(this))
        tel.put("skipPermissions", NodeForegroundService.getSkipPermissions(this))
        tel.put("cfToken", NodeForegroundService.getCloudflareToken(this))
        tel.put("cfHostname", NodeForegroundService.getCloudflareHostname(this))
        webView.evaluateJavascript("window.applyNativeState(${tel});", null)
    }

    inner class AndroidNodeBridge {
        @JavascriptInterface
        fun requestStateRefresh() {
            runOnUiThread { pushNativeState() }
        }

        @JavascriptInterface
        fun toggleNode() {
            runOnUiThread {
                if (NodeForegroundService.isRunning) {
                    startService(Intent(this@MainActivity, NodeForegroundService::class.java).apply {
                        action = NodeForegroundService.ACTION_STOP
                    })
                } else {
                    ContextCompat.startForegroundService(
                        this@MainActivity,
                        Intent(this@MainActivity, NodeForegroundService::class.java)
                    )
                }
                mainHandler.postDelayed({ pushNativeState() }, 400)
            }
        }

        @JavascriptInterface
        fun startSignIn() {
            NodeLog.add("Starting Google AI Ultra auth flow…")
            agyManager.triggerAuthFlow(
                onUrl = { url ->
                    runOnUiThread {
                        try {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                        } catch (_: Exception) {
                            NodeLog.add("Open URL manually: $url")
                        }
                    }
                },
                onDone = { msg -> NodeLog.add(msg) }
            )
        }

        @JavascriptInterface
        fun setSkipPermissions(enabled: Boolean) {
            NodeForegroundService.setSkipPermissions(this@MainActivity, enabled)
            NodeLog.add("Auto-approve tools: $enabled")
            agyManager.closeProcess()
            runOnUiThread { pushNativeState() }
        }

        @JavascriptInterface
        fun saveTunnelConfig(token: String, hostname: String) {
            NodeForegroundService.saveCloudflareConfig(this@MainActivity, token, hostname)
            NodeLog.add(
                if (token.isNotBlank()) "Saved persistent Cloudflare Named Tunnel — reconnecting…"
                else "Switched back to Cloudflare Quick Tunnel — reconnecting…"
            )
            runOnUiThread {
                if (NodeForegroundService.isRunning) {
                    startService(Intent(this@MainActivity, NodeForegroundService::class.java).apply {
                        action = NodeForegroundService.ACTION_RESTART_TUNNEL
                    })
                }
                Toast.makeText(this@MainActivity, "Tunnel config saved", Toast.LENGTH_SHORT).show()
                mainHandler.postDelayed({ pushNativeState() }, 500)
            }
        }

        @JavascriptInterface
        fun requestBatteryExempt() {
            runOnUiThread {
                try {
                    val intent = Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)
                    startActivity(intent)
                } catch (_: Exception) {
                    Toast.makeText(this@MainActivity, "Open Android Battery settings manually", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun copyPairing(asJson: Boolean) {
            val ep = NodeForegroundService.currentEndpoint()
            val tok = NodeForegroundService.getOrCreateToken(this@MainActivity)
            val text = if (asJson) {
                JSONObject().put("endpointUrl", ep).put("apiKey", tok).put("adapter", "http").toString(2)
            } else {
                "$ep\nToken: $tok"
            }
            copyText(text, if (asJson) "Copied JSON config" else "Copied $ep")
        }

        @JavascriptInterface
        fun copyText(text: String, toastMsg: String) {
            runOnUiThread {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("Antigravity Node", text))
                Toast.makeText(this@MainActivity, toastMsg, Toast.LENGTH_SHORT).show()
            }
        }

        @JavascriptInterface
        fun onConsoleInput(rawText: String) {
            val text = rawText.trim()
            AgyConsoleHandler.emitUserEcho(text)
            if (agyManager.hasActiveAuthPty()) {
                agyManager.sendAuthInput(text)
                return
            }
            if (text.isEmpty()) return
            consoleExec.submit {
                try {
                    when {
                        text.equals("/models", ignoreCase = true) -> {
                            val models = agyManager.listModels(force = true)
                            if (models.isEmpty()) AgyConsoleHandler.emitRaw("No models returned.", "line-err")
                            else models.forEach { (id, label) -> AgyConsoleHandler.emitRaw("  • $label ($id)") }
                        }
                        text.equals("/reload", ignoreCase = true) || text.equals("/reset", ignoreCase = true) -> {
                            agyManager.closeProcess()
                            AgyConsoleHandler.emitRaw("Reloaded warm agy session.", "line-ok")
                        }
                        text.startsWith("/agy") -> {
                            val rawArgs = text.removePrefix("/agy").trim()
                            val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
                            AgyConsoleHandler.emitRaw(agyManager.runDirectCli(argsList))
                        }
                        else -> {
                            val res = agyManager.runTurn(text, null) { ev ->
                                val st = ev.optString("status")
                                if (st.isNotBlank()) AgyConsoleHandler.emitRaw("… $st", "line-sys")
                            }
                            AgyConsoleHandler.emitRaw(res.optString("reply"))
                        }
                    }
                } catch (e: Exception) {
                    AgyConsoleHandler.emitRaw("Error: ${e.message}", "line-err")
                }
            }
        }

        @JavascriptInterface
        fun onConsoleCtrlC() {
            AgyConsoleHandler.emitUserEcho("^C")
            if (agyManager.hasActiveAuthPty()) agyManager.sendAuthCtrlC()
            else {
                agyManager.closeProcess()
                AgyConsoleHandler.emitRaw("Stopped active agy process.", "line-sys")
            }
        }

        @JavascriptInterface
        fun openUrl(url: String) {
            runOnUiThread {
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                } catch (_: Exception) {
                    Toast.makeText(this@MainActivity, "Cannot open URL", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }
}

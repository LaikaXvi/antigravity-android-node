package com.laikaxvi.antigravitynode

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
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
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.color.DynamicColors
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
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
        DynamicColors.applyToActivityIfAvailable(this)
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

    override fun onResume() {
        super.onResume()
        pushNativeState()
    }

    override fun onStop() {
        mainHandler.removeCallbacks(periodicRefresh)
        AgyConsoleHandler.unsubscribe(consoleListener)
        super.onStop()
    }

    private fun hexColor(resId: Int, fallback: String): String {
        return try {
            val c = ContextCompat.getColor(this, resId)
            String.format("#%06X", 0xFFFFFF and c)
        } catch (_: Exception) {
            fallback
        }
    }

    private fun readMaterialYouPalette(): JSONObject {
        val isDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        val out = JSONObject()
        out.put("supported", Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
        out.put("isSystemDark", isDark)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val dark = JSONObject().apply {
                put("bg", hexColor(android.R.color.system_neutral1_900, "#131314"))
                put("surface", hexColor(android.R.color.system_neutral1_800, "#1E1F20"))
                put("surface2", hexColor(android.R.color.system_neutral2_800, "#282A2C"))
                put("border", hexColor(android.R.color.system_neutral2_700, "#33363B"))
                put("text", hexColor(android.R.color.system_neutral1_50, "#E3E3E3"))
                put("muted", hexColor(android.R.color.system_neutral2_300, "#9AA0A6"))
                put("accent", hexColor(android.R.color.system_accent1_200, "#8AB4F8"))
                put("accent2", hexColor(android.R.color.system_accent3_200, "#C58AF9"))
                put("accentFg", hexColor(android.R.color.system_accent1_900, "#0B192C"))
                put("userBg", hexColor(android.R.color.system_accent1_700, "#284B7A"))
                put("userBg2", hexColor(android.R.color.system_accent3_700, "#4B3B7A"))
                put("userFg", hexColor(android.R.color.system_accent1_50, "#F1F3F4"))
            }
            val light = JSONObject().apply {
                put("bg", hexColor(android.R.color.system_neutral1_10, "#FAF9FC"))
                put("surface", hexColor(android.R.color.system_neutral1_50, "#F0EFF4"))
                put("surface2", hexColor(android.R.color.system_neutral2_100, "#E4E2EC"))
                put("border", hexColor(android.R.color.system_neutral2_200, "#D0CEDB"))
                put("text", hexColor(android.R.color.system_neutral1_900, "#1B1B1F"))
                put("muted", hexColor(android.R.color.system_neutral2_600, "#5F6368"))
                put("accent", hexColor(android.R.color.system_accent1_600, "#1A73E8"))
                put("accent2", hexColor(android.R.color.system_accent3_600, "#7B4BA8"))
                put("accentFg", hexColor(android.R.color.system_neutral1_0, "#FFFFFF"))
                put("userBg", hexColor(android.R.color.system_accent1_600, "#1A73E8"))
                put("userBg2", hexColor(android.R.color.system_accent3_500, "#8A56C2"))
                put("userFg", hexColor(android.R.color.system_neutral1_0, "#FFFFFF"))
            }
            out.put("dark", dark)
            out.put("light", light)
            out.put("swatches", org.json.JSONArray().apply {
                put(hexColor(android.R.color.system_accent1_400, "#8AB4F8"))
                put(hexColor(android.R.color.system_accent2_400, "#78D9EC"))
                put(hexColor(android.R.color.system_accent3_400, "#C58AF9"))
                put(hexColor(android.R.color.system_neutral1_800, "#1E1F20"))
            })
        }
        return out
    }

    private fun pushConsoleLine(line: AgyConsoleHandler.Line) {
        if (!webReady) return
        val jsHtml = JSONObject.quote(line.html)
        val jsCls = JSONObject.quote(line.cssClass)
        webView.evaluateJavascript("window.appendConsoleLine($jsHtml, $jsCls);", null)
    }

    private var cachedQrKey: String = ""
    private var cachedQrDataUrl: String = ""

    private fun pushNativeState() {
        if (!webReady) return
        val tel = hardwareManager.getTelemetry()
        val ep = NodeForegroundService.currentEndpoint()
        val tok = NodeForegroundService.getOrCreateToken(this)
        val pairUrl = PairingHelper.buildPairUrl(ep, tok)
        val pairCode = PairingHelper.buildPairCode(ep, tok)
        if (pairUrl != cachedQrKey) {
            cachedQrKey = pairUrl
            cachedQrDataUrl = try {
                PairingHelper.generateQrDataUrl(pairUrl, 340)
            } catch (_: Exception) {
                ""
            }
        }
        tel.put("port", NodeForegroundService.PORT)
        tel.put("token", tok)
        tel.put("pairCode", pairCode)
        tel.put("pairUrl", pairUrl)
        tel.put("qrDataUrl", cachedQrDataUrl)
        tel.put("skipPermissions", NodeForegroundService.getSkipPermissions(this))
        tel.put("cfToken", NodeForegroundService.getCloudflareToken(this))
        tel.put("cfHostname", NodeForegroundService.getCloudflareHostname(this))
        tel.put("targetMode", NodeForegroundService.getTargetMode(this))
        tel.put("remoteEndpoint", NodeForegroundService.getRemoteEndpoint(this))
        tel.put("remoteToken", NodeForegroundService.getRemoteToken(this))
        tel.put("materialYou", readMaterialYouPalette())
        webView.evaluateJavascript("window.applyNativeState(${tel});", null)
    }

    inner class AndroidNodeBridge {
        @JavascriptInterface
        fun setSystemBars(bgHex: String, isLight: Boolean) {
            runOnUiThread {
                try {
                    val color = Color.parseColor(bgHex)
                    window.statusBarColor = color
                    window.navigationBarColor = color
                    webView.setBackgroundColor(color)
                    val ctrl = WindowInsetsControllerCompat(window, window.decorView)
                    ctrl.isAppearanceLightStatusBars = isLight
                    ctrl.isAppearanceLightNavigationBars = isLight
                } catch (_: Exception) {}
            }
        }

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
        fun copyPairCode() {
            val ep = NodeForegroundService.currentEndpoint()
            val tok = NodeForegroundService.getOrCreateToken(this@MainActivity)
            copyText(PairingHelper.buildPairCode(ep, tok), "Copied agpair:// code")
        }

        @JavascriptInterface
        fun scanNodeQr() {
            runOnUiThread {
                try {
                    val scanner = GmsBarcodeScanning.getClient(this@MainActivity)
                    scanner.startScan()
                        .addOnSuccessListener { barcode ->
                            val raw = barcode.rawValue ?: ""
                            pairFromCode(raw)
                        }
                        .addOnFailureListener { e ->
                            Toast.makeText(
                                this@MainActivity,
                                "QR scan unavailable (${e.message}); paste agpair:// code instead.",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                } catch (e: Exception) {
                    Toast.makeText(this@MainActivity, "Scanner error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun pairFromCode(raw: String) {
            val parsed = PairingHelper.parsePairingString(raw)
            runOnUiThread {
                if (parsed == null) {
                    Toast.makeText(this@MainActivity, "Invalid pairing QR or code", Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                NodeForegroundService.saveRemoteNode(this@MainActivity, parsed.first, parsed.second)
                NodeLog.add("Paired to remote node: ${parsed.first}")
                Toast.makeText(this@MainActivity, "Paired to remote node!", Toast.LENGTH_SHORT).show()
                pushNativeState()
            }
        }

        @JavascriptInterface
        fun setTargetMode(mode: String) {
            val clean = if (mode == "remote") "remote" else "local"
            NodeForegroundService.setTargetMode(this@MainActivity, clean)
            runOnUiThread {
                Toast.makeText(
                    this@MainActivity,
                    if (clean == "remote") "Chat target: Remote Node" else "Chat target: This Device",
                    Toast.LENGTH_SHORT
                ).show()
                pushNativeState()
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

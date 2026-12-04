package com.laikaxvi.antigravitynode

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var endpointText: TextView
    private lateinit var tokenText: TextView
    private lateinit var toggleBtn: Button
    private lateinit var terminalWebView: WebView
    private lateinit var agyManager: AgyProcessManager
    private val consoleExec = Executors.newSingleThreadExecutor()
    @Volatile private var webReady = false

    private val consoleListener: (AgyConsoleHandler.Line) -> Unit = { line ->
        runOnUiThread {
            pushLineToWebView(line)
            refreshStatus()
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        agyManager = AgyProcessManager(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 100)
        }

        val token = NodeForegroundService.getOrCreateToken(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0F1115"))
            setPadding(28, 44, 28, 24)
        }

        val title = TextView(this).apply {
            text = "Antigravity Android Node"
            textSize = 18f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#E6E8EC"))
        }

        statusText = TextView(this).apply {
            textSize = 12.5f
            setTextColor(Color.parseColor("#8AB4F8"))
            setPadding(0, 4, 0, 10)
        }

        endpointText = TextView(this).apply {
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.parseColor("#E6E8EC"))
            setPadding(0, 2, 0, 4)
        }

        tokenText = TextView(this).apply {
            text = "Token: $token"
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.parseColor("#8E96A4"))
            setPadding(0, 0, 0, 10)
        }

        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }

        toggleBtn = Button(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener {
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
                postDelayed({ refreshStatus() }, 350)
            }
        }

        val copyTokenBtn = Button(this).apply {
            text = "Copy"
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.7f)
            setOnClickListener {
                val ep = NodeForegroundService.currentEndpoint()
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("Antigravity Node", "$ep\nToken: $token"))
                Toast.makeText(this@MainActivity, "Copied $ep", Toast.LENGTH_SHORT).show()
            }
        }

        val authBtn = Button(this).apply {
            text = "Sign In"
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 0.8f)
            setOnClickListener {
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
        }

        btnRow.addView(toggleBtn)
        btnRow.addView(copyTokenBtn)
        btnRow.addView(authBtn)

        val skipPermsCheck = CheckBox(this).apply {
            text = "Auto-approve tools (unattended self-extension)"
            textSize = 12f
            setTextColor(Color.parseColor("#C4CBD6"))
            isChecked = NodeForegroundService.getSkipPermissions(this@MainActivity)
            setOnCheckedChangeListener { _, checked ->
                NodeForegroundService.setSkipPermissions(this@MainActivity, checked)
                NodeLog.add("Auto-approve tools: $checked")
                agyManager.closeProcess()
            }
        }

        terminalWebView = WebView(this).apply {
            setBackgroundColor(Color.parseColor("#0D1016"))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            addJavascriptInterface(ConsoleJsBridge(), "AndroidConsole")
            webViewClient = object : WebViewClient() {
                override fun onPageFinished(view: WebView?, url: String?) {
                    webReady = true
                    val existing = AgyConsoleHandler.snapshot()
                    if (existing.isEmpty()) {
                        AgyConsoleHandler.emitRaw(
                            "AGY Console ready. libagy.so=${agyManager.binaryFile.exists()}, libpy3.so=${agyManager.pythonRuntime.pythonBin.exists()}",
                            "line-sys"
                        )
                    } else {
                        for (l in existing) pushLineToWebView(l)
                    }
                }
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            ).apply { topMargin = 8 }
            loadUrl("file:///android_asset/terminal.html")
        }

        root.addView(title)
        root.addView(statusText)
        root.addView(endpointText)
        root.addView(tokenText)
        root.addView(btnRow)
        root.addView(skipPermsCheck)
        root.addView(terminalWebView)
        setContentView(root)

        refreshStatus()
    }

    override fun onStart() {
        super.onStart()
        AgyConsoleHandler.subscribe(consoleListener)
        refreshStatus()
    }

    override fun onStop() {
        AgyConsoleHandler.unsubscribe(consoleListener)
        super.onStop()
    }

    private fun pushLineToWebView(line: AgyConsoleHandler.Line) {
        if (!webReady) return
        val jsHtml = JSONObject.quote(line.html)
        val jsCls = JSONObject.quote(line.cssClass)
        terminalWebView.evaluateJavascript("window.appendHtmlLine($jsHtml, $jsCls);", null)
    }

    private fun refreshStatus() {
        val running = NodeForegroundService.isRunning
        val binOk = agyManager.binaryFile.exists()
        statusText.text = buildString {
            append(if (running) "● Running" else "○ Stopped")
            append("  •  agy: ")
            append(if (binOk) "ok" else "missing")
            append("  •  py3: ")
            append(if (agyManager.pythonRuntime.pythonBin.exists()) "ok" else "missing")
        }
        toggleBtn.text = if (running) "Stop" else "Start"
        endpointText.text = "Endpoint: ${NodeForegroundService.currentEndpoint()}"
    }

    inner class ConsoleJsBridge {
        @JavascriptInterface
        fun onUserInput(rawText: String) {
            val text = rawText.trim()
            AgyConsoleHandler.emitUserEcho(text)

            // Route directly to active auth PTY if signing in
            if (agyManager.hasActiveAuthPty()) {
                agyManager.sendAuthInput(text)
                return
            }

            if (text.isEmpty()) return
            consoleExec.submit {
                try {
                    when (text.lowercase()) {
                        "/models" -> {
                            val models = agyManager.listModels(force = true)
                            if (models.isEmpty()) {
                                AgyConsoleHandler.emitRaw("No models returned (sign in first).", "line-err")
                            } else {
                                for ((id, label) in models) {
                                    AgyConsoleHandler.emitRaw("  • $label ($id)")
                                }
                            }
                        }
                        "/reload", "/reset" -> {
                            agyManager.closeProcess()
                            AgyConsoleHandler.emitRaw("Reloaded warm agy session.", "line-ok")
                        }
                        else -> {
                            val res = agyManager.runTurn(text, null) { ev ->
                                val status = ev.optString("status")
                                if (status.isNotBlank()) AgyConsoleHandler.emitRaw("… $status", "line-sys")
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
        fun onCtrlC() {
            AgyConsoleHandler.emitUserEcho("^C")
            if (agyManager.hasActiveAuthPty()) {
                agyManager.sendAuthCtrlC()
            } else {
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

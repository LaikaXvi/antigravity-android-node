package com.laikaxvi.antigravitynode

import android.Manifest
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
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var endpointText: TextView
    private lateinit var tokenText: TextView
    private lateinit var logText: TextView
    private lateinit var toggleBtn: Button
    private lateinit var agyManager: AgyProcessManager

    private val logListener: () -> Unit = {
        runOnUiThread {
            logText.text = NodeLog.dump()
            refreshStatus()
        }
    }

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
        val endpoint = "http://${NodeForegroundService.getLanIp()}:${NodeForegroundService.PORT}/chat"

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0F1115"))
            setPadding(40, 56, 40, 40)
        }

        val title = TextView(this).apply {
            text = "Antigravity Android Node"
            textSize = 20f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.parseColor("#E6E8EC"))
        }

        statusText = TextView(this).apply {
            textSize = 13f
            setTextColor(Color.parseColor("#8AB4F8"))
            setPadding(0, 8, 0, 20)
        }

        endpointText = TextView(this).apply {
            text = "Endpoint: $endpoint"
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.parseColor("#E6E8EC"))
            setPadding(0, 4, 0, 8)
        }

        tokenText = TextView(this).apply {
            text = "Bearer Token: $token"
            textSize = 12f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.parseColor("#8E96A4"))
            setPadding(0, 0, 0, 16)
        }

        toggleBtn = Button(this).apply {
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
            text = "Copy Endpoint + Token"
            setOnClickListener {
                val ep = NodeForegroundService.currentEndpoint()
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("Antigravity Node", "$ep\nToken: $token"))
                Toast.makeText(this@MainActivity, "Copied $ep", Toast.LENGTH_SHORT).show()
            }
        }

        val authBtn = Button(this).apply {
            text = "Sign in to Google AI Ultra (agy)"
            setOnClickListener {
                NodeLog.add("Starting Google AI Ultra auth check…")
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

        val skipPermsCheck = CheckBox(this).apply {
            text = "Auto-approve tools (unattended self-extension)"
            setTextColor(Color.parseColor("#E6E8EC"))
            isChecked = NodeForegroundService.getSkipPermissions(this@MainActivity)
            setPadding(0, 10, 0, 10)
            setOnCheckedChangeListener { _, checked ->
                NodeForegroundService.setSkipPermissions(this@MainActivity, checked)
                NodeLog.add("Auto-approve tools: $checked (reloading on next turn)")
                agyManager.closeProcess()
            }
        }

        val authInputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 8, 0, 8)
        }

        val authCodeInput = EditText(this).apply {
            hint = "Optional: paste auth code / press Send"
            setTextColor(Color.parseColor("#E6E8EC"))
            setHintTextColor(Color.parseColor("#6E7685"))
            setBackgroundColor(Color.parseColor("#161920"))
            setPadding(20, 14, 20, 14)
            textSize = 12.5f
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }

        val sendCodeBtn = Button(this).apply {
            text = "Send"
            setOnClickListener {
                val value = authCodeInput.text.toString().trim()
                agyManager.sendAuthInput(value)
                authCodeInput.setText("")
            }
        }

        authInputRow.addView(authCodeInput)
        authInputRow.addView(sendCodeBtn)

        logText = TextView(this).apply {
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
            setTextColor(Color.parseColor("#A8B0BE"))
            setPadding(20, 20, 20, 20)
            setBackgroundColor(Color.parseColor("#161920"))
            text = NodeLog.dump().ifEmpty {
                "Binary present: ${agyManager.binaryFile.exists()}\nTap Start Node to begin."
            }
        }

        val logScroll = ScrollView(this).apply {
            addView(logText)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            ).apply { topMargin = 20 }
        }

        root.addView(title)
        root.addView(statusText)
        root.addView(endpointText)
        root.addView(tokenText)
        root.addView(toggleBtn)
        root.addView(copyTokenBtn)
        root.addView(authBtn)
        root.addView(skipPermsCheck)
        root.addView(authInputRow)
        root.addView(logScroll)
        setContentView(root)

        refreshStatus()
    }

    override fun onStart() {
        super.onStart()
        NodeLog.subscribe(logListener)
        refreshStatus()
    }

    override fun onStop() {
        NodeLog.unsubscribe(logListener)
        super.onStop()
    }

    private fun refreshStatus() {
        val running = NodeForegroundService.isRunning
        val binOk = agyManager.binaryFile.exists()
        statusText.text = buildString {
            append(if (running) "● Running" else "○ Stopped")
            append("  •  libagy.so: ")
            append(if (binOk) "installed" else "missing")
        }
        toggleBtn.text = if (running) "Stop Node" else "Start Node"
        endpointText.text = "Endpoint: ${NodeForegroundService.currentEndpoint()}"
    }
}

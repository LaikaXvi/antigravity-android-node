package com.laikaxvi.antigravitynode

import android.app.ActivityManager
import android.app.AlertDialog
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.text.Spannable
import android.text.SpannableStringBuilder
import android.text.TextUtils
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.GravityCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.drawerlayout.widget.DrawerLayout
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure native Android UI controller (zero WebView allocation -> ~150-220 MB RAM reclaimed).
 *
 * Directly observes in-process NodeForegroundService runtime objects (LocalGgufAgent, LocalGgufManager,
 * AgyProcessManager, NodeConversationStore, DeviceHardwareManager, AgyConsoleHandler) with zero
 * localhost HTTP/SSE loopback overhead.
 */
class NativeChatController(
    private val activity: AppCompatActivity,
    private val hardware: DeviceHardwareManager,
    private val onPickAttachments: () -> Unit,
    private val onRequestStorageAccess: () -> Unit,
    private val onToggleNodeService: () -> Unit,
    private val onSwitchToWebUi: () -> Unit
) {

    data class Palette(
        val bg: Int,
        val surface: Int,
        val surface2: Int,
        val border: Int,
        val text: Int,
        val muted: Int,
        val accent: Int,
        val accent2: Int,
        val accentFg: Int,
        val userBg: Int,
        val userBg2: Int,
        val userFg: Int,
        val ok: Int,
        val warn: Int,
        val err: Int
    )

    data class PhaseItem(
        val id: String,
        var status: String,
        var label: String,
        var startedAt: Long = System.currentTimeMillis(),
        var durationMs: Long? = null
    )

    data class ToolItem(
        val name: String,
        var status: String,
        var label: String,
        var args: JSONObject = JSONObject(),
        var output: String = "",
        var startedAt: Long = System.currentTimeMillis(),
        var durationMs: Long? = null,
        var detailOpen: Boolean = false
    )

    data class ChatMsg(
        val id: String = UUID.randomUUID().toString(),
        val role: String, // "user" | "assistant"
        var content: String,
        var status: String = "",
        var createdAt: Long = System.currentTimeMillis(),
        var startedAt: Long = System.currentTimeMillis(),
        var completedAt: Long = 0L,
        var durationMs: Long = 0L,
        var isError: Boolean = false,
        var workExpanded: Boolean? = null,
        val phases: MutableList<PhaseItem> = mutableListOf(),
        val tools: MutableList<ToolItem> = mutableListOf()
    )

    data class PendingAttachment(
        val name: String,
        val mimeType: String,
        val bytes: ByteArray
    )

    data class ModelOption(
        val id: String,
        val label: String,
        val isLocalGguf: Boolean
    )

    private val prefs = activity.getSharedPreferences("antigravity_native_ui", Context.MODE_PRIVATE)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val turnExec = Executors.newSingleThreadExecutor()
    private val bgExec = Executors.newCachedThreadPool()

    private val palette: Palette = buildPalette()
    private val monoTypeface: Typeface = loadMonoFont()

    private val messages = mutableListOf<ChatMsg>()
    private val pendingAttachments = mutableListOf<PendingAttachment>()
    private val availableModels = mutableListOf<ModelOption>()

    private var activeConversationId: String? = null
    private var activeModelId: String = prefs.getString("selected_model_id", "") ?: ""
    private var activeModelLabel: String = prefs.getString("selected_model_label", "Select model") ?: "Select model"
    private var activeCancelFlag: AtomicBoolean? = null
    @Volatile private var turnInFlight = false
    @Volatile private var pendingDeltaUi = false
    private var streamingMsgIndex = -1

    // Root views
    private lateinit var drawerLayout: DrawerLayout
    private lateinit var titleText: TextView
    private lateinit var subtitleText: TextView
    private lateinit var engineDot: View
    private lateinit var engineStripText: TextView
    private lateinit var engineStripBadge: TextView
    private lateinit var emptyStateLayout: LinearLayout
    private lateinit var chatRecycler: RecyclerView
    private lateinit var chatAdapter: ChatAdapter
    private lateinit var attachRow: LinearLayout
    private lateinit var modelChip: TextView
    private lateinit var inputEdit: EditText
    private lateinit var sendBtn: TextView

    // Drawer views
    private lateinit var drawerNodeStatus: TextView
    private lateinit var drawerEndpointText: TextView
    private lateinit var drawerHardwareText: TextView
    private lateinit var drawerEngineSummary: TextView
    private lateinit var drawerProfileBtn: TextView
    private lateinit var drawerBackendBtn: TextView
    private lateinit var drawerGpuSwitch: Switch
    private lateinit var drawerConvList: LinearLayout

    // Live console dialog state
    private var consoleDialog: Dialog? = null
    private var consoleAdapter: ConsoleAdapter? = null
    private var consoleRecycler: RecyclerView? = null
    private val consoleLines = mutableListOf<AgyConsoleHandler.Line>()

    private val consoleListener: (AgyConsoleHandler.Line) -> Unit = { line ->
        mainHandler.post {
            consoleLines.add(line)
            if (consoleLines.size > 400) consoleLines.removeAt(0)
            consoleAdapter?.notifyDataSetChanged()
            consoleRecycler?.let { rv ->
                if (consoleLines.isNotEmpty()) rv.scrollToPosition(consoleLines.size - 1)
            }
        }
    }

    private val telemetryTicker = object : Runnable {
        override fun run() {
            refreshTelemetryAndEngineStrip()
            if (turnInFlight && streamingMsgIndex in messages.indices) {
                chatAdapter.notifyItemChanged(streamingMsgIndex, PAYLOAD_STATUS)
            }
            mainHandler.postDelayed(this, 1500L)
        }
    }

    companion object {
        private const val PAYLOAD_DELTA = "delta"
        private const val PAYLOAD_STATUS = "status"
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), activity.resources.displayMetrics).toInt()

    private fun loadMonoFont(): Typeface {
        return try {
            Typeface.createFromAsset(activity.assets, "FiraCode-VF.woff2")
        } catch (_: Exception) {
            Typeface.MONOSPACE
        }
    }

    private fun resColor(resId: Int, fallbackHex: String): Int {
        return try {
            ContextCompat.getColor(activity, resId)
        } catch (_: Exception) {
            Color.parseColor(fallbackHex)
        }
    }

    private fun buildPalette(): Palette {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Palette(
                bg = resColor(android.R.color.system_neutral1_900, "#0F1115"),
                surface = resColor(android.R.color.system_neutral1_800, "#171A21"),
                surface2 = resColor(android.R.color.system_neutral2_800, "#21252F"),
                border = resColor(android.R.color.system_neutral2_700, "#2E3440"),
                text = resColor(android.R.color.system_neutral1_50, "#E6E8EC"),
                muted = resColor(android.R.color.system_neutral2_300, "#9AA0A6"),
                accent = resColor(android.R.color.system_accent1_200, "#8AB4F8"),
                accent2 = resColor(android.R.color.system_accent3_200, "#C58AF9"),
                accentFg = resColor(android.R.color.system_accent1_900, "#0B192C"),
                userBg = resColor(android.R.color.system_accent1_700, "#284B7A"),
                userBg2 = resColor(android.R.color.system_accent3_700, "#4B3B7A"),
                userFg = resColor(android.R.color.system_accent1_50, "#F1F3F4"),
                ok = Color.parseColor("#34D399"),
                warn = Color.parseColor("#FBBF24"),
                err = Color.parseColor("#FB7185")
            )
        } else {
            Palette(
                bg = Color.parseColor("#0F1115"),
                surface = Color.parseColor("#171A21"),
                surface2 = Color.parseColor("#21252F"),
                border = Color.parseColor("#2E3440"),
                text = Color.parseColor("#E6E8EC"),
                muted = Color.parseColor("#9AA0A6"),
                accent = Color.parseColor("#8AB4F8"),
                accent2 = Color.parseColor("#C58AF9"),
                accentFg = Color.parseColor("#0B192C"),
                userBg = Color.parseColor("#284B7A"),
                userBg2 = Color.parseColor("#4B3B7A"),
                userFg = Color.parseColor("#F1F3F4"),
                ok = Color.parseColor("#34D399"),
                warn = Color.parseColor("#FBBF24"),
                err = Color.parseColor("#FB7185")
            )
        }
    }

    private fun roundedBg(fill: Int, radiusDp: Int, strokeColor: Int = Color.TRANSPARENT, strokeDp: Int = 0): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(fill)
            if (strokeDp > 0 && strokeColor != Color.TRANSPARENT) {
                setStroke(dp(strokeDp), strokeColor)
            }
        }
    }

    private fun gradientBg(c1: Int, c2: Int, radiusDp: Int): GradientDrawable {
        return GradientDrawable(GradientDrawable.Orientation.TL_BR, intArrayOf(c1, c2)).apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
        }
    }

    fun buildRootView(): View {
        @Suppress("DEPRECATION")
        activity.window.statusBarColor = palette.bg
        @Suppress("DEPRECATION")
        activity.window.navigationBarColor = palette.bg
        WindowInsetsControllerCompat(activity.window, activity.window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }

        drawerLayout = DrawerLayout(activity).apply {
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setBackgroundColor(palette.bg)
        }

        val mainCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = DrawerLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setBackgroundColor(palette.bg)
        }

        // Apply system bar + IME insets smoothly so composer rides directly above keyboard
        ViewCompat.setOnApplyWindowInsetsListener(mainCol) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            val bottomPad = maxOf(sys.bottom, ime.bottom)
            v.setPadding(sys.left, sys.top, sys.right, bottomPad)
            insets
        }

        mainCol.addView(buildTopBar())
        mainCol.addView(buildEngineStrip())

        // Chat area (RecyclerView + Empty State overlay)
        val chatFrame = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        }

        chatAdapter = ChatAdapter()
        chatRecycler = RecyclerView(activity).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            layoutManager = LinearLayoutManager(activity).apply { stackFromEnd = false }
            adapter = chatAdapter
            itemAnimator = null // zero flicker during 12+ tok/s streaming
            clipToPadding = false
            setPadding(dp(12), dp(8), dp(12), dp(12))
        }
        chatFrame.addView(chatRecycler)

        emptyStateLayout = buildEmptyState()
        chatFrame.addView(emptyStateLayout)
        mainCol.addView(chatFrame)

        mainCol.addView(buildComposer())

        drawerLayout.addView(mainCol)
        drawerLayout.addView(buildDrawer())

        // Load initial models & most recent conversation once service runtime comes online
        waitForRuntimeAndInit()
        return drawerLayout
    }

    private fun buildTopBar(): View {
        val bar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(10), dp(10), dp(10), dp(8))
            setBackgroundColor(palette.bg)
        }

        val menuBtn = iconPill("☰") {
            refreshDrawerContent()
            drawerLayout.openDrawer(GravityCompat.START)
        }
        bar.addView(menuBtn)

        val titleCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(10)
                marginEnd = dp(8)
            }
        }
        titleText = TextView(activity).apply {
            text = "Antigravity"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            setTypeface(null, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        subtitleText = TextView(activity).apply {
            text = "Starting local node…"
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        titleCol.addView(titleText)
        titleCol.addView(subtitleText)
        bar.addView(titleCol)

        val newBtn = iconPill("+") { startNewChat() }
        bar.addView(newBtn)

        val consoleBtn = iconPill(">_", mono = true) { openConsoleDialog() }.apply {
            (layoutParams as LinearLayout.LayoutParams).marginStart = dp(6)
        }
        bar.addView(consoleBtn)
        return bar
    }

    private fun iconPill(label: String, mono: Boolean = false, onClick: () -> Unit): TextView {
        return TextView(activity).apply {
            text = label
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, if (mono) 13f else 17f)
            if (mono) typeface = monoTypeface
            gravity = Gravity.CENTER
            background = roundedBg(palette.surface, 12, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(dp(38), dp(36))
            setOnClickListener { onClick() }
        }
    }

    private fun buildEngineStrip(): View {
        val strip = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(12)
                marginEnd = dp(12)
                bottomMargin = dp(4)
            }
            setPadding(dp(12), dp(7), dp(10), dp(7))
            background = roundedBg(palette.surface, 12, palette.border, 1)
            setOnClickListener {
                refreshDrawerContent()
                drawerLayout.openDrawer(GravityCompat.START)
            }
        }

        engineDot = View(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(8), dp(8)).apply { marginEnd = dp(8) }
            background = roundedBg(palette.muted, 4)
        }
        strip.addView(engineDot)

        engineStripText = TextView(activity).apply {
            text = "agy-engine · idle"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = monoTypeface
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        strip.addView(engineStripText)

        engineStripBadge = TextView(activity).apply {
            text = "NATIVE"
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            typeface = monoTypeface
            setPadding(dp(7), dp(2), dp(7), dp(2))
            background = roundedBg(palette.surface2, 8, palette.border, 1)
        }
        strip.addView(engineStripBadge)
        return strip
    }

    private fun buildEmptyState(): LinearLayout {
        return LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setPadding(dp(28), dp(24), dp(28), dp(24))

            val crest = TextView(activity).apply {
                text = "▲"
                setTextColor(palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 26f)
                gravity = Gravity.CENTER
                background = roundedBg(palette.surface, 16, palette.border, 1)
                layoutParams = LinearLayout.LayoutParams(dp(54), dp(54)).apply { bottomMargin = dp(14) }
            }
            addView(crest)

            addView(TextView(activity).apply {
                text = "What are we working on?"
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
                setTypeface(null, Typeface.BOLD)
                gravity = Gravity.CENTER
            })

            addView(TextView(activity).apply {
                text = "Native Kotlin UI · Direct in-process monitoring · Zero WebView RAM"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(6)
                    bottomMargin = dp(20)
                }
            })

            val prompts = listOf(
                "List the files in your workspace",
                "Create a test.txt file with hello world",
                "Run python3 --version"
            )
            for (p in prompts) {
                addView(TextView(activity).apply {
                    text = p
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                    gravity = Gravity.CENTER
                    setPadding(dp(16), dp(10), dp(16), dp(10))
                    background = roundedBg(palette.surface, 14, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(8)
                    }
                    setOnClickListener {
                        inputEdit.setText(p)
                        sendCurrentMessage()
                    }
                })
            }
        }
    }

    private fun buildComposer(): View {
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(12), dp(6), dp(12), dp(10))
            setBackgroundColor(palette.bg)
        }

        val attachScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        attachRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            visibility = View.GONE
            setPadding(0, 0, 0, dp(6))
        }
        attachScroll.addView(attachRow)
        wrap.addView(attachScroll)

        // Compact model picker chip row
        val chipRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        modelChip = TextView(activity).apply {
            text = "$activeModelLabel ▾"
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = monoTypeface
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg(palette.surface, 10, palette.border, 1)
            setOnClickListener { showModelPickerDialog() }
        }
        chipRow.addView(modelChip)
        wrap.addView(chipRow)

        // Input box row
        val box = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.BOTTOM
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(8), dp(6), dp(8), dp(6))
            background = roundedBg(palette.surface, 20, palette.border, 1)
        }

        val attachBtn = TextView(activity).apply {
            text = "+"
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            gravity = Gravity.CENTER
            background = roundedBg(palette.surface2, 16)
            layoutParams = LinearLayout.LayoutParams(dp(36), dp(36)).apply {
                marginEnd = dp(6)
                bottomMargin = dp(2)
            }
            setOnClickListener { onPickAttachments() }
        }
        box.addView(attachBtn)

        inputEdit = EditText(activity).apply {
            hint = "Ask Antigravity or run /agy …"
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
            background = null
            maxLines = 5
            minHeight = dp(38)
            setPadding(dp(4), dp(6), dp(4), dp(6))
            imeOptions = EditorInfo.IME_ACTION_SEND
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            setOnEditorActionListener { _, actionId, event ->
                if (actionId == EditorInfo.IME_ACTION_SEND ||
                    (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN && !event.isShiftPressed)
                ) {
                    sendCurrentMessage()
                    true
                } else {
                    false
                }
            }
        }
        box.addView(inputEdit)

        sendBtn = TextView(activity).apply {
            text = "↑"
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
            setTypeface(null, Typeface.BOLD)
            gravity = Gravity.CENTER
            background = roundedBg(palette.accent, 18)
            layoutParams = LinearLayout.LayoutParams(dp(38), dp(38)).apply {
                marginStart = dp(6)
                bottomMargin = dp(1)
            }
            setOnClickListener {
                if (turnInFlight) {
                    activeCancelFlag?.set(true)
                    Toast.makeText(activity, "Stopping generation…", Toast.LENGTH_SHORT).show()
                } else {
                    sendCurrentMessage()
                }
            }
        }
        box.addView(sendBtn)
        wrap.addView(box)
        return wrap
    }

    private fun buildDrawer(): View {
        val scroll = ScrollView(activity).apply {
            layoutParams = DrawerLayout.LayoutParams(dp(304), ViewGroup.LayoutParams.MATCH_PARENT, GravityCompat.START)
            setBackgroundColor(palette.bg)
            isFillViewport = true
        }
        ViewCompat.setOnApplyWindowInsetsListener(scroll) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(dp(14), sys.top + dp(14), dp(14), sys.bottom + dp(18))
            insets
        }

        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }

        col.addView(TextView(activity).apply {
            text = "Antigravity Node"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
            setTypeface(null, Typeface.BOLD)
        })
        col.addView(TextView(activity).apply {
            text = "Native UI · In-Process Monitor"
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        })

        // 1. Live Hardware & Node Monitor Card
        val hwCard = drawerCard()
        drawerNodeStatus = TextView(activity).apply {
            text = "Node: Checking…"
            setTextColor(palette.ok)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setTypeface(null, Typeface.BOLD)
        }
        hwCard.addView(drawerNodeStatus)

        drawerHardwareText = TextView(activity).apply {
            text = "Battery · Temp · RAM"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(4)
            }
        }
        hwCard.addView(drawerHardwareText)

        drawerEndpointText = TextView(activity).apply {
            text = "Endpoint: —"
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(6)
            }
            setOnClickListener {
                val ep = NodeForegroundService.currentEndpoint()
                copyToClipboard("Node Endpoint", ep)
            }
        }
        hwCard.addView(drawerEndpointText)

        val nodeBtnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        nodeBtnRow.addView(drawerButton("Start / Stop Node") {
            onToggleNodeService()
            mainHandler.postDelayed({ refreshDrawerContent(); refreshTelemetryAndEngineStrip() }, 500)
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        nodeBtnRow.addView(drawerButton("Console >_") {
            drawerLayout.closeDrawer(GravityCompat.START)
            openConsoleDialog()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        hwCard.addView(nodeBtnRow)
        col.addView(hwCard)

        // 2. Local GGUF Engine Card
        val engCard = drawerCard()
        engCard.addView(TextView(activity).apply {
            text = "LOCAL GGUF ENGINE"
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            typeface = monoTypeface
        })
        drawerEngineSummary = TextView(activity).apply {
            text = "Idle"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(4)
                bottomMargin = dp(8)
            }
        }
        engCard.addView(drawerEngineSummary)

        val toggleRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        toggleRow.addView(TextView(activity).apply {
            text = "GPU Co-Exec (OpenCL)"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        drawerGpuSwitch = Switch(activity).apply {
            isChecked = true
            setOnCheckedChangeListener { _, checked ->
                NodeForegroundService.liveRuntime?.server?.localGguf?.let { gg ->
                    gg.gpuOffloadEnabled = checked
                    refreshTelemetryAndEngineStrip()
                }
            }
        }
        toggleRow.addView(drawerGpuSwitch)
        engCard.addView(toggleRow)

        val profRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        drawerProfileBtn = drawerButton("Profile: auto") { cyclePerfProfile() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        }
        drawerBackendBtn = drawerButton("Backend: agy") { toggleEngineBackend() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        profRow.addView(drawerProfileBtn)
        profRow.addView(drawerBackendBtn)
        engCard.addView(profRow)

        val actRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        actRow.addView(drawerButton("Unload Model") {
            bgExec.submit {
                NodeForegroundService.liveRuntime?.server?.localGguf?.unload()
                mainHandler.post {
                    Toast.makeText(activity, "Model unloaded", Toast.LENGTH_SHORT).show()
                    refreshTelemetryAndEngineStrip()
                    refreshDrawerContent()
                }
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        actRow.addView(drawerButton("Storage Access") { onRequestStorageAccess() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        engCard.addView(actRow)
        col.addView(engCard)

        // 3. Conversations Section
        val convHeader = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(6)
                bottomMargin = dp(6)
            }
        }
        convHeader.addView(TextView(activity).apply {
            text = "CONVERSATIONS"
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        convHeader.addView(drawerButton("+ New") {
            drawerLayout.closeDrawer(GravityCompat.START)
            startNewChat()
        })
        col.addView(convHeader)

        drawerConvList = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        col.addView(drawerConvList)

        // 4. Switch back to Classic Web UI option (for QR pairing / account UI if needed)
        col.addView(drawerButton("Switch to Classic Web UI") {
            drawerLayout.closeDrawer(GravityCompat.START)
            onSwitchToWebUi()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(14)
            }
        })

        scroll.addView(col)
        return scroll
    }

    private fun drawerCard(): LinearLayout {
        return LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(10)
            }
            setPadding(dp(12), dp(10), dp(12), dp(10))
            background = roundedBg(palette.surface, 14, palette.border, 1)
        }
    }

    private fun drawerButton(label: String, onClick: () -> Unit): TextView {
        return TextView(activity).apply {
            text = label
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            gravity = Gravity.CENTER
            setPadding(dp(10), dp(8), dp(10), dp(8))
            background = roundedBg(palette.surface2, 10, palette.border, 1)
            setOnClickListener { onClick() }
        }
    }

    fun onStart() {
        AgyConsoleHandler.subscribe(consoleListener)
        consoleLines.clear()
        consoleLines.addAll(AgyConsoleHandler.snapshot())
        mainHandler.post(telemetryTicker)
    }

    fun onStop() {
        mainHandler.removeCallbacks(telemetryTicker)
        AgyConsoleHandler.unsubscribe(consoleListener)
    }

    fun onResume() {
        refreshTelemetryAndEngineStrip()
        refreshModelsAsync()
    }

    fun addPickedAttachment(name: String, mimeType: String, bytes: ByteArray) {
        mainHandler.post {
            pendingAttachments.add(PendingAttachment(name, mimeType, bytes))
            renderAttachmentsRow()
        }
    }

    private fun renderAttachmentsRow() {
        attachRow.removeAllViews()
        if (pendingAttachments.isEmpty()) {
            attachRow.visibility = View.GONE
            return
        }
        attachRow.visibility = View.VISIBLE
        for ((idx, att) in pendingAttachments.withIndex()) {
            val chip = TextView(activity).apply {
                text = "${att.name} (${att.bytes.size / 1024} KB) ×"
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                setPadding(dp(10), dp(5), dp(10), dp(5))
                background = roundedBg(palette.surface2, 10, palette.border, 1)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    marginEnd = dp(6)
                }
                setOnClickListener {
                    if (idx in pendingAttachments.indices) {
                        pendingAttachments.removeAt(idx)
                        renderAttachmentsRow()
                    }
                }
            }
            attachRow.addView(chip)
        }
    }

    private fun waitForRuntimeAndInit(attempt: Int = 0) {
        val rt = NodeForegroundService.liveRuntime
        if (rt == null) {
            if (attempt < 20) {
                mainHandler.postDelayed({ waitForRuntimeAndInit(attempt + 1) }, 250L)
            }
            return
        }
        rt.server.localGguf.triggerBackgroundPrewarm()
        refreshModelsAsync()
        refreshTelemetryAndEngineStrip()
        refreshDrawerContent()
        loadLatestConversationIfEmpty()
    }

    private fun loadLatestConversationIfEmpty() {
        if (messages.isNotEmpty() || activeConversationId != null) return
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val list = rt.server.convStore.listSummaries(null)
            if (list.length() > 0) {
                val firstId = list.optJSONObject(0)?.optString("conversationId").orEmpty()
                if (firstId.isNotBlank()) {
                    mainHandler.post { loadConversation(firstId) }
                }
            }
        }
    }

    private fun refreshModelsAsync() {
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val discovered = mutableListOf<ModelOption>()
            val localModels = rt.server.localGguf.discoverModels()
            for (g in localModels) {
                discovered.add(
                    ModelOption(
                        id = g.id,
                        label = "Local · ${g.name} (${rt.server.localGguf.formatSize(g.sizeBytes)})",
                        isLocalGguf = true
                    )
                )
            }
            try {
                for ((id, label) in rt.agy.listModels(force = false)) {
                    discovered.add(ModelOption(id = id, label = "Cloud · $label", isLocalGguf = false))
                }
            } catch (_: Exception) {}

            mainHandler.post {
                availableModels.clear()
                availableModels.addAll(discovered)
                if (activeModelId.isBlank() && availableModels.isNotEmpty()) {
                    val firstLocal = availableModels.firstOrNull { it.isLocalGguf } ?: availableModels.first()
                    selectModel(firstLocal)
                } else {
                    availableModels.firstOrNull { it.id == activeModelId }?.let {
                        activeModelLabel = it.label
                    }
                    modelChip.text = "${shortModelLabel(activeModelLabel)} ▾"
                }
            }
        }
    }

    private fun shortModelLabel(full: String): String {
        return if (full.length > 34) full.take(33) + "…" else full
    }

    private fun selectModel(opt: ModelOption) {
        activeModelId = opt.id
        activeModelLabel = opt.label
        prefs.edit()
            .putString("selected_model_id", opt.id)
            .putString("selected_model_label", opt.label)
            .apply()
        modelChip.text = "${shortModelLabel(opt.label)} ▾"
    }

    private fun showModelPickerDialog() {
        refreshModelsAsync()
        if (availableModels.isEmpty()) {
            Toast.makeText(activity, "No GGUF or cloud models found yet. Check Storage Access in Drawer.", Toast.LENGTH_LONG).show()
            return
        }
        val labels = availableModels.map { it.label }.toTypedArray()
        val checked = availableModels.indexOfFirst { it.id == activeModelId }.coerceAtLeast(0)
        AlertDialog.Builder(activity)
            .setTitle("Choose Model")
            .setSingleChoiceItems(labels, checked) { dlg, which ->
                selectModel(availableModels[which])
                dlg.dismiss()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun cyclePerfProfile() {
        val gg = NodeForegroundService.liveRuntime?.server?.localGguf ?: return
        val order = listOf("auto", "turbo", "balanced", "eco")
        val next = order[(order.indexOf(gg.perfProfile.lowercase()) + 1) % order.size]
        gg.perfProfile = next
        refreshDrawerContent()
        refreshTelemetryAndEngineStrip()
        Toast.makeText(activity, "Performance profile: $next", Toast.LENGTH_SHORT).show()
    }

    private fun toggleEngineBackend() {
        val gg = NodeForegroundService.liveRuntime?.server?.localGguf ?: return
        gg.engineBackend = if (gg.engineBackend == "agy-engine") "llama.cpp" else "agy-engine"
        refreshDrawerContent()
        refreshTelemetryAndEngineStrip()
        Toast.makeText(activity, "Engine backend: ${gg.engineBackend}", Toast.LENGTH_SHORT).show()
    }

    private fun refreshTelemetryAndEngineStrip() {
        val tel = hardware.getTelemetry()
        val bat = tel.optInt("batteryPct", -1)
        val chg = tel.optBoolean("charging", false)
        val temp = tel.optDouble("tempC", 0.0)
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val freeMb = mi.availMem / (1024 * 1024)

        val batStr = if (bat >= 0) "$bat%${if (chg) "⚡" else ""}" else "—"
        val tempStr = if (temp > 0.1) String.format(Locale.US, "%.1f°C", temp) else "—"
        val nodeTag = if (NodeForegroundService.isRunning) "Local" else "Stopped"
        subtitleText.text = "$nodeTag · $batStr · $tempStr · ${freeMb}MB free"

        val gg = NodeForegroundService.liveRuntime?.server?.localGguf
        if (gg != null) {
            val running = gg.isRunning()
            engineDot.background = roundedBg(if (running) palette.ok else palette.muted, 4)
            val mName = gg.loadedModelName?.removeSuffix(".gguf") ?: "idle"
            val gpuTag = if (gg.gpuOffloadEnabled) "CoExec" else "NEON"
            engineStripText.text = if (running) {
                "${gg.engineBackend} · $mName"
            } else {
                "${gg.engineBackend} · idle (tap for controls)"
            }
            engineStripBadge.text = "${gg.perfProfile.uppercase()} · $gpuTag"
        }
    }

    private fun refreshDrawerContent() {
        val rt = NodeForegroundService.liveRuntime
        val running = NodeForegroundService.isRunning
        drawerNodeStatus.text = if (running) "● Node Running (port ${NodeForegroundService.PORT})" else "○ Node Stopped"
        drawerNodeStatus.setTextColor(if (running) palette.ok else palette.err)

        val tel = hardware.getTelemetry()
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val freeMb = mi.availMem / (1024 * 1024)
        val totalMb = mi.totalMem / (1024 * 1024)
        drawerHardwareText.text = String.format(
            Locale.US,
            "Bat: %d%%%s  Temp: %.1f°C\nRAM: %d MB free / %d MB",
            tel.optInt("batteryPct", 0),
            if (tel.optBoolean("charging", false)) " ⚡" else "",
            tel.optDouble("tempC", 0.0),
            freeMb,
            totalMb
        )
        drawerEndpointText.text = "Tap to copy endpoint:\n${NodeForegroundService.currentEndpoint()}"

        if (rt != null) {
            val gg = rt.server.localGguf
            drawerEngineSummary.text = if (gg.isRunning()) {
                "Warm: ${gg.loadedModelName}\n${gg.loadedBackend}"
            } else {
                "Idle · ${gg.discoverModels().size} GGUF model(s) on disk"
            }
            drawerGpuSwitch.isChecked = gg.gpuOffloadEnabled
            drawerProfileBtn.text = "Profile: ${gg.perfProfile}"
            drawerBackendBtn.text = "Engine: ${if (gg.engineBackend == "agy-engine") "agy" else "llama"}"

            // Load conversation list
            bgExec.submit {
                val arr = rt.server.convStore.listSummaries(activeConversationId)
                mainHandler.post {
                    drawerConvList.removeAllViews()
                    if (arr.length() == 0) {
                        drawerConvList.addView(TextView(activity).apply {
                            text = "No saved conversations yet."
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                            setPadding(dp(4), dp(8), dp(4), dp(8))
                        })
                    } else {
                        for (i in 0 until arr.length()) {
                            val c = arr.optJSONObject(i) ?: continue
                            val cid = c.optString("conversationId", c.optString("id"))
                            val title = c.optString("title", "Conversation").ifBlank { "Conversation" }
                            val isActive = cid == activeConversationId
                            val row = TextView(activity).apply {
                                text = title
                                setTextColor(if (isActive) palette.accent else palette.text)
                                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                                maxLines = 1
                                ellipsize = TextUtils.TruncateAt.END
                                setPadding(dp(10), dp(10), dp(10), dp(10))
                                background = roundedBg(
                                    if (isActive) palette.surface2 else palette.surface,
                                    10,
                                    if (isActive) palette.accent else palette.border,
                                    1
                                )
                                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                    bottomMargin = dp(6)
                                }
                                setOnClickListener {
                                    drawerLayout.closeDrawer(GravityCompat.START)
                                    loadConversation(cid)
                                }
                                setOnLongClickListener {
                                    AlertDialog.Builder(activity)
                                        .setTitle("Delete conversation?")
                                        .setMessage(title)
                                        .setPositiveButton("Delete") { _, _ ->
                                            rt.server.convStore.deleteConversation(cid)
                                            if (cid == activeConversationId) startNewChat()
                                            refreshDrawerContent()
                                        }
                                        .setNegativeButton("Cancel", null)
                                        .show()
                                    true
                                }
                            }
                            drawerConvList.addView(row)
                        }
                    }
                }
            }
        }
    }

    private fun startNewChat() {
        if (turnInFlight) {
            activeCancelFlag?.set(true)
        }
        activeConversationId = null
        messages.clear()
        titleText.text = "Antigravity"
        syncEmptyState()
        chatAdapter.notifyDataSetChanged()
    }

    private fun loadConversation(cid: String) {
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val conv = rt.server.convStore.getConversation(cid) ?: return@submit
            val loaded = mutableListOf<ChatMsg>()
            val arr = conv.optJSONArray("messages")
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val m = arr.optJSONObject(i) ?: continue
                    val role = m.optString("role", "user")
                    val msg = ChatMsg(
                        role = role,
                        content = m.optString("content", ""),
                        status = m.optString("status", ""),
                        createdAt = m.optLong("createdAt", System.currentTimeMillis()),
                        startedAt = m.optLong("startedAt", m.optLong("createdAt", System.currentTimeMillis())),
                        completedAt = m.optLong("completedAt", 0L),
                        durationMs = m.optLong("durationMs", 0L)
                    )
                    val pArr = m.optJSONArray("phases")
                    if (pArr != null) {
                        for (pi in 0 until pArr.length()) {
                            val po = pArr.optJSONObject(pi) ?: continue
                            msg.phases.add(
                                PhaseItem(
                                    id = po.optString("id", "p_$pi"),
                                    status = po.optString("status", "done"),
                                    label = po.optString("label", ""),
                                    durationMs = if (po.has("durationMs")) po.optLong("durationMs") else null
                                )
                            )
                        }
                    }
                    val tArr = m.optJSONArray("tools")
                    if (tArr != null) {
                        for (ti in 0 until tArr.length()) {
                            val to = tArr.optJSONObject(ti) ?: continue
                            msg.tools.add(
                                ToolItem(
                                    name = to.optString("name", "tool"),
                                    status = to.optString("status", "done"),
                                    label = to.optString("label", to.optString("name", "Tool")),
                                    args = to.optJSONObject("args") ?: JSONObject(),
                                    output = to.optString("output", ""),
                                    durationMs = if (to.has("durationMs")) to.optLong("durationMs") else null
                                )
                            )
                        }
                    }
                    loaded.add(msg)
                }
            }
            val title = conv.optString("title", "Antigravity").ifBlank { "Antigravity" }
            mainHandler.post {
                activeConversationId = cid
                titleText.text = title
                messages.clear()
                messages.addAll(loaded)
                syncEmptyState()
                chatAdapter.notifyDataSetChanged()
                if (messages.isNotEmpty()) chatRecycler.scrollToPosition(messages.size - 1)
            }
        }
    }

    private fun syncEmptyState() {
        emptyStateLayout.visibility = if (messages.isEmpty()) View.VISIBLE else View.GONE
        chatRecycler.visibility = if (messages.isEmpty()) View.GONE else View.VISIBLE
    }

    private fun updateSendButtonUi() {
        if (turnInFlight) {
            sendBtn.text = "■"
            sendBtn.setTextColor(Color.WHITE)
            sendBtn.background = roundedBg(palette.err, 18)
        } else {
            sendBtn.text = "↑"
            sendBtn.setTextColor(palette.accentFg)
            sendBtn.background = roundedBg(palette.accent, 18)
        }
    }

    private fun saveAttachmentsToWorkspace(rt: NodeForegroundService.LiveRuntime, atts: List<PendingAttachment>): String {
        if (atts.isEmpty()) return ""
        val dir = File(rt.agy.workspaceDir, "uploads").apply { mkdirs() }
        val sb = StringBuilder("[Attached files saved in workspace]\n")
        for (a in atts) {
            val safe = a.name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "file" }
            val target = File(dir, "${System.currentTimeMillis()}_$safe")
            try {
                target.writeBytes(a.bytes)
                sb.append("- File: ").append(a.name).append(" (").append(a.mimeType).append(", ").append(a.bytes.size).append(" bytes)\n")
                sb.append("  Saved path: ").append(target.absolutePath).append(" (workspace relative: uploads/").append(target.name).append(")\n")
                if (a.mimeType.startsWith("text/") || safe.endsWith(".md") || safe.endsWith(".py") || safe.endsWith(".json") || safe.endsWith(".kt")) {
                    val snippet = String(a.bytes, Charsets.UTF_8).take(12_000)
                    sb.append("  Content:\n```\n").append(snippet).append("\n```\n")
                }
            } catch (e: Exception) {
                NodeLog.add("[upload] Failed saving ${a.name}: ${e.message}")
            }
        }
        sb.append("\n[User message]\n")
        return sb.toString()
    }

    private fun sendCurrentMessage() {
        val rawText = inputEdit.text.toString().trim()
        if (rawText.isEmpty() && pendingAttachments.isEmpty()) return
        if (turnInFlight) return

        val rt = NodeForegroundService.liveRuntime
        if (rt == null) {
            Toast.makeText(activity, "Node service is still starting — try again in a second.", Toast.LENGTH_SHORT).show()
            return
        }

        val attsSnapshot = pendingAttachments.toList()
        pendingAttachments.clear()
        renderAttachmentsRow()
        inputEdit.setText("")

        val displayUser = rawText.ifBlank { "Please inspect the attached file(s)." }
        if (messages.isEmpty()) {
            titleText.text = displayUser.replace(Regex("\\s+"), " ").take(40)
        }

        // Snapshot prior messages BEFORE adding the new turn
        val priorJson = JSONArray()
        for (m in messages) {
            val obj = JSONObject()
                .put("role", m.role)
                .put("content", m.content)
            if (m.tools.isNotEmpty()) {
                val tArr = JSONArray()
                for (t in m.tools) {
                    tArr.put(
                        JSONObject()
                            .put("name", t.name)
                            .put("args", t.args)
                            .put("output", t.output.take(500))
                    )
                }
                obj.put("tools", tArr)
            }
            priorJson.put(obj)
        }

        val now = System.currentTimeMillis()
        val userMsg = ChatMsg(role = "user", content = displayUser, createdAt = now, startedAt = now)
        val assistantMsg = ChatMsg(
            role = "assistant",
            content = "",
            status = if (displayUser.startsWith("/agy")) "Running agy CLI…" else "Thinking…",
            createdAt = now,
            startedAt = now
        )
        messages.add(userMsg)
        messages.add(assistantMsg)
        streamingMsgIndex = messages.size - 1
        syncEmptyState()
        chatAdapter.notifyItemRangeInserted(messages.size - 2, 2)
        chatRecycler.scrollToPosition(streamingMsgIndex)

        val cancelFlag = AtomicBoolean(false)
        activeCancelFlag = cancelFlag
        turnInFlight = true
        updateSendButtonUi()

        val chosenModel = activeModelId.takeIf { it.isNotBlank() }
        val cidSnapshot = activeConversationId

        turnExec.submit {
            val turnKey = rt.server.convStore.startTurn(cidSnapshot, displayUser, priorJson)
            val attPrefix = saveAttachmentsToWorkspace(rt, attsSnapshot)
            val fullPrompt = attPrefix + displayUser

            try {
                // Direct `/agy` CLI command support
                if (displayUser.startsWith("/agy ") || displayUser == "/agy") {
                    val rawArgs = displayUser.removePrefix("/agy").trim()
                    val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
                    val cliOut = rt.agy.runDirectCli(argsList)
                    val reply = "```\n$cliOut\n```"
                    rt.server.convStore.finishTurn(turnKey, cidSnapshot, displayUser, reply, null, priorJson)
                    mainHandler.post {
                        finishAssistantMessage(assistantMsg, reply, isErr = false)
                    }
                    return@submit
                }

                val onEventDirect: (JSONObject) -> Unit = { ev ->
                    rt.server.convStore.updateLiveTurn(turnKey, ev)
                    handleDirectAgentEvent(assistantMsg, ev)
                }

                val useLocalGguf = chosenModel != null && chosenModel.startsWith("gguf:")
                val result = if (useLocalGguf) {
                    val tel = hardware.getTelemetry()
                    rt.server.ggufAgent.runTurn(
                        prompt = fullPrompt,
                        modelSpec = chosenModel!!,
                        requestedConversationId = cidSnapshot,
                        priorMessages = priorJson,
                        tempC = tel.optDouble("tempC", 34.0),
                        batteryPct = tel.optInt("batteryPct", 80),
                        charging = tel.optBoolean("charging", false),
                        isCancelled = { cancelFlag.get() },
                        onHeartbeat = {},
                        onEvent = onEventDirect
                    )
                } else {
                    rt.agy.runTurn(
                        prompt = fullPrompt,
                        model = chosenModel,
                        requestedConversationId = cidSnapshot,
                        priorMessages = priorJson,
                        isCancelled = { cancelFlag.get() },
                        onHeartbeat = {},
                        onEvent = onEventDirect
                    )
                }

                val finalCid = result.optString("conversationId").ifBlank { cidSnapshot }
                val finalReply = result.optString("reply")
                rt.server.convStore.finishTurn(
                    turnKey = turnKey,
                    finalConversationId = finalCid,
                    userText = displayUser,
                    reply = finalReply,
                    tools = result.optJSONArray("tools"),
                    priorMessages = priorJson,
                    phases = result.optJSONArray("phases")
                )
                mainHandler.post {
                    if (!finalCid.isNullOrBlank()) activeConversationId = finalCid
                    val shown = if (cancelFlag.get() && assistantMsg.content.isBlank()) "(Stopped)" else finalReply.ifBlank { assistantMsg.content }
                    finishAssistantMessage(assistantMsg, shown, isErr = false)
                }
            } catch (e: Exception) {
                mainHandler.post {
                    finishAssistantMessage(assistantMsg, "Error: ${e.message}", isErr = true)
                }
            }
        }
    }

    private fun handleDirectAgentEvent(msg: ChatMsg, ev: JSONObject) {
        val statusStr = ev.optString("status")
        val phaseObj = ev.optJSONObject("phase")
        val toolObj = ev.optJSONObject("tool")
        val delta = ev.optString("delta")
        val cid = ev.optString("conversationId")

        mainHandler.post {
            if (cid.isNotBlank()) activeConversationId = cid
            var needsStructUpdate = false

            if (statusStr.isNotBlank()) {
                msg.status = statusStr
                needsStructUpdate = true
            }
            if (phaseObj != null) {
                val pid = phaseObj.optString("id", "")
                val existing = if (pid.isNotBlank()) msg.phases.firstOrNull { it.id == pid } else null
                if (existing != null) {
                    existing.status = phaseObj.optString("status", existing.status)
                    existing.label = phaseObj.optString("label", existing.label)
                    if (phaseObj.has("durationMs")) existing.durationMs = phaseObj.optLong("durationMs")
                } else {
                    msg.phases.add(
                        PhaseItem(
                            id = pid.ifBlank { "p_${msg.phases.size}" },
                            status = phaseObj.optString("status", "running"),
                            label = phaseObj.optString("label", "Working…"),
                            durationMs = if (phaseObj.has("durationMs")) phaseObj.optLong("durationMs") else null
                        )
                    )
                }
                needsStructUpdate = true
            }
            if (toolObj != null) {
                val tName = toolObj.optString("name", "tool")
                val tStatus = toolObj.optString("status", "running")
                val runningIdx = msg.tools.indexOfFirst { it.name == tName && it.status == "running" }
                val now = System.currentTimeMillis()
                if (runningIdx >= 0 && tStatus != "running") {
                    val cur = msg.tools[runningIdx]
                    cur.status = tStatus
                    cur.label = toolObj.optString("label", cur.label)
                    toolObj.optJSONObject("args")?.let { cur.args = it }
                    cur.output = toolObj.optString("output", cur.output)
                    cur.durationMs = maxOf(0L, now - cur.startedAt)
                } else {
                    msg.tools.add(
                        ToolItem(
                            name = tName,
                            status = tStatus,
                            label = toolObj.optString("label", tName),
                            args = toolObj.optJSONObject("args") ?: JSONObject(),
                            output = toolObj.optString("output", ""),
                            startedAt = now,
                            durationMs = if (tStatus == "running") null else 0L
                        )
                    )
                }
                needsStructUpdate = true
            }
            if (delta.isNotEmpty()) {
                msg.content += delta
                scheduleDeltaPatch()
            }
            if (needsStructUpdate && streamingMsgIndex in messages.indices) {
                chatAdapter.notifyItemChanged(streamingMsgIndex, PAYLOAD_STATUS)
            }
        }
    }

    private fun scheduleDeltaPatch() {
        if (pendingDeltaUi) return
        pendingDeltaUi = true
        mainHandler.postDelayed({
            pendingDeltaUi = false
            val idx = streamingMsgIndex
            if (idx in messages.indices) {
                chatAdapter.notifyItemChanged(idx, PAYLOAD_DELTA)
                chatRecycler.scrollToPosition(idx)
            }
        }, 65L)
    }

    private fun finishAssistantMessage(msg: ChatMsg, finalContent: String, isErr: Boolean) {
        val now = System.currentTimeMillis()
        msg.status = ""
        msg.completedAt = now
        msg.durationMs = maxOf(0L, now - msg.startedAt)
        msg.content = finalContent
        msg.isError = isErr
        for (t in msg.tools) {
            if (t.status == "running") {
                t.status = "done"
                t.durationMs = maxOf(0L, now - t.startedAt)
            }
        }
        val idx = streamingMsgIndex
        turnInFlight = false
        activeCancelFlag = null
        streamingMsgIndex = -1
        updateSendButtonUi()
        if (idx in messages.indices) {
            chatAdapter.notifyItemChanged(idx)
            chatRecycler.scrollToPosition(idx)
        } else {
            chatAdapter.notifyDataSetChanged()
        }
        refreshTelemetryAndEngineStrip()
    }

    private fun openConsoleDialog() {
        if (consoleDialog?.isShowing == true) return
        val dlg = Dialog(activity, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE)

        val root = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#07222B"))
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(sys.left, sys.top, sys.right, sys.bottom)
            insets
        }

        val header = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(10), dp(12), dp(10))
            setBackgroundColor(Color.parseColor("#051920"))
        }
        header.addView(TextView(activity).apply {
            text = "AGY Console (Live)"
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            typeface = monoTypeface
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        header.addView(drawerButton("Copy Logs") {
            val allText = consoleLines.joinToString("\n") { it.plain.ifBlank { stripHtml(it.html) } }
            copyToClipboard("AGY Console Logs", allText)
        }.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginEnd = dp(8)
            }
        })
        header.addView(drawerButton("Done") { dlg.dismiss() })
        root.addView(header)

        val adapter = ConsoleAdapter()
        consoleAdapter = adapter
        val rv = RecyclerView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            layoutManager = LinearLayoutManager(activity).apply { stackFromEnd = true }
            this.adapter = adapter
            setPadding(dp(10), dp(8), dp(10), dp(8))
            clipToPadding = false
        }
        consoleRecycler = rv
        root.addView(rv)

        val footer = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(10), dp(8), dp(10), dp(10))
            setBackgroundColor(Color.parseColor("#051920"))
        }
        footer.addView(drawerButton("Refresh Models") {
            NodeForegroundService.liveRuntime?.let { rt ->
                bgExec.submit {
                    val models = rt.server.localGguf.discoverModels()
                    AgyConsoleHandler.emitRaw("Local GGUF models: ${models.size}", "line-ok")
                    models.forEach { AgyConsoleHandler.emitRaw("  • ${it.name} (${rt.server.localGguf.formatSize(it.sizeBytes)})") }
                }
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        footer.addView(drawerButton("Clear View") {
            consoleLines.clear()
            adapter.notifyDataSetChanged()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        root.addView(footer)

        dlg.setContentView(root)
        dlg.setOnDismissListener {
            consoleDialog = null
            consoleAdapter = null
            consoleRecycler = null
        }
        consoleDialog = dlg
        dlg.show()
        if (consoleLines.isNotEmpty()) rv.scrollToPosition(consoleLines.size - 1)
    }

    private fun stripHtml(html: String): String =
        html.replace(Regex("<[^>]+>"), "")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
            .replace("&quot;", "\"")

    private fun copyToClipboard(label: String, text: String) {
        val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        cm.setPrimaryClip(ClipData.newPlainText(label, text))
        Toast.makeText(activity, "Copied $label", Toast.LENGTH_SHORT).show()
    }

    private fun formatElapsed(ms: Long): String {
        val sec = (ms.coerceAtLeast(0L) / 1000L)
        return if (sec < 60) "${sec}s" else "${sec / 60}m ${sec % 60}s"
    }

    private fun formatStepElapsed(ms: Long): String {
        val s = ms.coerceAtLeast(0L)
        return when {
            s < 100 -> "<0.1s"
            s < 10_000 -> String.format(Locale.US, "%.1fs", s / 1000.0)
            else -> formatElapsed(s)
        }
    }

    private fun toPastAction(label: String): String {
        val s = label.trim().replace(Regex("(?:\\.\\.\\.|…)+$"), "").trim()
        if (s.isBlank()) return "Completed action"
        return s.replace(Regex("^Reading\\b", RegexOption.IGNORE_CASE), "Read")
            .replace(Regex("^Writing\\b", RegexOption.IGNORE_CASE), "Wrote")
            .replace(Regex("^Editing\\b", RegexOption.IGNORE_CASE), "Edited")
            .replace(Regex("^Running\\b", RegexOption.IGNORE_CASE), "Ran")
            .replace(Regex("^Searching\\b", RegexOption.IGNORE_CASE), "Searched")
            .replace(Regex("^Listing\\b", RegexOption.IGNORE_CASE), "Listed")
    }

    private fun formatMarkdownLite(raw: String): CharSequence {
        if (raw.isEmpty()) return ""
        val sb = SpannableStringBuilder()
        val fenceRegex = Regex("```[a-zA-Z0-9_-]*\\n?([\\s\\S]*?)```")
        var cursor = 0

        fun appendInline(seg: String) {
            val inlineRegex = Regex("(`[^`\\n]+`|\\*\\*[^*\\n]+\\*\\*)")
            var pos = 0
            for (m in inlineRegex.findAll(seg)) {
                if (m.range.first > pos) sb.append(seg.substring(pos, m.range.first))
                val tok = m.value
                val start = sb.length
                if (tok.startsWith("`")) {
                    sb.append(tok.substring(1, tok.length - 1))
                    sb.setSpan(TypefaceSpan("monospace"), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                    sb.setSpan(BackgroundColorSpan(palette.surface2), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                    sb.setSpan(ForegroundColorSpan(palette.accent), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                } else if (tok.startsWith("**")) {
                    sb.append(tok.substring(2, tok.length - 2))
                    sb.setSpan(StyleSpan(Typeface.BOLD), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                }
                pos = m.range.last + 1
            }
            if (pos < seg.length) sb.append(seg.substring(pos))
        }

        for (m in fenceRegex.findAll(raw)) {
            if (m.range.first > cursor) appendInline(raw.substring(cursor, m.range.first))
            val code = m.groupValues[1].trimEnd()
            val start = sb.length
            sb.append(code)
            sb.setSpan(TypefaceSpan("monospace"), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(BackgroundColorSpan(palette.surface2), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(ForegroundColorSpan(palette.accent), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            cursor = m.range.last + 1
        }
        if (cursor < raw.length) appendInline(raw.substring(cursor))
        return sb
    }

    private inner class ChatAdapter : RecyclerView.Adapter<RecyclerView.ViewHolder>() {
        private val TYPE_USER = 1
        private val TYPE_ASSISTANT = 2
        private val timeFmt = SimpleDateFormat("HH:mm", Locale.getDefault())

        override fun getItemViewType(position: Int): Int =
            if (messages[position].role == "user") TYPE_USER else TYPE_ASSISTANT

        override fun getItemCount(): Int = messages.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
            return if (viewType == TYPE_USER) {
                UserVH(buildUserItemView())
            } else {
                AssistantVH(buildAssistantItemView())
            }
        }

        private fun buildUserItemView(): LinearLayout {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.END
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(10)
                }
            }
            val bubble = TextView(activity).apply {
                tag = "body"
                setTextColor(palette.userFg)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
                setTextIsSelectable(true)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                background = gradientBg(palette.userBg, palette.userBg2, 18)
                maxWidth = (activity.resources.displayMetrics.widthPixels * 0.82f).toInt()
            }
            val ts = TextView(activity).apply {
                tag = "ts"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(4), dp(3), dp(4), 0)
            }
            row.addView(bubble)
            row.addView(ts)
            return row
        }

        private fun buildAssistantItemView(): LinearLayout {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.START
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(12)
                }
            }
            val card = LinearLayout(activity).apply {
                tag = "card"
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(dp(14), dp(11), dp(14), dp(11))
                background = roundedBg(palette.surface, 16, palette.border, 1)
            }

            // Work header (status / Thought for Xs / tool summary)
            val workHeader = LinearLayout(activity).apply {
                tag = "workHeader"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            val workTitle = TextView(activity).apply {
                tag = "workTitle"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                typeface = monoTypeface
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            val workDur = TextView(activity).apply {
                tag = "workDur"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                typeface = monoTypeface
                setPadding(dp(6), 0, dp(4), 0)
            }
            val workChev = TextView(activity).apply {
                tag = "workChev"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            }
            workHeader.addView(workTitle)
            workHeader.addView(workDur)
            workHeader.addView(workChev)
            card.addView(workHeader)

            // Expandable steps container (phases + interactive tool cards)
            val stepsCol = LinearLayout(activity).apply {
                tag = "stepsCol"
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(6)
                }
            }
            card.addView(stepsCol)

            // Main reply body
            val body = TextView(activity).apply {
                tag = "body"
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
                setLineSpacing(dp(3).toFloat(), 1.0f)
                setTextIsSelectable(true)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(6)
                }
            }
            card.addView(body)
            row.addView(card)

            val ts = TextView(activity).apply {
                tag = "ts"
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(6), dp(3), dp(4), 0)
            }
            row.addView(ts)
            return row
        }

        override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
            onBindViewHolder(holder, position, mutableListOf())
        }

        override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int, payloads: MutableList<Any>) {
            val msg = messages[position]
            if (holder is UserVH) {
                holder.body.text = msg.content
                holder.ts.text = timeFmt.format(Date(msg.createdAt))
                return
            }
            val vh = holder as AssistantVH
            if (payloads.contains(PAYLOAD_DELTA) && !payloads.contains(PAYLOAD_STATUS)) {
                vh.body.visibility = if (msg.content.isNotEmpty()) View.VISIBLE else View.GONE
                vh.body.text = msg.content
                return
            }

            bindAssistantWork(vh, msg, position)
            if (!payloads.contains(PAYLOAD_STATUS) || payloads.isEmpty()) {
                vh.body.visibility = if (msg.content.isNotEmpty()) View.VISIBLE else View.GONE
                vh.body.setTextColor(if (msg.isError) palette.err else palette.text)
                vh.body.text = if (msg.status.isNotEmpty()) msg.content else formatMarkdownLite(msg.content)
                vh.ts.text = timeFmt.format(Date(msg.createdAt))
            }
        }

        private fun bindAssistantWork(vh: AssistantVH, msg: ChatMsg, pos: Int) {
            val isWorking = msg.status.isNotEmpty() || msg.tools.any { it.status == "running" }
            val hasTools = msg.tools.isNotEmpty()
            val hasPhases = msg.phases.isNotEmpty()
            val durMs = if (msg.durationMs > 0) msg.durationMs else maxOf(0L, System.currentTimeMillis() - msg.startedAt)

            if (!isWorking && !hasTools && !hasPhases && durMs < 1000L) {
                vh.workHeader.visibility = View.GONE
                vh.stepsCol.visibility = View.GONE
                return
            }

            vh.workHeader.visibility = View.VISIBLE
            val heading = when {
                isWorking -> msg.tools.firstOrNull { it.status == "running" }?.label ?: msg.status.ifBlank { "Working…" }
                hasTools && msg.tools.size == 1 -> toPastAction(msg.tools[0].label)
                hasTools -> "Ran ${msg.tools.size} tools"
                else -> "Thought for ${formatElapsed(durMs)}"
            }
            vh.workTitle.text = heading
            vh.workTitle.setTextColor(if (isWorking) palette.accent else if (hasTools) palette.ok else palette.muted)
            vh.workDur.text = if (isWorking || hasTools) formatElapsed(durMs) else ""

            val hasDetails = hasTools || hasPhases
            val expanded = msg.workExpanded ?: (isWorking || hasTools)
            vh.workChev.text = if (!hasDetails) "" else if (expanded) "▾" else "▸"
            vh.workHeader.setOnClickListener {
                if (!hasDetails) return@setOnClickListener
                msg.workExpanded = !expanded
                notifyItemChanged(pos, PAYLOAD_STATUS)
            }

            if (!hasDetails || !expanded) {
                vh.stepsCol.visibility = View.GONE
                return
            }
            vh.stepsCol.visibility = View.VISIBLE
            vh.stepsCol.removeAllViews()

            // Render phases
            for (p in msg.phases) {
                val pRow = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(dp(4), dp(2), dp(4), dp(2))
                }
                val mark = when (p.status) {
                    "running" -> "•"
                    "error" -> "✕"
                    else -> "✓"
                }
                val markColor = when (p.status) {
                    "running" -> palette.accent
                    "error" -> palette.err
                    else -> palette.ok
                }
                pRow.addView(TextView(activity).apply {
                    text = "$mark "
                    setTextColor(markColor)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    typeface = monoTypeface
                })
                pRow.addView(TextView(activity).apply {
                    text = p.label
                    setTextColor(if (p.status == "running") palette.text else palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    typeface = monoTypeface
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                p.durationMs?.let { d ->
                    pRow.addView(TextView(activity).apply {
                        text = formatStepElapsed(d)
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                        typeface = monoTypeface
                    })
                }
                vh.stepsCol.addView(pRow)
            }

            // Render interactive tool execution cards
            for (t in msg.tools) {
                val tCard = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        topMargin = dp(5)
                    }
                    setPadding(dp(10), dp(7), dp(10), dp(7))
                    val stroke = if (t.status == "error") palette.err else if (t.status == "running") palette.accent else palette.border
                    background = roundedBg(palette.surface2, 10, stroke, 1)
                }
                val tHead = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                val mark = when (t.status) {
                    "running" -> "•"
                    "error" -> "✕"
                    else -> "✓"
                }
                val mCol = when (t.status) {
                    "running" -> palette.accent
                    "error" -> palette.err
                    else -> palette.ok
                }
                val labelText = if (t.status == "running") t.label else toPastAction(t.label)
                tHead.addView(TextView(activity).apply {
                    text = "$mark $labelText"
                    setTextColor(if (t.status == "error") palette.err else palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    typeface = monoTypeface
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                tHead.addView(TextView(activity).apply {
                    text = "${t.durationMs?.let { formatStepElapsed(it) + " " } ?: ""}${if (t.detailOpen) "▾" else "▸"}"
                    setTextColor(mCol)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                    typeface = monoTypeface
                })
                tCard.addView(tHead)

                if (t.detailOpen) {
                    val detailText = buildString {
                        if (t.args.length() > 0) {
                            append("args: ").append(t.args.toString()).append("\n")
                        }
                        if (t.output.isNotBlank()) {
                            append(t.output.take(1600))
                        }
                    }.trim()
                    if (detailText.isNotEmpty()) {
                        tCard.addView(TextView(activity).apply {
                            text = detailText
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            typeface = monoTypeface
                            setTextIsSelectable(true)
                            setPadding(0, dp(6), 0, 0)
                        })
                    }
                }
                tCard.setOnClickListener {
                    t.detailOpen = !t.detailOpen
                    notifyItemChanged(pos, PAYLOAD_STATUS)
                }
                vh.stepsCol.addView(tCard)
            }
        }
    }

    private class UserVH(root: LinearLayout) : RecyclerView.ViewHolder(root) {
        val body: TextView = root.findViewWithTag("body")
        val ts: TextView = root.findViewWithTag("ts")
    }

    private class AssistantVH(root: LinearLayout) : RecyclerView.ViewHolder(root) {
        val workHeader: LinearLayout = root.findViewWithTag("workHeader")
        val workTitle: TextView = root.findViewWithTag("workTitle")
        val workDur: TextView = root.findViewWithTag("workDur")
        val workChev: TextView = root.findViewWithTag("workChev")
        val stepsCol: LinearLayout = root.findViewWithTag("stepsCol")
        val body: TextView = root.findViewWithTag("body")
        val ts: TextView = root.findViewWithTag("ts")
    }

    private inner class ConsoleAdapter : RecyclerView.Adapter<ConsoleVH>() {
        override fun getItemCount(): Int = consoleLines.size
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ConsoleVH {
            val tv = TextView(activity).apply {
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                typeface = monoTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setPadding(dp(2), dp(2), dp(2), dp(2))
                setTextIsSelectable(true)
            }
            return ConsoleVH(tv)
        }

        override fun onBindViewHolder(holder: ConsoleVH, position: Int) {
            val line = consoleLines[position]
            val plain = line.plain.ifBlank { stripHtml(line.html) }
            holder.tv.text = plain
            val color = when (line.cssClass) {
                "line-err" -> palette.err
                "line-warn" -> palette.warn
                "line-ok" -> palette.ok
                "line-in" -> palette.accent
                else -> Color.parseColor("#CBE4EC")
            }
            holder.tv.setTextColor(color)
        }
    }

    private class ConsoleVH(val tv: TextView) : RecyclerView.ViewHolder(tv)
}

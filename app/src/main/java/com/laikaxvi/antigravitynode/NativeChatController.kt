package com.laikaxvi.antigravitynode

import android.animation.ValueAnimator
import android.app.ActivityManager
import android.app.AlertDialog
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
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
import android.view.animation.LinearInterpolator
import android.view.inputmethod.EditorInfo
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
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
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure native Android UI controller maintaining 1:1 visual & layout parity with `app.html`
 * (zero WebView allocation -> ~150-220 MB RAM reclaimed, direct in-process observation).
 *
 * Layout parity:
 *  - Topbar (50dp): left `Λ <Title>` (opens Conversations drawer), right `+` (new chat) + `[● Local · XX%]` pill (opens Settings sheet)
 *  - Chat canvas: subtle ambient radial glow, right-aligned gradient user bubbles, left-aligned surface assistant cards
 *    with indented left-border work/phase/tool tree, Fira Code typography throughout
 *  - Composer card: top borderless multiline EditText, bottom bar with circular `+` attach + muted `model ▾` + circular white `↑` send
 *  - Left drawer: Conversations list only (`Conversations` + `+ New`)
 *  - Settings sheet: Android-style category home -> Host This Node (Server, Local GGUF, System Prompt, Telemetry), Workspace Files, AGY Console (Solarized)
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
        val composer: Int,
        val border: Int,
        val borderStrong: Int,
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
        val danger: Int,
        val codeBg: Int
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

    data class StepItem(
        val title: String,
        val status: String // "pending" | "in_progress" | "done" | "failed"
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
        val tools: MutableList<ToolItem> = mutableListOf(),
        val steps: MutableList<StepItem> = mutableListOf()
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

    private val isDarkTheme: Boolean =
        (activity.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
    private val palette: Palette = buildPalette(isDarkTheme)
    private val firaTypeface: Typeface = loadFiraCodeFont()

    private val messages = mutableListOf<ChatMsg>()
    private val pendingAttachments = mutableListOf<PendingAttachment>()
    private val availableModels = mutableListOf<ModelOption>()

    private var activeConversationId: String? = null
    private var activeModelId: String = prefs.getString("selected_model_id", "") ?: ""
    private var activeModelLabel: String = prefs.getString("selected_model_label", "Local GGUF") ?: "Local GGUF"
    private var activeCancelFlag: AtomicBoolean? = null
    @Volatile private var turnInFlight = false
    @Volatile private var pendingDeltaUi = false
    private var streamingMsgIndex = -1

    // Root views
    private lateinit var drawerLayout: DrawerLayout
    private lateinit var topConvTitle: TextView
    private lateinit var topDot: View
    private lateinit var topNodeLabel: TextView
    private lateinit var emptyStateLayout: LinearLayout
    private lateinit var chatRecycler: RecyclerView
    private lateinit var chatAdapter: ChatAdapter
    private lateinit var attachRow: LinearLayout
    private lateinit var modelSelectBtn: TextView
    private lateinit var inputEdit: EditText
    private lateinit var sendBtn: SendStopButtonView

    // Left drawer (Conversations only)
    private lateinit var drawerConvList: LinearLayout

    // Settings sheet state (mirrors app.html #setupSheet)
    private var settingsDialog: Dialog? = null
    private var settingsTitle: TextView? = null
    private var settingsBackBtn: TextView? = null
    private var settingsContentHost: FrameLayout? = null
    private var settingsPage: String = "home"

    // Live console views inside Settings -> AGY Console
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
            refreshTopNodePill()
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

    private fun loadFiraCodeFont(): Typeface {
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

    private fun withAlpha(color: Int, alphaFrac: Float): Int {
        val a = (alphaFrac.coerceIn(0f, 1f) * 255f).toInt()
        return Color.argb(a, Color.red(color), Color.green(color), Color.blue(color))
    }

    private fun buildPalette(isDark: Boolean): Palette {
        if (!isDark) {
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                Palette(
                    bg = resColor(android.R.color.system_neutral1_10, "#FAF9FC"),
                    surface = resColor(android.R.color.system_neutral1_0, "#FFFFFF"),
                    surface2 = resColor(android.R.color.system_neutral2_100, "#E4E2EC"),
                    composer = resColor(android.R.color.system_neutral1_0, "#FFFFFF"),
                    border = resColor(android.R.color.system_neutral2_200, "#D0CEDB"),
                    borderStrong = resColor(android.R.color.system_neutral2_300, "#B8B5C4"),
                    text = resColor(android.R.color.system_neutral1_900, "#1B1B1F"),
                    muted = resColor(android.R.color.system_neutral2_600, "#5F6368"),
                    accent = resColor(android.R.color.system_accent1_600, "#1A73E8"),
                    accent2 = resColor(android.R.color.system_accent3_600, "#7B4BA8"),
                    accentFg = resColor(android.R.color.system_neutral1_0, "#FFFFFF"),
                    userBg = resColor(android.R.color.system_accent1_600, "#1A73E8"),
                    userBg2 = resColor(android.R.color.system_accent3_500, "#8A56C2"),
                    userFg = resColor(android.R.color.system_neutral1_0, "#FFFFFF"),
                    ok = Color.parseColor("#188038"),
                    warn = Color.parseColor("#B06000"),
                    danger = Color.parseColor("#D93025"),
                    codeBg = resColor(android.R.color.system_neutral1_50, "#F2F1F6")
                )
            } else {
                Palette(
                    bg = Color.parseColor("#FAF9FC"),
                    surface = Color.parseColor("#FFFFFF"),
                    surface2 = Color.parseColor("#F0EFF4"),
                    composer = Color.parseColor("#FFFFFF"),
                    border = Color.parseColor("#D8D6E2"),
                    borderStrong = Color.parseColor("#BDBAC9"),
                    text = Color.parseColor("#1B1B1F"),
                    muted = Color.parseColor("#5F6368"),
                    accent = Color.parseColor("#1A73E8"),
                    accent2 = Color.parseColor("#7B4BA8"),
                    accentFg = Color.parseColor("#FFFFFF"),
                    userBg = Color.parseColor("#1A73E8"),
                    userBg2 = Color.parseColor("#7B4BA8"),
                    userFg = Color.parseColor("#FFFFFF"),
                    ok = Color.parseColor("#188038"),
                    warn = Color.parseColor("#B06000"),
                    danger = Color.parseColor("#D93025"),
                    codeBg = Color.parseColor("#F2F1F6")
                )
            }
        }
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Palette(
                bg = resColor(android.R.color.system_neutral1_900, "#0F1115"),
                surface = resColor(android.R.color.system_neutral1_800, "#161920"),
                surface2 = resColor(android.R.color.system_neutral2_800, "#1F242E"),
                composer = resColor(android.R.color.system_neutral1_800, "#171A21"),
                border = resColor(android.R.color.system_neutral2_700, "#252A35"),
                borderStrong = resColor(android.R.color.system_neutral2_600, "#353C4B"),
                text = resColor(android.R.color.system_neutral1_50, "#E6E8EC"),
                muted = resColor(android.R.color.system_neutral2_300, "#8E96A4"),
                accent = resColor(android.R.color.system_accent1_200, "#8AB4F8"),
                accent2 = resColor(android.R.color.system_accent3_200, "#C58AF9"),
                accentFg = resColor(android.R.color.system_accent1_900, "#0F1115"),
                userBg = resColor(android.R.color.system_accent1_700, "#284B7A"),
                userBg2 = resColor(android.R.color.system_accent3_700, "#4B3B7A"),
                userFg = resColor(android.R.color.system_accent1_50, "#F1F3F4"),
                ok = Color.parseColor("#81C995"),
                warn = Color.parseColor("#FDD663"),
                danger = Color.parseColor("#F28B82"),
                codeBg = Color.parseColor("#0A0C10")
            )
        } else {
            Palette(
                bg = Color.parseColor("#0F1115"),
                surface = Color.parseColor("#161920"),
                surface2 = Color.parseColor("#1F242E"),
                composer = Color.parseColor("#171A21"),
                border = Color.parseColor("#252A35"),
                borderStrong = Color.parseColor("#353C4B"),
                text = Color.parseColor("#E6E8EC"),
                muted = Color.parseColor("#8E96A4"),
                accent = Color.parseColor("#8AB4F8"),
                accent2 = Color.parseColor("#C58AF9"),
                accentFg = Color.parseColor("#0F1115"),
                userBg = Color.parseColor("#1C2029"),
                userBg2 = Color.parseColor("#2B3347"),
                userFg = Color.parseColor("#E6E8EC"),
                ok = Color.parseColor("#81C995"),
                warn = Color.parseColor("#FDD663"),
                danger = Color.parseColor("#F28B82"),
                codeBg = Color.parseColor("#0A0C10")
            )
        }
    }

    private fun roundedBg(
        fill: Int,
        radiusDp: Int,
        strokeColor: Int = Color.TRANSPARENT,
        strokeDp: Int = 0
    ): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(fill)
            if (strokeDp > 0 && strokeColor != Color.TRANSPARENT) {
                setStroke(dp(strokeDp), strokeColor)
            }
        }
    }

    private fun bubbleBg(
        fill1: Int,
        fill2: Int?,
        radiusDp: Int,
        smallCorner: String, // "br" | "bl"
        strokeColor: Int = Color.TRANSPARENT,
        strokeDp: Int = 0
    ): GradientDrawable {
        val r = dp(radiusDp).toFloat()
        val s = dp(5).toFloat()
        val radii = if (smallCorner == "br") {
            floatArrayOf(r, r, r, r, s, s, r, r)
        } else {
            floatArrayOf(r, r, r, r, r, r, s, s)
        }
        return (if (fill2 != null) {
            GradientDrawable(GradientDrawable.Orientation.TL_BR, intArrayOf(fill1, fill2))
        } else {
            GradientDrawable().apply { setColor(fill1) }
        }).apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadii = radii
            if (strokeDp > 0 && strokeColor != Color.TRANSPARENT) {
                setStroke(dp(strokeDp), strokeColor)
            }
        }
    }

    /** Subtle radial-glow chat canvas matching `body.chat-bg-ambient #chat` in app.html. */
    private inner class AmbientChatDrawable : Drawable() {
        private val basePaint = Paint().apply { color = palette.bg }
        private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        override fun draw(canvas: Canvas) {
            val b = bounds
            if (b.width() <= 0 || b.height() <= 0) return
            canvas.drawRect(b, basePaint)
            val rad1 = maxOf(b.width(), b.height()) * 0.48f
            glowPaint.shader = RadialGradient(
                b.width() * 0.12f, b.height() * 0.16f, rad1,
                withAlpha(palette.accent, 0.14f), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
            canvas.drawRect(b, glowPaint)
            val rad2 = maxOf(b.width(), b.height()) * 0.50f
            glowPaint.shader = RadialGradient(
                b.width() * 0.88f, b.height() * 0.82f, rad2,
                withAlpha(palette.accent2, 0.13f), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
            canvas.drawRect(b, glowPaint)
        }
        override fun setAlpha(alpha: Int) {}
        override fun setColorFilter(colorFilter: ColorFilter?) {}
        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.OPAQUE
    }

    /** Crisp Antigravity `Λ` brand mark matching app.html SVG icon. */
    private inner class BrandMarkView(sizeDp: Int, private val tint: Int) : View(activity) {
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            color = tint
            strokeWidth = dp(2).toFloat()
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = tint
        }
        private val path = Path()
        init {
            layoutParams = LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp))
        }
        override fun onDraw(canvas: Canvas) {
            val w = width.toFloat()
            val h = height.toFloat()
            path.reset()
            path.moveTo(w * (5f / 24f), h * (17f / 24f))
            path.lineTo(w * 0.5f, h * (5f / 24f))
            path.lineTo(w * (19f / 24f), h * (17f / 24f))
            canvas.drawPath(path, strokePaint)
            canvas.drawCircle(w * 0.5f, h * (15.5f / 24f), w * (1.4f / 24f), dotPaint)
        }
    }

    /** Crisp circular Send (centered ↑) / Stop (centered rounded square on red circle) button. */
    private inner class SendStopButtonView : View(activity) {
        var isStop: Boolean = false
            set(value) {
                if (field != value) {
                    field = value
                    contentDescription = if (value) "Stop" else "Send"
                    invalidate()
                }
            }
        private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        private val stopPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.WHITE
        }
        private val arrowPath = Path()
        private val stopRect = RectF()

        init {
            contentDescription = "Send"
            isClickable = true
            isFocusable = true
        }

        override fun onDraw(canvas: Canvas) {
            val w = width.toFloat()
            val h = height.toFloat()
            val r = minOf(w, h) * 0.5f
            bgPaint.color = if (isStop) palette.danger else palette.text
            canvas.drawCircle(w * 0.5f, h * 0.5f, r, bgPaint)

            if (isStop) {
                val sq = minOf(w, h) * 0.36f
                val left = (w - sq) * 0.5f
                val top = (h - sq) * 0.5f
                stopRect.set(left, top, left + sq, top + sq)
                val cr = dp(2).toFloat()
                canvas.drawRoundRect(stopRect, cr, cr, stopPaint)
            } else {
                arrowPaint.color = palette.bg
                arrowPaint.strokeWidth = dp(2).toFloat()
                val cx = w * 0.5f
                val topY = h * 0.30f
                val botY = h * 0.70f
                val wing = w * 0.19f
                val midY = topY + wing
                arrowPath.reset()
                arrowPath.moveTo(cx, botY)
                arrowPath.lineTo(cx, topY)
                arrowPath.moveTo(cx - wing, midY)
                arrowPath.lineTo(cx, topY)
                arrowPath.lineTo(cx + wing, midY)
                canvas.drawPath(arrowPath, arrowPaint)
            }
        }
    }

    /** Multi-step checklist status icon matching Antigravity's 4-dot active grid, hollow circle, check, and X. */
    private inner class PlanIconView(private val stepStatus: String) : View(activity) {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val path = Path()
        private var phase: Float = 0f
        private var anim: ValueAnimator? = null

        init {
            layoutParams = LinearLayout.LayoutParams(dp(15), dp(15)).apply { marginEnd = dp(10) }
        }

        override fun onAttachedToWindow() {
            super.onAttachedToWindow()
            if (stepStatus == "in_progress" && anim == null) {
                anim = ValueAnimator.ofFloat(0f, 1f).apply {
                    duration = 1200L
                    repeatCount = ValueAnimator.INFINITE
                    interpolator = LinearInterpolator()
                    addUpdateListener {
                        phase = it.animatedValue as Float
                        invalidate()
                    }
                    start()
                }
            }
        }

        override fun onDetachedFromWindow() {
            anim?.cancel()
            anim = null
            super.onDetachedFromWindow()
        }

        override fun onDraw(canvas: Canvas) {
            val w = width.toFloat()
            val h = height.toFloat()
            when (stepStatus) {
                "in_progress" -> {
                    paint.style = Paint.Style.FILL
                    val r = w * 0.11f
                    val coords = arrayOf(
                        w * 0.31f to h * 0.31f,
                        w * 0.69f to h * 0.31f,
                        w * 0.31f to h * 0.69f,
                        w * 0.69f to h * 0.69f
                    )
                    for ((idx, pt) in coords.withIndex()) {
                        val p = ((phase + idx * 0.25f) % 1f)
                        val wave = 0.32f + 0.68f * (1f - kotlin.math.abs(p * 2f - 1f))
                        paint.color = withAlpha(palette.text, wave)
                        canvas.drawCircle(pt.first, pt.second, r, paint)
                    }
                }
                "done" -> {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.5f)
                    paint.strokeCap = Paint.Cap.ROUND
                    paint.strokeJoin = Paint.Join.ROUND
                    paint.color = withAlpha(palette.ok, 0.55f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                    paint.color = palette.ok
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(2f)
                    path.reset()
                    path.moveTo(w * 0.33f, h * 0.51f)
                    path.lineTo(w * 0.45f, h * 0.63f)
                    path.lineTo(w * 0.68f, h * 0.38f)
                    canvas.drawPath(path, paint)
                }
                "failed" -> {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.8f)
                    paint.strokeCap = Paint.Cap.ROUND
                    paint.color = withAlpha(palette.danger, 0.65f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                    paint.color = palette.danger
                    canvas.drawLine(w * 0.36f, h * 0.36f, w * 0.64f, h * 0.64f, paint)
                    canvas.drawLine(w * 0.64f, h * 0.36f, w * 0.36f, h * 0.64f, paint)
                }
                else -> {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.4f)
                    paint.color = withAlpha(palette.muted, 0.72f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                }
            }
        }
    }

    /** TextView with Antigravity-style sweeping shimmer highlight when active. */
    private inner class ShimmerTextView : TextView(activity) {
        private var shimmerOn = false
        private var anim: ValueAnimator? = null
        private val shaderMatrix = Matrix()
        private var gradient: LinearGradient? = null
        private var lastW = 0

        fun setShimmerActive(active: Boolean) {
            if (shimmerOn == active) return
            shimmerOn = active
            if (active) {
                startShimmer()
            } else {
                stopShimmer()
            }
        }

        private fun ensureGradient(w: Int) {
            if (w <= 0) return
            if (gradient == null || lastW != w) {
                lastW = w
                val span = w.toFloat().coerceAtLeast(dp(90).toFloat())
                gradient = LinearGradient(
                    -span, 0f, 0f, 0f,
                    intArrayOf(palette.muted, palette.muted, palette.text, palette.muted, palette.muted),
                    floatArrayOf(0f, 0.34f, 0.50f, 0.66f, 1f),
                    Shader.TileMode.CLAMP
                )
            }
        }

        private fun startShimmer() {
            if (anim != null) return
            anim = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 1800L
                repeatCount = ValueAnimator.INFINITE
                interpolator = LinearInterpolator()
                addUpdateListener {
                    if (!shimmerOn) return@addUpdateListener
                    val w = width.coerceAtLeast(dp(90))
                    ensureGradient(w)
                    val frac = it.animatedValue as Float
                    shaderMatrix.setTranslate(frac * (w * 2.2f), 0f)
                    gradient?.setLocalMatrix(shaderMatrix)
                    paint.shader = gradient
                    invalidate()
                }
                start()
            }
        }

        private fun stopShimmer() {
            anim?.cancel()
            anim = null
            paint.shader = null
            invalidate()
        }

        override fun onDetachedFromWindow() {
            anim?.cancel()
            anim = null
            super.onDetachedFromWindow()
        }

        override fun onAttachedToWindow() {
            super.onAttachedToWindow()
            if (shimmerOn && anim == null) startShimmer()
        }
    }

    private fun dividerView(): View = View(activity).apply {
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1))
        setBackgroundColor(palette.border)
    }

    fun buildRootView(): View {
        @Suppress("DEPRECATION")
        activity.window.statusBarColor = palette.bg
        @Suppress("DEPRECATION")
        activity.window.navigationBarColor = palette.bg
        WindowInsetsControllerCompat(activity.window, activity.window.decorView).apply {
            isAppearanceLightStatusBars = !isDarkTheme
            isAppearanceLightNavigationBars = !isDarkTheme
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

        ViewCompat.setOnApplyWindowInsetsListener(mainCol) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.setPadding(sys.left, sys.top, sys.right, maxOf(sys.bottom, ime.bottom))
            insets
        }

        mainCol.addView(buildTopBar())
        mainCol.addView(dividerView())

        // Main chat canvas (#chat)
        val chatFrame = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            background = AmbientChatDrawable()
        }

        chatAdapter = ChatAdapter()
        chatRecycler = RecyclerView(activity).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            layoutManager = LinearLayoutManager(activity).apply { stackFromEnd = false }
            adapter = chatAdapter
            itemAnimator = null
            clipToPadding = false
            setPadding(dp(14), dp(16), dp(14), dp(12))
        }
        chatFrame.addView(chatRecycler)

        emptyStateLayout = buildEmptyState()
        chatFrame.addView(emptyStateLayout)
        mainCol.addView(chatFrame)

        mainCol.addView(buildComposer())

        drawerLayout.addView(mainCol)
        drawerLayout.addView(buildConversationsDrawer())

        waitForRuntimeAndInit()
        return drawerLayout
    }

    /** Exact match to app.html `.topbar`: left `Λ <Title>` -> drawer, right `+` + `[● Local · XX%]` -> Settings sheet. */
    private fun buildTopBar(): View {
        val bar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50))
            setPadding(dp(10), 0, dp(12), 0)
            setBackgroundColor(palette.bg)
        }

        val brandBtn = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), dp(6), dp(8), dp(6))
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
            setOnClickListener {
                refreshConversationsDrawer()
                drawerLayout.openDrawer(GravityCompat.START)
            }
        }
        brandBtn.addView(BrandMarkView(19, palette.accent).apply {
            (layoutParams as LinearLayout.LayoutParams).marginEnd = dp(8)
        })
        topConvTitle = TextView(activity).apply {
            text = "Antigravity"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
            setTypeface(firaTypeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        brandBtn.addView(topConvTitle)
        bar.addView(brandBtn)

        val newChatBtn = TextView(activity).apply {
            text = "+"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(6) }
            setOnClickListener { startNewChat() }
        }
        bar.addView(newChatBtn)

        val nodePill = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), 0, dp(10), 0)
            background = roundedBg(palette.surface, 999, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30))
            setOnClickListener { openSettingsSheet("home") }
        }
        topDot = View(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(7), dp(7)).apply { marginEnd = dp(6) }
            background = roundedBg(palette.ok, 999)
        }
        topNodeLabel = TextView(activity).apply {
            text = "Local"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            maxLines = 1
        }
        nodePill.addView(topDot)
        nodePill.addView(topNodeLabel)
        bar.addView(nodePill)
        return bar
    }

    /** Exact match to app.html `.empty`. */
    private fun buildEmptyState(): LinearLayout {
        return LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setPadding(dp(28), dp(24), dp(28), dp(24))

            val badge = FrameLayout(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(42), dp(42)).apply { bottomMargin = dp(10) }
                background = roundedBg(palette.surface, 12, palette.border, 1)
                addView(BrandMarkView(22, palette.accent).apply {
                    layoutParams = FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER)
                })
            }
            addView(badge)

            addView(TextView(activity).apply {
                text = "What are we working on?"
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
                setTypeface(firaTypeface, Typeface.BOLD)
                gravity = Gravity.CENTER
            })

            addView(TextView(activity).apply {
                text = "Chat directly with your on-device Antigravity agent, attach files with +, or prefix with /agy to run CLI commands."
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(8)
                    bottomMargin = dp(14)
                }
            })

            val chips = listOf(
                "/agy mcp list" to "/agy mcp list",
                "Device status" to "Check my device battery and RAM status.",
                "Workspace files" to "List the files in my workspace."
            )
            val chipRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            for ((idx, pair) in chips.withIndex()) {
                val (label, prompt) = pair
                chipRow.addView(TextView(activity).apply {
                    text = label
                    typeface = firaTypeface
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    setPadding(dp(11), dp(6), dp(11), dp(6))
                    background = roundedBg(palette.surface, 999, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        if (idx > 0) marginStart = dp(6)
                    }
                    setOnClickListener {
                        inputEdit.setText(prompt)
                        sendCurrentMessage()
                    }
                })
            }
            addView(chipRow)
        }
    }

    /** Exact match to app.html `.composer-wrap > .composer-card`: input row on top, `+` + `model ▾` + white circular `↑` on bottom. */
    private fun buildComposer(): View {
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(12), dp(8), dp(12), dp(12))
            setBackgroundColor(palette.bg)
        }

        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(12), dp(10), dp(10), dp(8))
            background = roundedBg(palette.composer, 16, palette.border, 1)
        }

        // Row 0: Pending attachments strip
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
        card.addView(attachScroll)

        // Row 1 (TOP): Borderless multiline textarea
        inputEdit = EditText(activity).apply {
            hint = "Ask Antigravity or run /agy …"
            typeface = firaTypeface
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            background = null
            maxLines = 5
            minHeight = dp(28)
            setPadding(0, dp(2), 0, dp(6))
            imeOptions = EditorInfo.IME_ACTION_SEND
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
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
        card.addView(inputEdit)

        // Row 2 (BOTTOM `.composer-bar`): `+` + `Local GGUF · model ▾` on left, circular white `↑` on right
        val bar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }

        val attachBtn = TextView(activity).apply {
            text = "+"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            gravity = Gravity.CENTER
            background = roundedBg(palette.surface2, 999, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(dp(30), dp(30)).apply { marginEnd = dp(6) }
            setOnClickListener { onPickAttachments() }
        }
        bar.addView(attachBtn)

        modelSelectBtn = TextView(activity).apply {
            text = "${shortModelLabel(activeModelLabel)} ▾"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(4), dp(4), dp(8), dp(4))
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener { showModelPickerDialog() }
        }
        bar.addView(modelSelectBtn)

        sendBtn = SendStopButtonView().apply {
            layoutParams = LinearLayout.LayoutParams(dp(30), dp(30)).apply { marginStart = dp(6) }
            setOnClickListener {
                if (turnInFlight) {
                    activeCancelFlag?.set(true)
                    Toast.makeText(activity, "Stopping generation…", Toast.LENGTH_SHORT).show()
                } else {
                    sendCurrentMessage()
                }
            }
        }
        bar.addView(sendBtn)
        card.addView(bar)
        wrap.addView(card)
        return wrap
    }

    /** Exact match to app.html `#convDrawer`: left 280dp drawer with ONLY Conversations + `+ New`. */
    private fun buildConversationsDrawer(): View {
        val drawer = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = DrawerLayout.LayoutParams(dp(280), ViewGroup.LayoutParams.MATCH_PARENT, GravityCompat.START)
            setBackgroundColor(palette.surface)
        }
        ViewCompat.setOnApplyWindowInsetsListener(drawer) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(0, sys.top, 0, sys.bottom)
            insets
        }

        val head = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50))
            setPadding(dp(14), 0, dp(12), 0)
        }
        head.addView(TextView(activity).apply {
            text = "Conversations"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(firaTypeface, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        head.addView(TextView(activity).apply {
            text = "+ New"
            typeface = firaTypeface
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTypeface(firaTypeface, Typeface.BOLD)
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg(palette.accent, 8)
            setOnClickListener {
                drawerLayout.closeDrawer(GravityCompat.START)
                startNewChat()
            }
        })
        drawer.addView(head)
        drawer.addView(dividerView())

        val scroll = ScrollView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        drawerConvList = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
        }
        scroll.addView(drawerConvList)
        drawer.addView(scroll)
        return drawer
    }

    /** Exact match to app.html `#setupSheet`: full-screen modal with `< Title` + `Done` header and category navigation. */
    private fun openSettingsSheet(initialPage: String = "home") {
        if (settingsDialog?.isShowing == true) {
            navigateSettingsPage(initialPage)
            return
        }
        val dlg = Dialog(activity, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dlg.window?.let { w ->
            @Suppress("DEPRECATION")
            w.statusBarColor = palette.bg
            @Suppress("DEPRECATION")
            w.navigationBarColor = palette.bg
        }

        val root = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(palette.bg)
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.setPadding(sys.left, sys.top, sys.right, maxOf(sys.bottom, ime.bottom))
            insets
        }

        val header = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50))
            setPadding(dp(10), 0, dp(12), 0)
            setBackgroundColor(palette.bg)
        }
        val backBtn = TextView(activity).apply {
            text = "‹"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(4) }
            setOnClickListener { navigateSettingsPage("home") }
        }
        val title = TextView(activity).apply {
            text = "Settings"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setTypeface(firaTypeface, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val doneBtn = TextView(activity).apply {
            text = "Done"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = roundedBg(palette.surface, 8, palette.border, 1)
            setOnClickListener { dlg.dismiss() }
        }
        header.addView(backBtn)
        header.addView(title)
        header.addView(doneBtn)
        root.addView(header)
        root.addView(dividerView())

        val host = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        root.addView(host)

        settingsBackBtn = backBtn
        settingsTitle = title
        settingsContentHost = host
        settingsDialog = dlg
        dlg.setContentView(root)
        dlg.setOnDismissListener {
            settingsDialog = null
            settingsBackBtn = null
            settingsTitle = null
            settingsContentHost = null
            consoleAdapter = null
            consoleRecycler = null
        }
        navigateSettingsPage(initialPage)
        dlg.show()
    }

    private fun navigateSettingsPage(page: String) {
        settingsPage = page
        val host = settingsContentHost ?: return
        host.removeAllViews()
        consoleAdapter = null
        consoleRecycler = null

        settingsBackBtn?.visibility = if (page == "home") View.GONE else View.VISIBLE
        settingsTitle?.text = when (page) {
            "node" -> "Host This Node"
            "files" -> "Workspace Files"
            "console" -> "AGY Console"
            else -> "Settings"
        }

        val view: View = when (page) {
            "node" -> buildHostNodeTab()
            "files" -> buildWorkspaceFilesTab()
            "console" -> buildConsoleTab()
            else -> buildSettingsHomeTab()
        }
        host.addView(view)
    }

    private fun buildSettingsHomeTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(20))
        }

        fun groupLabel(text: String) {
            col.addView(TextView(activity).apply {
                this.text = text.uppercase(Locale.US)
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setTypeface(firaTypeface, Typeface.BOLD)
                setPadding(dp(4), dp(12), dp(4), dp(6))
            })
        }

        fun settingsRow(glyph: String, title: String, sub: String, onClick: () -> Unit) {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(12), dp(12), dp(12), dp(12))
                background = roundedBg(palette.surface, 12, palette.border, 1)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
                setOnClickListener { onClick() }
            }
            row.addView(TextView(activity).apply {
                text = glyph
                typeface = firaTypeface
                setTextColor(palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(10) }
                background = roundedBg(palette.surface2, 9)
            })
            val body = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            body.addView(TextView(activity).apply {
                text = title
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setTypeface(firaTypeface, Typeface.BOLD)
            })
            body.addView(TextView(activity).apply {
                text = sub
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(2)
                }
            })
            row.addView(body)
            row.addView(TextView(activity).apply {
                text = "›"
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                setPadding(dp(8), 0, 0, 0)
            })
            col.addView(row)
        }

        val gg = NodeForegroundService.liveRuntime?.server?.localGguf
        val nodeSub = if (gg?.isRunning() == true) {
            "Warm: ${gg.loadedModelName} · ${gg.perfProfile} · ${if (gg.gpuOffloadEnabled) "OpenCL" else "NEON"}"
        } else {
            "Server controls, Local GGUF engine, storage & telemetry"
        }

        groupLabel("Host Node")
        settingsRow("▤", "Host This Node", nodeSub) { navigateSettingsPage("node") }

        groupLabel("Tools & Diagnostics")
        settingsRow("▸_", "AGY Console", "Live Solarized terminal, engine benchmarks & Copy Logs") { navigateSettingsPage("console") }
        settingsRow("◫", "Workspace Files", "Browse workspace files, skills & generated outputs") { navigateSettingsPage("files") }

        groupLabel("Interface")
        settingsRow("◈", "Switch to Classic Web UI", "Open WebView UI for QR pairing, accounts & theme editor") {
            settingsDialog?.dismiss()
            onSwitchToWebUi()
        }

        scroll.addView(col)
        return scroll
    }

    private fun settingsCard(title: String): LinearLayout {
        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
            background = roundedBg(palette.surface, 12, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        card.addView(TextView(activity).apply {
            text = title
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTypeface(firaTypeface, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        })
        return card
    }

    private fun uiBtn(label: String, primary: Boolean = false, danger: Boolean = false, onClick: () -> Unit): TextView {
        val bg = when {
            danger -> withAlpha(palette.danger, 0.16f)
            primary -> palette.accent
            else -> palette.surface2
        }
        val fg = when {
            danger -> palette.danger
            primary -> palette.accentFg
            else -> palette.text
        }
        val stroke = when {
            danger -> palette.danger
            primary -> Color.TRANSPARENT
            else -> palette.border
        }
        return TextView(activity).apply {
            text = label
            typeface = firaTypeface
            setTextColor(fg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            if (primary) setTypeface(firaTypeface, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(dp(10), dp(9), dp(10), dp(9))
            background = roundedBg(bg, 9, stroke, if (stroke == Color.TRANSPARENT) 0 else 1)
            setOnClickListener { onClick() }
        }
    }

    private fun buildHostNodeTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }

        // 1. Server Controls
        val srvCard = settingsCard("Server Controls")
        val running = NodeForegroundService.isRunning
        val row1 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        row1.addView(uiBtn(if (running) "● Host Node: Running" else "○ Host Node: Stopped", primary = running) {
            onToggleNodeService()
            mainHandler.postDelayed({ navigateSettingsPage("node"); refreshTopNodePill() }, 500)
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        row1.addView(uiBtn("Storage Access") { onRequestStorageAccess() }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        srvCard.addView(row1)

        val ep = NodeForegroundService.currentEndpoint()
        srvCard.addView(TextView(activity).apply {
            text = "Endpoint (tap to copy): $ep"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            setOnClickListener { copyToClipboard("Node Endpoint", ep) }
        })
        col.addView(srvCard)

        // 2. Local GGUF Engine (On-Device)
        val ggCard = settingsCard("Local GGUF Engine (On-Device)")
        val rt = NodeForegroundService.liveRuntime
        val gg = rt?.server?.localGguf
        if (gg != null) {
            val statusTxt = if (gg.isRunning()) {
                "Loaded: ${gg.loadedModelName} (${gg.loadedBackend})"
            } else {
                "Idle · ${gg.discoverModels().size} GGUF model(s) on disk"
            }
            ggCard.addView(TextView(activity).apply {
                text = statusTxt
                typeface = firaTypeface
                setTextColor(if (gg.isRunning()) palette.ok else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            })

            // Segmented engine row
            val engRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            for ((idx, eng) in listOf("agy-engine" to "agy-engine (Custom)", "llama.cpp" to "llama.cpp").withIndex()) {
                engRow.addView(uiBtn(eng.second, primary = gg.engineBackend == eng.first) {
                    gg.engineBackend = eng.first
                    navigateSettingsPage("node")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx == 0) marginEnd = dp(6)
                    }
                })
            }
            ggCard.addView(engRow)

            // Segmented performance profile row
            val profRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            for ((idx, p) in listOf("auto", "eco", "balanced", "turbo").withIndex()) {
                profRow.addView(uiBtn(p.replaceFirstChar { it.uppercase() }, primary = gg.perfProfile.equals(p, true)) {
                    gg.perfProfile = p
                    navigateSettingsPage("node")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(4)
                    }
                })
            }
            ggCard.addView(profRow)

            // GPU CoExec checkbox
            ggCard.addView(CheckBox(activity).apply {
                text = "Adreno OpenCL GPU Offload (auto speed gate)"
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                isChecked = gg.gpuOffloadEnabled
                setOnCheckedChangeListener { _, checked -> gg.gpuOffloadEnabled = checked }
            })

            val actRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(8)
                }
            }
            actRow.addView(uiBtn("Scan Models") {
                refreshModelsAsync()
                navigateSettingsPage("node")
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
            })
            actRow.addView(uiBtn("Unload", danger = true) {
                bgExec.submit {
                    gg.unload()
                    mainHandler.post {
                        Toast.makeText(activity, "Model unloaded", Toast.LENGTH_SHORT).show()
                        navigateSettingsPage("node")
                    }
                }
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            ggCard.addView(actRow)
        }
        col.addView(ggCard)

        // 2b. Abliteration.ai API (Node-Only, same security model as agy CLI)
        if (gg != null) {
            val ablCard = settingsCard("Abliteration.ai API (Node-Only)")
            val ablHint = if (gg.ablApiKey.length >= 4) "••••${gg.ablApiKey.takeLast(4)}" else ""
            val ablStatusTv = TextView(activity).apply {
                text = if (gg.isAblConfigured()) {
                    "Connected (${gg.ablModels.size} model(s)) · Saved $ablHint"
                } else {
                    "Not configured · API key is stored only on this device"
                }
                typeface = firaTypeface
                setTextColor(if (gg.isAblConfigured()) palette.ok else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            ablCard.addView(ablStatusTv)

            val ablKeyInput = EditText(activity).apply {
                hint = if (ablHint.isNotBlank()) "Saved ($ablHint) — enter new key to replace" else "Abliteration.ai API Key (ak_…)"
                inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
                setSingleLine(true)
                typeface = firaTypeface
                setTextColor(palette.text)
                setHintTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                background = GradientDrawable().apply {
                    setColor(palette.panelAlt)
                    setStroke(dp(1), palette.border)
                    cornerRadius = dp(8).toFloat()
                }
                setPadding(dp(10), dp(8), dp(10), dp(8))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
            }
            ablCard.addView(ablKeyInput)

            val ablBaseInput = EditText(activity).apply {
                setText(gg.ablBaseUrl)
                hint = "https://api.abliteration.ai/v1"
                inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_URI
                setSingleLine(true)
                typeface = firaTypeface
                setTextColor(palette.text)
                setHintTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                background = GradientDrawable().apply {
                    setColor(palette.panelAlt)
                    setStroke(dp(1), palette.border)
                    cornerRadius = dp(8).toFloat()
                }
                setPadding(dp(10), dp(8), dp(10), dp(8))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            ablCard.addView(ablBaseInput)

            val ablBtnRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            ablBtnRow.addView(uiBtn(if (gg.isAblConfigured()) "Sync / Update" else "Connect", primary = true) {
                val rawKey = ablKeyInput.text?.toString().orEmpty()
                val rawBase = ablBaseInput.text?.toString().orEmpty()
                ablStatusTv.text = "Validating key & syncing Abliteration.ai models…"
                ablStatusTv.setTextColor(palette.muted)
                bgExec.submit {
                    val (ok, msg) = gg.configureAbl(rawKey, rawBase, disconnect = false)
                    mainHandler.post {
                        Toast.makeText(activity, msg, Toast.LENGTH_SHORT).show()
                        refreshModelsAsync()
                        if (ok) {
                            ablKeyInput.setText("")
                            navigateSettingsPage("node")
                        } else {
                            ablStatusTv.text = msg
                            ablStatusTv.setTextColor(palette.danger)
                        }
                    }
                }
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (gg.isAblConfigured()) marginEnd = dp(6)
                }
            })
            if (gg.isAblConfigured()) {
                ablBtnRow.addView(uiBtn("Disconnect", danger = true) {
                    bgExec.submit {
                        val (_, msg) = gg.configureAbl("", "", disconnect = true)
                        mainHandler.post {
                            Toast.makeText(activity, msg, Toast.LENGTH_SHORT).show()
                            refreshModelsAsync()
                            navigateSettingsPage("node")
                        }
                    }
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
            }
            ablCard.addView(ablBtnRow)
            col.addView(ablCard)
        }

        // 3. Device Telemetry (2x2 grid matching app.html `.grid-2`)
        val telCard = settingsCard("Device Telemetry")
        val tel = hardware.getTelemetry()
        val am = activity.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am?.getMemoryInfo(mi)
        val freeMb = mi.availMem / (1024 * 1024)
        val totalMb = mi.totalMem / (1024 * 1024)
        val upSec = SystemClock.elapsedRealtime() / 1000

        fun statTile(k: String, v: String): LinearLayout {
            return LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(10), dp(8), dp(10), dp(8))
                background = roundedBg(palette.bg, 9, palette.border, 1)
                addView(TextView(activity).apply {
                    text = k
                    typeface = firaTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                addView(TextView(activity).apply {
                    text = v
                    typeface = firaTypeface
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                    setTypeface(firaTypeface, Typeface.BOLD)
                })
            }
        }
        val g1 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        g1.addView(statTile("Battery", "${tel.optInt("batteryPct", 0)}%${if (tel.optBoolean("charging")) " ⚡" else ""}").apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        g1.addView(statTile("Temp", String.format(Locale.US, "%.1f°C", tel.optDouble("tempC", 0.0))).apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        telCard.addView(g1)

        val g2 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        g2.addView(statTile("RAM Free", "${freeMb} / ${totalMb} MB").apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        })
        g2.addView(statTile("Uptime", "${upSec / 3600}h ${(upSec % 3600) / 60}m").apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        telCard.addView(g2)
        col.addView(telCard)

        scroll.addView(col)
        return scroll
    }

    private fun buildWorkspaceFilesTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }
        val ws = NodeForegroundService.liveRuntime?.agy?.workspaceDir
        if (ws == null) {
            col.addView(TextView(activity).apply {
                text = "Node workspace not ready."
                typeface = firaTypeface
                setTextColor(palette.muted)
            })
            scroll.addView(col)
            return scroll
        }
        col.addView(TextView(activity).apply {
            text = ws.absolutePath
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(10)
            }
        })
        val files = ws.walkTopDown()
            .maxDepth(3)
            .filter { it != ws && it.name != "__pycache__" }
            .sortedBy { it.relativeTo(ws).path }
            .take(80)
            .toList()
        if (files.isEmpty()) {
            col.addView(TextView(activity).apply {
                text = "(workspace empty)"
                typeface = firaTypeface
                setTextColor(palette.muted)
            })
        } else {
            for (f in files) {
                val rel = f.relativeTo(ws).path
                val meta = if (f.isDirectory) "[DIR]" else "${f.length()} B"
                col.addView(TextView(activity).apply {
                    text = "$rel  $meta"
                    typeface = firaTypeface
                    setTextColor(if (f.isDirectory) palette.accent else palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    setPadding(dp(10), dp(8), dp(10), dp(8))
                    background = roundedBg(palette.surface, 9, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(6)
                    }
                    setOnClickListener {
                        if (f.isFile && f.length() < 64_000) {
                            val txt = try { f.readText(Charsets.UTF_8) } catch (e: Exception) { "Error: ${e.message}" }
                            AlertDialog.Builder(activity)
                                .setTitle(rel)
                                .setMessage(txt.take(4000))
                                .setPositiveButton("Close", null)
                                .show()
                        }
                    }
                })
            }
        }
        scroll.addView(col)
        return scroll
    }

    /** Exact Solarized Dark AGY Console matching app.html (`#002b36` background + bottom action pills + Copy Logs). */
    private fun buildConsoleTab(): View {
        val root = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#002B36"))
        }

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
            setPadding(dp(8), dp(8), dp(8), dp(10))
            setBackgroundColor(Color.parseColor("#073642"))
        }
        fun termBtn(label: String, onClick: () -> Unit): TextView = TextView(activity).apply {
            text = label
            typeface = firaTypeface
            setTextColor(Color.parseColor("#93A1A1"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            gravity = Gravity.CENTER
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(Color.parseColor("#002B36"), 7, Color.parseColor("#1B4D5C"), 1)
            setOnClickListener { onClick() }
        }
        footer.addView(termBtn("Copy Logs") {
            val allText = consoleLines.joinToString("\n") { it.plain.ifBlank { stripHtml(it.html) } }
            copyToClipboard("AGY Console Logs", allText)
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.3f).apply { marginEnd = dp(5) }
        })
        footer.addView(termBtn("/models") {
            NodeForegroundService.liveRuntime?.let { rt ->
                bgExec.submit {
                    val models = rt.server.localGguf.discoverModels()
                    AgyConsoleHandler.emitRaw("Local GGUF models: ${models.size}", "line-ok")
                    models.forEach { AgyConsoleHandler.emitRaw("  • ${it.name} (${rt.server.localGguf.formatSize(it.sizeBytes)})") }
                }
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) }
        })
        footer.addView(termBtn("/reload") {
            NodeForegroundService.liveRuntime?.let { rt ->
                bgExec.submit {
                    rt.agy.closeProcess()
                    AgyConsoleHandler.emitRaw("Reloaded warm agy session.", "line-ok")
                }
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) }
        })
        footer.addView(termBtn("Clear") {
            consoleLines.clear()
            adapter.notifyDataSetChanged()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.9f)
        })
        root.addView(footer)

        if (consoleLines.isNotEmpty()) rv.scrollToPosition(consoleLines.size - 1)
        return root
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
        refreshTopNodePill()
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
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                setPadding(dp(8), dp(4), dp(8), dp(4))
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
            if (attempt < 20) mainHandler.postDelayed({ waitForRuntimeAndInit(attempt + 1) }, 250L)
            return
        }
        rt.server.localGguf.triggerBackgroundPrewarm()
        refreshModelsAsync()
        refreshTopNodePill()
        refreshConversationsDrawer()
        loadLatestConversationIfEmpty()
    }

    private fun loadLatestConversationIfEmpty() {
        if (messages.isNotEmpty() || activeConversationId != null) return
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val list = rt.server.convStore.listSummaries(null)
            if (list.length() > 0) {
                val firstId = list.optJSONObject(0)?.optString("conversationId").orEmpty()
                if (firstId.isNotBlank()) mainHandler.post { loadConversation(firstId) }
            }
        }
    }

    private fun refreshModelsAsync() {
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val discovered = mutableListOf<ModelOption>()
            for (g in rt.server.localGguf.discoverModels()) {
                discovered.add(
                    ModelOption(
                        id = g.id,
                        label = "Local GGUF · ${g.name}",
                        isLocalGguf = true
                    )
                )
            }
            if (rt.server.localGguf.isAblConfigured()) {
                val ablList = rt.server.localGguf.ablModels.ifEmpty { listOf("abliterated-model") }
                for (mId in ablList) {
                    discovered.add(
                        ModelOption(
                            id = "abl:$mId",
                            label = "Abliteration · $mId",
                            isLocalGguf = false
                        )
                    )
                }
            }
            try {
                for ((id, label) in rt.agy.listModels(force = false)) {
                    discovered.add(ModelOption(id = id, label = label, isLocalGguf = false))
                }
            } catch (_: Exception) {}

            mainHandler.post {
                availableModels.clear()
                availableModels.addAll(discovered)
                if (activeModelId.isBlank() && availableModels.isNotEmpty()) {
                    val firstLocal = availableModels.firstOrNull { it.isLocalGguf } ?: availableModels.first()
                    selectModel(firstLocal)
                } else {
                    availableModels.firstOrNull { it.id == activeModelId }?.let { activeModelLabel = it.label }
                    modelSelectBtn.text = "${shortModelLabel(activeModelLabel)} ▾"
                }
            }
        }
    }

    private fun shortModelLabel(full: String): String {
        val clean = full.removeSuffix(".gguf")
        return if (clean.length > 26) clean.take(25) + "…" else clean
    }

    private fun selectModel(opt: ModelOption) {
        activeModelId = opt.id
        activeModelLabel = opt.label
        prefs.edit()
            .putString("selected_model_id", opt.id)
            .putString("selected_model_label", opt.label)
            .apply()
        modelSelectBtn.text = "${shortModelLabel(opt.label)} ▾"
    }

    private fun showModelPickerDialog() {
        refreshModelsAsync()
        if (availableModels.isEmpty()) {
            Toast.makeText(activity, "No models discovered yet. Check Storage Access in Settings → Host This Node.", Toast.LENGTH_LONG).show()
            return
        }
        val labels = availableModels.map { it.label }.toTypedArray()
        val checked = availableModels.indexOfFirst { it.id == activeModelId }.coerceAtLeast(0)
        AlertDialog.Builder(activity)
            .setTitle("Model")
            .setSingleChoiceItems(labels, checked) { dlg, which ->
                selectModel(availableModels[which])
                dlg.dismiss()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun refreshTopNodePill() {
        val tel = hardware.getTelemetry()
        val bat = tel.optInt("batteryPct", -1)
        val running = NodeForegroundService.isRunning
        topDot.background = roundedBg(if (running) palette.ok else palette.danger, 999)
        topNodeLabel.text = if (running) {
            if (bat >= 0) "Local · $bat%" else "Local"
        } else {
            "Stopped"
        }
    }

    private fun refreshConversationsDrawer() {
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val arr = rt.server.convStore.listSummaries(activeConversationId)
            mainHandler.post {
                drawerConvList.removeAllViews()
                if (arr.length() == 0) {
                    drawerConvList.addView(TextView(activity).apply {
                        text = "No conversations yet."
                        typeface = firaTypeface
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        setPadding(dp(8), dp(12), dp(8), dp(12))
                    })
                    return@post
                }
                for (i in 0 until arr.length()) {
                    val c = arr.optJSONObject(i) ?: continue
                    val cid = c.optString("conversationId", c.optString("id"))
                    val title = c.optString("title", "Conversation").ifBlank { "Conversation" }
                    val count = c.optInt("messageCount", 0)
                    val isActive = cid == activeConversationId

                    val row = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        setPadding(dp(10), dp(9), dp(8), dp(9))
                        background = roundedBg(
                            if (isActive) palette.surface2 else Color.TRANSPARENT,
                            9,
                            if (isActive) palette.borderStrong else Color.TRANSPARENT,
                            if (isActive) 1 else 0
                        )
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            bottomMargin = dp(4)
                        }
                        setOnClickListener {
                            drawerLayout.closeDrawer(GravityCompat.START)
                            loadConversation(cid)
                        }
                    }
                    val meta = LinearLayout(activity).apply {
                        orientation = LinearLayout.VERTICAL
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    }
                    meta.addView(TextView(activity).apply {
                        text = title
                        typeface = firaTypeface
                        setTextColor(palette.text)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                    })
                    meta.addView(TextView(activity).apply {
                        text = "$count msgs"
                        typeface = firaTypeface
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                    })
                    row.addView(meta)
                    row.addView(TextView(activity).apply {
                        text = "×"
                        typeface = firaTypeface
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                        gravity = Gravity.CENTER
                        layoutParams = LinearLayout.LayoutParams(dp(26), dp(26))
                        setOnClickListener {
                            rt.server.convStore.deleteConversation(cid)
                            if (cid == activeConversationId) startNewChat()
                            refreshConversationsDrawer()
                        }
                    })
                    drawerConvList.addView(row)
                }
            }
        }
    }

    private fun startNewChat() {
        if (turnInFlight) activeCancelFlag?.set(true)
        activeConversationId = null
        messages.clear()
        topConvTitle.text = "Antigravity"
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
                    val msg = ChatMsg(
                        role = m.optString("role", "user"),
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
                            val tNameLoaded = to.optString("name", "tool")
                            val tSt = to.optString("status", "done")
                            msg.tools.add(
                                ToolItem(
                                    name = tNameLoaded,
                                    status = tSt,
                                    label = to.optString("label", tNameLoaded),
                                    args = to.optJSONObject("args") ?: JSONObject(),
                                    output = to.optString("output", ""),
                                    durationMs = if (to.has("durationMs")) to.optLong("durationMs") else null,
                                    detailOpen = false
                                )
                            )
                        }
                    }
                    val sArr = m.optJSONArray("steps")
                    if (sArr != null) {
                        for (si in 0 until sArr.length()) {
                            val so = sArr.optJSONObject(si) ?: continue
                            val sTitle = so.optString("title", "").trim()
                            if (sTitle.isNotBlank()) {
                                msg.steps.add(StepItem(sTitle, so.optString("status", "done")))
                            }
                        }
                    }
                    loaded.add(msg)
                }
            }
            val title = conv.optString("title", "Antigravity").ifBlank { "Antigravity" }
            mainHandler.post {
                activeConversationId = cid
                topConvTitle.text = title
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
        sendBtn.isStop = turnInFlight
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
            Toast.makeText(activity, "Node service is still starting…", Toast.LENGTH_SHORT).show()
            return
        }

        val attsSnapshot = pendingAttachments.toList()
        pendingAttachments.clear()
        renderAttachmentsRow()
        inputEdit.setText("")

        val displayUser = rawText.ifBlank { "Please inspect the attached file(s)." }
        if (messages.isEmpty()) {
            topConvTitle.text = displayUser.replace(Regex("\\s+"), " ").take(40)
        }

        val priorJson = JSONArray()
        for (m in messages) {
            val obj = JSONObject()
                .put("role", m.role)
                .put("content", m.content)
            if (m.tools.isNotEmpty()) {
                val tArr = JSONArray()
                for (t in m.tools) {
                    tArr.put(JSONObject().put("name", t.name).put("args", t.args).put("output", t.output.take(500)))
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
                if (displayUser.startsWith("/agy ") || displayUser == "/agy") {
                    val rawArgs = displayUser.removePrefix("/agy").trim()
                    val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
                    val cliOut = rt.agy.runDirectCli(argsList)
                    val reply = "```\n$cliOut\n```"
                    rt.server.convStore.finishTurn(turnKey, cidSnapshot, displayUser, reply, null, priorJson)
                    mainHandler.post { finishAssistantMessage(assistantMsg, reply, isErr = false) }
                    return@submit
                }

                val onEventDirect: (JSONObject) -> Unit = { ev ->
                    rt.server.convStore.updateLiveTurn(turnKey, ev)
                    handleDirectAgentEvent(assistantMsg, ev)
                }

                val isAblModel = chosenModel != null && chosenModel.startsWith("abl:")
                val useLocalGguf = chosenModel != null && chosenModel.startsWith("gguf:")
                val result = when {
                    isAblModel -> {
                        rt.server.ablAgent.runTurn(
                            prompt = fullPrompt,
                            modelSpec = chosenModel!!,
                            requestedConversationId = cidSnapshot,
                            priorMessages = priorJson,
                            isCancelled = { cancelFlag.get() },
                            onHeartbeat = {},
                            onEvent = onEventDirect
                        )
                    }
                    useLocalGguf -> {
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
                    }
                    else -> {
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
                    phases = result.optJSONArray("phases"),
                    steps = result.optJSONArray("steps")
                )
                mainHandler.post {
                    if (!finalCid.isNullOrBlank()) activeConversationId = finalCid
                    val shown = if (cancelFlag.get() && assistantMsg.content.isBlank()) "(Stopped)" else finalReply.ifBlank { assistantMsg.content }
                    finishAssistantMessage(assistantMsg, shown, isErr = false)
                }
            } catch (e: Exception) {
                mainHandler.post { finishAssistantMessage(assistantMsg, "Error: ${e.message}", isErr = true) }
            }
        }
    }

    private fun handleDirectAgentEvent(msg: ChatMsg, ev: JSONObject) {
        val statusStr = ev.optString("status")
        val phaseObj = ev.optJSONObject("phase")
        val toolObj = ev.optJSONObject("tool")
        val stepsArr = ev.optJSONArray("steps")
        val delta = ev.optString("delta")
        val cid = ev.optString("conversationId")

        mainHandler.post {
            if (cid.isNotBlank()) activeConversationId = cid
            var needsStructUpdate = false

            if (statusStr.isNotBlank()) {
                msg.status = statusStr
                needsStructUpdate = true
            }
            if (stepsArr != null) {
                msg.steps.clear()
                for (si in 0 until stepsArr.length()) {
                    val so = stepsArr.optJSONObject(si) ?: continue
                    val title = so.optString("title", "").trim()
                    if (title.isNotBlank()) {
                        msg.steps.add(StepItem(title, so.optString("status", "pending")))
                    }
                }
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
                            durationMs = if (tStatus == "running") null else 0L,
                            detailOpen = false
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
        refreshTopNodePill()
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

    private fun formatRelativeAge(ts: Long): String {
        val diffSec = maxOf(0L, (System.currentTimeMillis() - ts) / 1000L)
        return when {
            diffSec < 10 -> "Just now"
            diffSec < 60 -> "${diffSec}s ago"
            diffSec < 3600 -> "${diffSec / 60}m ago"
            diffSec < 86400 -> "${diffSec / 3600}h ago"
            else -> "${diffSec / 86400}d ago"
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
            .replace(Regex("^Checking\\b", RegexOption.IGNORE_CASE), "Checked")
            .replace(Regex("^Exploring\\b", RegexOption.IGNORE_CASE), "Explored")
            .replace(Regex("^Installing\\b", RegexOption.IGNORE_CASE), "Installed")
            .replace(Regex("^Fetching\\b", RegexOption.IGNORE_CASE), "Fetched")
            .replace(Regex("^Planning\\b", RegexOption.IGNORE_CASE), "Planned")
            .replace(Regex("^Re-planning\\b", RegexOption.IGNORE_CASE), "Re-planned")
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
                    sb.setSpan(BackgroundColorSpan(palette.codeBg), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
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
            sb.setSpan(BackgroundColorSpan(palette.codeBg), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(ForegroundColorSpan(palette.text), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            cursor = m.range.last + 1
        }
        if (cursor < raw.length) appendInline(raw.substring(cursor))
        return sb
    }

    private inner class ChatAdapter : RecyclerView.Adapter<RecyclerView.ViewHolder>() {
        private val TYPE_USER = 1
        private val TYPE_ASSISTANT = 2

        override fun getItemViewType(position: Int): Int =
            if (messages[position].role == "user") TYPE_USER else TYPE_ASSISTANT

        override fun getItemCount(): Int = messages.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
            return if (viewType == TYPE_USER) UserVH(buildUserItemView()) else AssistantVH(buildAssistantItemView())
        }

        private fun buildUserItemView(): LinearLayout {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.END
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(15)
                }
            }
            val bubble = TextView(activity).apply {
                tag = "body"
                typeface = firaTypeface
                setTextColor(palette.userFg)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setLineSpacing(dp(3).toFloat(), 1.0f)
                setTextIsSelectable(true)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                background = bubbleBg(palette.userBg, palette.userBg2, 18, "br")
                maxWidth = (activity.resources.displayMetrics.widthPixels * 0.86f).toInt()
            }
            val ts = TextView(activity).apply {
                tag = "ts"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.68f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(2), dp(3), dp(2), 0)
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
                    bottomMargin = dp(15)
                }
            }
            val maxW = (activity.resources.displayMetrics.widthPixels * 0.94f).toInt()
            val card = LinearLayout(activity).apply {
                tag = "card"
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(maxW, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                background = bubbleBg(palette.surface, null, 18, "bl", palette.border, 1)
            }

            // Multi-step checklist card (exact match to Antigravity live checklist above shimmering status)
            val planCard = LinearLayout(activity).apply {
                tag = "planCard"
                orientation = LinearLayout.VERTICAL
                visibility = View.GONE
                setPadding(dp(12), dp(10), dp(12), dp(10))
                background = roundedBg(withAlpha(palette.surface2, 0.42f), 12, palette.border, 1)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            card.addView(planCard)

            // Work header (exact app.html `.work-group > summary`)
            val workHeader = LinearLayout(activity).apply {
                tag = "workHeader"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(0, dp(2), 0, dp(2))
            }
            val workTitle = ShimmerTextView().apply {
                tag = "workTitle"
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }
            val workDur = TextView(activity).apply {
                tag = "workDur"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.72f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setPadding(dp(6), 0, dp(4), 0)
            }
            val workChev = TextView(activity).apply {
                tag = "workChev"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.55f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            }
            workHeader.addView(workTitle)
            workHeader.addView(workDur)
            workHeader.addView(workChev)
            card.addView(workHeader)

            // Exact app.html `.work-steps`: indented container with 1.5dp left border line
            val stepsWrap = LinearLayout(activity).apply {
                tag = "stepsWrap"
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(4)
                    bottomMargin = dp(4)
                    marginStart = dp(4)
                }
            }
            val leftRail = View(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(2), ViewGroup.LayoutParams.MATCH_PARENT).apply {
                    marginEnd = dp(10)
                }
                setBackgroundColor(palette.border)
            }
            val stepsCol = LinearLayout(activity).apply {
                tag = "stepsCol"
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            stepsWrap.addView(leftRail)
            stepsWrap.addView(stepsCol)
            card.addView(stepsWrap)

            // Main reply body
            val body = TextView(activity).apply {
                tag = "body"
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setLineSpacing(dp(4).toFloat(), 1.0f)
                setTextIsSelectable(true)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(6)
                }
            }
            card.addView(body)
            row.addView(card)

            val ts = TextView(activity).apply {
                tag = "ts"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.68f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(2), dp(3), dp(2), 0)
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
                holder.ts.text = formatRelativeAge(msg.createdAt)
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
                vh.body.setTextColor(if (msg.isError) palette.danger else palette.text)
                vh.body.text = if (msg.status.isNotEmpty()) msg.content else formatMarkdownLite(msg.content)
                vh.ts.text = formatRelativeAge(msg.createdAt)
            }
        }

        private fun bindAssistantWork(vh: AssistantVH, msg: ChatMsg, pos: Int) {
            // Render multi-step checklist card directly above the shimmering status line
            if (msg.steps.isNotEmpty()) {
                vh.planCard.visibility = View.VISIBLE
                vh.planCard.removeAllViews()
                for ((idx, st) in msg.steps.withIndex()) {
                    val sRow = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        setPadding(0, if (idx == 0) 0 else dp(6), 0, 0)
                    }
                    sRow.addView(PlanIconView(st.status))
                    sRow.addView(TextView(activity).apply {
                        text = st.title
                        typeface = firaTypeface
                        setTextColor(
                            when (st.status) {
                                "done" -> palette.muted
                                "failed" -> palette.danger
                                else -> palette.text
                            }
                        )
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    })
                    vh.planCard.addView(sRow)
                }
            } else {
                vh.planCard.visibility = View.GONE
            }

            val isWorking = msg.status.isNotEmpty() || msg.tools.any { it.status == "running" }
            val hasTools = msg.tools.isNotEmpty()
            val hasPhases = msg.phases.isNotEmpty()
            val durMs = if (msg.durationMs > 0) msg.durationMs else maxOf(0L, System.currentTimeMillis() - msg.startedAt)

            if (!isWorking && !hasTools && !hasPhases && durMs < 1000L) {
                vh.workTitle.setShimmerActive(false)
                vh.workHeader.visibility = View.GONE
                vh.stepsWrap.visibility = View.GONE
                return
            }

            vh.workHeader.visibility = View.VISIBLE
            val heading = when {
                isWorking -> msg.tools.firstOrNull { it.status == "running" }?.label ?: msg.status.ifBlank { "Thinking…" }
                hasTools && msg.tools.size == 1 -> {
                    val t0 = msg.tools[0]
                    if (t0.status == "error") {
                        "Failed: " + t0.label.trim().replace(Regex("(?:\\.\\.\\.|…)+$"), "").trim()
                    } else {
                        toPastAction(t0.label)
                    }
                }
                hasTools -> {
                    val errCount = msg.tools.count { it.status == "error" }
                    val okCount = msg.tools.size - errCount
                    when {
                        errCount == 0 -> "Completed ${msg.tools.size} steps"
                        okCount == 0 -> "Failed ${errCount} steps"
                        else -> "Completed $okCount steps, $errCount failed"
                    }
                }
                else -> "Thought for ${formatElapsed(durMs)}"
            }
            vh.workTitle.text = heading
            vh.workTitle.setTextColor(palette.muted)
            vh.workTitle.setShimmerActive(isWorking)
            vh.workDur.text = if (isWorking || hasTools) formatElapsed(durMs) else ""

            val hasDetails = hasTools || hasPhases
            val expanded = msg.workExpanded ?: false
            vh.workChev.text = if (!hasDetails) "" else if (expanded) "⌄" else "›"
            vh.workHeader.setOnClickListener {
                if (!hasDetails) return@setOnClickListener
                msg.workExpanded = !expanded
                notifyItemChanged(pos, PAYLOAD_STATUS)
            }

            if (!hasDetails || !expanded) {
                vh.stepsWrap.visibility = View.GONE
                return
            }
            vh.stepsWrap.visibility = View.VISIBLE
            vh.stepsCol.removeAllViews()

            // Render phases (plaintext muted tree rows, exact app.html `.work-step`)
            for (p in msg.phases) {
                val pRow = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, dp(2), 0, dp(2))
                }
                val mark = when (p.status) {
                    "running" -> "•"
                    "error" -> "✕"
                    else -> "✓"
                }
                pRow.addView(TextView(activity).apply {
                    text = "$mark "
                    typeface = firaTypeface
                    setTextColor(if (p.status == "error") palette.danger else withAlpha(palette.muted, 0.75f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                })
                pRow.addView(TextView(activity).apply {
                    text = p.label
                    typeface = firaTypeface
                    setTextColor(if (p.status == "running") palette.text else palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                p.durationMs?.let { d ->
                    pRow.addView(TextView(activity).apply {
                        text = formatStepElapsed(d)
                        typeface = firaTypeface
                        setTextColor(withAlpha(palette.muted, 0.62f))
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                        setPadding(dp(8), 0, 0, 0)
                    })
                }
                vh.stepsCol.addView(pRow)
            }

            // Render tools (matching `.work-step` + expandable `.work-step-detail`)
            for (t in msg.tools) {
                val tWrap = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(0, dp(2), 0, dp(2))
                }
                val tRow = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                val mark = when (t.status) {
                    "running" -> "•"
                    "error" -> "✕"
                    else -> "✓"
                }
                val labelText = if (t.status == "running") t.label else toPastAction(t.label)
                tRow.addView(TextView(activity).apply {
                    text = "$mark "
                    typeface = firaTypeface
                    setTextColor(if (t.status == "error") palette.danger else withAlpha(palette.muted, 0.85f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                })
                tRow.addView(TextView(activity).apply {
                    text = labelText
                    typeface = firaTypeface
                    setTextColor(if (t.status == "error") palette.danger else palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                tRow.addView(TextView(activity).apply {
                    text = "${t.durationMs?.let { formatStepElapsed(it) + " " } ?: ""}${if (t.detailOpen) "⌄" else "›"}"
                    typeface = firaTypeface
                    setTextColor(withAlpha(palette.muted, 0.65f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                    setPadding(dp(6), 0, 0, 0)
                })
                tWrap.addView(tRow)

                if (t.detailOpen) {
                    val detail = buildString {
                        if (t.args.length() > 0) append(t.args.toString(2)).append("\n\n")
                        if (t.output.isNotBlank()) append(t.output.take(1600))
                    }.trim()
                    if (detail.isNotEmpty()) {
                        tWrap.addView(TextView(activity).apply {
                            text = detail
                            typeface = firaTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            setTextIsSelectable(true)
                            setPadding(dp(8), dp(6), dp(8), dp(6))
                            background = roundedBg(palette.codeBg, 7, palette.border, 1)
                            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                topMargin = dp(4)
                                marginStart = dp(12)
                            }
                        })
                    }
                }
                tWrap.setOnClickListener {
                    t.detailOpen = !t.detailOpen
                    notifyItemChanged(pos, PAYLOAD_STATUS)
                }
                vh.stepsCol.addView(tWrap)
            }
        }
    }

    private class UserVH(root: LinearLayout) : RecyclerView.ViewHolder(root) {
        val body: TextView = root.findViewWithTag("body")
        val ts: TextView = root.findViewWithTag("ts")
    }

    private inner class AssistantVH(root: LinearLayout) : RecyclerView.ViewHolder(root) {
        val planCard: LinearLayout = root.findViewWithTag("planCard")
        val workHeader: LinearLayout = root.findViewWithTag("workHeader")
        val workTitle: ShimmerTextView = root.findViewWithTag("workTitle")
        val workDur: TextView = root.findViewWithTag("workDur")
        val workChev: TextView = root.findViewWithTag("workChev")
        val stepsWrap: LinearLayout = root.findViewWithTag("stepsWrap")
        val stepsCol: LinearLayout = root.findViewWithTag("stepsCol")
        val body: TextView = root.findViewWithTag("body")
        val ts: TextView = root.findViewWithTag("ts")
    }

    private inner class ConsoleAdapter : RecyclerView.Adapter<ConsoleVH>() {
        override fun getItemCount(): Int = consoleLines.size
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ConsoleVH {
            val tv = TextView(activity).apply {
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                typeface = firaTypeface
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setPadding(dp(2), dp(2), dp(2), dp(2))
                setTextIsSelectable(true)
            }
            return ConsoleVH(tv)
        }

        override fun onBindViewHolder(holder: ConsoleVH, position: Int) {
            val line = consoleLines[position]
            holder.tv.text = line.plain.ifBlank { stripHtml(line.html) }
            val color = when (line.cssClass) {
                "line-err" -> Color.parseColor("#DC322F")
                "line-warn" -> Color.parseColor("#B58900")
                "line-ok" -> Color.parseColor("#859900")
                "line-in" -> Color.parseColor("#268BD2")
                else -> Color.parseColor("#93A1A1")
            }
            holder.tv.setTextColor(color)
        }
    }

    private class ConsoleVH(val tv: TextView) : RecyclerView.ViewHolder(tv)
}

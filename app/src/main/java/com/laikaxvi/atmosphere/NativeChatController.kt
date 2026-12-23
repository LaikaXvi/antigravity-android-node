package com.laikaxvi.atmosphere

import android.animation.ValueAnimator
import android.app.ActivityManager
import android.app.AlertDialog
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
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
import android.media.MediaPlayer
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.text.InputType
import android.text.Spannable
import android.text.SpannableStringBuilder
import android.text.TextUtils
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.util.TypedValue
import android.view.GestureDetector
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.view.animation.LinearInterpolator
import android.view.inputmethod.EditorInfo
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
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
 *  - Settings sheet: Android-style category home -> Host this world (Server, Local GGUF, System Prompt, Telemetry), Workspace Files, AGY Console (Solarized)
 */
class NativeChatController(
    private val activity: AppCompatActivity,
    private val hardware: DeviceHardwareManager,
    private val onPickAttachments: () -> Unit,
    private val onPickAvatar: () -> Unit,
    private val onRequestStorageAccess: () -> Unit,
    private val onToggleNodeService: () -> Unit,
    private val onPickVoiceClips: ((List<File>) -> Unit) -> Unit = {},
    private val onImportToWorkspace: (File, () -> Unit) -> Unit = { _, _ -> },
    private val onPickOnnxVoice: ((File?) -> Unit) -> Unit = {},
    private val onPickGgufModels: () -> Unit = {}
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
        val id: String = "",
        val name: String,
        var status: String,
        var label: String,
        var args: JSONObject = JSONObject(),
        var output: String = "",
        var startedAt: Long = System.currentTimeMillis(),
        var durationMs: Long? = null,
        var detailOpen: Boolean = false,
        var isEdit: Boolean = false,
        var added: Int = 0,
        var removed: Int = 0,
        var diff: String = "",
        var relPath: String = ""
    )

    data class StepItem(
        val title: String,
        val status: String // "pending" | "in_progress" | "done" | "skipped" | "failed"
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
        var userCancelled: Boolean = false,
        var workExpanded: Boolean? = null,
        var senderId: String = "",
        var senderName: String = "",
        var senderColor: String = "",
        var senderAvatar: String = "",
        val phases: MutableList<PhaseItem> = mutableListOf(),
        val tools: MutableList<ToolItem> = mutableListOf(),
        val steps: MutableList<StepItem> = mutableListOf()
    )

    data class TypingPeer(
        val id: String,
        val name: String,
        val color: String,
        val avatar: String
    )

    data class PendingAttachment(
        val name: String,
        val mimeType: String,
        val bytes: ByteArray = ByteArray(0),
        val localFile: File? = null,
        val sizeBytes: Long = localFile?.length() ?: bytes.size.toLong()
    )

    data class ModelOption(
        val id: String,
        val label: String,
        val isLocalGguf: Boolean
    )

    private val prefs = activity.getSharedPreferences("Atmosphere_native_ui", Context.MODE_PRIVATE)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val turnExec = Executors.newSingleThreadExecutor()
    private val bgExec = Executors.newCachedThreadPool()

    private fun computeIsDark(): Boolean {
        val preset = prefs.getString("theme_preset", "material-you") ?: "material-you"
        return when (preset) {
            "cotton-candy" -> false
            "Atmosphere", "ig-love", "sunset", "ocean", "aurora", "berry", "solarized", "monochrome" -> true
            else -> when (prefs.getString("theme_mode", "auto")) {
                "dark" -> true
                "light" -> false
                else -> (activity.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
            }
        }
    }

    private val isDarkTheme: Boolean = computeIsDark()
    private val palette: Palette = buildPalette(isDarkTheme)
    private val firaTypeface: Typeface = loadFiraCodeFont()
    private val uiTypeface: Typeface = firaTypeface

    private var activeSessionToken: String
        get() = prefs.getString("account_session_token", "") ?: ""
        set(v) { prefs.edit().putString("account_session_token", v).apply() }

    private var groupMentionOnly: Boolean
        get() = prefs.getBoolean("group_mention_only", false)
        set(v) { prefs.edit().putBoolean("group_mention_only", v).apply() }

    private var profileAccentColor: String
        get() = prefs.getString("profile_color", "#8AB4F8") ?: "#8AB4F8"
        set(v) { prefs.edit().putString("profile_color", v).apply() }

    private var profileAvatarDataUrl: String
        get() = prefs.getString("profile_avatar", "") ?: ""
        set(v) { prefs.edit().putString("profile_avatar", v).apply() }

    private val localClientId: String by lazy {
        val existing = prefs.getString("local_client_id", "")?.trim().orEmpty()
        if (existing.isNotBlank()) existing else {
            val created = "cli_" + UUID.randomUUID().toString().replace("-", "").take(10)
            prefs.edit().putString("local_client_id", created).apply()
            created
        }
    }

    private val localClientTag: String by lazy {
        (kotlin.math.abs(localClientId.hashCode()) % 10000).toString().padStart(4, '0')
    }

    private val avatarBitmapCache = android.util.LruCache<String, Bitmap>(32)
    private var accountCreateMode: Boolean = false
    private var lastTypingSentMs: Long = 0L
    private var lastTypingState: Boolean = false
    private var lastSyncedSignature: String = ""

    private val messages = mutableListOf<ChatMsg>()
    private val pendingAttachments = mutableListOf<PendingAttachment>()
    private val availableModels = mutableListOf<ModelOption>()

    private var activeConversationId: String? = null
    private var activeCustomTitle: String? = null
    private val collapsedFolders = mutableSetOf<String>()
    private var fbRootMode: String = "workspace"
    private var fbRelPath: String = ""
    private var fbCategory: String = "all"
    private var fbQuery: String = ""
    private var fbGridMode: Boolean = true

    data class MusicPlaylist(
        val id: String,
        var name: String,
        val tracks: MutableList<String> = mutableListOf()
    )

    private var mediaVolumePct: Int = prefs.getInt("media_volume_pct", 100).coerceIn(0, 100)
    private var mediaMuted: Boolean = prefs.getBoolean("media_muted", false)
    private var topVolumeBtn: TextView? = null

    private val musicPlaylists = mutableListOf<MusicPlaylist>()
    private var activePlaylistId: String? = null
    private val musicQueue = mutableListOf<File>()
    private var musicIndex: Int = -1
    private var musicPlayer: MediaPlayer? = null
    private var musicPlaying: Boolean = false
    private var musicDurationMs: Int = 0
    data class MiniPillRefs(
        val wrap: LinearLayout,
        val titleTv: TextView,
        val timeTv: TextView,
        val playBtn: TextView,
        val progFill: View
    )

    data class AudioTrackMeta(
        val title: String,
        val artist: String,
        val durationMs: Int,
        val art: Bitmap?
    )

    data class MusicDeckRefs(
        val wrap: LinearLayout,
        val discBox: FrameLayout,
        val discArtIv: ImageView,
        val discNoteTv: TextView,
        val titleTv: TextView,
        val subTv: TextView,
        val addPlBtn: TextView,
        val seekBar: android.widget.SeekBar,
        val curTimeTv: TextView,
        val durTimeTv: TextView,
        val shuffleBtn: TextView,
        val playBtn: TextView,
        val loopBtn: TextView,
        val volMuteBtn: TextView,
        val volSeek: android.widget.SeekBar,
        val volPctTv: TextView
    )

    private val audioMetaCache = java.util.concurrent.ConcurrentHashMap<String, AudioTrackMeta>()
    private var browserAudioAdapter: RecyclerView.Adapter<*>? = null
    private var mediaSession: android.media.session.MediaSession? = null
    private var mediaActionReceiver: android.content.BroadcastReceiver? = null
    private var chatMiniPlayer: MiniPillRefs? = null
    private var browserMusicDeck: MusicDeckRefs? = null
    private var currentTrackTitle: String = ""
    private var currentTrackFile: File? = null
    private var musicShuffle: Boolean = false
    private var musicLoopMode: String = "off" // "off", "all", "one"
    private var musicDeckScrubbing: Boolean = false
    private var miniTicker: Runnable? = null
    private var activeModelId: String = prefs.getString("selected_model_id", "") ?: ""
    private var activeModelLabel: String = prefs.getString("selected_model_label", "Local GGUF") ?: "Local GGUF"
    private var activeCancelFlag: AtomicBoolean? = null
    @Volatile private var turnInFlight = false
    @Volatile private var pendingDeltaUi = false
    private var streamingMsgIndex = -1

    // Root views
    private lateinit var drawerLayout: DrawerLayout
    private lateinit var topConvTitle: TextView
    private lateinit var topWorldStatusTv: TextView
    private lateinit var topDot: View
    private lateinit var topNodeLabel: TextView
    private lateinit var emptyStateLayout: LinearLayout
    private lateinit var chatRecycler: RecyclerView
    private lateinit var chatAdapter: ChatAdapter
    private lateinit var attachRow: LinearLayout
    private lateinit var modelSelectBtn: TextView
    private lateinit var inputEdit: EditText
    private lateinit var sendBtn: SendStopButtonView
    private var typingIndicatorBar: LinearLayout? = null
    private var typingAvatarView: AvatarRingView? = null
    private var typingLabelTv: TextView? = null
    private var typingDotsView: TypingDotsView? = null

    // Left drawer (Conversations only)
    private lateinit var drawerConvList: LinearLayout

    // Settings sheet state (mirrors app.html #setupSheet)
    private var settingsDialog: Dialog? = null
    private var settingsTitle: TextView? = null
    private var settingsBackBtn: TextView? = null
    private var settingsContentHost: FrameLayout? = null
    private var settingsPage: String = "home"
    private var lastSettingsPage: String = prefs.getString("last_settings_page", "home") ?: "home"
    private var fbHeaderCollapsed: Boolean = false
    private var fbSortMode: String = prefs.getString("fb_sort_mode", "custom") ?: "custom"
    private var rootMainCol: View? = null
    private var activeDiscordChannelId: String? = null
    private var activeDiscordChannelName: String? = null
    private val discordDms = mutableListOf<JSONObject>()
    @Volatile private var discordSyncInFlight: Boolean = false

    // Live console views inside Settings -> AGY Console
    private var consoleAdapter: ConsoleAdapter? = null
    private var consoleRecycler: RecyclerView? = null
    private val consoleLines = mutableListOf<AgyConsoleHandler.Line>()

    private val consoleListener: (AgyConsoleHandler.Line) -> Unit = { line ->
        mainHandler.post {
            consoleLines.add(line)
            if (consoleLines.size > 2500) consoleLines.removeAt(0)
            consoleAdapter?.notifyDataSetChanged()
            consoleRecycler?.let { rv ->
                if (consoleLines.isNotEmpty()) rv.scrollToPosition(consoleLines.size - 1)
            }
        }
    }

    private val clearLocalTypingRunnable = Runnable {
        reportLocalTyping(false)
    }

    private var tsTickCount = 0
    @Volatile private var remoteFriendlyName: String = ""
    @Volatile private var remoteOnline: Boolean = false
    @Volatile private var lastRemoteHealthPollMs: Long = 0L
    @Volatile private var remoteAgentStatusText: String = ""
    private val telemetryTicker = object : Runnable {
        override fun run() {
            refreshTopNodePill()
            if (turnInFlight && streamingMsgIndex in messages.indices) {
                chatAdapter.notifyItemChanged(streamingMsgIndex, PAYLOAD_STATUS)
            }
            tsTickCount++
            if (tsTickCount >= 10) {
                tsTickCount = 0
                if (messages.isNotEmpty()) {
                    chatAdapter.notifyItemRangeChanged(0, messages.size, PAYLOAD_TS)
                }
            }
            pollLiveGroupChatAndTyping()
            mainHandler.postDelayed(this, 1500L)
        }
    }

    companion object {
        private const val PAYLOAD_DELTA = "delta"
        private const val PAYLOAD_STATUS = "status"
        private const val PAYLOAD_TS = "ts"
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), activity.resources.displayMetrics).toInt()

    private fun loadFiraCodeFont(): Typeface {
        return try {
            Typeface.createFromAsset(activity.assets, "FiraCode-Regular.ttf")
        } catch (_: Exception) {
            try {
                Typeface.createFromAsset(activity.assets, "FiraCode-VF.woff2")
            } catch (_: Exception) {
                Typeface.MONOSPACE
            }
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

    private fun mixColor(a: Int, b: Int, fracA: Float): Int {
        val t = fracA.coerceIn(0f, 1f)
        val u = 1f - t
        return Color.argb(
            (Color.alpha(a) * t + Color.alpha(b) * u).toInt(),
            (Color.red(a) * t + Color.red(b) * u).toInt(),
            (Color.green(a) * t + Color.green(b) * u).toInt(),
            (Color.blue(a) * t + Color.blue(b) * u).toInt()
        )
    }

    private fun glassFill(color: Int, opacity: Float = 0.76f): Int = withAlpha(color, opacity)

    private fun glassStroke(p: Palette = palette): Int = withAlpha(mixColor(p.accent, p.border, 0.24f), 0.78f)
    private fun parseHexOrNull(hex: String?): Int? {
        val clean = hex?.trim().orEmpty()
        if (clean.isBlank()) return null
        return try { Color.parseColor(if (clean.startsWith("#")) clean else "#$clean") } catch (_: Exception) { null }
    }

    private fun buildPalette(isDark: Boolean): Palette {
        var base = if (!isDark) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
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
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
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

        // Exact hex presets matching app.html THEME_PRESETS 1-1
        fun applyPresetHex(
            bg: String, surface: String, surface2: String, border: String,
            text: String, muted: String, accent: String, accent2: String,
            accentFg: String, userBg: String, userBg2: String, userFg: String
        ) {
            val s = Color.parseColor(surface)
            val b = Color.parseColor(bg)
            base = base.copy(
                bg = b,
                surface = s,
                surface2 = Color.parseColor(surface2),
                composer = s,
                border = Color.parseColor(border),
                borderStrong = Color.parseColor(border),
                text = Color.parseColor(text),
                muted = Color.parseColor(muted),
                accent = Color.parseColor(accent),
                accent2 = Color.parseColor(accent2),
                accentFg = Color.parseColor(accentFg),
                userBg = Color.parseColor(userBg),
                userBg2 = Color.parseColor(userBg2),
                userFg = Color.parseColor(userFg),
                codeBg = mixColor(b, Color.BLACK, 0.75f)
            )
        }
        when (prefs.getString("theme_preset", "material-you")) {
            "Atmosphere" -> applyPresetHex("#0f1115", "#161920", "#1f242e", "#252a35", "#e6e8ec", "#8e96a4", "#8ab4f8", "#c58af9", "#0f1115", "#2855a8", "#5a46b8", "#ffffff")
            "ig-love" -> applyPresetHex("#140b12", "#1f121c", "#2c1a27", "#3d2336", "#fceef5", "#b890a8", "#ff4d9e", "#ff7a6b", "#ffffff", "#e11d74", "#ff5c77", "#ffffff")
            "sunset" -> applyPresetHex("#140e0c", "#1f1613", "#2d1f1b", "#402c25", "#fbf0ea", "#bda094", "#ff7849", "#e83e8c", "#ffffff", "#f9532c", "#d62976", "#ffffff")
            "ocean" -> applyPresetHex("#08121c", "#0f1d2b", "#172b3e", "#223d56", "#eaf4fc", "#8aa8c2", "#2cc6ff", "#3b82f6", "#061522", "#0284c7", "#2563eb", "#ffffff")
            "aurora" -> applyPresetHex("#091311", "#101e1c", "#182c29", "#24403c", "#e9f7f3", "#88aba2", "#34d399", "#a78bfa", "#062018", "#059669", "#6d28d9", "#ffffff")
            "berry" -> applyPresetHex("#110c18", "#1a1324", "#261c34", "#37294a", "#f3ecfc", "#a593bd", "#c084fc", "#f43f5e", "#14091f", "#7c3aed", "#db2777", "#ffffff")
            "solarized" -> applyPresetHex("#002b36", "#073642", "#0d4352", "#165261", "#93a1a1", "#657b83", "#268bd2", "#2aa198", "#fdf6e3", "#268bd2", "#2aa198", "#fdf6e3")
            "monochrome" -> applyPresetHex("#000000", "#111111", "#1c1c1c", "#2a2a2a", "#f5f5f5", "#8e8e8e", "#ffffff", "#a3a3a3", "#000000", "#e5e5e5", "#ffffff", "#000000")
            "cotton-candy" -> applyPresetHex("#faf7fc", "#ffffff", "#f2ecf7", "#e2d8eb", "#1e1626", "#6f637a", "#db2777", "#3b82f6", "#ffffff", "#ec4899", "#6366f1", "#ffffff")
        }

        if (isDark && prefs.getString("theme_backdrop", "ambient") == "oled") {
            base = base.copy(bg = Color.BLACK, composer = Color.parseColor("#0A0A0D"), codeBg = Color.BLACK)
        }

        val cAcc = parseHexOrNull(prefs.getString("theme_custom_accent", null))
        val cAcc2 = parseHexOrNull(prefs.getString("theme_custom_accent2", null))
        val cBg = parseHexOrNull(prefs.getString("theme_custom_bg", null))
        val cSurf = parseHexOrNull(prefs.getString("theme_custom_surface", null))
        val cUfg = parseHexOrNull(prefs.getString("theme_custom_user_fg", null))
        val cTxt = parseHexOrNull(prefs.getString("theme_custom_text", null))
        if (cAcc != null) base = base.copy(accent = cAcc, userBg = cAcc)
        if (cAcc2 != null) base = base.copy(accent2 = cAcc2, userBg2 = cAcc2)
        if (cBg != null) base = base.copy(bg = cBg)
        if (cSurf != null) base = base.copy(surface = cSurf, composer = cSurf)
        if (cUfg != null) base = base.copy(userFg = cUfg)
        if (cTxt != null) base = base.copy(text = cTxt)
        return base
    }

    private fun applyThemeAndReload(reopenPage: String = "theme") {
        settingsDialog?.dismiss()
        prefs.edit().putString("reopen_settings_page", reopenPage).apply()
        activity.recreate()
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
        smallCorner: String, // "br" | "bl" | "none"
        strokeColor: Int = Color.TRANSPARENT,
        strokeDp: Int = 0
    ): GradientDrawable {
        val r = dp(radiusDp).toFloat()
        val s = dp(5).toFloat()
        val radii = when (smallCorner) {
            "br" -> floatArrayOf(r, r, r, r, s, s, r, r)
            "bl" -> floatArrayOf(r, r, r, r, r, r, s, s)
            else -> floatArrayOf(r, r, r, r, r, r, r, r)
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

    /** Glassy dual-radial ambient backdrop matching Atmosphere-slideout sidebar.css. */
    private inner class AmbientChatDrawable : Drawable() {
        private val basePaint = Paint().apply { color = palette.bg }
        private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        override fun draw(canvas: Canvas) {
            val b = bounds
            if (b.width() <= 0 || b.height() <= 0) return
            canvas.drawRect(b, basePaint)
            val rad1 = maxOf(b.width(), b.height()) * 0.72f
            glowPaint.shader = RadialGradient(
                b.width() * 0.08f, b.height() * 0.18f, rad1,
                withAlpha(palette.accent, 0.22f), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
            canvas.drawRect(b, glowPaint)
            val rad2 = maxOf(b.width(), b.height()) * 0.72f
            glowPaint.shader = RadialGradient(
                b.width() * 0.92f, b.height() * 0.84f, rad2,
                withAlpha(palette.accent2, 0.18f), Color.TRANSPARENT, Shader.TileMode.CLAMP
            )
            canvas.drawRect(b, glowPaint)
        }
        override fun setAlpha(alpha: Int) {}
        override fun setColorFilter(colorFilter: ColorFilter?) {}
        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.OPAQUE
    }

    /** Crisp Atmosphere `Λ` brand mark matching app.html SVG icon. */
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

    /** Multi-step checklist status icon matching Atmosphere's 4-dot active grid, hollow circle, check, and X. */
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
                    paint.color = withAlpha(palette.muted, 0.65f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                    paint.color = palette.muted
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.8f)
                    path.reset()
                    path.moveTo(w * 0.33f, h * 0.51f)
                    path.lineTo(w * 0.45f, h * 0.63f)
                    path.lineTo(w * 0.68f, h * 0.38f)
                    canvas.drawPath(path, paint)
                }
                "failed" -> {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.6f)
                    paint.strokeCap = Paint.Cap.ROUND
                    paint.color = withAlpha(palette.muted, 0.65f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                    paint.color = palette.muted
                    canvas.drawLine(w * 0.36f, h * 0.36f, w * 0.64f, h * 0.64f, paint)
                    canvas.drawLine(w * 0.64f, h * 0.36f, w * 0.36f, h * 0.64f, paint)
                }
                "skipped" -> {
                    paint.style = Paint.Style.STROKE
                    paint.strokeWidth = dp(1).toFloat().coerceAtLeast(1.4f)
                    paint.strokeCap = Paint.Cap.ROUND
                    paint.color = withAlpha(palette.muted, 0.55f)
                    canvas.drawCircle(w * 0.5f, h * 0.5f, w * 0.38f, paint)
                    canvas.drawLine(w * 0.33f, h * 0.5f, w * 0.67f, h * 0.5f, paint)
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

    /** TextView with Atmosphere-style sweeping shimmer highlight when active. */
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

    private fun decodeAvatarBitmap(dataUrl: String?): Bitmap? {
        val raw = dataUrl?.trim().orEmpty()
        if (raw.isBlank() || !raw.startsWith("data:image/", ignoreCase = true)) return null
        val key = "${raw.length}:${raw.hashCode()}"
        avatarBitmapCache.get(key)?.let { if (!it.isRecycled) return it }
        val comma = raw.indexOf(',')
        if (comma < 0) return null
        return try {
            val b64 = raw.substring(comma + 1)
            val bytes = android.util.Base64.decode(b64, android.util.Base64.DEFAULT)
            val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return null
            avatarBitmapCache.put(key, bmp)
            bmp
        } catch (_: Exception) {
            null
        }
    }

    private fun currentSenderInfo(): NodeConversationStore.SenderInfo {
        val store = NodeForegroundService.liveRuntime?.server?.accountStore
        val acc = store?.getSessionAccount(activeSessionToken)
        if (acc != null) {
            val id = acc.optString("id").ifBlank { localClientId }
            val tag = acc.optString("tag").ifBlank { localClientTag }
            val uName = acc.optString("username").ifBlank { "Client" }
            val display = acc.optString("displayName").ifBlank { "$uName#$tag" }
            val col = acc.optString("color").ifBlank { profileAccentColor }
            val av = acc.optString("avatar").ifBlank { profileAvatarDataUrl }
            return NodeConversationStore.SenderInfo(id = id, name = display, color = col, tag = tag, avatar = av)
        }
        return NodeConversationStore.SenderInfo(
            id = localClientId,
            name = "Client#$localClientTag",
            color = profileAccentColor,
            tag = localClientTag,
            avatar = profileAvatarDataUrl
        )
    }

    private fun syncProfileToNode(colorHex: String, avatarUrl: String, overwriteAvatar: Boolean = true) {
        val rt = NodeForegroundService.liveRuntime ?: return
        val acc = rt.server.accountStore.getSessionAccount(activeSessionToken)
        if (acc != null) {
            rt.server.accountStore.updateSettings(
                sessionToken = activeSessionToken,
                settingsPatch = null,
                newColor = colorHex,
                newAvatar = if (overwriteAvatar) avatarUrl else null
            )
        }
        val sender = currentSenderInfo().copy(color = colorHex, avatar = avatarUrl)
        rt.server.convStore.upsertUser(sender, overwriteAvatar = overwriteAvatar)
        // Also push to remote node if paired in remote mode
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        if (isRemote) {
            bgExec.submit {
                try {
                    val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                    val tok = NodeForegroundService.getRemoteToken(activity)
                    val conn = (java.net.URL("$base/users/profile").openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "POST"
                        connectTimeout = 5_000
                        readTimeout = 5_000
                        doOutput = true
                        setRequestProperty("Content-Type", "application/json")
                        if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                    }
                    val body = JSONObject()
                        .put("id", sender.id)
                        .put("tag", sender.tag)
                        .put("name", sender.name)
                        .put("color", sender.color)
                        .put("avatar", sender.avatar)
                    conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
                    conn.responseCode
                    conn.disconnect()
                } catch (_: Exception) {}
            }
        }
    }

    fun onAvatarPicked(dataUrl: String) {
        profileAvatarDataUrl = dataUrl
        syncProfileToNode(profileAccentColor, dataUrl, overwriteAvatar = true)
        val me = currentSenderInfo()
        var updated = false
        for (m in messages) {
            if (m.role == "user" && (m.senderId == me.id || m.senderId.isBlank())) {
                m.senderAvatar = dataUrl
                m.senderColor = me.color
                updated = true
            }
        }
        if (updated) chatAdapter.notifyDataSetChanged()
        Toast.makeText(activity, "Profile picture updated", Toast.LENGTH_SHORT).show()
        if (settingsDialog?.isShowing == true && settingsPage == "profile") {
            navigateSettingsPage("profile")
        }
    }

    private fun reportLocalTyping(isTyping: Boolean) {
        val cid = activeConversationId?.takeIf { it.isNotBlank() } ?: return
        val now = System.currentTimeMillis()
        if (isTyping && lastTypingState && (now - lastTypingSentMs) < 1800L) return
        if (!isTyping && !lastTypingState) return
        lastTypingState = isTyping
        lastTypingSentMs = now

        val sender = currentSenderInfo()
        NodeForegroundService.liveRuntime?.server?.convStore?.setTyping(cid, sender, isTyping)

        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        if (isRemote) {
            bgExec.submit {
                try {
                    val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                    val tok = NodeForegroundService.getRemoteToken(activity)
                    val conn = (java.net.URL("$base/typing").openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "POST"
                        connectTimeout = 4_000
                        readTimeout = 4_000
                        doOutput = true
                        setRequestProperty("Content-Type", "application/json")
                        if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                    }
                    val payload = JSONObject()
                        .put("conversationId", cid)
                        .put("isTyping", isTyping)
                        .put(
                            "sender",
                            JSONObject()
                                .put("id", sender.id)
                                .put("tag", sender.tag)
                                .put("name", sender.name)
                                .put("color", sender.color)
                                .put("avatar", sender.avatar)
                        )
                    conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
                    conn.responseCode
                    conn.disconnect()
                } catch (_: Exception) {}
            }
        }
    }

    private fun updateTypingIndicator(peers: List<TypingPeer>) {
        val bar = typingIndicatorBar ?: return
        val av = typingAvatarView ?: return
        val tv = typingLabelTv ?: return
        val dots = typingDotsView ?: return

        if (peers.isEmpty()) {
            if (bar.visibility == View.VISIBLE) {
                dots.setAnimating(false)
                bar.animate().cancel()
                bar.animate()
                    .alpha(0f)
                    .translationY(dp(10).toFloat())
                    .setDuration(150L)
                    .withEndAction {
                        bar.visibility = View.GONE
                    }
                    .start()
            }
            return
        }

        val lead = peers[0]
        val leadColor = parseHexOrNull(lead.color) ?: palette.accent
        av.setAvatar(lead.name, lead.color, lead.avatar)
        dots.setDotColor(leadColor)
        bar.background = roundedBg(
            glassFill(palette.surface, 0.90f),
            999,
            withAlpha(leadColor, 0.50f),
            1
        )

        val sb = SpannableStringBuilder()
        when (peers.size) {
            1 -> {
                sb.append(lead.name)
                sb.setSpan(ForegroundColorSpan(leadColor), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.setSpan(StyleSpan(Typeface.BOLD), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.append(" is typing")
            }
            2 -> {
                val second = peers[1]
                val secColor = parseHexOrNull(second.color) ?: palette.accent2
                sb.append(lead.name)
                sb.setSpan(ForegroundColorSpan(leadColor), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.setSpan(StyleSpan(Typeface.BOLD), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.append(" and ")
                val s2 = sb.length
                sb.append(second.name)
                sb.setSpan(ForegroundColorSpan(secColor), s2, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.setSpan(StyleSpan(Typeface.BOLD), s2, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.append(" are typing")
            }
            else -> {
                sb.append(lead.name)
                sb.setSpan(ForegroundColorSpan(leadColor), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.setSpan(StyleSpan(Typeface.BOLD), 0, lead.name.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.append(" and ${peers.size - 1} others are typing")
            }
        }
        tv.text = sb

        if (bar.visibility != View.VISIBLE) {
            bar.animate().cancel()
            bar.alpha = 0f
            bar.translationY = dp(12).toFloat()
            bar.visibility = View.VISIBLE
            bar.animate()
                .alpha(1f)
                .translationY(0f)
                .setDuration(180L)
                .setInterpolator(android.view.animation.DecelerateInterpolator())
                .start()
        }
        dots.setAnimating(true)
    }

    private fun parseTypingArray(arr: JSONArray?, excludeId: String): List<TypingPeer> {
        if (arr == null || arr.length() == 0) return emptyList()
        val out = mutableListOf<TypingPeer>()
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val uid = o.optString("id").trim()
            if (uid.isBlank() || uid == excludeId) continue
            val name = o.optString("name").trim().ifBlank { "Client" }
            val color = o.optString("color").trim().ifBlank { "#8AB4F8" }
            val avatar = o.optString("avatar").trim()
            out.add(TypingPeer(id = uid, name = name, color = color, avatar = avatar))
        }
        return out
    }

    private fun buildConversationSignature(arr: JSONArray?): String {
        if (arr == null || arr.length() == 0) return "0"
        val last = arr.optJSONObject(arr.length() - 1)
        return "${arr.length()}:${last?.optString("role")}:${last?.optString("senderId")}:${last?.optString("content")?.length}:${last?.optString("status")}:${last?.optLong("createdAt", 0L)}"
    }

    private fun pollLiveGroupChatAndTyping() {
        val cid = activeConversationId?.takeIf { it.isNotBlank() } ?: run {
            updateTypingIndicator(emptyList())
            return
        }
        val myId = currentSenderInfo().id
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()

        if (!isRemote) {
            val rt = NodeForegroundService.liveRuntime ?: return
            val typingPeers = parseTypingArray(rt.server.convStore.getTyping(cid, excludeUserId = myId), myId)
            updateTypingIndicator(typingPeers)
            if (!turnInFlight) {
                bgExec.submit {
                    val conv = rt.server.convStore.getConversation(cid) ?: return@submit
                    val arr = conv.optJSONArray("messages") ?: return@submit
                    val sig = buildConversationSignature(arr)
                    if (sig != lastSyncedSignature && arr.length() >= messages.size) {
                        lastSyncedSignature = sig
                        applyLoadedConversationJson(cid, conv, preserveScrollIfFar = true)
                    }
                }
            }
            return
        }

        // Remote node mode polling for group chat + typing indicator
        bgExec.submit {
            try {
                val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                val tok = NodeForegroundService.getRemoteToken(activity)
                val encCid = java.net.URLEncoder.encode(cid, "UTF-8")
                val encMe = java.net.URLEncoder.encode(myId, "UTF-8")
                val tConn = (java.net.URL("$base/typing?conversationId=$encCid&exclude=$encMe").openConnection() as java.net.HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 3_000
                    readTimeout = 3_000
                    if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                }
                if (tConn.responseCode in 200..299) {
                    val j = JSONObject(tConn.inputStream.bufferedReader().readText())
                    val peers = parseTypingArray(j.optJSONArray("typing"), myId)
                    mainHandler.post { updateTypingIndicator(peers) }
                }
                tConn.disconnect()

                if (!turnInFlight) {
                    val cConn = (java.net.URL("$base/conversations/$encCid").openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "GET"
                        connectTimeout = 3_500
                        readTimeout = 3_500
                        if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                    }
                    if (cConn.responseCode in 200..299) {
                        val resp = JSONObject(cConn.inputStream.bufferedReader().readText())
                        val conv = resp.optJSONObject("conversation")
                        val arr = conv?.optJSONArray("messages")
                        val sig = buildConversationSignature(arr)
                        if (conv != null && arr != null && sig != lastSyncedSignature && arr.length() >= messages.size) {
                            lastSyncedSignature = sig
                            applyLoadedConversationJson(cid, conv, preserveScrollIfFar = true)
                        }
                    }
                    cConn.disconnect()
                }
            } catch (_: Exception) {}
        }
    }

    /**
     * Circular avatar with a subtle ring rendered in the user's profile accent color.
     */
    private inner class AvatarRingView(private val sizeDp: Int) : View(activity) {
        private var ringColor: Int = palette.accent
        private var initials: String = "C"
        private var bitmap: Bitmap? = null

        private val haloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        private val bmpPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            typeface = Typeface.create(uiTypeface, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
        private val clipPath = Path()
        private val dstRect = RectF()

        init {
            val px = dp(sizeDp)
            layoutParams = LinearLayout.LayoutParams(px, px)
        }

        fun setAvatar(displayName: String, colorHex: String, avatarDataUrl: String) {
            ringColor = parseHexOrNull(colorHex) ?: palette.accent
            val cleanBase = displayName.substringBefore('#').trim()
            initials = cleanBase.firstOrNull()?.uppercaseChar()?.toString() ?: "C"
            bitmap = decodeAvatarBitmap(avatarDataUrl)
            invalidate()
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val px = dp(sizeDp)
            setMeasuredDimension(px, px)
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            val cx = w / 2f
            val cy = h / 2f
            val maxR = minOf(w, h) / 2f

            val ringStroke = (if (sizeDp >= 48) dp(2).toFloat() else (dp(1) * 1.6f)).coerceAtLeast(2f)
            val gap = if (sizeDp >= 48) dp(2).toFloat() else (dp(1) * 1.4f)

            // Subtle outer glow
            haloPaint.color = withAlpha(ringColor, 0.16f)
            haloPaint.strokeWidth = ringStroke * 1.9f
            val ringR = (maxR - ringStroke * 1.1f).coerceAtLeast(1f)
            canvas.drawCircle(cx, cy, ringR, haloPaint)

            // Crisp profile accent ring
            ringPaint.color = withAlpha(ringColor, 0.86f)
            ringPaint.strokeWidth = ringStroke
            canvas.drawCircle(cx, cy, ringR, ringPaint)

            val innerR = (ringR - ringStroke / 2f - gap).coerceAtLeast(2f)
            val bmp = bitmap
            if (bmp != null && !bmp.isRecycled) {
                canvas.save()
                clipPath.reset()
                clipPath.addCircle(cx, cy, innerR, Path.Direction.CW)
                canvas.clipPath(clipPath)
                dstRect.set(cx - innerR, cy - innerR, cx + innerR, cy + innerR)
                canvas.drawBitmap(bmp, null, dstRect, bmpPaint)
                canvas.restore()
            } else {
                fillPaint.color = withAlpha(ringColor, 0.20f)
                canvas.drawCircle(cx, cy, innerR, fillPaint)
                textPaint.color = ringColor
                textPaint.textSize = innerR * 1.05f
                val fm = textPaint.fontMetrics
                val textY = cy - (fm.ascent + fm.descent) / 2f
                canvas.drawText(initials, cx, textY, textPaint)
            }
        }
    }

    /**
     * Compact 3-dot pulsing typing indicator rendered in the typing user's profile accent color.
     */
    private inner class TypingDotsView : View(activity) {
        private var dotColor: Int = palette.accent
        private var phase: Float = 0f
        private var animator: ValueAnimator? = null
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }

        fun setDotColor(color: Int) {
            dotColor = color
            invalidate()
        }

        fun setAnimating(active: Boolean) {
            if (active) {
                if (animator == null) {
                    animator = ValueAnimator.ofFloat(0f, 1f).apply {
                        duration = 950L
                        repeatCount = ValueAnimator.INFINITE
                        interpolator = LinearInterpolator()
                        addUpdateListener {
                            phase = it.animatedValue as Float
                            invalidate()
                        }
                        start()
                    }
                }
            } else {
                animator?.cancel()
                animator = null
            }
        }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            setMeasuredDimension(dp(22), dp(12))
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val r = dp(2).toFloat().coerceAtLeast(2.2f)
            val spacing = dp(6).toFloat()
            val startX = dp(4).toFloat()
            val baseY = height / 2f
            for (i in 0 until 3) {
                val t = ((phase + i * 0.22f) % 1f)
                val wave = kotlin.math.sin(t * Math.PI * 2.0).toFloat()
                val alphaFrac = (0.35f + 0.65f * ((wave + 1f) / 2f)).coerceIn(0.25f, 1f)
                val dy = -wave * dp(2).toFloat() * 0.65f
                paint.color = withAlpha(dotColor, alphaFrac)
                canvas.drawCircle(startX + i * spacing, baseY + dy, r, paint)
            }
        }

        override fun onDetachedFromWindow() {
            setAnimating(false)
            super.onDetachedFromWindow()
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
            setScrimColor(withAlpha(Color.BLACK, 0.36f))
        }

        val mainCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = DrawerLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            if (prefs.getString("theme_backdrop", "ambient") == "ambient") {
                background = AmbientChatDrawable()
            } else {
                setBackgroundColor(palette.bg)
            }
        }
        rootMainCol = mainCol

        ViewCompat.setOnApplyWindowInsetsListener(mainCol) { v, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.setPadding(sys.left, sys.top, sys.right, maxOf(sys.bottom, ime.bottom))
            insets
        }

        // Main chat canvas (#chat)
        val chatFrame = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            setBackgroundColor(Color.TRANSPARENT)
        }

        chatAdapter = ChatAdapter()
        chatRecycler = RecyclerView(activity).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            layoutManager = LinearLayoutManager(activity).apply { stackFromEnd = false }
            adapter = chatAdapter
            itemAnimator = null
            clipToPadding = false
            setPadding(dp(14), dp(62), dp(14), dp(112))
        }
        chatFrame.addView(chatRecycler)

        emptyStateLayout = buildEmptyState()
        chatFrame.addView(emptyStateLayout)

        val earR = dp(18)
        val topBar = buildTopBar().apply {
            elevation = dp(8).toFloat()
        }
        val topBarBlur = createFrostedBackdropView(
            sourceView = chatRecycler,
            anchorView = topBar,
            radiusDp = 0,
            clipPathProvider = { w, h ->
                val r = dp(18).toFloat().coerceAtMost(h * 0.45f).coerceAtMost(w * 0.25f)
                val baseY = (h - r).coerceAtLeast(0f)
                Path().apply {
                    moveTo(0f, 0f)
                    lineTo(w.toFloat(), 0f)
                    lineTo(w.toFloat(), h.toFloat())
                    quadTo(w.toFloat(), baseY, w - r, baseY)
                    lineTo(r, baseY)
                    quadTo(0f, baseY, 0f, h.toFloat())
                    close()
                }
            }
        ) { refresh ->
            chatRecycler.addOnScrollListener(object : RecyclerView.OnScrollListener() {
                override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) { refresh() }
            })
        }
        chatFrame.addView(topBarBlur)
        chatFrame.addView(
            topBar,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50) + earR, Gravity.TOP)
        )

        val miniWrap = buildMiniPlayerBar().apply {
            elevation = dp(6).toFloat()
        }
        val miniBlur = createFrostedBackdropView(
            sourceView = chatRecycler,
            anchorView = miniWrap,
            radiusDp = 18
        ) { refresh ->
            chatRecycler.addOnScrollListener(object : RecyclerView.OnScrollListener() {
                override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) { refresh() }
            })
        }
        chatFrame.addView(miniBlur)
        chatFrame.addView(
            miniWrap,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP).apply {
                topMargin = dp(50) + 9
                leftMargin = (dp(8) - 3).coerceAtLeast(0)
                rightMargin = (dp(8) - 3).coerceAtLeast(0)
            }
        )

        val composerWrap = buildComposer(chatFrame).apply {
            elevation = dp(7).toFloat()
        }
        val composerBlur = createFrostedBackdropView(
            sourceView = chatRecycler,
            anchorView = composerWrap,
            radiusDp = 16
        ) { refresh ->
            chatRecycler.addOnScrollListener(object : RecyclerView.OnScrollListener() {
                override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) { refresh() }
            })
        }
        chatFrame.addView(composerBlur)
        chatFrame.addView(
            composerWrap,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM).apply {
                leftMargin = dp(12)
                rightMargin = dp(12)
                bottomMargin = dp(12)
            }
        )

        val chatSwipeDetector = GestureDetector(activity, object : GestureDetector.SimpleOnGestureListener() {
            override fun onFling(e1: MotionEvent?, e2: MotionEvent, velocityX: Float, velocityY: Float): Boolean {
                if (e1 == null) return false
                val dx = e2.x - e1.x
                val dy = e2.y - e1.y
                if (kotlin.math.abs(dx) > dp(64) && kotlin.math.abs(dx) > kotlin.math.abs(dy) * 1.4f && kotlin.math.abs(velocityX) > 220f) {
                    if (dx < 0f) {
                        openSettingsSheet(lastSettingsPage)
                    } else {
                        refreshConversationsDrawer()
                        drawerLayout.openDrawer(GravityCompat.START)
                    }
                    return true
                }
                return false
            }
        })
        chatRecycler.addOnItemTouchListener(object : RecyclerView.SimpleOnItemTouchListener() {
            override fun onInterceptTouchEvent(rv: RecyclerView, e: MotionEvent): Boolean {
                chatSwipeDetector.onTouchEvent(e)
                return false
            }
        })
        emptyStateLayout.setOnTouchListener { _, e ->
            chatSwipeDetector.onTouchEvent(e)
            false
        }

        mainCol.addView(chatFrame)

        drawerLayout.addView(mainCol)
        drawerLayout.addView(buildConversationsDrawer())

        waitForRuntimeAndInit()
        val reopen = prefs.getString("reopen_settings_page", null)
        if (!reopen.isNullOrBlank()) {
            prefs.edit().remove("reopen_settings_page").apply()
            mainHandler.post { openSettingsSheet(reopen) }
        }
        return drawerLayout
    }

    fun onPairingUpdated() {
        mainHandler.post {
            refreshTopNodePill()
            if (settingsDialog?.isShowing == true && (settingsPage == "client" || settingsPage == "node")) {
                navigateSettingsPage(settingsPage)
            }
        }
    }

    /** Exact match to app.html `.topbar`: left `Λ <Title>` -> drawer, right `+` + `[● Local · XX%]` -> Settings sheet. */
    private fun buildTopBar(): View {
        val earR = dp(18).toFloat()
        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = withAlpha(mixArgb(palette.bg, Color.BLACK, 0.34f), 0.78f)
            style = Paint.Style.FILL
        }
        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = withAlpha(Color.WHITE, 0.16f)
            style = Paint.Style.STROKE
            strokeWidth = dp(1).toFloat()
        }
        val topBarBg = object : Drawable() {
            private fun buildPath(b: android.graphics.Rect): Path {
                val w = b.width().toFloat()
                val h = b.height().toFloat()
                val r = earR.coerceAtMost(h * 0.45f).coerceAtMost(w * 0.25f)
                val baseY = (h - r).coerceAtLeast(0f)
                return Path().apply {
                    moveTo(0f, 0f)
                    lineTo(w, 0f)
                    lineTo(w, h)
                    quadTo(w, baseY, w - r, baseY)
                    lineTo(r, baseY)
                    quadTo(0f, baseY, 0f, h)
                    close()
                }
            }
            override fun draw(canvas: Canvas) {
                val p = buildPath(bounds)
                canvas.drawPath(p, fillPaint)
                canvas.drawPath(p, strokePaint)
            }
            override fun setAlpha(alpha: Int) {}
            override fun setColorFilter(cf: ColorFilter?) {}
            @Deprecated("Deprecated in Java")
            override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
        }
        val bar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50) + dp(18), Gravity.TOP)
            setPadding(dp(10), 0, dp(12), dp(18))
            background = topBarBg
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
        val brandTextCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        topConvTitle = TextView(activity).apply {
            text = "Atmosphere"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(uiTypeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        topWorldStatusTv = TextView(activity).apply {
            text = "Ready"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        brandTextCol.addView(topConvTitle)
        brandTextCol.addView(topWorldStatusTv)
        brandBtn.addView(brandTextCol)
        bar.addView(brandBtn)

        val newChatBtn = TextView(activity).apply {
            text = "+"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            gravity = Gravity.CENTER
            background = roundedBg(Color.TRANSPARENT, 8)
            layoutParams = LinearLayout.LayoutParams(dp(32), dp(32)).apply { marginEnd = dp(6) }
            setOnClickListener { showNewConversationDialog() }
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
            typeface = uiTypeface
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
                typeface = uiTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
                setTypeface(uiTypeface, Typeface.BOLD)
                gravity = Gravity.CENTER
            })

            addView(TextView(activity).apply {
                text = "Chat directly with your on-device Atmosphere agent, attach files with +, or prefix with /agy to run CLI commands."
                typeface = uiTypeface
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
            val chipRow = object : ViewGroup(activity) {
                private val hGap = dp(6)
                private val vGap = dp(6)
                override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
                    val maxW = MeasureSpec.getSize(widthMeasureSpec).coerceAtLeast(1)
                    var lineW = 0
                    var lineH = 0
                    var totalH = 0
                    val childSpecW = MeasureSpec.makeMeasureSpec(maxW, MeasureSpec.AT_MOST)
                    val childSpecH = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
                    for (i in 0 until childCount) {
                        val c = getChildAt(i)
                        if (c.visibility == View.GONE) continue
                        c.measure(childSpecW, childSpecH)
                        val cw = c.measuredWidth
                        val ch = c.measuredHeight
                        val nextW = if (lineW == 0) cw else lineW + hGap + cw
                        if (nextW > maxW && lineW > 0) {
                            totalH += lineH + vGap
                            lineW = cw
                            lineH = ch
                        } else {
                            lineW = nextW
                            lineH = maxOf(lineH, ch)
                        }
                    }
                    totalH += lineH
                    setMeasuredDimension(maxW, totalH)
                }
                override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
                    val maxW = r - l
                    val rows = mutableListOf<MutableList<View>>()
                    val rowWidths = mutableListOf<Int>()
                    val rowHeights = mutableListOf<Int>()
                    var curRow = mutableListOf<View>()
                    var lineW = 0
                    var lineH = 0
                    for (i in 0 until childCount) {
                        val c = getChildAt(i)
                        if (c.visibility == View.GONE) continue
                        val cw = c.measuredWidth
                        val ch = c.measuredHeight
                        val nextW = if (lineW == 0) cw else lineW + hGap + cw
                        if (nextW > maxW && curRow.isNotEmpty()) {
                            rows.add(curRow)
                            rowWidths.add(lineW)
                            rowHeights.add(lineH)
                            curRow = mutableListOf(c)
                            lineW = cw
                            lineH = ch
                        } else {
                            curRow.add(c)
                            lineW = nextW
                            lineH = maxOf(lineH, ch)
                        }
                    }
                    if (curRow.isNotEmpty()) {
                        rows.add(curRow)
                        rowWidths.add(lineW)
                        rowHeights.add(lineH)
                    }
                    var y = 0
                    for (rIdx in rows.indices) {
                        val rw = rowWidths[rIdx]
                        val rh = rowHeights[rIdx]
                        var x = ((maxW - rw) / 2).coerceAtLeast(0)
                        for (c in rows[rIdx]) {
                            val cw = c.measuredWidth
                            val ch = c.measuredHeight
                            val cy = y + (rh - ch) / 2
                            c.layout(x, cy, x + cw, cy + ch)
                            x += cw + hGap
                        }
                        y += rh + vGap
                    }
                }
            }.apply {
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            for ((_, pair) in chips.withIndex()) {
                val (label, prompt) = pair
                chipRow.addView(TextView(activity).apply {
                    text = label
                    typeface = uiTypeface
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    maxLines = 1
                    setPadding(dp(11), dp(6), dp(11), dp(6))
                    background = roundedBg(palette.surface, 999, palette.border, 1)
                    layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT)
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
    private fun buildComposer(overlayParent: FrameLayout): View {
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM)
            setPadding(0, 0, 0, 0)
            setBackgroundColor(Color.TRANSPARENT)
        }

        data class SlashCmdSpec(val usage: String, val desc: String, val insert: String)
        val slashCommands = listOf(
            SlashCmdSpec("/system-prompt <new prompt>", "save new system prompt", "/system-prompt "),
            SlashCmdSpec("/system-prompt reset", "restore default prompt", "/system-prompt reset"),
            SlashCmdSpec("/system <new prompt>", "alias for /system-prompt", "/system "),
            SlashCmdSpec("/agy <prompt>", "run via agy CLI", "/agy "),
            SlashCmdSpec("/shrug [text]", "append ¯\\_(ツ)_/¯", "/shrug "),
            SlashCmdSpec("/tableflip [text]", "append (╯°□°）╯︵ ┻━┻", "/tableflip "),
            SlashCmdSpec("/unflip [text]", "append ┬─┬ノ( º _ ºノ)", "/unflip "),
            SlashCmdSpec("/lenny [text]", "append ( ͡° ͜ʖ ͡°)", "/lenny "),
            SlashCmdSpec("/disapprove [text]", "append ಠ_ಠ", "/disapprove "),
            SlashCmdSpec("/coin", "flip a coin", "/coin"),
            SlashCmdSpec("/roll [NdM]", "roll dice (e.g. 2d20)", "/roll "),
            SlashCmdSpec("/8ball <question>", "ask the magic 8-ball", "/8ball "),
            SlashCmdSpec("/time", "show local date & time", "/time"),
            SlashCmdSpec("/export", "copy chat as markdown", "/export"),
            SlashCmdSpec("/help", "list slash commands", "/help"),
            SlashCmdSpec("/new", "start new conversation", "/new"),
            SlashCmdSpec("/clear", "clear current chat", "/clear")
        )
        val maxSlashH = dp(150) // max 5 entries tall (30dp each), shrinks as results match
        val slashMenuCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            alpha = 0f
            translationY = dp(6).toFloat()
            elevation = dp(10).toFloat()
            background = GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                intArrayOf(glassFill(palette.surface, 0.92f), glassFill(palette.surface, 0.80f))
            ).apply {
                cornerRadius = dp(11).toFloat()
                setStroke(dp(1), withAlpha(Color.WHITE, 0.16f))
            }
            setPadding(dp(8), dp(3), dp(8), dp(3))
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM).apply {
                marginStart = dp(12)
                marginEnd = dp(12)
                bottomMargin = dp(98)
            }
        }
        val slashScroll = object : ScrollView(activity) {
            override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
                super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(maxSlashH, MeasureSpec.AT_MOST))
            }
        }.apply {
            isVerticalScrollBarEnabled = true
            isNestedScrollingEnabled = true
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        val slashListCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        slashScroll.addView(slashListCol)
        slashMenuCard.addView(slashScroll)
        overlayParent.addView(slashMenuCard)

        // Slide-up "username is typing" indicator directly above the composer field
        val typingAv = AvatarRingView(18).apply {
            layoutParams = LinearLayout.LayoutParams(dp(18), dp(18)).apply { marginEnd = dp(6) }
        }
        val typingTv = TextView(activity).apply {
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val typingDots = TypingDotsView().apply {
            layoutParams = LinearLayout.LayoutParams(dp(22), dp(12)).apply { marginStart = dp(4) }
        }
        val typingBar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            alpha = 0f
            translationY = dp(12).toFloat()
            elevation = dp(6).toFloat()
            setPadding(dp(8), dp(4), dp(10), dp(4))
            background = roundedBg(glassFill(palette.surface, 0.90f), 999, withAlpha(palette.accent, 0.45f), 1)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.START
            ).apply {
                marginStart = dp(14)
                marginEnd = dp(14)
                bottomMargin = dp(98)
            }
            addView(typingAv)
            addView(typingTv)
            addView(typingDots)
        }
        typingIndicatorBar = typingBar
        typingAvatarView = typingAv
        typingLabelTv = typingTv
        typingDotsView = typingDots
        overlayParent.addView(typingBar)

        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setPadding(dp(12), dp(10), dp(10), dp(8))
            background = glassCardBg(16, 0.10f, 0.28f)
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

        var slashMatches: List<SlashCmdSpec> = emptyList()
        var slashActiveIdx = 0

        fun refreshSlashHighlight() {
            for (i in 0 until slashListCol.childCount) {
                val child = slashListCol.getChildAt(i)
                child.background = if (i == slashActiveIdx) roundedBg(withAlpha(palette.accent, 0.22f), 7) else null
                if (i == slashActiveIdx) {
                    slashScroll.post {
                        val top = child.top
                        val bot = child.bottom
                        if (top < slashScroll.scrollY) slashScroll.smoothScrollTo(0, top)
                        else if (bot > slashScroll.scrollY + slashScroll.height) slashScroll.smoothScrollTo(0, bot - slashScroll.height)
                    }
                }
            }
        }

        fun commitSlashSelection(): Boolean {
            if (slashMenuCard.visibility != View.VISIBLE || slashMatches.isEmpty()) return false
            val cmd = slashMatches[slashActiveIdx.coerceIn(0, slashMatches.lastIndex)]
            inputEdit.setText(cmd.insert)
            inputEdit.setSelection(cmd.insert.length)
            slashMatches = emptyList()
            slashMenuCard.visibility = View.GONE
            return true
        }

        // Row 1 (TOP): Borderless multiline textarea
        inputEdit = EditText(activity).apply {
            hint = "Ask Atmosphere or run /agy …"
            typeface = uiTypeface
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            background = null
            maxLines = 5
            minHeight = dp(28)
            setPadding(0, dp(2), 0, dp(6))
            imeOptions = EditorInfo.IME_ACTION_SEND
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setOnKeyListener { _, keyCode, event ->
                if (event.action == KeyEvent.ACTION_DOWN && slashMenuCard.visibility == View.VISIBLE && slashMatches.isNotEmpty()) {
                    when (keyCode) {
                        KeyEvent.KEYCODE_DPAD_DOWN -> {
                            slashActiveIdx = (slashActiveIdx + 1) % slashMatches.size
                            refreshSlashHighlight()
                            return@setOnKeyListener true
                        }
                        KeyEvent.KEYCODE_DPAD_UP -> {
                            slashActiveIdx = (slashActiveIdx - 1 + slashMatches.size) % slashMatches.size
                            refreshSlashHighlight()
                            return@setOnKeyListener true
                        }
                        KeyEvent.KEYCODE_TAB -> {
                            return@setOnKeyListener commitSlashSelection()
                        }
                        KeyEvent.KEYCODE_ENTER -> {
                            if (!event.isShiftPressed) return@setOnKeyListener commitSlashSelection()
                        }
                        KeyEvent.KEYCODE_ESCAPE -> {
                            slashMatches = emptyList()
                            slashMenuCard.visibility = View.GONE
                            return@setOnKeyListener true
                        }
                    }
                }
                false
            }
            setOnEditorActionListener { _, actionId, event ->
                if (slashMenuCard.visibility == View.VISIBLE && slashMatches.isNotEmpty() &&
                    (actionId == EditorInfo.IME_ACTION_SEND || (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && !event.isShiftPressed))
                ) {
                    commitSlashSelection()
                    true
                } else if (actionId == EditorInfo.IME_ACTION_SEND ||
                    (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN && !event.isShiftPressed)
                ) {
                    sendCurrentMessage()
                    true
                } else {
                    false
                }
            }
            addTextChangedListener(object : android.text.TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: android.text.Editable?) {
                    val txt = s?.toString() ?: ""
                    mainHandler.removeCallbacks(clearLocalTypingRunnable)
                    if (txt.isNotBlank() && !txt.startsWith("/")) {
                        reportLocalTyping(true)
                        mainHandler.postDelayed(clearLocalTypingRunnable, 4_000L)
                    } else {
                        reportLocalTyping(false)
                    }
                    val show = txt.startsWith("/") && !txt.contains('\n') && !txt.contains(' ')
                    val matches = if (show) {
                        slashCommands.filter {
                            it.usage.startsWith(txt, ignoreCase = true) ||
                                it.insert.trim().startsWith(txt, ignoreCase = true)
                        }
                    } else emptyList()
                    slashMatches = matches
                    if (matches.isEmpty()) {
                        slashActiveIdx = 0
                        slashMenuCard.animate().cancel()
                        slashMenuCard.visibility = View.GONE
                        slashMenuCard.alpha = 0f
                        return
                    }
                    slashActiveIdx = 0
                    slashListCol.removeAllViews()
                    for ((idx, cmd) in matches.withIndex()) {
                        val rowTv = TextView(activity).apply {
                            typeface = firaTypeface
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            maxLines = 1
                            ellipsize = TextUtils.TruncateAt.END
                            gravity = Gravity.CENTER_VERTICAL
                            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(30))
                            setPadding(dp(6), 0, dp(6), 0)
                            val sb = SpannableStringBuilder(cmd.usage)
                            sb.setSpan(ForegroundColorSpan(withAlpha(palette.text, 0.85f)), 0, cmd.usage.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                            val sep = "  ${cmd.desc}"
                            val dStart = sb.length
                            sb.append(sep)
                            sb.setSpan(ForegroundColorSpan(withAlpha(palette.muted, 0.72f)), dStart, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                            text = sb
                            setOnClickListener {
                                slashActiveIdx = idx
                                commitSlashSelection()
                            }
                        }
                        slashListCol.addView(rowTv)
                    }
                    refreshSlashHighlight()
                    if (slashMenuCard.visibility != View.VISIBLE) {
                        slashMenuCard.alpha = 0f
                        slashMenuCard.translationY = dp(6).toFloat()
                        slashMenuCard.visibility = View.VISIBLE
                        slashMenuCard.animate().alpha(1f).translationY(0f).setDuration(130L).start()
                    }
                }
            })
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
            typeface = uiTypeface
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
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(4), dp(4), dp(8), dp(4))
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener { showModelPickerDialog() }
        }
        bar.addView(modelSelectBtn)

        var dictating = false
        var dictationBase = ""
        val micBtn = TextView(activity).apply {
            text = "🎙"
            contentDescription = "Dictate (speech to text)"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            gravity = Gravity.CENTER
            background = roundedBg(palette.surface2, 999, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(dp(30), dp(30)).apply { marginStart = dp(4) }
        }
        fun resetMicUi() {
            dictating = false
            micBtn.background = roundedBg(palette.surface2, 999, palette.border, 1)
            micBtn.scaleX = 1f; micBtn.scaleY = 1f
        }
        micBtn.setOnClickListener {
            val voice = VoiceEngine.shared(activity)
            if (dictating) { voice.finishDictation(); return@setOnClickListener }
            val hasMic = androidx.core.content.ContextCompat.checkSelfPermission(
                activity, android.Manifest.permission.RECORD_AUDIO
            ) == android.content.pm.PackageManager.PERMISSION_GRANTED
            if (!hasMic) {
                androidx.core.app.ActivityCompat.requestPermissions(activity, arrayOf(android.Manifest.permission.RECORD_AUDIO), 1043)
                Toast.makeText(activity, "Allow microphone access, then tap the mic again", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            if (!voice.dictationAvailable()) {
                Toast.makeText(activity, "No speech recognition service on this device", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            dictating = true
            dictationBase = inputEdit.text?.toString()?.trimEnd().orEmpty()
            micBtn.background = roundedBg(withAlpha(palette.danger, 0.35f), 999, palette.danger, 1)
            fun merged(spoken: String) = if (dictationBase.isBlank()) spoken else "$dictationBase $spoken"
            voice.startDictation(
                onPartial = { partial ->
                    inputEdit.setText(merged(partial))
                    inputEdit.setSelection(inputEdit.text?.length ?: 0)
                },
                onFinal = { final ->
                    resetMicUi()
                    if (!final.isNullOrBlank()) {
                        inputEdit.setText(merged(final))
                        inputEdit.setSelection(inputEdit.text?.length ?: 0)
                    } else if (inputEdit.text?.toString().orEmpty() == dictationBase) {
                        Toast.makeText(activity, "Didn't catch that", Toast.LENGTH_SHORT).show()
                    }
                },
                onLevel = { db ->
                    val s = 1f + ((db.coerceIn(0f, 10f)) / 40f)
                    micBtn.scaleX = s; micBtn.scaleY = s
                }
            )
        }
        bar.addView(micBtn)

        var voiceRecorder: android.media.MediaRecorder? = null
        var voiceFile: java.io.File? = null
        var voiceStartedAt = 0L
        var isRecordingVoice = false
        var voiceHoldTriggered = false
        val voiceHoldRunnable = Runnable {
            if (turnInFlight) return@Runnable
            val hasMic = androidx.core.content.ContextCompat.checkSelfPermission(
                activity,
                android.Manifest.permission.RECORD_AUDIO
            ) == android.content.pm.PackageManager.PERMISSION_GRANTED
            if (!hasMic) {
                voiceHoldTriggered = true
                androidx.core.app.ActivityCompat.requestPermissions(
                    activity,
                    arrayOf(android.Manifest.permission.RECORD_AUDIO),
                    1042
                )
                Toast.makeText(activity, "Allow microphone permission, then hold Send to record", Toast.LENGTH_SHORT).show()
                return@Runnable
            }
            try {
                val outF = java.io.File(activity.cacheDir, "voice_${System.currentTimeMillis()}.m4a")
                val rec = if (android.os.Build.VERSION.SDK_INT >= 31) {
                    android.media.MediaRecorder(activity)
                } else {
                    @Suppress("DEPRECATION")
                    android.media.MediaRecorder()
                }
                rec.setAudioSource(android.media.MediaRecorder.AudioSource.MIC)
                rec.setOutputFormat(android.media.MediaRecorder.OutputFormat.MPEG_4)
                rec.setAudioEncoder(android.media.MediaRecorder.AudioEncoder.AAC)
                rec.setAudioEncodingBitRate(96000)
                rec.setAudioSamplingRate(44100)
                rec.setOutputFile(outF.absolutePath)
                rec.prepare()
                rec.start()
                voiceRecorder = rec
                voiceFile = outF
                voiceStartedAt = System.currentTimeMillis()
                isRecordingVoice = true
                voiceHoldTriggered = true
                sendBtn.alpha = 0.65f
                sendBtn.scaleX = 1.18f
                sendBtn.scaleY = 1.18f
                Toast.makeText(activity, "Recording audio… release Send to send", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                isRecordingVoice = false
                voiceHoldTriggered = false
                try { voiceRecorder?.release() } catch (_: Exception) {}
                voiceRecorder = null
                Toast.makeText(activity, "Mic error: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }

        sendBtn = SendStopButtonView().apply {
            layoutParams = LinearLayout.LayoutParams(dp(30), dp(30)).apply { marginStart = dp(6) }
            setOnTouchListener { _, ev ->
                when (ev.actionMasked) {
                    android.view.MotionEvent.ACTION_DOWN -> {
                        voiceHoldTriggered = false
                        if (!turnInFlight) {
                            mainHandler.postDelayed(voiceHoldRunnable, 380L)
                        }
                        false
                    }
                    android.view.MotionEvent.ACTION_UP, android.view.MotionEvent.ACTION_CANCEL -> {
                        mainHandler.removeCallbacks(voiceHoldRunnable)
                        if (isRecordingVoice) {
                            isRecordingVoice = false
                            sendBtn.alpha = 1f
                            sendBtn.scaleX = 1f
                            sendBtn.scaleY = 1f
                            val durMs = System.currentTimeMillis() - voiceStartedAt
                            val rec = voiceRecorder
                            val outF = voiceFile
                            voiceRecorder = null
                            voiceFile = null
                            try { rec?.stop() } catch (_: Exception) {}
                            try { rec?.release() } catch (_: Exception) {}
                            if (ev.actionMasked == android.view.MotionEvent.ACTION_UP && outF != null && outF.exists() && durMs >= 300L) {
                                val bytes = try { outF.readBytes() } catch (_: Exception) { ByteArray(0) }
                                try { outF.delete() } catch (_: Exception) {}
                                if (bytes.isNotEmpty()) {
                                    val clipName = "voice_${System.currentTimeMillis()}.m4a"
                                    pendingAttachments.add(PendingAttachment(clipName, "audio/mp4", bytes))
                                    if (inputEdit.text?.toString()?.trim().isNullOrEmpty()) {
                                        inputEdit.setText("Audio message: $clipName")
                                    }
                                    sendCurrentMessage()
                                }
                            } else {
                                try { outF?.delete() } catch (_: Exception) {}
                            }
                            true
                        } else {
                            voiceHoldTriggered
                        }
                    }
                    else -> false
                }
            }
            setOnClickListener {
                if (voiceHoldTriggered) {
                    voiceHoldTriggered = false
                    return@setOnClickListener
                }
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
        val drawerFrame = FrameLayout(activity).apply {
            layoutParams = DrawerLayout.LayoutParams(dp(280), ViewGroup.LayoutParams.MATCH_PARENT, GravityCompat.START)
            setBackgroundColor(Color.TRANSPARENT)
        }
        val drawer = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            background = roundedBg(withAlpha(mixArgb(palette.surface, palette.accent, 0.08f), 0.76f), 0, withAlpha(palette.border, 0.55f), 1)
            elevation = dp(4).toFloat()
        }
        val drawerBlur = createFrostedBackdropView(
            sourceView = rootMainCol ?: drawerLayout,
            anchorView = drawerFrame,
            radiusDp = 0
        ) { refresh ->
            drawerLayout.addDrawerListener(object : DrawerLayout.SimpleDrawerListener() {
                override fun onDrawerSlide(drawerView: View, slideOffset: Float) {
                    if (slideOffset > 0.02f) refresh()
                }
                override fun onDrawerOpened(drawerView: View) { refresh() }
            })
        }
        drawerFrame.addView(drawerBlur)
        drawerFrame.addView(drawer)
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
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTypeface(uiTypeface, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        head.addView(TextView(activity).apply {
            text = "+ New"
            typeface = uiTypeface
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTypeface(uiTypeface, Typeface.BOLD)
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg(palette.accent, 8)
            setOnClickListener {
                drawerLayout.closeDrawer(GravityCompat.START)
                showNewConversationDialog()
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
        return drawerFrame
    }

    /** Exact match to app.html `#setupSheet`: full-screen modal with `< Title` + `Done` header and category navigation. */
    private fun openSettingsSheet(initialPage: String = "home") {
        if (settingsDialog?.isShowing == true) {
            navigateSettingsPage(initialPage)
            return
        }
        var swipeStartX = 0f
        var swipeStartY = 0f
        var trackingSwipe = false
        val dlg = object : Dialog(activity, android.R.style.Theme_Translucent_NoTitleBar) {
            override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        swipeStartX = ev.rawX
                        swipeStartY = ev.rawY
                        trackingSwipe = true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (trackingSwipe) {
                            val dx = ev.rawX - swipeStartX
                            val dy = ev.rawY - swipeStartY
                            if (dx > dp(88) && dx > kotlin.math.abs(dy) * 1.6f) {
                                trackingSwipe = false
                                dismiss()
                                return true
                            }
                        }
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        trackingSwipe = false
                    }
                }
                return super.dispatchTouchEvent(ev)
            }
        }
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dlg.window?.let { w ->
            w.setBackgroundDrawable(android.graphics.drawable.ColorDrawable(Color.TRANSPARENT))
            w.addFlags(android.view.WindowManager.LayoutParams.FLAG_DRAWS_SYSTEM_BAR_BACKGROUNDS)
            @Suppress("DEPRECATION")
            w.statusBarColor = withAlpha(palette.bg, 0.85f)
            @Suppress("DEPRECATION")
            w.navigationBarColor = withAlpha(palette.bg, 0.85f)
            w.setWindowAnimations(R.style.SlideRightDialogAnim)
            if (Build.VERSION.SDK_INT >= 31) {
                try { w.setBackgroundBlurRadius(dp(24)) } catch (_: Exception) {}
            }
        }

        val root = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(withAlpha(mixArgb(palette.bg, palette.accent, 0.06f), 0.78f))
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
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(54))
            setPadding(dp(12), 0, dp(12), 0)
            setBackgroundColor(glassFill(palette.surface, 0.78f))
        }
        val backBtn = TextView(activity).apply {
            text = "‹"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
            gravity = Gravity.CENTER
            background = roundedBg(Color.TRANSPARENT, 999)
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(6) }
            setOnClickListener { navigateSettingsPage("home") }
        }
        val title = TextView(activity).apply {
            text = "Settings"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setTypeface(uiTypeface, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val doneBtn = TextView(activity).apply {
            text = "Done"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTypeface(uiTypeface, Typeface.BOLD)
            setPadding(dp(11), dp(5), dp(11), dp(5))
            background = roundedBg(glassFill(palette.surface2), 9, glassStroke(), 1)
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
        val settingsHostFrame = FrameLayout(activity)
        val src = rootMainCol
        if (src != null && src.width > 0 && src.height > 0) {
            val scale = 8
            val bw = (src.width / scale).coerceAtLeast(2)
            val bh = (src.height / scale).coerceAtLeast(2)
            val bgBmp = try {
                Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).also { bmp ->
                    val c = Canvas(bmp)
                    c.drawColor(palette.bg)
                    c.scale(1f / scale, 1f / scale)
                    src.draw(c)
                    if (Build.VERSION.SDK_INT < 31) boxBlurSmallBitmap(bmp)
                }
            } catch (_: Exception) { null }
            if (bgBmp != null) {
                settingsHostFrame.addView(ImageView(activity).apply {
                    scaleType = ImageView.ScaleType.FIT_XY
                    setImageBitmap(bgBmp)
                    if (Build.VERSION.SDK_INT >= 31) {
                        try {
                            setRenderEffect(
                                android.graphics.RenderEffect.createBlurEffect(
                                    dp(22).toFloat(),
                                    dp(22).toFloat(),
                                    Shader.TileMode.CLAMP
                                )
                            )
                        } catch (_: Exception) {}
                    }
                    layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                })
            }
        }
        settingsHostFrame.addView(root, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        dlg.setContentView(settingsHostFrame)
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
        val prevPage = settingsPage
        settingsPage = page
        lastSettingsPage = page
        prefs.edit().putString("last_settings_page", page).apply()
        val host = settingsContentHost ?: return
        val hadChildren = host.childCount > 0
        host.removeAllViews()
        consoleAdapter = null
        consoleRecycler = null

        settingsBackBtn?.visibility = if (page == "home") View.GONE else View.VISIBLE
        settingsTitle?.text = when (page) {
            "profile" -> "Profile & Group Chat"
            "client" -> "Remote & Client"
            "node" -> "Host this world"
            "gguf" -> "Local Engine"
            "tunnel" -> "Cloudflare Tunnel"
            "theme" -> "Appearance & Theme"
            "files" -> "Workspace Files"
            "console" -> "AGY Console"
            else -> "Settings"
        }

        val view: View = when (page) {
            "profile" -> buildProfileTab()
            "client" -> buildRemoteClientTab()
            "node" -> buildHostNodeTab()
            "gguf" -> buildLocalEngineTab()
            "tunnel" -> buildTunnelTab()
            "theme" -> buildThemeTab()
            "files" -> buildWorkspaceFilesTab()
            "console" -> buildConsoleTab()
            else -> buildSettingsHomeTab()
        }
        host.addView(view)
        if (hadChildren && prevPage != page) {
            val goingBack = page == "home"
            view.alpha = 0f
            view.translationX = dp(if (goingBack) -28 else 28).toFloat()
            view.animate()
                .alpha(1f)
                .translationX(0f)
                .setDuration(200L)
                .setInterpolator(android.view.animation.DecelerateInterpolator())
                .start()
        }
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
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setTypeface(uiTypeface, Typeface.BOLD)
                setPadding(dp(4), dp(12), dp(4), dp(6))
            })
        }

        fun settingsRow(glyph: String, title: String, sub: String, onClick: () -> Unit) {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(12), dp(11), dp(12), dp(11))
                background = roundedBg(glassFill(palette.surface), 14, glassStroke(), 1)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
                setOnClickListener { onClick() }
            }
            row.addView(TextView(activity).apply {
                text = glyph
                typeface = uiTypeface
                setTextColor(palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                gravity = Gravity.CENTER
                layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(10) }
                background = roundedBg(mixColor(palette.accent, palette.surface2, 0.16f), 10)
            })
            val body = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            body.addView(TextView(activity).apply {
                text = title
                typeface = uiTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setTypeface(uiTypeface, Typeface.BOLD)
            })
            body.addView(TextView(activity).apply {
                text = sub
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(2)
                }
            })
            row.addView(body)
            row.addView(TextView(activity).apply {
                text = "›"
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                setPadding(dp(8), 0, 0, 0)
            })
            col.addView(row)
        }

        val gg = NodeForegroundService.liveRuntime?.server?.localGguf
        val nodeSub = "6-digit pairing code, QR share, server controls, ABL key & RPC"
        val ggufSub = if (gg?.isRunning() == true) {
            "Warm: ${gg.loadedModelName} · ${gg.perfProfile} · ${if (gg.gpuOffloadEnabled) "OpenCL" else "NEON"}"
        } else {
            "On-device GGUF models, atmosphere-engine / llama.cpp & OpenCL offload"
        }
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        val clientSub = if (isRemote) {
            "Active target: Remote (${NodeForegroundService.getRemoteEndpoint(activity).removePrefix("https://").take(26)})"
        } else {
            "Active target: This Device (Local Node) · QR & code pairing"
        }
        val cfHost = NodeForegroundService.getCloudflareHostname(activity)
        val tunnelSub = if (cfHost.isNotBlank()) "Named tunnel: $cfHost" else "Quick Tunnel (ephemeral) or persistent Named Tunnel"
        val curPreset = prefs.getString("theme_preset", "material-you") ?: "material-you"
        val curMode = prefs.getString("theme_mode", "auto") ?: "auto"
        val themeSub = "Mode: $curMode · Preset: $curPreset · Bubbles & custom colors"

        groupLabel("Account & Remote")
        settingsRow("👤", "Profile & Group Chat", "Account sync, username, #tag, color & group chat") { navigateSettingsPage("profile") }
        settingsRow("⇄", "Remote & Client", clientSub) { navigateSettingsPage("client") }

        groupLabel("Host Node")
        settingsRow("▤", "Host this world", nodeSub) { navigateSettingsPage("node") }
        settingsRow("⚙", "Local Engine", ggufSub) { navigateSettingsPage("gguf") }
        settingsRow("☁", "Cloudflare Tunnel", tunnelSub) { navigateSettingsPage("tunnel") }

        groupLabel("Appearance & Workspace")
        settingsRow("◐", "Appearance & Theme", themeSub) { navigateSettingsPage("theme") }
        settingsRow("◫", "Workspace Files", "Browse workspace files, skills & generated outputs") { navigateSettingsPage("files") }
        settingsRow("▸_", "AGY Console", "Live Solarized terminal, engine benchmarks & Copy Logs") { navigateSettingsPage("console") }

        scroll.addView(col)
        return scroll
    }

    private fun settingsCard(title: String): LinearLayout {
        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
            background = roundedBg(glassFill(palette.surface), 12, glassStroke(), 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        card.addView(TextView(activity).apply {
            text = title.uppercase(Locale.US)
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTypeface(uiTypeface, Typeface.BOLD)
            letterSpacing = 0.04f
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
            else -> glassFill(palette.surface2)
        }
        val fg = when {
            danger -> palette.danger
            primary -> palette.accentFg
            else -> palette.text
        }
        val stroke = when {
            danger -> palette.danger
            primary -> Color.TRANSPARENT
            else -> glassStroke()
        }
        return TextView(activity).apply {
            text = label
            typeface = uiTypeface
            setTextColor(fg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setTypeface(uiTypeface, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(dp(10), dp(7), dp(10), dp(7))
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
        val mainAct = activity as? MainActivity

        // 1. Share Active World (6-char typable code + QR Bitmap — top of Host tab)
        val shareCard = settingsCard("Share Active World")
        fun currentShareTuple(): Triple<String, String, String> =
            mainAct?.resolveNodeForScopeNative("active")
                ?: Triple(NodeForegroundService.currentEndpoint(), NodeForegroundService.getOrCreateToken(activity), "Android Node")
        val (initEp, initTok, _) = currentShareTuple()

        val shortCodeTv = TextView(activity).apply {
            text = "……"
            typeface = uiTypeface
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
            setTypeface(uiTypeface, Typeface.BOLD)
            gravity = Gravity.CENTER
        }
        val shortUrlTv = TextView(activity).apply {
            text = if (NodeForegroundService.isTunnelStarting()) {
                "Refreshing tunnel & generating code…"
            } else {
                "Generating 6-char pairing code…"
            }
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            gravity = Gravity.CENTER
        }
        var currentShortCode = ""
        var currentShortUrl = ""
        var currentShortForEndpoint = ""
        var shortPairReqSeq = 0
        fun fetchShortPair(force: Boolean) {
            val reqId = ++shortPairReqSeq
            val (targetEp, _, _) = currentShareTuple()
            shortCodeTv.text = "……"
            shortUrlTv.text = if (NodeForegroundService.isTunnelStarting()) {
                "Refreshing tunnel & generating code…"
            } else {
                "Generating 6-char pairing code…"
            }
            mainAct?.requestShortPairNative("active", force) { code, sUrl, err ->
                if (reqId != shortPairReqSeq) return@requestShortPairNative
                val (resolvedEp, _, _) = currentShareTuple()
                if (code.isNotBlank()) {
                    currentShortCode = code
                    currentShortUrl = sUrl
                    currentShortForEndpoint = resolvedEp.ifBlank { targetEp }
                    shortCodeTv.text = code
                    shortUrlTv.text = if (sUrl.isNotBlank()) sUrl else "Ready to pair"
                } else {
                    shortCodeTv.text = "—"
                    shortUrlTv.text = err ?: "Short link unavailable (use QR / atmpair://)"
                }
            }
        }
        fetchShortPair(false)

        val shortBox = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(10), dp(10), dp(10))
            background = roundedBg(palette.bg, 10, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        shortBox.addView(shortCodeTv)
        shortBox.addView(shortUrlTv)
        val shortBtns = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        shortBtns.addView(uiBtn("Copy Code", primary = true) {
            if (currentShortCode.isNotBlank()) mainAct?.copyTextNative(currentShortCode, "Copied code $currentShortCode")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) } })
        shortBtns.addView(uiBtn("Copy Link") {
            val isRealLink = currentShortUrl.startsWith("http", ignoreCase = true) ||
                currentShortUrl.contains("spoo.me/", ignoreCase = true) ||
                currentShortUrl.contains("dpaste.org/", ignoreCase = true)
            val v = if (isRealLink) currentShortUrl else currentShortCode
            if (v.isNotBlank()) mainAct?.copyTextNative(v, if (isRealLink) "Copied pairing link" else "Copied code $v")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) } })
        shortBtns.addView(uiBtn("New") { fetchShortPair(true) }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.7f) })
        shortBox.addView(shortBtns)
        shareCard.addView(shortBox)

        val qrIv = ImageView(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(180), dp(180)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                topMargin = dp(4)
                bottomMargin = dp(8)
            }
            setBackgroundColor(Color.WHITE)
            setPadding(dp(6), dp(6), dp(6), dp(6))
        }
        shareCard.addView(qrIv)
        var lastRenderedQrEp = ""
        fun updateQrFor(ep: String, tok: String) {
            if (ep.isBlank() || tok.isBlank() || ep == lastRenderedQrEp) return
            lastRenderedQrEp = ep
            val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
                NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
            val lan = if (!isRemote) NodeForegroundService.reachableLanEndpoint() else null
            val pUrl = PairingHelper.buildPairUrl(
                ep,
                tok,
                "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifBlank { "Android Node" },
                lan
            )
            bgExec.submit {
                val png = try { PairingHelper.generateQrPngBytes(pUrl, sizePx = 420, margin = 2) } catch (_: Exception) { null }
                val bmp = if (png != null) BitmapFactory.decodeByteArray(png, 0, png.size) else null
                if (bmp != null) mainHandler.post { qrIv.setImageBitmap(bmp) }
            }
        }
        updateQrFor(initEp, initTok)

        val shareMetaTv = TextView(activity).apply {
            text = "Endpoint: $initEp\nToken: ${if (initTok.length > 8) initTok.take(4) + "••••" + initTok.takeLast(4) else "••••"}"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        shareCard.addView(shareMetaTv)
        val shareRow1 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        shareRow1.addView(uiBtn("Download QR", primary = true) { mainAct?.downloadQrNative("active") }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        shareRow1.addView(uiBtn("Share…", primary = true) { mainAct?.shareNodeNative("active") }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        shareCard.addView(shareRow1)

        val shareRow2 = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        shareRow2.addView(uiBtn("Copy atmpair://") { mainAct?.copyPairCodeScopedNative("active") }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) } })
        shareRow2.addView(uiBtn("Copy /pair#") { mainAct?.copyPairUrlScopedNative("active") }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(5) } })
        shareRow2.addView(uiBtn("URL + Token") { mainAct?.copyPairingScopedNative(false, "active") }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        shareCard.addView(shareRow2)
        col.addView(shareCard)

        // 2. Server Controls (1-1 with app.html)
        val srvCard = settingsCard("Server Controls")
        val running = NodeForegroundService.isRunning
        val row1 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val toggleNodeBtn = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(10), dp(9), dp(10), dp(9))
            val bgCol = if (running) Color.argb(46, Color.red(palette.ok), Color.green(palette.ok), Color.blue(palette.ok)) else palette.bg
            val stCol = if (running) palette.ok else palette.border
            background = roundedBg(bgCol, 9, stCol, 1)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
            setOnClickListener {
                onToggleNodeService()
                mainHandler.postDelayed({ navigateSettingsPage("node"); refreshTopNodePill() }, 500)
            }
        }
        toggleNodeBtn.addView(View(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(8), dp(8)).apply { marginEnd = dp(7) }
            background = roundedBg(if (running) palette.ok else withAlpha(palette.muted, 0.55f), 999)
        })
        toggleNodeBtn.addView(TextView(activity).apply {
            text = "Host Node"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(if (running) palette.text else palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginEnd = dp(7) }
        })
        toggleNodeBtn.addView(TextView(activity).apply {
            text = if (running) "ENABLED" else "DISABLED"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(if (running) palette.ok else palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
            setPadding(dp(6), dp(2), dp(6), dp(2))
            background = roundedBg(if (running) withAlpha(palette.ok, 0.22f) else withAlpha(palette.text, 0.08f), 999)
        })
        row1.addView(toggleNodeBtn)
        row1.addView(uiBtn("Google Sign-In") {
            val agy = NodeForegroundService.liveRuntime?.agy
            if (agy == null) {
                Toast.makeText(activity, "Start Host Node first", Toast.LENGTH_SHORT).show()
            } else {
                agy.triggerAuthFlow(
                    onUrl = { url ->
                        mainHandler.post {
                            try {
                                val intent = android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(url)).apply {
                                    addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK)
                                }
                                activity.startActivity(intent)
                            } catch (_: Exception) {}
                        }
                    },
                    onDone = { msg -> mainHandler.post { Toast.makeText(activity, msg, Toast.LENGTH_SHORT).show() } }
                )
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        srvCard.addView(row1)

        srvCard.addView(CheckBox(activity).apply {
            text = "Auto-approve tools (unattended self-extension)"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            isChecked = NodeForegroundService.getSkipPermissions(activity)
            setOnCheckedChangeListener { _, checked ->
                NodeForegroundService.setSkipPermissions(activity, checked)
                NodeForegroundService.liveRuntime?.agy?.closeProcess()
            }
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        })
        val permRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        permRow.addView(uiBtn("Battery Exempt") { (activity as? MainActivity)?.requestBatteryExemptNative() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        permRow.addView(uiBtn("All Files Access") { onRequestStorageAccess() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        permRow.addView(uiBtn("Refresh Tunnel") { mainAct?.refreshTunnelNative() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        srvCard.addView(permRow)

        val endpointCopyTv = TextView(activity).apply {
            val ep = NodeForegroundService.currentEndpoint()
            val st = NodeForegroundService.tunnelStatus
            text = when (st) {
                "refreshing" -> "Tunnel: Refreshing endpoint…"
                "starting" -> "Tunnel: Starting…"
                "verifying" -> "Tunnel: Verifying reachability…"
                else -> "Endpoint (tap to copy): $ep"
            }
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            setOnClickListener { copyToClipboard("World Endpoint", NodeForegroundService.currentEndpoint()) }
        }
        srvCard.addView(endpointCopyTv)
        col.addView(srvCard)

        val hostTabTunnelListener: (String?, String) -> Unit = { url, st ->
            mainHandler.post {
                val ep = NodeForegroundService.currentEndpoint()
                endpointCopyTv.text = when (st) {
                    "refreshing" -> "Tunnel: Refreshing endpoint…"
                    "starting" -> "Tunnel: Starting…"
                    "verifying" -> "Tunnel: Verifying reachability…"
                    else -> "Endpoint (tap to copy): $ep"
                }
                val (curEp, curTok, _) = currentShareTuple()
                val maskedTok = if (curTok.length > 8) curTok.take(4) + "••••" + curTok.takeLast(4) else "••••"
                shareMetaTv.text = "Endpoint: $curEp\nToken: $maskedTok"
                if (curEp.startsWith("https://") || !NodeForegroundService.isTunnelStarting()) {
                    updateQrFor(curEp, curTok)
                }
                if (st == "live" && !url.isNullOrBlank() && curEp != currentShortForEndpoint) {
                    fetchShortPair(true)
                }
            }
        }
        NodeForegroundService.addTunnelListener(hostTabTunnelListener)
        col.addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v: View) {}
            override fun onViewDetachedFromWindow(v: View) {
                NodeForegroundService.removeTunnelListener(hostTabTunnelListener)
            }
        })

        // 2a. Shizuku Raw-Access ADB Shell (UID 2000 / UID 0 privileged backend)
        val shzMgr = NodeForegroundService.liveRuntime?.agy?.toolkit?.shizukuShell ?: ShizukuShellManager(activity.applicationContext)
        val shzCard = settingsCard("Shizuku Raw-Access ADB Shell")
        val shzStatusTv = TextView(activity).apply {
            text = "Checking Shizuku binder…"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        shzCard.addView(shzStatusTv)

        fun refreshShizukuCard() {
            bgExec.submit {
                val st = shzMgr.getStatusJson()
                val ready = st.optBoolean("ready", false)
                val alive = st.optBoolean("binderAlive", false)
                val installed = st.optBoolean("installed", false)
                val uid = st.optInt("serverUid", -1)
                val priv = st.optString("privilege", "offline")
                val bound = st.optBoolean("serviceBound", false)
                val se = st.optString("selinuxContext", "")
                val summary = buildString {
                    append("State: ")
                    when {
                        ready -> append("ACTIVE · $priv (UID $uid)")
                        alive -> append("RUNNING · Permission required (UID $uid)")
                        installed -> append("OFFLINE · Start Shizuku Wireless Debugging")
                        else -> append("NOT INSTALLED (moe.shizuku.privileged.api)")
                    }
                    append("\nUserService: ").append(if (bound) "Bound (IRawShellService)" else if (ready) "On-demand" else "Unbound")
                    if (se.isNotBlank()) append(" · SELinux: ").append(se)
                    append("\nAPI: POST /shizuku/exec · /shizuku/session/* · tool: adb_shell · CLI: rish / adb")
                }
                mainHandler.post {
                    shzStatusTv.text = summary
                    shzStatusTv.setTextColor(if (ready) palette.ok else palette.muted)
                }
            }
        }
        refreshShizukuCard()

        val shzBtnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        shzBtnRow.addView(uiBtn("Grant Access", primary = true) {
            bgExec.submit {
                val res = shzMgr.requestPermissionBlocking(20_000L)
                val ok = res.optBoolean("ok", false)
                val msg = if (ok) {
                    "Shizuku raw ADB shell authorized (${res.optString("privilege")} · UID ${res.optInt("serverUid")})"
                } else {
                    res.optString("error").ifBlank { res.optString("message", "Tap Allow in Shizuku") }
                }
                mainHandler.post {
                    Toast.makeText(activity, msg, Toast.LENGTH_LONG).show()
                    refreshShizukuCard()
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.1f).apply { marginEnd = dp(6) } })
        shzBtnRow.addView(uiBtn("Open Shizuku") {
            if (!shzMgr.openManagerApp()) {
                Toast.makeText(activity, "Shizuku app is not installed on this device.", Toast.LENGTH_LONG).show()
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        shzBtnRow.addView(uiBtn("Refresh") { refreshShizukuCard() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.75f) })
        shzCard.addView(shzBtnRow)

        val shzCmdRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        val shzCmdInput = EditText(activity).apply {
            setText("id && getprop ro.build.version.release")
            hint = "Raw ADB shell command (UID 2000 / 0)"
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            typeface = firaTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setSingleLine(true)
            setPadding(dp(9), dp(7), dp(9), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        }
        val shzOutTv = TextView(activity).apply {
            text = ""
            visibility = View.GONE
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setTextIsSelectable(true)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        shzCmdRow.addView(shzCmdInput)
        shzCmdRow.addView(uiBtn("Exec", primary = true) {
            val rawCmd = shzCmdInput.text?.toString()?.trim().orEmpty()
            if (rawCmd.isEmpty()) return@uiBtn
            shzOutTv.visibility = View.VISIBLE
            shzOutTv.text = "Running via Shizuku…"
            bgExec.submit {
                val res = shzMgr.execRaw(JSONObject().put("command", rawCmd).put("timeoutMs", 20_000L))
                val outBody = res.optString("output", "").trimEnd().ifEmpty {
                    res.optString("error", "(exit=${res.optInt("exitCode", -1)}, no output)")
                }
                val header = "[uid=${res.optInt("uid", -1)} exit=${res.optInt("exitCode", -1)} ${res.optLong("durationMs", 0L)}ms]"
                mainHandler.post {
                    shzOutTv.text = "$header\n$outBody"
                    refreshShizukuCard()
                }
            }
        })
        shzCard.addView(shzCmdRow)
        shzCard.addView(shzOutTv)
        col.addView(shzCard)

        // 2b. Autonomous Mind & Continuous Memory Controls (live, source-aware status monitor)
        val mindCard = settingsCard("Autonomous Mind & Continuous Memory")
        val mindInfoTv = TextView(activity).apply {
            text = "Loading live status…"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val mindEnergyBar = android.widget.ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(6)).apply {
                bottomMargin = dp(6)
            }
        }
        var sleepWakeBtnRef: TextView? = null
        var enabledCbRef: CheckBox? = null
        var outreachCbRef: CheckBox? = null
        var suppressMindToggles = false
        val mindFetchBusy = AtomicBoolean(false)

        fun applyMindStatus(st: JSONObject) {
            mindInfoTv.text = formatMindStatus(st)
            if (st.optBoolean("ok", false)) {
                mindEnergyBar.progress = st.optInt("energyPct", (st.optDouble("energy", 1.0) * 100).toInt()).coerceIn(0, 100)
                val sleeping = st.optBoolean("isSleeping", st.optString("phase") == "SLEEPING")
                sleepWakeBtnRef?.text = if (sleeping) "Wake Up" else "Sleep"
                suppressMindToggles = true
                if (st.has("enabled")) enabledCbRef?.isChecked = st.optBoolean("enabled", true)
                if (st.has("outreachEnabled")) outreachCbRef?.isChecked = st.optBoolean("outreachEnabled", true)
                suppressMindToggles = false
            }
        }

        fun refreshMindInfo(userInitiated: Boolean = false) {
            if (!mindFetchBusy.compareAndSet(false, true)) return
            bgExec.submit {
                val st = try { fetchMindStatusBlocking() } catch (e: Exception) {
                    JSONObject().put("ok", false).put("error", e.message ?: "status error")
                }
                mainHandler.post {
                    mindFetchBusy.set(false)
                    applyMindStatus(st)
                    if (userInitiated) {
                        val toastMsg = if (st.optBoolean("ok", false)) {
                            val pct = st.optInt("energyPct", (st.optDouble("energy", 1.0) * 100).toInt()).coerceIn(0, 100)
                            val ph = st.optString("displayPhase", st.optString("phase", "IDLE"))
                            "Status refreshed ($pct% energy · $ph)"
                        } else {
                            "Status refresh failed: ${st.optString("error", "unavailable")}"
                        }
                        Toast.makeText(activity, toastMsg, Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }

        fun runMindAction(action: String, body: JSONObject = JSONObject(), onDone: (JSONObject) -> Unit = {}) {
            bgExec.submit {
                val res = try { mindActionBlocking(action, body) } catch (e: Exception) {
                    JSONObject().put("ok", false).put("error", e.message ?: "action failed")
                }
                mainHandler.post {
                    onDone(res)
                    refreshMindInfo()
                    mainHandler.postDelayed({ refreshMindInfo() }, 1500)
                }
            }
        }

        // Auto-refresh every few seconds while the card is on screen; stops when the page closes
        val mindAutoRefresh = object : Runnable {
            override fun run() {
                if (!mindInfoTv.isAttachedToWindow) return
                refreshMindInfo()
                mainHandler.postDelayed(this, 4000)
            }
        }
        mindInfoTv.addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v: View) {
                mainHandler.removeCallbacks(mindAutoRefresh)
                mainHandler.post(mindAutoRefresh)
            }
            override fun onViewDetachedFromWindow(v: View) {
                mainHandler.removeCallbacks(mindAutoRefresh)
            }
        })

        enabledCbRef = CheckBox(activity).apply {
            text = "Autonomous free-will loop (self-directed thinking, creating & resting)"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            isChecked = true
            setOnCheckedChangeListener { _, checked ->
                if (!suppressMindToggles) runMindAction("toggle", JSONObject().put("enabled", checked))
            }
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(4)
            }
        }
        mindCard.addView(enabledCbRef)
        outreachCbRef = CheckBox(activity).apply {
            text = "Allow unprompted messages to you (whenever & whyever he chooses)"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            isChecked = true
            setOnCheckedChangeListener { _, checked ->
                if (!suppressMindToggles) runMindAction("toggle", JSONObject().put("outreachEnabled", checked))
            }
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        mindCard.addView(outreachCbRef)
        mindCard.addView(mindEnergyBar)
        mindCard.addView(mindInfoTv)
        val mindPrefs = activity.getSharedPreferences("atmosphere_node", android.content.Context.MODE_PRIVATE)
        val initialIntervalMs = mindPrefs.getLong("mind_interval_ms", AutonomousMindLoop.DEFAULT_REMOTE_PACE_MS)
            .coerceIn(AutonomousMindLoop.MIN_INTERVAL_MS, AutonomousMindLoop.MAX_INTERVAL_MS)
        val intervalLabelTv = TextView(activity).apply {
            text = "Autonomy interval: ${AutonomousMindLoop.formatIntervalLabel(initialIntervalMs)}"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(4)
                bottomMargin = dp(2)
            }
        }
        mindCard.addView(intervalLabelTv)
        val intervalSeekBar = android.widget.SeekBar(activity).apply {
            max = 1000
            progress = AutonomousMindLoop.intervalToProgress(initialIntervalMs, 1000)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(4)
            }
            setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
                    val ms = AutonomousMindLoop.progressToIntervalMs(progress, 1000)
                    intervalLabelTv.text = "Autonomy interval: ${AutonomousMindLoop.formatIntervalLabel(ms)}"
                }
                override fun onStartTrackingTouch(seekBar: android.widget.SeekBar?) {}
                override fun onStopTrackingTouch(seekBar: android.widget.SeekBar?) {
                    val ms = AutonomousMindLoop.progressToIntervalMs(seekBar?.progress ?: 0, 1000)
                    mindPrefs.edit().putLong("mind_interval_ms", ms).apply()
                    runMindAction("toggle", JSONObject().put("intervalMs", ms))
                }
            })
        }
        mindCard.addView(intervalSeekBar)
        val milestoneRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        for ((lbl, ms) in AutonomousMindLoop.INTERVAL_MILESTONES_MS) {
            val pill = TextView(activity).apply {
                text = lbl
                typeface = uiTypeface
                gravity = android.view.Gravity.CENTER
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                setPadding(dp(2), dp(4), dp(2), dp(4))
                setOnClickListener {
                    intervalSeekBar.progress = AutonomousMindLoop.intervalToProgress(ms, 1000)
                    intervalLabelTv.text = "Autonomy interval: ${AutonomousMindLoop.formatIntervalLabel(ms)}"
                    mindPrefs.edit().putLong("mind_interval_ms", ms).apply()
                    runMindAction("toggle", JSONObject().put("intervalMs", ms))
                }
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            milestoneRow.addView(pill)
        }
        mindCard.addView(milestoneRow)
        val mindBtnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        }
        mindBtnRow.addView(uiBtn("Free Moment", primary = true) {
            runMindAction("pulse", JSONObject().put("phase", "volitional")) { res ->
                Toast.makeText(activity, if (res.optBoolean("ok")) "Autonomous moment started" else res.optString("error", "Busy"), Toast.LENGTH_SHORT).show()
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.2f).apply { marginEnd = dp(6) } })
        mindBtnRow.addView(uiBtn("Reach Out") {
            runMindAction("pulse", JSONObject().put("phase", "outreach")) { res ->
                Toast.makeText(activity, if (res.optBoolean("ok")) "Prompted an open check-in" else res.optString("error", "Busy"), Toast.LENGTH_SHORT).show()
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        mindCard.addView(mindBtnRow)
        val mindBtnRow2 = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        val sleepBtn = uiBtn("Sleep") {
            val wantsWake = sleepWakeBtnRef?.text?.toString() == "Wake Up"
            if (wantsWake) {
                runMindAction("wake", JSONObject().put("reason", "Woken from Host settings")) { res ->
                    Toast.makeText(activity, if (res.optBoolean("ok", true) && !res.has("error")) "Mind woken up" else res.optString("error", "Couldn't wake"), Toast.LENGTH_SHORT).show()
                }
            } else {
                runMindAction("sleep", JSONObject().put("minutes", AutonomousMindLoop.DEFAULT_SLEEP_MINUTES).put("reason", "Rest time from Host settings")) { res ->
                    Toast.makeText(activity, if (res.optBoolean("ok", true) && !res.has("error")) "Mind tucked in to sleep (~60m)" else res.optString("error", "Couldn't start sleep"), Toast.LENGTH_SHORT).show()
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } }
        sleepWakeBtnRef = sleepBtn
        mindBtnRow2.addView(sleepBtn)
        mindBtnRow2.addView(uiBtn("Refresh Status") {
            mindInfoTv.text = "Refreshing…\n" + mindInfoTv.text
            refreshMindInfo(userInitiated = true)
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        mindCard.addView(mindBtnRow2)
        col.addView(mindCard)
        refreshMindInfo()
        col.addView(buildVoiceVisionCard())

        fun isSharingLocalNode(): Boolean {
            val mode = NodeForegroundService.getTargetMode(activity)
            val remoteEp = NodeForegroundService.getRemoteEndpoint(activity)
            return mode != "remote" || remoteEp.isBlank()
        }
        var lastRenderedEp = initEp
        val hostTunnelListener: (String?, String) -> Unit = { url, st ->
            mainHandler.post {
                val (newEp, newTok, _) = currentShareTuple()
                shareMetaTv.text = "Endpoint: $newEp\nToken: ${if (newTok.length > 8) newTok.take(4) + "••••" + newTok.takeLast(4) else "••••"}"
                endpointCopyTv.text = when (st) {
                    "refreshing" -> "Tunnel: Refreshing endpoint…"
                    "starting" -> "Tunnel: Starting…"
                    "verifying" -> "Tunnel: Verifying reachability…"
                    else -> "Endpoint (tap to copy): ${NodeForegroundService.currentEndpoint()}"
                }
                if (isSharingLocalNode()) {
                    if (st in setOf("starting", "refreshing", "verifying")) {
                        shortCodeTv.text = "……"
                        shortUrlTv.text = when (st) {
                            "refreshing" -> "Refreshing tunnel & generating code…"
                            "verifying" -> "Verifying tunnel endpoint…"
                            else -> "Starting tunnel…"
                        }
                    } else if (st == "live" && (!url.isNullOrBlank() || newEp != lastRenderedEp)) {
                        lastRenderedEp = newEp
                        updateQrFor(newEp, newTok)
                        fetchShortPair(true)
                    }
                }
            }
        }
        scroll.addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v: View) {
                NodeForegroundService.addTunnelListener(hostTunnelListener)
                val (curEp, _, _) = currentShareTuple()
                if (isSharingLocalNode() && NodeForegroundService.tunnelStatus == "live" && curEp != lastRenderedEp) {
                    hostTunnelListener(NodeForegroundService.currentTunnelUrl, "live")
                }
            }
            override fun onViewDetachedFromWindow(v: View) {
                NodeForegroundService.removeTunnelListener(hostTunnelListener)
            }
        })

        val rt = NodeForegroundService.liveRuntime
        val gg = rt?.server?.localGguf

        // 3. Abliteration.ai API (Node-Only, same security model as agy CLI)
        if (gg != null) {
            val ablCard = settingsCard("Abliteration.ai API (Node-Only)")
            val ablHint = if (gg.ablApiKey.length >= 4) "••••${gg.ablApiKey.takeLast(4)}" else ""
            val ablStatusTv = TextView(activity).apply {
                text = if (gg.isAblConfigured()) {
                    "Connected (${gg.ablModels.size} model(s)) · Saved $ablHint"
                } else {
                    "Not configured · API key is stored only on this device"
                }
                typeface = uiTypeface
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
                typeface = uiTypeface
                setTextColor(palette.text)
                setHintTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                background = GradientDrawable().apply {
                    setColor(palette.bg)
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
                typeface = uiTypeface
                setTextColor(palette.text)
                setHintTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                background = GradientDrawable().apply {
                    setColor(palette.bg)
                    setStroke(dp(1), palette.border)
                    cornerRadius = dp(8).toFloat()
                }
                setPadding(dp(10), dp(8), dp(10), dp(8))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            ablCard.addView(ablBaseInput)

            val ablImgBridgeInput = EditText(activity).apply {
                setText(prefs.getString("ag_image_bridge_url", "") ?: "")
                hint = "Image Bridge URL (optional, e.g. http://127.0.0.1:7860/sdapi/v1/txt2img)"
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
                setSingleLine(true)
                typeface = uiTypeface
                setTextColor(palette.text)
                setHintTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                background = GradientDrawable().apply {
                    setColor(palette.bg)
                    setStroke(dp(1), palette.border)
                    cornerRadius = dp(8).toFloat()
                }
                setPadding(dp(10), dp(8), dp(10), dp(8))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            ablCard.addView(ablImgBridgeInput)

            val ablBtnRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            ablBtnRow.addView(uiBtn(if (gg.isAblConfigured()) "Sync / Update" else "Connect", primary = true) {
                val rawKey = ablKeyInput.text?.toString().orEmpty()
                val rawBase = ablBaseInput.text?.toString().orEmpty()
                prefs.edit().putString("ag_image_bridge_url", ablImgBridgeInput.text?.toString()?.trim() ?: "").apply()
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
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                addView(TextView(activity).apply {
                    text = v
                    typeface = uiTypeface
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                    setTypeface(uiTypeface, Typeface.BOLD)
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

        // 4. Adreno GPU Cluster (Multi-Phone RPC)
        if (gg != null) {
            val rpcCard = settingsCard("Adreno GPU Cluster (Multi-Phone RPC)")
            val rpcRunning = gg.isRpcWorkerRunning()
            val rpcAddr = gg.getRpcWorkerAddr()
            rpcCard.addView(TextView(activity).apply {
                text = if (rpcRunning) "Worker listening on $rpcAddr" else "Pool RAM & Adreno GPUs across phones on Wi-Fi."
                typeface = uiTypeface
                setTextColor(if (rpcRunning) palette.ok else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            })
            val rpcTopRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            rpcTopRow.addView(uiBtn(if (rpcRunning) "Stop GPU Worker" else "Start GPU Worker", primary = !rpcRunning, danger = rpcRunning) {
                bgExec.submit {
                    val (_, msg) = if (rpcRunning) { gg.stopRpcWorker(); true to "RPC Worker stopped" } else gg.startRpcWorker()
                    mainHandler.post {
                        Toast.makeText(activity, msg, Toast.LENGTH_SHORT).show()
                        navigateSettingsPage("node")
                    }
                }
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
            rpcTopRow.addView(uiBtn("Copy Address") {
                (activity as? MainActivity)?.copyTextNative(rpcAddr, "Copied RPC address")
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
            rpcCard.addView(rpcTopRow)

            val peersInput = styledInput("Worker peers (e.g. 192.168.1.45:50052)", gg.getRpcPeers())
            rpcCard.addView(peersInput)
            val rpcSaveRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
            rpcSaveRow.addView(uiBtn("Save Cluster Peers", primary = true) {
                gg.setRpcPeers(peersInput.text?.toString().orEmpty())
                Toast.makeText(activity, "Saved RPC cluster peers", Toast.LENGTH_SHORT).show()
                navigateSettingsPage("node")
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
            rpcSaveRow.addView(uiBtn("Clear") {
                gg.setRpcPeers("")
                peersInput.setText("")
                Toast.makeText(activity, "Cleared RPC peers", Toast.LENGTH_SHORT).show()
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
            rpcCard.addView(rpcSaveRow)
            col.addView(rpcCard)
        }

        // 5. System Prompt (Local Persona)
        val ggufAgent = rt?.agy?.toolkit
        if (ggufAgent != null) {
            val spCard = settingsCard("System Prompt (Local Persona)")
            spCard.addView(TextView(activity).apply {
                text = if (ggufAgent.hasCustomSystemPrompt()) "Status: Custom persona active" else "Status: Default (Atmosphere)"
                typeface = uiTypeface
                setTextColor(if (ggufAgent.hasCustomSystemPrompt()) palette.accent else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
            })
            val spInput = styledInput("Custom instructions for local GGUF / ABL models…", ggufAgent.getSystemPrompt(), multiLine = true)
            spCard.addView(spInput)
            val spRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
            spRow.addView(uiBtn("Save Prompt", primary = true) {
                ggufAgent.setSystemPrompt(spInput.text?.toString().orEmpty())
                Toast.makeText(activity, "Saved custom system prompt", Toast.LENGTH_SHORT).show()
                navigateSettingsPage("node")
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
            spRow.addView(uiBtn("Reset Default") {
                ggufAgent.setSystemPrompt("")
                Toast.makeText(activity, "Reset to default prompt", Toast.LENGTH_SHORT).show()
                navigateSettingsPage("node")
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
            spCard.addView(spRow)
            col.addView(spCard)
        }

        // 6. Learning Proposals
        if (ggufAgent != null) {
            val propCard = settingsCard("Learning Proposals")
            val props = ggufAgent.listProposals()
            if (props.length() == 0) {
                propCard.addView(TextView(activity).apply {
                    text = "No learning proposals yet."
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                })
            } else {
                for (i in 0 until props.length()) {
                    val p = props.optJSONObject(i) ?: continue
                    val pId = p.optString("id")
                    val pStatus = p.optString("status", "pending")
                    val pTitle = p.optString("title", pId)
                    val pKind = p.optString("kind", "rule")
                    val itemBox = LinearLayout(activity).apply {
                        orientation = LinearLayout.VERTICAL
                        setPadding(dp(10), dp(8), dp(10), dp(8))
                        background = roundedBg(palette.bg, 9, palette.border, 1)
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            bottomMargin = dp(6)
                        }
                    }
                    itemBox.addView(TextView(activity).apply {
                        text = "[$pKind · $pStatus] $pTitle"
                        typeface = uiTypeface
                        setTextColor(palette.text)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        setTypeface(uiTypeface, Typeface.BOLD)
                    })
                    val rationale = p.optString("rationale")
                    if (rationale.isNotBlank()) {
                        itemBox.addView(TextView(activity).apply {
                            text = rationale
                            typeface = uiTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                        })
                    }
                    if (pStatus == "pending") {
                        val pRow = LinearLayout(activity).apply {
                            orientation = LinearLayout.HORIZONTAL
                            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                topMargin = dp(6)
                            }
                        }
                        pRow.addView(uiBtn("Approve", primary = true) {
                            ggufAgent.decideProposal(pId, "approved")
                            navigateSettingsPage("node")
                        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
                        pRow.addView(uiBtn("Reject", danger = true) {
                            ggufAgent.decideProposal(pId, "rejected")
                            navigateSettingsPage("node")
                        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
                        itemBox.addView(pRow)
                    }
                    propCard.addView(itemBox)
                }
            }
            col.addView(propCard)
        }

        // Battery optimization shortcut
        col.addView(uiBtn("Disable Battery Optimization (Keep Alive)") {
            mainAct?.requestBatteryExemptNative()
        })

        scroll.addView(col)
        return scroll
    }

    private fun buildLocalEngineTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }
        val ggCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
            background = roundedBg(glassFill(palette.surface), 12, glassStroke(), 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        val gg = NodeForegroundService.liveRuntime?.server?.localGguf
        val ggHeader = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        ggHeader.addView(TextView(activity).apply {
            text = "Local GGUF Engine (On-Device)"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        ggHeader.addView(uiBtn("Scan") {
            refreshModelsAsync()
            navigateSettingsPage("gguf")
        }.apply { setPadding(dp(10), dp(4), dp(10), dp(4)) })
        ggHeader.addView(uiBtn("Benchmark") {
            Toast.makeText(activity, "Benchmarking local model (TTFT + tok/s)…", Toast.LENGTH_SHORT).show()
            bgExec.submit {
                val result = gg?.benchmark() ?: "Benchmark: engine not running"
                mainHandler.post {
                    Toast.makeText(activity, result, Toast.LENGTH_LONG).show()
                    navigateSettingsPage("gguf")
                }
            }
        }.apply {
            setPadding(dp(10), dp(4), dp(10), dp(4))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = dp(6) }
        })
        if (gg?.isRunning() == true) {
            ggHeader.addView(uiBtn("Unload", danger = true) {
                bgExec.submit {
                    gg.unload()
                    mainHandler.post {
                        Toast.makeText(activity, "Model unloaded", Toast.LENGTH_SHORT).show()
                        navigateSettingsPage("gguf")
                    }
                }
            }.apply {
                setPadding(dp(10), dp(4), dp(10), dp(4))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = dp(6) }
            })
        }
        ggCard.addView(ggHeader)
        if (gg != null) {
            val discoveredGgufs = gg.discoverModels()
            val hasExtAccess = gg.hasExternalStorageAccess()
            val statusTxt = if (gg.isRunning()) {
                "Loaded: ${gg.loadedModelName} (${gg.loadedBackend})" +
                    if (gg.lastBenchmarkText.isNotBlank()) "\n${gg.lastBenchmarkText}" else ""
            } else if (discoveredGgufs.isEmpty() && !hasExtAccess) {
                // Scoped storage blocks the raw-path scan of Download/Models —
                // saying "place files in Download/" without this is a dead end.
                "No .gguf found, and shared storage is blocked (scoped storage). Grant All Files Access to scan Download/ & Models/ in place, or import a .gguf with the button below."
            } else {
                "Place .gguf files in Download/, Models/, or workspace/models/ · ${discoveredGgufs.size} found"
            }
            ggCard.addView(TextView(activity).apply {
                text = statusTxt
                typeface = uiTypeface
                setTextColor(if (gg.isRunning()) palette.ok else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            })

            // Scoped-storage escape hatches (see LocalGgufManager.hasExternalStorageAccess):
            // 1) All Files Access -> existing Download/Models scan works zero-copy.
            // 2) SAF import -> copies the .gguf into workspace/models/ (always readable).
            val accessRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            if (!hasExtAccess) {
                accessRow.addView(uiBtn("Grant All Files Access", primary = true) {
                    onRequestStorageAccess()
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
                })
            }
            accessRow.addView(uiBtn("Import .gguf…") {
                onPickGgufModels()
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            ggCard.addView(accessRow)

            val engRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            for ((idx, eng) in listOf("atmosphere-engine" to "atmosphere-engine (Custom)", "llama.cpp" to "llama.cpp").withIndex()) {
                engRow.addView(uiBtn(eng.second, primary = gg.engineBackend == eng.first) {
                    gg.engineBackend = eng.first
                    navigateSettingsPage("gguf")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx == 0) marginEnd = dp(6)
                    }
                })
            }
            ggCard.addView(engRow)

            val profRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            for ((idx, p) in listOf("auto", "eco", "balanced", "turbo").withIndex()) {
                profRow.addView(uiBtn(p.replaceFirstChar { it.uppercase() }, primary = gg.perfProfile.equals(p, true)) {
                    gg.perfProfile = p
                    navigateSettingsPage("gguf")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(4)
                    }
                })
            }
            ggCard.addView(profRow)

            ggCard.addView(CheckBox(activity).apply {
                text = "Adreno OpenCL GPU Offload (auto speed gate)"
                typeface = uiTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                isChecked = gg.gpuOffloadEnabled
                setOnCheckedChangeListener { _, checked -> gg.gpuOffloadEnabled = checked }
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
            })

            for (g in discoveredGgufs) {
                val isLoaded = gg.isRunning() && gg.loadedModelPath == g.path
                val mRow = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(10), dp(8), dp(10), dp(8))
                    background = roundedBg(glassFill(palette.surface2, 0.55f), 9, if (isLoaded) palette.ok else glassStroke(), 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(6)
                    }
                }
                val metaCol = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                metaCol.addView(TextView(activity).apply {
                    text = g.name
                    typeface = uiTypeface
                    setTypeface(uiTypeface, Typeface.BOLD)
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                    maxLines = 1
                    ellipsize = TextUtils.TruncateAt.END
                })
                metaCol.addView(TextView(activity).apply {
                    text = gg.formatSize(g.sizeBytes) + if (isLoaded) " · Loaded" else ""
                    typeface = uiTypeface
                    setTextColor(if (isLoaded) palette.ok else palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                mRow.addView(metaCol)
                mRow.addView(uiBtn(if (isLoaded) "Loaded" else "Load", primary = isLoaded) {
                    if (!isLoaded) {
                        Toast.makeText(activity, "Loading ${g.name}…", Toast.LENGTH_SHORT).show()
                        bgExec.submit {
                            val tel = hardware.getTelemetry()
                            val (ok, errMsg) = gg.ensureModelLoaded(g.path, tempC = tel.optDouble("tempC", 34.0), batteryPct = tel.optInt("batteryPct", 80), charging = tel.optBoolean("charging", false))
                            mainHandler.post {
                                Toast.makeText(activity, if (ok) "Loaded ${g.name}" else errMsg, Toast.LENGTH_SHORT).show()
                                navigateSettingsPage("gguf")
                            }
                        }
                    }
                }.apply { setPadding(dp(10), dp(5), dp(10), dp(5)) })
                ggCard.addView(mRow)
            }
        } else {
            ggCard.addView(TextView(activity).apply {
                text = "Start Host Node to discover and load local .gguf models."
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            })
        }
        col.addView(ggCard)
        scroll.addView(col)
        return scroll
    }

    private fun formatMindStatus(st: JSONObject): String = MindStatusFormatter.format(st)

    private fun isRemoteMindTarget(): Boolean =
        NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()

    /** Calls the paired remote node's `/mind/...` API; returns parsed JSON (also for 4xx bodies) or null if unreachable. */
    private fun mindRemoteCall(method: String, path: String, body: JSONObject?): JSONObject? {
        return try {
            val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
            val tok = NodeForegroundService.getRemoteToken(activity)
            val conn = (java.net.URL("$base$path").openConnection() as java.net.HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = 6_000
                readTimeout = 8_000
                useCaches = false
                setRequestProperty("Cache-Control", "no-cache")
                if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                if (method == "POST") {
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                }
            }
            if (method == "POST") {
                conn.outputStream.use { it.write((body ?: JSONObject()).toString().toByteArray(Charsets.UTF_8)) }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            conn.disconnect()
            if (text.isBlank()) {
                JSONObject().put("ok", false).put("error", "HTTP $code from paired node")
            } else {
                JSONObject(text).also { if (code !in 200..299 && !it.has("ok")) it.put("ok", false) }
            }
        } catch (_: Exception) {
            null
        }
    }

    /** Fresh mind status from wherever his mind actually lives (remote node, local host, or saved snapshot). */
    private fun fetchMindStatusBlocking(): JSONObject {
        if (isRemoteMindTarget()) {
            val remote = mindRemoteCall("GET", "/mind/status", null)
            return (remote ?: JSONObject().put("ok", false).put("error", "Couldn't reach the paired node")).put("source", "remote")
        }
        val live = NodeForegroundService.liveRuntime?.server?.mindLoop
        if (live != null) return live.getStatusJson().put("source", "local")
        return try {
            val store = AgentMemoryStore(File(activity.filesDir, "workspace"))
            val st = store.loadMindState()
            val now = System.currentTimeMillis()
            val sleeping = st.isSleeping(now)
            val liveEnergy = if (sleeping && st.sleepStartedAtMs > 0L) {
                val sleptMs = (now - st.sleepStartedAtMs).coerceAtLeast(0L)
                val plannedMs = if (st.sleepUntilMs > st.sleepStartedAtMs) {
                    (st.sleepUntilMs - st.sleepStartedAtMs).coerceAtLeast(60_000L)
                } else {
                    AutonomousMindLoop.DEFAULT_SLEEP_MINUTES * 60_000L
                }
                AgentMemoryStore.MindState.sleepRecharge(st.sleepStartEnergy, st.energy, sleptMs, plannedMs)
            } else {
                st.energy
            }
            st.toJson().apply {
                put("ok", true)
                put("source", "offline")
                put("running", false)
                put("statusAtMs", now)
                put("isSleeping", sleeping)
                put("displayPhase", if (sleeping) "SLEEPING" else "OFFLINE")
                put("energy", Math.round(liveEnergy * 100.0) / 100.0)
                put("energyPct", Math.round(liveEnergy * 100.0).toInt().coerceIn(0, 100))
                put("sleepRemainingMin", if (sleeping && st.sleepUntilMs > now) ((st.sleepUntilMs - now + 59_999L) / 60_000L).toInt() else 0)
                put("intentions", store.loadIntentions(1600))
            }
        } catch (e: Exception) {
            JSONObject().put("ok", false).put("source", "offline").put("error", e.message ?: "couldn't read saved state")
        }
    }

    /** Runs a mind control action (toggle/sleep/wake/pulse) against wherever the mind lives. */
    private fun mindActionBlocking(action: String, body: JSONObject): JSONObject {
        if (isRemoteMindTarget()) {
            val path = when (action) {
                "toggle" -> "/mind/toggle"
                "sleep" -> "/mind/sleep"
                "wake" -> "/mind/wake"
                "pulse" -> "/mind/pulse"
                else -> "/mind/status"
            }
            return mindRemoteCall(if (path == "/mind/status") "GET" else "POST", path, body)
                ?: JSONObject().put("ok", false).put("error", "Couldn't reach the paired node")
        }
        val m = NodeForegroundService.liveRuntime?.server?.mindLoop
            ?: return JSONObject().put("ok", false).put("error", "Start Host Node first")
        return when (action) {
            "toggle" -> {
                var r = m.getStatusJson()
                if (body.has("enabled")) r = m.setEnabled(body.optBoolean("enabled", true))
                if (body.has("outreachEnabled")) r = m.setOutreachEnabled(body.optBoolean("outreachEnabled", true))
                r
            }
            "sleep" -> m.sleepNow(
                body.optInt("minutes", AutonomousMindLoop.DEFAULT_SLEEP_MINUTES),
                body.optString("reason", "Rest time from Host settings").ifBlank { "Rest time from Host settings" }
            )
            "wake" -> m.wakeNow(body.optString("reason", "Woken from Host settings").ifBlank { "Woken from Host settings" })
            "pulse" -> m.triggerPulseNow(body.optString("phase", "volitional"))
            else -> m.getStatusJson()
        }
    }

    /** Settings card for the agent's senses: speaking voice, voice training, listening and vision endpoints. */
    private fun buildVoiceVisionCard(): LinearLayout {
        val card = settingsCard("Voice, Hearing & Vision")
        val voice = VoiceEngine.shared(activity)
        val prefs = activity.getSharedPreferences(VoiceEngine.PREFS, Context.MODE_PRIVATE)
        fun note(t: String) = TextView(activity).apply {
            text = t
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            setPadding(0, dp(2), 0, dp(6))
        }
        fun fullWidth(v: View, bottom: Int = 6): View = v.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { bottomMargin = dp(bottom) }
        }

        val profileTv = TextView(activity).apply {
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(7), dp(8), dp(7))
            background = roundedBg(palette.bg, 8, palette.border, 1)
        }
        val onnxSpeakerBtn = uiBtn("Speaker #0") {}
        fun refreshProfile() {
            val p = voice.loadProfile()
            val samples = voice.sampleFiles().size
            val onnxSummary = voice.onnxStatusSummary()
            profileTv.text = onnxSummary + "\n" + p.describe() + if (samples > 0) "\nStored clips: $samples" else "\nNo training clips yet."
            val activeOnnx = voice.activeOnnxModelFile()
            val numSpk = if (activeOnnx != null) PiperVoiceConfig.loadForModel(activeOnnx).first.numSpeakers else 1
            onnxSpeakerBtn.visibility = if (numSpk > 1) View.VISIBLE else View.GONE
            onnxSpeakerBtn.text = "Speaker #${voice.onnxSpeakerId} / $numSpk"
        }
        refreshProfile()
        card.addView(fullWidth(profileTv, 8))

        card.addView(note("Local offline .onnx voice (Piper VITS): import a .onnx model + its matching .onnx.json config (or drop them in workspace/models/voice/) to speak 100% offline with true character vocals."))
        val rowOnnx = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        rowOnnx.addView(uiBtn("Import .onnx + .json", primary = true) {
            onPickOnnxVoice { importedOnnx ->
                if (importedOnnx != null) {
                    voice.onnxModelPath = importedOnnx.absolutePath
                    voice.onnxSpeakerId = 0
                    refreshProfile()
                    voice.speak("Testing, testing. Now's your chance to hear my offline voice!")
                } else {
                    refreshProfile()
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        rowOnnx.addView(uiBtn("Select .onnx Voice") {
            bgExec.submit {
                val found = voice.onnx.discoverModels()
                mainHandler.post {
                    val activePath = voice.onnxModelPath
                    val labels = mutableListOf<String>()
                    labels.add((if (activePath.isBlank()) "✓ " else "") + "None (Use Android TTS)")
                    for (m in found) {
                        val mark = if (m.onnxFile.absolutePath == activePath) "✓ " else ""
                        val cfgTag = if (m.configFile != null) "json" else "no json"
                        labels.add("$mark${m.displayName}  (${fbFormatSize(m.sizeBytes)}, ${m.config.sampleRate}Hz, $cfgTag)")
                    }
                    AlertDialog.Builder(activity)
                        .setTitle(if (found.isEmpty()) "No .onnx voices found yet" else "Offline .onnx Voice")
                        .setItems(labels.toTypedArray()) { _, which ->
                            if (which == 0) {
                                voice.onnxModelPath = ""
                                voice.onnxSpeakerId = 0
                                refreshProfile()
                                Toast.makeText(activity, "Switched to Android TTS", Toast.LENGTH_SHORT).show()
                            } else {
                                val chosen = found[which - 1]
                                voice.onnxModelPath = chosen.onnxFile.absolutePath
                                voice.onnxSpeakerId = 0
                                refreshProfile()
                                Toast.makeText(activity, "Active .onnx voice: ${chosen.displayName}", Toast.LENGTH_SHORT).show()
                                voice.speak("Testing, testing. How do I sound now?")
                            }
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        card.addView(fullWidth(rowOnnx, 6))

        onnxSpeakerBtn.setOnClickListener {
            val f = voice.activeOnnxModelFile() ?: return@setOnClickListener
            val (cfg, _) = PiperVoiceConfig.loadForModel(f)
            val count = cfg.numSpeakers.coerceAtLeast(1)
            val byId = cfg.speakerIdMap.entries.associate { it.value to it.key }
            val items = (0 until count).map { id ->
                val nm = byId[id]
                val mark = if (id == voice.onnxSpeakerId) "✓ " else ""
                if (!nm.isNullOrBlank()) "$mark#$id — $nm" else "$mark Speaker #$id"
            }.toTypedArray()
            AlertDialog.Builder(activity)
                .setTitle("ONNX Speaker ID")
                .setItems(items) { _, which ->
                    voice.onnxSpeakerId = which
                    refreshProfile()
                    voice.speak("Testing speaker number $which.")
                }
                .setNegativeButton("Cancel", null)
                .show()
        }
        card.addView(fullWidth(onnxSpeakerBtn, 6))

        card.addView(CheckBox(activity).apply {
            text = "1997 Radio / Salesman FX on .onnx voice"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            isChecked = voice.onnxRadioFx
            setOnCheckedChangeListener { _, on ->
                voice.onnxRadioFx = on
                refreshProfile()
            }
        })

        card.addView(CheckBox(activity).apply {
            text = "Speak replies aloud automatically"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            isChecked = voice.autoSpeak
            setOnCheckedChangeListener { _, on -> voice.autoSpeak = on; if (!on) voice.stop() }
        })

        // Pitch and tempo sliders (0.5x – 2.0x), persisted into the voice profile.
        fun slider(label: String, initial: Float, onSet: (Float) -> Unit): View {
            val wrap = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
            val lbl = note("$label: ${"%.2f".format(initial)}x")
            val bar = android.widget.SeekBar(activity).apply {
                max = 150
                progress = ((initial - 0.5f) * 100).toInt().coerceIn(0, 150)
                setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) {
                        lbl.text = "$label: ${"%.2f".format(0.5f + p / 100f)}x"
                    }
                    override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
                    override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {
                        onSet(0.5f + (sb?.progress ?: 50) / 100f)
                        refreshProfile()
                    }
                })
            }
            wrap.addView(lbl)
            wrap.addView(bar)
            return fullWidth(wrap, 2)
        }
        val prof = voice.loadProfile()
        card.addView(slider("Pitch", prof.ttsPitch) { voice.setTuning(pitch = it) })
        card.addView(slider("Tempo", prof.ttsRate) { voice.setTuning(rate = it) })

        val row1 = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        row1.addView(uiBtn("Test Voice", primary = true) {
            voice.speak("Testing, testing. This is my voice now. How do I sound?")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        row1.addView(uiBtn("Choose Voice") {
            bgExec.submit {
                val voices = voice.listVoices()
                mainHandler.post {
                    if (voices.isEmpty()) {
                        Toast.makeText(activity, "No TTS voices found — install a speech engine (e.g. Google TTS)", Toast.LENGTH_LONG).show()
                        return@post
                    }
                    val labels = voices.map { "${it.name}  (${it.locale}${if (it.offline) ", offline" else ""})" }.toTypedArray()
                    AlertDialog.Builder(activity)
                        .setTitle("Speaking voice")
                        .setItems(labels) { _, which ->
                            voice.setTuning(voiceName = voices[which].name)
                            refreshProfile()
                            voice.speak("This one?")
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        card.addView(fullWidth(row1, 8))

        card.addView(note("Voice training: tap Import Audio to pick vocal clips of any size directly from your phone (up to 250 MB each), or pick existing workspace/uploads clips. Atmosphere Workspace is also accessible in Android's Files app. On-device speech approximates pitch & tempo; set Voice-clone URL below for true neural timbre matching."))
        val rowImport = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        rowImport.addView(uiBtn("Import Audio & Train", primary = true) {
            onPickVoiceClips { importedFiles ->
                if (importedFiles.isEmpty()) return@onPickVoiceClips
                profileTv.text = "Analyzing ${importedFiles.size} imported clip(s)…"
                bgExec.submit {
                    val (ok, msg) = voice.trainVoice(importedFiles)
                    mainHandler.post {
                        refreshProfile()
                        Toast.makeText(activity, if (ok) "Voice trained from ${importedFiles.size} clip(s)" else msg.take(140), Toast.LENGTH_LONG).show()
                        if (ok) voice.speak("Okay. I've been listening. How about now?")
                    }
                }
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT) })
        card.addView(fullWidth(rowImport, 6))

        val row2 = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        row2.addView(uiBtn("Train From Workspace") {
            val ws = voice.workspaceDir
            val pool = (File(ws, "uploads").listFiles().orEmpty().toList() + voice.sampleFiles())
                .filter { it.isFile && VoiceEngine.isAudioFile(it.name) }
                .distinctBy { it.name }
                .sortedByDescending { it.lastModified() }
            if (pool.isEmpty()) {
                Toast.makeText(activity, "No audio clips in workspace yet — tap Import Audio & Train above", Toast.LENGTH_LONG).show()
                return@uiBtn
            }
            val checked = BooleanArray(pool.size) { true }
            AlertDialog.Builder(activity)
                .setTitle("Train voice on…")
                .setMultiChoiceItems(pool.map { it.name }.toTypedArray(), checked) { _, i, on -> checked[i] = on }
                .setPositiveButton("Train") { _, _ ->
                    val chosen = pool.filterIndexed { i, _ -> checked[i] }
                    if (chosen.isEmpty()) return@setPositiveButton
                    profileTv.text = "Analyzing ${chosen.size} clip(s)…"
                    bgExec.submit {
                        val (ok, msg) = voice.trainVoice(chosen)
                        mainHandler.post {
                            refreshProfile()
                            Toast.makeText(activity, if (ok) "Voice trained" else msg.take(140), Toast.LENGTH_LONG).show()
                            if (ok) voice.speak("Okay. I've been listening. How about now?")
                        }
                    }
                }
                .setNegativeButton("Cancel", null)
                .show()
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        row2.addView(uiBtn("Reset Training", danger = true) {
            voice.clearVoiceTraining()
            refreshProfile()
            Toast.makeText(activity, "Voice training cleared", Toast.LENGTH_SHORT).show()
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        card.addView(fullWidth(row2, 10))

        val cloneIn = styledInput("Voice-clone URL (optional, e.g. http://192.168.1.20:8020/v1/audio/speech)",
            prefs.getString(VoiceEngine.PREF_CLONE_URL, "") ?: "", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val cloneVoiceIn = styledInput("Clone server voice/speaker id (optional)", prefs.getString(VoiceEngine.PREF_CLONE_VOICE, "") ?: "")
        val sttIn = styledInput("Speech-to-text URL (optional Whisper/OpenAI /audio/transcriptions)",
            prefs.getString(VoiceEngine.PREF_STT_URL, "") ?: "", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val visionUrlIn = styledInput("Vision model URL (optional OpenAI-compatible base, e.g. http://host:11434/v1)",
            prefs.getString("ag_vision_url", "") ?: "", InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val visionModelIn = styledInput("Vision model name (optional, e.g. llava, qwen2-vl, gpt-4o-mini)", prefs.getString("ag_vision_model", "") ?: "")
        listOf(cloneIn, cloneVoiceIn, sttIn, visionUrlIn, visionModelIn).forEach { card.addView(fullWidth(it, 6)) }
        card.addView(note("Photos are always analyzed on-device (objects, faces, text, colors, lighting). A vision model adds a natural-language scene description on top."))
        card.addView(fullWidth(uiBtn("Save Voice & Vision Settings", primary = true) {
            prefs.edit()
                .putString(VoiceEngine.PREF_CLONE_URL, cloneIn.text?.toString()?.trim().orEmpty())
                .putString(VoiceEngine.PREF_CLONE_VOICE, cloneVoiceIn.text?.toString()?.trim().orEmpty())
                .putString(VoiceEngine.PREF_STT_URL, sttIn.text?.toString()?.trim().orEmpty())
                .putString("ag_vision_url", visionUrlIn.text?.toString()?.trim().orEmpty())
                .putString("ag_vision_model", visionModelIn.text?.toString()?.trim().orEmpty())
                .apply()
            Toast.makeText(activity, "Saved", Toast.LENGTH_SHORT).show()
        }, 0))
        return card
    }

    private fun styledInput(
        hint: String,
        initialText: String = "",
        inputType: Int = InputType.TYPE_CLASS_TEXT,
        multiLine: Boolean = false
    ): EditText {
        return EditText(activity).apply {
            this.hint = hint
            if (initialText.isNotEmpty()) setText(initialText)
            this.inputType = if (multiLine) {
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            } else {
                inputType
            }
            setSingleLine(!multiLine)
            if (multiLine) {
                minLines = 4
                maxLines = 8
                gravity = Gravity.TOP or Gravity.START
            }
            typeface = uiTypeface
            setTextColor(palette.text)
            setHintTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            background = roundedBg(palette.bg, 8, palette.border, 1)
            setPadding(dp(10), dp(8), dp(10), dp(8))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
    }

    private fun buildProfileTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }
        val rt = NodeForegroundService.liveRuntime
        val store = rt?.server?.accountStore
        val convStore = rt?.server?.convStore
        val acc = store?.getSessionAccount(activeSessionToken)
        val me = currentSenderInfo()

        // 1. Account & Cross-Session Sync
        val accCard = settingsCard("Account")
        if (acc == null) {
            val modeRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(10)
                }
            }
            modeRow.addView(uiBtn("Sign In", primary = !accountCreateMode) {
                if (accountCreateMode) {
                    accountCreateMode = false
                    navigateSettingsPage("profile")
                }
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
            modeRow.addView(uiBtn("Create Account", primary = accountCreateMode) {
                if (!accountCreateMode) {
                    accountCreateMode = true
                    navigateSettingsPage("profile")
                }
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
            accCard.addView(modeRow)

            val emailOrUserInp = styledInput(
                if (accountCreateMode) "Email (e.g. you@example.com)" else "Email or Username",
                "",
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS
            )
            val passInp = styledInput(
                "Password (at least 4 chars)",
                "",
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            )
            val staticUserInp = if (accountCreateMode) {
                styledInput("Username (static — cannot be changed later)")
            } else null

            val statusTv = TextView(activity).apply {
                text = if (accountCreateMode) {
                    "Choose a permanent username for your account. Your username remains static after creation."
                } else {
                    "Currently chatting as placeholder ${me.name}. Sign in or create an account to set a permanent username."
                }
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }

            accCard.addView(emailOrUserInp)
            accCard.addView(passInp)
            if (staticUserInp != null) {
                accCard.addView(staticUserInp)
            }
            accCard.addView(statusTv)

            if (!accountCreateMode) {
                accCard.addView(uiBtn("Sign In", primary = true) {
                    val ident = emailOrUserInp.text?.toString().orEmpty().trim()
                    val p = passInp.text?.toString().orEmpty()
                    val res = store?.login(ident, p)
                    if (res != null && res.first in 200..299) {
                        activeSessionToken = res.second.optString("sessionToken")
                        res.second.optJSONObject("account")?.let { a ->
                            val c = a.optString("color").trim()
                            val av = a.optString("avatar").trim()
                            if (c.isNotBlank()) profileAccentColor = c
                            if (av.isNotBlank()) profileAvatarDataUrl = av
                            syncProfileToNode(profileAccentColor, profileAvatarDataUrl, overwriteAvatar = av.isNotBlank())
                        }
                        Toast.makeText(activity, "Signed in!", Toast.LENGTH_SHORT).show()
                        navigateSettingsPage("profile")
                    } else {
                        statusTv.text = res?.second?.optString("error") ?: "Node not ready"
                        statusTv.setTextColor(palette.danger)
                    }
                })
            } else {
                accCard.addView(uiBtn("Create Account", primary = true) {
                    val emailVal = emailOrUserInp.text?.toString().orEmpty().trim()
                    val p = passInp.text?.toString().orEmpty()
                    val uname = staticUserInp?.text?.toString().orEmpty().trim()
                    if (emailVal.isBlank() || !emailVal.contains("@")) {
                        statusTv.text = "Please enter a valid email address."
                        statusTv.setTextColor(palette.danger)
                        return@uiBtn
                    }
                    if (uname.length < 2) {
                        statusTv.text = "Username must be at least 2 characters."
                        statusTv.setTextColor(palette.danger)
                        return@uiBtn
                    }
                    val res = store?.register(
                        rawUsername = uname,
                        password = p,
                        email = emailVal,
                        preferredColor = profileAccentColor,
                        preferredAvatar = profileAvatarDataUrl,
                        preferredClientId = localClientId,
                        preferredTag = localClientTag
                    )
                    if (res != null && res.first in 200..299) {
                        activeSessionToken = res.second.optString("sessionToken")
                        accountCreateMode = false
                        syncProfileToNode(profileAccentColor, profileAvatarDataUrl, overwriteAvatar = true)
                        Toast.makeText(activity, "Account created as $uname#$localClientTag!", Toast.LENGTH_SHORT).show()
                        navigateSettingsPage("profile")
                    } else {
                        statusTv.text = res?.second?.optString("error") ?: "Node not ready"
                        statusTv.setTextColor(palette.danger)
                    }
                })
            }
        } else {
            val role = acc.optString("role", "member")
            val uName = acc.optString("username", "Client")
            val tag = acc.optString("tag", "0000")
            val emailStr = acc.optString("email", "")
            val accColor = acc.optString("color").ifBlank { profileAccentColor }
            val accAvatar = acc.optString("avatar").ifBlank { profileAvatarDataUrl }

            val headRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(10)
                }
            }
            val headAvatar = AvatarRingView(42).apply {
                setAvatar("$uName#$tag", accColor, accAvatar)
                layoutParams = LinearLayout.LayoutParams(dp(42), dp(42)).apply { marginEnd = dp(10) }
            }
            val metaCol = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            metaCol.addView(TextView(activity).apply {
                text = "$uName#$tag"
                typeface = Typeface.create(uiTypeface, Typeface.BOLD)
                setTextColor(parseHexOrNull(accColor) ?: palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            })
            metaCol.addView(TextView(activity).apply {
                text = buildString {
                    if (emailStr.isNotBlank()) append(emailStr).append(" · ")
                    append(role.uppercase(Locale.US))
                }
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            })
            headRow.addView(headAvatar)
            headRow.addView(metaCol)
            accCard.addView(headRow)

            accCard.addView(uiBtn("Sign Out", danger = true) {
                store.logout(activeSessionToken)
                activeSessionToken = ""
                navigateSettingsPage("profile")
            })
        }
        col.addView(accCard)

        // 2. Profile Settings (Static Username, Profile Picture & Profile Accent Color)
        val idCard = settingsCard("Profile Settings")
        val curDisplayName = me.name
        var selectedColor = acc?.optString("color")?.ifBlank { null } ?: profileAccentColor
        var selectedAvatar = acc?.optString("avatar")?.ifBlank { null } ?: profileAvatarDataUrl

        // Static username readout (cannot be edited once set)
        val staticRow = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        staticRow.addView(TextView(activity).apply {
            text = "Username (static)"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
        })
        staticRow.addView(TextView(activity).apply {
            text = curDisplayName
            typeface = Typeface.create(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        })
        staticRow.addView(TextView(activity).apply {
            text = if (acc != null) {
                "Your username is permanent and remains static across all group chats."
            } else {
                "Placeholder tag until you create an account above."
            }
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setPadding(0, dp(2), 0, 0)
        })
        idCard.addView(staticRow)

        // Profile Picture preview with subtle accent ring + Choose/Remove actions
        val picRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        val previewAvatar = AvatarRingView(64).apply {
            setAvatar(curDisplayName, selectedColor, selectedAvatar)
            layoutParams = LinearLayout.LayoutParams(dp(64), dp(64)).apply { marginEnd = dp(14) }
        }
        val picControls = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        picControls.addView(TextView(activity).apply {
            text = "Profile Picture"
            typeface = Typeface.create(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(6)
            }
        })
        val picBtns = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        picBtns.addView(uiBtn("Choose Photo") {
            onPickAvatar()
        }.apply { layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginEnd = dp(6) } })
        if (selectedAvatar.isNotBlank()) {
            picBtns.addView(uiBtn("Remove", danger = true) {
                selectedAvatar = ""
                profileAvatarDataUrl = ""
                syncProfileToNode(selectedColor, "", overwriteAvatar = true)
                previewAvatar.setAvatar(curDisplayName, selectedColor, "")
                chatAdapter.notifyDataSetChanged()
                navigateSettingsPage("profile")
            })
        }
        picControls.addView(picBtns)
        picRow.addView(previewAvatar)
        picRow.addView(picControls)
        idCard.addView(picRow)

        // Profile Accent Color picker
        idCard.addView(TextView(activity).apply {
            text = "Profile Accent Color (avatar ring & typing indicator)"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        })

        val swatches = listOf(
            "#8AB4F8", "#C58AF9", "#81C995", "#FDD663", "#F28B82",
            "#4DD0E1", "#FF8A65", "#F472B6", "#34D399", "#A78BFA"
        )
        val hexInp = styledInput("#RRGGBB", selectedColor)
        val swScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val swRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        val swViews = mutableListOf<View>()
        fun renderSwatches() {
            swViews.forEachIndexed { i, v ->
                val hex = swatches[i]
                val colInt = parseHexOrNull(hex) ?: palette.accent
                val stroke = if (selectedColor.equals(hex, true)) palette.text else Color.TRANSPARENT
                v.background = roundedBg(colInt, 999, stroke, if (stroke == Color.TRANSPARENT) 0 else 2)
            }
            previewAvatar.setAvatar(curDisplayName, selectedColor, selectedAvatar)
        }
        for (hex in swatches) {
            val dot = View(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(28), dp(28)).apply { marginEnd = dp(8) }
                setOnClickListener {
                    selectedColor = hex
                    hexInp.setText(hex)
                    renderSwatches()
                }
            }
            swViews.add(dot)
            swRow.addView(dot)
        }
        renderSwatches()
        swScroll.addView(swRow)
        idCard.addView(swScroll)
        idCard.addView(hexInp)

        idCard.addView(uiBtn("Save Profile", primary = true) {
            val typedHex = hexInp.text?.toString()?.trim().orEmpty()
            val finalColor = if (Regex("^#[0-9a-fA-F]{6}$").matches(typedHex)) typedHex else selectedColor
            selectedColor = finalColor
            profileAccentColor = finalColor
            syncProfileToNode(finalColor, selectedAvatar, overwriteAvatar = true)
            val myId = currentSenderInfo().id
            for (m in messages) {
                if (m.role == "user" && (m.senderId == myId || m.senderId.isBlank())) {
                    m.senderColor = finalColor
                    m.senderAvatar = selectedAvatar
                }
            }
            chatAdapter.notifyDataSetChanged()
            Toast.makeText(activity, "Profile saved", Toast.LENGTH_SHORT).show()
            navigateSettingsPage("profile")
        })
        col.addView(idCard)

        // 3. AI Summon Behavior (Group chat itself is always baked in)
        val grpCard = settingsCard("Group Chat AI Behavior")
        grpCard.addView(CheckBox(activity).apply {
            text = "Only summon Atmosphere AI when @agy or @ai is mentioned"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            isChecked = groupMentionOnly
            setOnCheckedChangeListener { _, checked -> groupMentionOnly = checked }
        })
        col.addView(grpCard)

        // 3.5. Discord DM Sync
        val discordCard = settingsCard("Discord DM Sync")
        val savedDiscordToken = prefs.getString("discord_token", "") ?: ""
        val discordTokInp = styledInput(
            "Discord Token (Bot or User token)",
            savedDiscordToken,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        )
        val discordStatusTv = TextView(activity).apply {
            text = if (savedDiscordToken.isNotBlank()) {
                "Connected (${discordDms.size} DMs cached). Open Conversations drawer to view & reply."
            } else {
                "Connect a Discord token to view and reply to Discord Direct Messages in your Conversations menu."
            }
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val discordBtnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        discordBtnRow.addView(uiBtn("Save & Sync DMs", primary = true) {
            val tok = discordTokInp.text?.toString()?.trim().orEmpty()
            if (tok.isEmpty()) {
                Toast.makeText(activity, "Enter a Discord token first.", Toast.LENGTH_SHORT).show()
                return@uiBtn
            }
            prefs.edit().putString("discord_token", tok).apply()
            discordStatusTv.text = "Syncing Discord DMs…"
            syncDiscordDmsAsync(force = true) { ok, msg ->
                discordStatusTv.text = msg
                if (ok) refreshConversationsDrawer()
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        discordBtnRow.addView(uiBtn("Disconnect", danger = true) {
            prefs.edit().remove("discord_token").apply()
            discordTokInp.setText("")
            discordDms.clear()
            if (activeDiscordChannelId != null) {
                activeDiscordChannelId = null
                activeDiscordChannelName = null
            }
            discordStatusTv.text = "Disconnected."
            refreshConversationsDrawer()
        })
        discordCard.addView(discordTokInp)
        discordCard.addView(discordStatusTv)
        discordCard.addView(discordBtnRow)
        col.addView(discordCard)

        // 4. Connected Users on Node (live Slideout Client#XXXX peers + node accounts)
        val usersCard = settingsCard("Connected Users on Node")
        val liveUsers = convStore?.listUsers() ?: JSONArray()
        val accounts = store?.listAccounts() ?: JSONArray()
        val accountsById = mutableMapOf<String, JSONObject>()
        for (i in 0 until accounts.length()) {
            accounts.optJSONObject(i)?.let { accountsById[it.optString("id")] = it }
        }
        val mergedIds = LinkedHashSet<String>()
        val mergedRows = mutableListOf<JSONObject>()
        for (i in 0 until liveUsers.length()) {
            val u = liveUsers.optJSONObject(i) ?: continue
            val uid = u.optString("id")
            if (uid.isNotBlank() && mergedIds.add(uid)) {
                mergedRows.add(u)
            }
        }
        for (i in 0 until accounts.length()) {
            val a = accounts.optJSONObject(i) ?: continue
            val uid = a.optString("id")
            if (uid.isNotBlank() && mergedIds.add(uid)) {
                mergedRows.add(
                    JSONObject()
                        .put("id", uid)
                        .put("name", a.optString("displayName").ifBlank { "${a.optString("username")}#${a.optString("tag")}" })
                        .put("color", a.optString("color"))
                        .put("avatar", a.optString("avatar"))
                        .put("online", uid == me.id)
                )
            }
        }

        if (mergedRows.isEmpty()) {
            usersCard.addView(TextView(activity).apply {
                text = "No connected users yet. Slideout clients and accounts appear here automatically."
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            })
        } else {
            val canManageRoles = store?.hasPermission(activeSessionToken, "manage_roles") == true
            for (u in mergedRows) {
                val uId = u.optString("id")
                val uName = u.optString("name").ifBlank { "Client" }
                val uColor = u.optString("color").ifBlank { "#8AB4F8" }
                val uAvatar = u.optString("avatar")
                val isOnline = u.optBoolean("online", false) || uId == me.id
                val accEntry = accountsById[uId]
                val roleLabel = accEntry?.optString("role", "")?.takeIf { it.isNotBlank() }

                val row = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(8), dp(6), dp(8), dp(6))
                    background = roundedBg(palette.bg, 8, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(5)
                    }
                }
                row.addView(AvatarRingView(28).apply {
                    setAvatar(uName, uColor, uAvatar)
                    layoutParams = LinearLayout.LayoutParams(dp(28), dp(28)).apply { marginEnd = dp(8) }
                })
                val labelCol = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                }
                labelCol.addView(TextView(activity).apply {
                    text = uName + (if (uId == me.id) " (You)" else "")
                    typeface = Typeface.create(uiTypeface, Typeface.BOLD)
                    setTextColor(parseHexOrNull(uColor) ?: palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                })
                labelCol.addView(TextView(activity).apply {
                    val statusTxt = if (isOnline) "● Online" else "○ Offline"
                    text = if (roleLabel != null) "$statusTxt · ${roleLabel.uppercase(Locale.US)}" else statusTxt
                    typeface = uiTypeface
                    setTextColor(if (isOnline) palette.ok else palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                })
                row.addView(labelCol)
                if (canManageRoles && accEntry != null && roleLabel != "owner") {
                    val nextRole = if (roleLabel == "developer") "member" else "developer"
                    row.addView(uiBtn("Make $nextRole") {
                        store?.setAccountRole(activeSessionToken, uId, nextRole)
                        navigateSettingsPage("profile")
                    })
                }
                usersCard.addView(row)
            }
        }
        col.addView(usersCard)

        scroll.addView(col)
        return scroll
    }

    private fun buildRemoteClientTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }
        val mainAct = activity as? MainActivity
        val targetMode = NodeForegroundService.getTargetMode(activity)
        val remoteEp = NodeForegroundService.getRemoteEndpoint(activity)
        val isRemoteActive = targetMode == "remote" && remoteEp.isNotBlank()

        // 1. Active Chat Target
        val tgtCard = settingsCard("Active Chat Target")
        val statusTv = TextView(activity).apply {
            text = if (isRemoteActive) "Active target: Remote Node ($remoteEp)" else "Active target: This Device (Local Node)"
            typeface = uiTypeface
            setTextColor(if (isRemoteActive) palette.accent else palette.ok)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        tgtCard.addView(statusTv)
        val tgtRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        tgtRow.addView(uiBtn("Use Local", primary = !isRemoteActive) {
            NodeForegroundService.setTargetMode(activity, "local")
            refreshTopNodePill()
            navigateSettingsPage("client")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        tgtRow.addView(uiBtn("Use Remote", primary = isRemoteActive) {
            if (remoteEp.isBlank()) {
                Toast.makeText(activity, "Pair to a remote node below first", Toast.LENGTH_SHORT).show()
            } else {
                NodeForegroundService.setTargetMode(activity, "remote")
                refreshTopNodePill()
                navigateSettingsPage("client")
            }
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        tgtCard.addView(tgtRow)

        if (remoteEp.isNotBlank()) {
            tgtCard.addView(uiBtn("Ping Remote Node") {
                statusTv.text = "Pinging $remoteEp…"
                bgExec.submit {
                    val ok = try {
                        val base = remoteEp.removeSuffix("/chat").removeSuffix("/")
                        val conn = (java.net.URL("$base/node-info").openConnection() as java.net.HttpURLConnection).apply {
                            connectTimeout = 5000; readTimeout = 5000
                            val rtTok = NodeForegroundService.getRemoteToken(activity)
                            if (rtTok.isNotBlank()) setRequestProperty("Authorization", "Bearer $rtTok")
                        }
                        val c = conn.responseCode
                        conn.disconnect()
                        c in 200..299
                    } catch (_: Exception) { false }
                    mainHandler.post {
                        statusTv.text = if (ok) "Remote reachable: $remoteEp" else "Remote unreachable: $remoteEp"
                        statusTv.setTextColor(if (ok) palette.ok else palette.danger)
                    }
                }
            })
        }
        col.addView(tgtCard)

        // 2. Pair to a Remote Node
        val pairCard = settingsCard("Pair to a Remote Node")
        val qrRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        qrRow.addView(uiBtn("Scan QR", primary = true) { mainAct?.scanQrNative() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        qrRow.addView(uiBtn("Upload QR", primary = true) { mainAct?.pickQrImageNative() }
            .apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        pairCard.addView(qrRow)

        val pasteInp = styledInput("6-char code (e.g. k7m4p9), short link, or atmpair://")
        pairCard.addView(pasteInp)
        pairCard.addView(uiBtn("Connect to Remote Node") {
            val raw = pasteInp.text?.toString()?.trim().orEmpty()
            if (raw.isBlank()) {
                Toast.makeText(activity, "Enter a pairing code or atmpair:// URI", Toast.LENGTH_SHORT).show()
                return@uiBtn
            }
            mainAct?.pairFromCodeNative(raw) { ok, _ ->
                if (ok) {
                    pasteInp.setText("")
                    navigateSettingsPage("client")
                }
            }
        })
        col.addView(pairCard)

        scroll.addView(col)
        return scroll
    }

    private fun buildTunnelTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }
        val mainAct = activity as? MainActivity
        val cfCard = settingsCard("Persistent Cloudflare Named Tunnel")
        cfCard.addView(TextView(activity).apply {
            text = "Paste a Tunnel Token from Cloudflare Zero Trust (pointing to http://127.0.0.1:8766) for a permanent URL across restarts, or leave blank for automatic Quick Tunnels."
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        })
        val hostInp = styledInput("https://node.yourdomain.com", NodeForegroundService.getCloudflareHostname(activity), InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val tokInp = styledInput("Cloudflare Tunnel Token (eyJhIjoi…)", NodeForegroundService.getCloudflareToken(activity), InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD)
        cfCard.addView(hostInp)
        cfCard.addView(tokInp)

        val btnRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        btnRow.addView(uiBtn("Save & Reconnect", primary = true) {
            mainAct?.saveCloudflareTunnelNative(tokInp.text?.toString()?.trim().orEmpty(), hostInp.text?.toString()?.trim().orEmpty())
            navigateSettingsPage("tunnel")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        btnRow.addView(uiBtn("Use Quick Tunnel", danger = true) {
            hostInp.setText("")
            tokInp.setText("")
            mainAct?.saveCloudflareTunnelNative("", "")
            navigateSettingsPage("tunnel")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        cfCard.addView(btnRow)
        col.addView(cfCard)

        scroll.addView(col)
        return scroll
    }

    private fun buildThemeTab(): View {
        val scroll = ScrollView(activity)
        val col = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(24))
        }

        // 1. Material You & ColorBlendr (1-1 with app.html)
        val myCard = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(12))
            background = roundedBg(glassFill(palette.surface), 12, glassStroke(), 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        val myHead = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        myHead.addView(TextView(activity).apply {
            text = "Material You & ColorBlendr"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        for (dotCol in listOf(palette.accent, palette.accent2, palette.userBg, palette.surface2)) {
            myHead.addView(View(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(16), dp(16)).apply { marginStart = dp(5) }
                background = roundedBg(dotCol, 999, withAlpha(Color.WHITE, 0.22f), 1)
            })
        }
        myCard.addView(myHead)
        myCard.addView(TextView(activity).apply {
            text = "Reads live Android Dynamic Color & ColorBlendr overlays automatically."
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        })
        val curMode = prefs.getString("theme_mode", "auto") ?: "auto"
        val modeRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        for ((idx, m) in listOf("auto" to "Auto", "dark" to "Dark", "light" to "Light").withIndex()) {
            modeRow.addView(uiBtn(m.second, primary = curMode == m.first) {
                prefs.edit().putString("theme_mode", m.first).apply()
                applyThemeAndReload("theme")
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (idx > 0) marginStart = dp(6)
                }
            })
        }
        myCard.addView(modeRow)
        col.addView(myCard)

        // 2. Color Presets (exact 10 presets & hex codes from app.html THEME_PRESETS)
        val preCard = settingsCard("Color Presets")
        val curPre = prefs.getString("theme_preset", "material-you") ?: "material-you"
        data class PresetSpec(val id: String, val name: String, val sub: String, val c1: Int, val c2: Int)
        val presets = listOf(
            PresetSpec("material-you", "Material You", "System / ColorBlendr", Color.parseColor("#8ab4f8"), Color.parseColor("#c58af9")),
            PresetSpec("Atmosphere", "Atmosphere", "Classic dark blue", Color.parseColor("#3b6fd8"), Color.parseColor("#8ab4f8")),
            PresetSpec("ig-love", "Love", "Instagram rose", Color.parseColor("#ff2e93"), Color.parseColor("#ff6b6b")),
            PresetSpec("sunset", "Sunset", "Warm coral glow", Color.parseColor("#ff512f"), Color.parseColor("#dd2476")),
            PresetSpec("ocean", "Ocean", "Cyan to royal", Color.parseColor("#00c6ff"), Color.parseColor("#0072ff")),
            PresetSpec("aurora", "Aurora", "Emerald & violet", Color.parseColor("#10b981"), Color.parseColor("#7c3aed")),
            PresetSpec("berry", "Berry", "Deep IG gradient", Color.parseColor("#833ab4"), Color.parseColor("#fd1d1d")),
            PresetSpec("solarized", "Solarized", "Solarized Dark", Color.parseColor("#268bd2"), Color.parseColor("#2aa198")),
            PresetSpec("monochrome", "Monochrome", "Pure OLED contrast", Color.parseColor("#f5f5f5"), Color.parseColor("#737373")),
            PresetSpec("cotton-candy", "Cotton Candy", "Soft pastel light", Color.parseColor("#ec4899"), Color.parseColor("#60a5fa"))
        )
        for (chunk in presets.chunked(2)) {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
            }
            chunk.forEachIndexed { idx, p ->
                val active = curPre == p.id
                val pCard = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(10), dp(9), dp(10), dp(9))
                    background = roundedBg(
                        if (active) withAlpha(palette.accent, 0.14f) else glassFill(palette.surface2, 0.55f),
                        11,
                        if (active) palette.accent else glassStroke(),
                        if (active) 2 else 1
                    )
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(8)
                    }
                    setOnClickListener {
                        prefs.edit().putString("theme_preset", p.id).apply()
                        applyThemeAndReload("theme")
                    }
                }
                pCard.addView(View(activity).apply {
                    layoutParams = LinearLayout.LayoutParams(dp(28), dp(28)).apply { marginEnd = dp(9) }
                    background = GradientDrawable(GradientDrawable.Orientation.TL_BR, intArrayOf(p.c1, p.c2)).apply {
                        shape = GradientDrawable.OVAL
                        setStroke(dp(1), withAlpha(Color.WHITE, 0.22f))
                    }
                })
                val txtCol = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
                txtCol.addView(TextView(activity).apply {
                    text = p.name
                    typeface = uiTypeface
                    setTypeface(uiTypeface, Typeface.BOLD)
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                })
                txtCol.addView(TextView(activity).apply {
                    text = p.sub
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                pCard.addView(txtCol)
                row.addView(pCard)
            }
            if (chunk.size == 1) {
                row.addView(View(activity).apply { layoutParams = LinearLayout.LayoutParams(0, 1, 1f).apply { marginStart = dp(8) } })
            }
            preCard.addView(row)
        }
        col.addView(preCard)

        // 3. Chat Style
        val styleCard = settingsCard("Chat Style")
        fun segGroup(label: String, prefKey: String, defVal: String, options: List<Pair<String, String>>) {
            styleCard.addView(TextView(activity).apply {
                text = label
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(4)
                }
            })
            val cur = prefs.getString(prefKey, defVal) ?: defVal
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(10)
                }
            }
            options.forEachIndexed { idx, o ->
                row.addView(uiBtn(o.second, primary = cur == o.first) {
                    prefs.edit().putString(prefKey, o.first).apply()
                    applyThemeAndReload("theme")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(4)
                    }
                })
            }
            styleCard.addView(row)
        }
        segGroup("Bubble Style", "theme_bubble_style", "gradient", listOf("gradient" to "Gradient", "solid" to "Solid", "minimal" to "Minimal", "glass" to "Glass"))
        segGroup("Bubble Shape", "theme_shape", "pill", listOf("pill" to "Pill", "rounded" to "Rounded", "sharp" to "Sharp"))
        segGroup("Chat Backdrop", "theme_backdrop", "ambient", listOf("clean" to "Clean", "ambient" to "Ambient", "oled" to "OLED"))
        segGroup("Spacing", "theme_density", "cozy", listOf("compact" to "Compact", "cozy" to "Cozy", "spacious" to "Spacious"))
        col.addView(styleCard)

        // 4. Custom Color Scheme
        val customCard = settingsCard("Custom Color Scheme (Hex)")
        val acc1Inp = styledInput("Accent 1 (#8AB4F8)", prefs.getString("theme_custom_accent", "") ?: "")
        val acc2Inp = styledInput("Accent 2 (#C58AF9)", prefs.getString("theme_custom_accent2", "") ?: "")
        val bgInp = styledInput("Background (#0F1115)", prefs.getString("theme_custom_bg", "") ?: "")
        val surfInp = styledInput("Surface (#161920)", prefs.getString("theme_custom_surface", "") ?: "")
        val ufgInp = styledInput("Bubble Text (#FFFFFF)", prefs.getString("theme_custom_user_fg", "") ?: "")
        val txtInp = styledInput("Main Text (#E6E8EC)", prefs.getString("theme_custom_text", "") ?: "")
        listOf(acc1Inp, acc2Inp, bgInp, surfInp, ufgInp, txtInp).forEach { customCard.addView(it) }
        val customRow = LinearLayout(activity).apply { orientation = LinearLayout.HORIZONTAL }
        customRow.addView(uiBtn("Apply Custom Colors", primary = true) {
            prefs.edit()
                .putString("theme_custom_accent", acc1Inp.text?.toString()?.trim().orEmpty())
                .putString("theme_custom_accent2", acc2Inp.text?.toString()?.trim().orEmpty())
                .putString("theme_custom_bg", bgInp.text?.toString()?.trim().orEmpty())
                .putString("theme_custom_surface", surfInp.text?.toString()?.trim().orEmpty())
                .putString("theme_custom_user_fg", ufgInp.text?.toString()?.trim().orEmpty())
                .putString("theme_custom_text", txtInp.text?.toString()?.trim().orEmpty())
                .apply()
            applyThemeAndReload("theme")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
        customRow.addView(uiBtn("Reset to Material You") {
            prefs.edit()
                .putString("theme_preset", "material-you")
                .remove("theme_custom_accent")
                .remove("theme_custom_accent2")
                .remove("theme_custom_bg")
                .remove("theme_custom_surface")
                .remove("theme_custom_user_fg")
                .remove("theme_custom_text")
                .apply()
            applyThemeAndReload("theme")
        }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
        customCard.addView(customRow)
        col.addView(customCard)

        scroll.addView(col)
        return scroll
    }

    private fun effectiveMediaVolume(): Float {
        return if (mediaMuted) 0f else (mediaVolumePct.coerceIn(0, 100) / 100f)
    }

    private fun applyGlobalVolumeToActivePlayers() {
        val v = effectiveMediaVolume()
        try { musicPlayer?.setVolume(v, v) } catch (_: Exception) {}
        try { activeAudioPlayer?.setVolume(v, v) } catch (_: Exception) {}
        topVolumeBtn?.text = if (mediaMuted || mediaVolumePct == 0) "🔇" else "🔊"
        browserMusicDeck?.let { d ->
            d.volMuteBtn.text = if (mediaMuted || mediaVolumePct == 0) "🔇" else "🔊"
            val shown = if (mediaMuted) 0 else mediaVolumePct
            if (d.volSeek.progress != shown) d.volSeek.progress = shown
            d.volPctTv.text = if (mediaMuted) "0%" else "$mediaVolumePct%"
        }
    }

    private fun showVolumeDialog() {
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(14), dp(18), dp(10))
        }
        val pctLabel = TextView(activity).apply {
            text = if (mediaMuted) "Muted ($mediaVolumePct%)" else "Output Level: $mediaVolumePct%"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val seek = android.widget.SeekBar(activity).apply {
            max = 100
            progress = mediaVolumePct
            setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) {
                    mediaVolumePct = p.coerceIn(0, 100)
                    if (fromUser && mediaVolumePct > 0 && mediaMuted) mediaMuted = false
                    pctLabel.text = if (mediaMuted) "Muted ($mediaVolumePct%)" else "Output Level: $mediaVolumePct%"
                    applyGlobalVolumeToActivePlayers()
                }
                override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
                override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {
                    prefs.edit().putInt("media_volume_pct", mediaVolumePct).putBoolean("media_muted", mediaMuted).apply()
                }
            })
        }
        val muteBox = CheckBox(activity).apply {
            text = "Mute media playback"
            isChecked = mediaMuted
            typeface = uiTypeface
            setTextColor(palette.text)
            setOnCheckedChangeListener { _, checked ->
                mediaMuted = checked
                pctLabel.text = if (mediaMuted) "Muted ($mediaVolumePct%)" else "Output Level: $mediaVolumePct%"
                applyGlobalVolumeToActivePlayers()
                prefs.edit().putBoolean("media_muted", mediaMuted).apply()
            }
        }
        wrap.addView(pctLabel)
        wrap.addView(seek)
        wrap.addView(muteBox)
        AlertDialog.Builder(activity)
            .setTitle("Media Volume")
            .setView(wrap)
            .setPositiveButton("Done", null)
            .show()
    }

    private fun ensurePlaylistsLoaded() {
        if (musicPlaylists.isNotEmpty()) return
        val raw = prefs.getString("ag_playlists", null) ?: return
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optString("id")
                val name = obj.optString("name")
                if (id.isBlank() || name.isBlank()) continue
                val tracks = mutableListOf<String>()
                val tArr = obj.optJSONArray("tracks")
                if (tArr != null) {
                    for (j in 0 until tArr.length()) {
                        val p = tArr.optString(j)
                        if (p.isNotBlank()) tracks.add(p)
                    }
                }
                musicPlaylists.add(MusicPlaylist(id, name, tracks))
            }
        } catch (_: Exception) {}
    }

    private fun savePlaylists() {
        val arr = JSONArray()
        for (pl in musicPlaylists) {
            arr.put(JSONObject().apply {
                put("id", pl.id)
                put("name", pl.name)
                put("tracks", JSONArray(pl.tracks))
            })
        }
        prefs.edit().putString("ag_playlists", arr.toString()).apply()
    }

    private fun fmtMsMusic(ms: Int): String {
        val totalSec = (ms.coerceAtLeast(0)) / 1000
        return "${totalSec / 60}:${String.format(Locale.US, "%02d", totalSec % 60)}"
    }

    private fun mixArgb(base: Int, tint: Int, weight: Float): Int {
        return androidx.core.graphics.ColorUtils.blendARGB(base, tint, weight.coerceIn(0f, 1f))
    }

    private fun loadAudioTrackMeta(file: File, onReady: (AudioTrackMeta) -> Unit) {
        val key = file.absolutePath
        audioMetaCache[key]?.let {
            onReady(it)
            return
        }
        bgExec.submit {
            val fallbackTitle = file.nameWithoutExtension.ifBlank { file.name }
            var title = fallbackTitle
            var artist = "Unknown artist"
            var durMs = 0
            var artBmp: Bitmap? = null
            val mmr = android.media.MediaMetadataRetriever()
            try {
                mmr.setDataSource(key)
                mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_TITLE)
                    ?.trim()?.takeIf { it.isNotEmpty() }?.let { title = it }
                val customArtists = try {
                    JSONObject(prefs.getString("ag_track_artists", "{}") ?: "{}")
                } catch (_: Exception) { JSONObject() }
                val customArtist = customArtists.optString(key).trim()
                if (customArtist.isNotEmpty()) {
                    artist = customArtist
                } else {
                    val a1 = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_ARTIST)?.trim()
                    val a2 = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_ALBUMARTIST)?.trim()
                    val pickedArtist = when {
                        !a1.isNullOrEmpty() -> a1
                        !a2.isNullOrEmpty() -> a2
                        else -> null
                    }
                    if (pickedArtist != null) artist = pickedArtist
                }
                mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toIntOrNull()?.let { durMs = it.coerceAtLeast(0) }
                val pic = mmr.embeddedPicture
                if (pic != null && pic.isNotEmpty()) {
                    val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                    BitmapFactory.decodeByteArray(pic, 0, pic.size, opts)
                    val maxDim = maxOf(opts.outWidth, opts.outHeight)
                    val sample = if (maxDim > 180) (maxDim / 180).coerceAtLeast(1) else 1
                    val decOpts = BitmapFactory.Options().apply { inSampleSize = sample }
                    artBmp = BitmapFactory.decodeByteArray(pic, 0, pic.size, decOpts)
                }
            } catch (_: Exception) {
            } finally {
                try { mmr.release() } catch (_: Exception) {}
            }
            if (artBmp == null) {
                val parent = file.parentFile
                if (parent != null && parent.isDirectory) {
                    val thumbDirs = listOf("thumbnails", ".thumbnails", "thumbs", "artwork", "covers")
                        .map { File(parent, it) }
                        .filter { it.exists() && it.isDirectory }
                    val base = file.nameWithoutExtension
                    val exts = listOf("jpg", "jpeg", "png", "webp")
                    var foundImg: File? = null
                    outer@ for (td in thumbDirs) {
                        for (ext in exts) {
                            val cand1 = File(td, "$base.$ext")
                            if (cand1.exists() && cand1.isFile) { foundImg = cand1; break@outer }
                            val cand2 = File(td, "${file.name}.$ext")
                            if (cand2.exists() && cand2.isFile) { foundImg = cand2; break@outer }
                        }
                    }
                    if (foundImg != null) {
                        try {
                            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                            BitmapFactory.decodeFile(foundImg.absolutePath, opts)
                            val maxDim = maxOf(opts.outWidth, opts.outHeight)
                            val sample = if (maxDim > 180) (maxDim / 180).coerceAtLeast(1) else 1
                            val decOpts = BitmapFactory.Options().apply { inSampleSize = sample }
                            artBmp = BitmapFactory.decodeFile(foundImg.absolutePath, decOpts)
                        } catch (_: Exception) {}
                    }
                }
            }
            val meta = AudioTrackMeta(title, artist, durMs, artBmp)
            audioMetaCache[key] = meta
            mainHandler.post { onReady(meta) }
        }
    }

    private fun glassCardBg(radiusDp: Int, tintWeight: Float = 0.12f, strokeWeight: Float = 0.32f): Drawable {
        val fill = withAlpha(mixArgb(palette.surface, palette.accent, tintWeight), 0.75f)
        val stroke = withAlpha(mixArgb(palette.border, palette.accent, strokeWeight), 0.75f)
        return roundedBg(fill, radiusDp, stroke, 1)
    }

    private fun boxBlurSmallBitmap(bmp: Bitmap): Bitmap {
        val w = bmp.width
        val h = bmp.height
        if (w < 3 || h < 3) return bmp
        val pixels = IntArray(w * h)
        val out = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var r = 0; var g = 0; var b = 0; var a = 0; var c = 0
                for (dy in -1..1) {
                    val ny = (y + dy).coerceIn(0, h - 1)
                    for (dx in -1..1) {
                        val nx = (x + dx).coerceIn(0, w - 1)
                        val p = pixels[ny * w + nx]
                        a += (p ushr 24) and 0xFF
                        r += (p ushr 16) and 0xFF
                        g += (p ushr 8) and 0xFF
                        b += p and 0xFF
                        c++
                    }
                }
                out[y * w + x] = ((a / c) shl 24) or ((r / c) shl 16) or ((g / c) shl 8) or (b / c)
            }
        }
        bmp.setPixels(out, 0, w, 0, 0, w, h)
        return bmp
    }

    private fun createFrostedBackdropView(
        sourceView: View,
        anchorView: View,
        radiusDp: Int,
        clipPathProvider: ((Int, Int) -> Path)? = null,
        wireScroll: ((() -> Unit) -> Unit)? = null
    ): ImageView {
        var blurBmp: Bitmap? = null
        var capturing = false
        var pending = false

        val iv = object : ImageView(activity) {
            override fun draw(canvas: Canvas) {
                if (clipPathProvider != null && width > 0 && height > 0) {
                    val save = canvas.save()
                    canvas.clipPath(clipPathProvider(width, height))
                    super.draw(canvas)
                    canvas.restoreToCount(save)
                } else {
                    super.draw(canvas)
                }
            }
        }.apply {
            scaleType = ImageView.ScaleType.FIT_XY
            visibility = anchorView.visibility
            if (clipPathProvider == null && radiusDp > 0) {
                clipToOutline = true
                outlineProvider = object : android.view.ViewOutlineProvider() {
                    override fun getOutline(v: View, outline: android.graphics.Outline) {
                        val rad = if (radiusDp >= 999) (minOf(v.width, v.height) / 2f) else dp(radiusDp).toFloat()
                        outline.setRoundRect(0, 0, v.width, v.height, rad)
                    }
                }
            }
            if (Build.VERSION.SDK_INT >= 31) {
                try {
                    setRenderEffect(
                        android.graphics.RenderEffect.createBlurEffect(
                            dp(16).toFloat(),
                            dp(16).toFloat(),
                            Shader.TileMode.CLAMP
                        )
                    )
                } catch (_: Exception) {}
            }
        }

        fun syncBoundsAndCapture() {
            if (capturing) return
            if (anchorView.visibility != View.VISIBLE || anchorView.width <= 0 || anchorView.height <= 0) {
                iv.visibility = View.GONE
                return
            }
            val lp = anchorView.layoutParams as? FrameLayout.LayoutParams
            val targetLp = FrameLayout.LayoutParams(anchorView.width, anchorView.height, lp?.gravity ?: Gravity.TOP).apply {
                if (lp != null) {
                    setMargins(lp.leftMargin, lp.topMargin, lp.rightMargin, lp.bottomMargin)
                }
            }
            val curLp = iv.layoutParams as? FrameLayout.LayoutParams
            if (curLp == null || curLp.width != targetLp.width || curLp.height != targetLp.height ||
                curLp.topMargin != targetLp.topMargin || curLp.bottomMargin != targetLp.bottomMargin) {
                iv.layoutParams = targetLp
            }
            iv.elevation = (anchorView.elevation - 1f).coerceAtLeast(0f)
            iv.visibility = View.VISIBLE

            val scale = 8
            val bw = (anchorView.width / scale).coerceAtLeast(2)
            val bh = (anchorView.height / scale).coerceAtLeast(2)
            val bmp = blurBmp?.takeIf { it.width == bw && it.height == bh }
                ?: Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).also { blurBmp = it }

            capturing = true
            try {
                val c = Canvas(bmp)
                c.drawColor(palette.bg)
                c.save()
                c.scale(1f / scale, 1f / scale)
                c.translate(-anchorView.left.toFloat(), -anchorView.top.toFloat())
                sourceView.draw(c)
                c.restore()
                if (Build.VERSION.SDK_INT < 31) {
                    boxBlurSmallBitmap(bmp)
                }
                iv.setImageBitmap(bmp)
                iv.invalidate()
            } catch (_: Exception) {
            } finally {
                capturing = false
            }
        }

        fun scheduleCapture() {
            if (pending) return
            pending = true
            iv.post {
                pending = false
                syncBoundsAndCapture()
            }
        }

        anchorView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> scheduleCapture() }
        wireScroll?.invoke { scheduleCapture() }
        return iv
    }

    private fun buildMiniPlayerBar(): View {
        val pillBg = withAlpha(mixArgb(palette.bg, Color.BLACK, 0.34f), 0.78f)
        val pillStroke = withAlpha(Color.WHITE, 0.16f)
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            visibility = if (currentTrackTitle.isNotEmpty()) View.VISIBLE else View.GONE
            background = roundedBg(pillBg, 18, pillStroke, 1)
            elevation = dp(6).toFloat()
            setPadding(dp(8), dp(5), dp(8), dp(5))
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP).apply {
                topMargin = dp(50) + 9
                leftMargin = (dp(8) - 3).coerceAtLeast(0)
                rightMargin = (dp(8) - 3).coerceAtLeast(0)
            }
        }
        val row = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, 0, 0, dp(4))
        }
        val infoRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(4)
            }
        }
        val noteBadge = TextView(activity).apply {
            text = "♪"
            typeface = uiTypeface
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            gravity = Gravity.CENTER
            background = roundedBg(withAlpha(palette.accent, 0.22f), 999, withAlpha(palette.accent, 0.40f), 1)
            layoutParams = LinearLayout.LayoutParams(dp(24), dp(24)).apply { marginEnd = dp(6) }
        }
        val titleTv = TextView(activity).apply {
            text = if (currentTrackTitle.isNotEmpty()) currentTrackTitle else "No track"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            isSingleLine = true
            ellipsize = TextUtils.TruncateAt.MARQUEE
            marqueeRepeatLimit = -1
            isSelected = true
            setHorizontallyScrolling(true)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(4)
            }
        }
        val timeTv = TextView(activity).apply {
            text = "0:00/0:00"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 9.5f)
            gravity = Gravity.END
            layoutParams = LinearLayout.LayoutParams(dp(64), ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        infoRow.addView(noteBadge)
        infoRow.addView(titleTv)
        infoRow.addView(timeTv)
        row.addView(infoRow)

        fun miniBtn(label: String, isPlay: Boolean = false, onClick: () -> Unit): TextView {
            val size = if (isPlay) dp(30) else dp(28)
            return TextView(activity).apply {
                text = label
                typeface = uiTypeface
                setTextColor(if (isPlay) Color.parseColor("#0F1115") else palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, if (isPlay) 14.5f else 13.5f)
                gravity = Gravity.CENTER
                background = if (isPlay) {
                    roundedBg(palette.accent, 999, withAlpha(Color.WHITE, 0.35f), 1)
                } else {
                    roundedBg(withAlpha(palette.surface2, 0.45f), 7, withAlpha(palette.border, 0.78f), 1)
                }
                layoutParams = LinearLayout.LayoutParams(size, size).apply {
                    marginStart = dp(2)
                }
                setOnClickListener { onClick() }
            }
        }

        val prevBtn = miniBtn("⏮") { stepMusicTrack(-1) }
        val back10Btn = miniBtn("↺") { seekMusicByMs(-10_000) }
        val playBtn = miniBtn(if (musicPlaying) "❚❚" else "▶", isPlay = true) { toggleMusicPlayPause() }
        val fwd10Btn = miniBtn("↻") { seekMusicByMs(10_000) }
        val nextBtn = miniBtn("⏭") { stepMusicTrack(1) }

        row.addView(prevBtn)
        row.addView(back10Btn)
        row.addView(playBtn)
        row.addView(fwd10Btn)
        row.addView(nextBtn)
        wrap.addView(row)

        // Swipe up on player pill to dismiss & stop audio; tap infoRow to open Music browser
        var pillDownY = 0f
        var pillDownX = 0f
        var pillSwiped = false
        val pillTouchListener = View.OnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    pillDownY = ev.rawY
                    pillDownX = ev.rawX
                    pillSwiped = false
                }
                MotionEvent.ACTION_MOVE -> {
                    val dy = ev.rawY - pillDownY
                    if (dy < -dp(8)) {
                        wrap.translationY = dy.coerceAtLeast(-dp(48).toFloat())
                        wrap.alpha = (1f + dy / dp(56).toFloat()).coerceIn(0.25f, 1f)
                    }
                    if (dy < -dp(26) && kotlin.math.abs(dy) > kotlin.math.abs(ev.rawX - pillDownX)) {
                        pillSwiped = true
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (pillSwiped || (ev.rawY - pillDownY) < -dp(26)) {
                        wrap.animate()
                            .translationY(-dp(48).toFloat())
                            .alpha(0f)
                            .setDuration(140L)
                            .withEndAction {
                                wrap.translationY = 0f
                                wrap.alpha = 1f
                                stopMusicPlayer()
                            }
                            .start()
                        return@OnTouchListener true
                    } else {
                        wrap.animate().translationY(0f).alpha(1f).setDuration(120L).start()
                    }
                }
            }
            false
        }
        wrap.setOnTouchListener(pillTouchListener)
        infoRow.setOnTouchListener(pillTouchListener)
        infoRow.setOnClickListener {
            if (!pillSwiped) {
                fbCategory = "audio"
                openSettingsSheet("files")
            }
        }

        val progBg = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(3)).apply {
                setMargins(dp(10), 0, dp(10), 0)
            }
            background = roundedBg(withAlpha(palette.border, 0.75f), 999)
        }
        val progFill = View(activity).apply {
            layoutParams = FrameLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT)
            background = roundedBg(palette.accent, 999)
        }
        progBg.addView(progFill)
        progBg.setOnTouchListener { v, ev ->
            if (ev.action == MotionEvent.ACTION_DOWN || ev.action == MotionEvent.ACTION_UP) {
                if (v.width > 0 && musicDurationMs > 0) {
                    val frac = (ev.x / v.width.toFloat()).coerceIn(0f, 1f)
                    try { musicPlayer?.seekTo((frac * musicDurationMs).toInt()) } catch (_: Exception) {}
                    syncMiniPlayerProgress()
                }
            }
            true
        }
        wrap.addView(progBg)

        chatMiniPlayer = MiniPillRefs(wrap, titleTv, timeTv, playBtn, progFill)
        return wrap
    }

    private fun loadAudioOrder(): List<String> {
        val raw = prefs.getString("ag_audio_order", null) ?: return emptyList()
        return try {
            val arr = JSONArray(raw)
            (0 until arr.length()).mapNotNull { arr.optString(it).takeIf { s -> s.isNotBlank() } }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun saveAudioOrder(paths: List<String>) {
        prefs.edit().putString("ag_audio_order", JSONArray(paths).toString()).apply()
    }

    private fun renameFileFromBrowser(file: File, onRenamed: () -> Unit) {
        val parent = file.parentFile ?: return
        val input = EditText(activity).apply {
            setText(file.name)
            setSingleLine(true)
            setSelection(0, file.nameWithoutExtension.length.coerceAtLeast(0))
        }
        AlertDialog.Builder(activity)
            .setTitle("Rename")
            .setView(input)
            .setPositiveButton("Save") { _, _ ->
                val rawName = input.text?.toString()?.trim().orEmpty()
                if (rawName.isEmpty() || rawName.contains('/') || rawName.contains('\\')) {
                    Toast.makeText(activity, "Invalid file name.", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val origExt = file.extension
                val newName = if (origExt.isNotEmpty() && !rawName.contains('.')) {
                    "$rawName.$origExt"
                } else {
                    rawName
                }
                val target = File(parent, newName)
                if (target.exists() && target.absolutePath != file.absolutePath) {
                    Toast.makeText(activity, "A file with that name already exists.", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val oldPath = file.absolutePath
                if (file.renameTo(target)) {
                    audioMetaCache.remove(oldPath)
                    ensurePlaylistsLoaded()
                    var plChanged = false
                    for (pl in musicPlaylists) {
                        val idx = pl.tracks.indexOf(oldPath)
                        if (idx >= 0) {
                            pl.tracks[idx] = target.absolutePath
                            plChanged = true
                        }
                    }
                    if (plChanged) savePlaylists()
                    val order = loadAudioOrder().toMutableList()
                    val oIdx = order.indexOf(oldPath)
                    if (oIdx >= 0) {
                        order[oIdx] = target.absolutePath
                        saveAudioOrder(order)
                    }
                    val qIdx = musicQueue.indexOfFirst { it.absolutePath == oldPath }
                    if (qIdx >= 0) musicQueue[qIdx] = target
                    if (currentTrackFile?.absolutePath == oldPath) {
                        currentTrackFile = target
                        currentTrackTitle = target.name
                        syncMiniPlayerState()
                    }
                    try {
                        val artMap = JSONObject(prefs.getString("ag_track_artists", "{}") ?: "{}")
                        if (artMap.has(oldPath)) {
                            val valArtist = artMap.optString(oldPath)
                            artMap.remove(oldPath)
                            artMap.put(target.absolutePath, valArtist)
                            prefs.edit().putString("ag_track_artists", artMap.toString()).apply()
                        }
                    } catch (_: Exception) {}
                    onRenamed()
                } else {
                    Toast.makeText(activity, "Rename failed.", Toast.LENGTH_SHORT).show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun setTrackArtistFromBrowser(file: File, onUpdated: () -> Unit) {
        val key = file.absolutePath
        val cur = audioMetaCache[key]?.artist?.takeIf { it != "Unknown artist" } ?: ""
        val input = EditText(activity).apply {
            hint = "Artist name"
            setText(cur)
            setSingleLine(true)
            setSelection(text?.length ?: 0)
        }
        AlertDialog.Builder(activity)
            .setTitle("Set Artist")
            .setView(input)
            .setPositiveButton("Save") { _, _ ->
                val newArtist = input.text?.toString()?.trim().orEmpty()
                try {
                    val artMap = JSONObject(prefs.getString("ag_track_artists", "{}") ?: "{}")
                    if (newArtist.isEmpty()) artMap.remove(key) else artMap.put(key, newArtist)
                    prefs.edit().putString("ag_track_artists", artMap.toString()).apply()
                } catch (_: Exception) {}
                audioMetaCache.remove(key)
                if (currentTrackFile?.absolutePath == key) {
                    syncMiniPlayerState()
                }
                onUpdated()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun openAddTrackToPlaylistDialog(file: File, onAdded: () -> Unit) {
        ensurePlaylistsLoaded()
        if (musicPlaylists.isEmpty()) {
            Toast.makeText(activity, "Create a playlist first using + New Playlist.", Toast.LENGTH_SHORT).show()
            return
        }
        val names = musicPlaylists.map { it.name }.toTypedArray()
        AlertDialog.Builder(activity)
            .setTitle("Add \"${file.name}\" to Playlist")
            .setItems(names) { _, pIdx ->
                val pl = musicPlaylists[pIdx]
                if (file.absolutePath !in pl.tracks) {
                    pl.tracks.add(file.absolutePath)
                    savePlaylists()
                }
                Toast.makeText(activity, "Added to ${pl.name}", Toast.LENGTH_SHORT).show()
                onAdded()
            }
            .show()
    }

    private fun buildMusicDeckCard(onPlaylistAdded: () -> Unit): MusicDeckRefs {
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = glassCardBg(14, 0.12f, 0.30f)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }

        // 1. Header (.ag-music-now): album art / disc + title/artist + (+ Playlist)
        val nowRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val discBox = FrameLayout(activity).apply {
            background = roundedBg(withAlpha(palette.accent, 0.20f), 10, withAlpha(palette.accent, 0.42f), 1)
            clipToOutline = true
            layoutParams = LinearLayout.LayoutParams(dp(44), dp(44)).apply { marginEnd = dp(10) }
        }
        val discNoteTv = TextView(activity).apply {
            text = "♪"
            typeface = uiTypeface
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f)
            gravity = Gravity.CENTER
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        val discArtIv = ImageView(activity).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            visibility = View.GONE
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        discBox.addView(discNoteTv)
        discBox.addView(discArtIv)
        val textCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
        }
        val titleTv = TextView(activity).apply {
            text = if (currentTrackTitle.isNotEmpty()) currentTrackTitle else "Select a track to play"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val subTv = TextView(activity).apply {
            text = "Tap any audio track below"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        textCol.addView(titleTv)
        textCol.addView(subTv)

        val addPlBtn = TextView(activity).apply {
            text = "+ Playlist"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setPadding(dp(8), dp(5), dp(8), dp(5))
            background = roundedBg(palette.bg, 8, palette.border, 1)
            visibility = if (currentTrackFile != null) View.VISIBLE else View.GONE
            setOnClickListener {
                currentTrackFile?.let { f -> openAddTrackToPlaylistDialog(f, onPlaylistAdded) }
            }
        }
        nowRow.addView(discBox)
        nowRow.addView(textCol)
        nowRow.addView(addPlBtn)
        wrap.addView(nowRow)

        // 2. Seek bar + time row (.ag-music-seek-wrap)
        val accentCsl = android.content.res.ColorStateList.valueOf(palette.accent)
        val seekBar = android.widget.SeekBar(activity).apply {
            max = 1000
            progress = 0
            progressTintList = accentCsl
            thumbTintList = accentCsl
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
                    if (fromUser && musicDurationMs > 0) {
                        val target = ((progress / 1000f) * musicDurationMs).toInt()
                        browserMusicDeck?.curTimeTv?.text = fmtMsMusic(target)
                    }
                }
                override fun onStartTrackingTouch(sb: android.widget.SeekBar?) { musicDeckScrubbing = true }
                override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {
                    musicDeckScrubbing = false
                    if (musicDurationMs > 0) {
                        val target = (((sb?.progress ?: 0) / 1000f) * musicDurationMs).toInt()
                        try { musicPlayer?.seekTo(target) } catch (_: Exception) {}
                        syncMiniPlayerProgress()
                    }
                }
            })
        }
        val timesRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val curTimeTv = TextView(activity).apply {
            text = "0:00"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val durTimeTv = TextView(activity).apply {
            text = "0:00"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
        }
        timesRow.addView(curTimeTv)
        timesRow.addView(durTimeTv)
        wrap.addView(seekBar)
        wrap.addView(timesRow)

        // 3. Controls row (.ag-music-controls)
        val ctrlRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        fun deckCtrlBtn(label: String, isActive: Boolean = false, onClick: () -> Unit): TextView {
            return TextView(activity).apply {
                text = label
                typeface = uiTypeface
                setTypeface(uiTypeface, Typeface.BOLD)
                setTextColor(if (isActive) palette.accent else palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                gravity = Gravity.CENTER
                minWidth = dp(28)
                setPadding(dp(7), dp(5), dp(7), dp(5))
                background = if (isActive) {
                    roundedBg(withAlpha(palette.accent, 0.16f), 8, withAlpha(palette.accent, 0.45f), 1)
                } else {
                    roundedBg(Color.TRANSPARENT, 8)
                }
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(28)).apply {
                    marginStart = dp(3)
                    marginEnd = dp(3)
                }
                setOnClickListener { onClick() }
            }
        }

        val shuffleBtn = deckCtrlBtn("⇄", musicShuffle) {
            musicShuffle = !musicShuffle
            syncMiniPlayerState()
        }
        val prevBtn = deckCtrlBtn("⏮") { stepMusicTrack(-1) }
        val back10Btn = deckCtrlBtn("-10s") { seekMusicByMs(-10_000) }
        val playBtn = TextView(activity).apply {
            text = if (musicPlaying) "❚❚" else "▶"
            typeface = uiTypeface
            setTextColor(Color.parseColor("#0F1115"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            gravity = Gravity.CENTER
            background = roundedBg(palette.accent, 999)
            layoutParams = LinearLayout.LayoutParams(dp(36), dp(36)).apply {
                marginStart = dp(5)
                marginEnd = dp(5)
            }
            setOnClickListener { toggleMusicPlayPause() }
        }
        val fwd10Btn = deckCtrlBtn("+10s") { seekMusicByMs(10_000) }
        val nextBtn = deckCtrlBtn("⏭") { stepMusicTrack(1) }
        val loopBtn = deckCtrlBtn(if (musicLoopMode == "one") "1↻" else "↻", musicLoopMode != "off") {
            musicLoopMode = when (musicLoopMode) {
                "off" -> "all"
                "all" -> "one"
                else -> "off"
            }
            syncMiniPlayerState()
        }

        ctrlRow.addView(shuffleBtn)
        ctrlRow.addView(prevBtn)
        ctrlRow.addView(back10Btn)
        ctrlRow.addView(playBtn)
        ctrlRow.addView(fwd10Btn)
        ctrlRow.addView(nextBtn)
        ctrlRow.addView(loopBtn)
        wrap.addView(ctrlRow)

        // 4. Bottom volume row (.ag-music-deck-bottom)
        val volDivider = View(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)).apply {
                bottomMargin = dp(6)
            }
            setBackgroundColor(withAlpha(palette.border, 0.65f))
        }
        val volRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val volMuteBtn = TextView(activity).apply {
            text = if (mediaMuted || mediaVolumePct == 0) "🔇" else "🔊"
            typeface = uiTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(dp(26), dp(26)).apply { marginEnd = dp(4) }
            setOnClickListener {
                mediaMuted = !mediaMuted
                prefs.edit().putBoolean("media_muted", mediaMuted).apply()
                applyGlobalVolumeToActivePlayers()
            }
        }
        val volSeek = android.widget.SeekBar(activity).apply {
            max = 100
            progress = if (mediaMuted) 0 else mediaVolumePct
            progressTintList = accentCsl
            thumbTintList = accentCsl
            layoutParams = LinearLayout.LayoutParams(dp(120), ViewGroup.LayoutParams.WRAP_CONTENT)
            setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) {
                    if (fromUser) {
                        mediaVolumePct = p.coerceIn(0, 100)
                        if (mediaVolumePct > 0 && mediaMuted) mediaMuted = false
                        applyGlobalVolumeToActivePlayers()
                    }
                }
                override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
                override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {
                    prefs.edit().putInt("media_volume_pct", mediaVolumePct).putBoolean("media_muted", mediaMuted).apply()
                }
            })
        }
        val volPctTv = TextView(activity).apply {
            text = if (mediaMuted) "0%" else "$mediaVolumePct%"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            setPadding(dp(6), 0, 0, 0)
        }
        volRow.addView(volMuteBtn)
        volRow.addView(volSeek)
        volRow.addView(volPctTv)
        wrap.addView(volDivider)
        wrap.addView(volRow)

        return MusicDeckRefs(
            wrap, discBox, discArtIv, discNoteTv, titleTv, subTv, addPlBtn,
            seekBar, curTimeTv, durTimeTv,
            shuffleBtn, playBtn, loopBtn,
            volMuteBtn, volSeek, volPctTv
        )
    }

    private fun syncMiniPlayerState(loadingText: String? = null) {
        val visible = currentTrackTitle.isNotEmpty()
        val curFile = currentTrackFile
        val meta = curFile?.let { audioMetaCache[it.absolutePath] }
        val shownTitle = meta?.title ?: currentTrackTitle
        chatMiniPlayer?.let { p ->
            p.wrap.visibility = if (visible) View.VISIBLE else View.GONE
            val targetTitle = if (visible) shownTitle else "No track"
            if (p.titleTv.text?.toString() != targetTitle) {
                p.titleTv.text = targetTitle
                p.titleTv.isSelected = true
            }
            p.playBtn.text = if (musicPlaying) "❚❚" else "▶"
            if (loadingText != null) p.timeTv.text = loadingText
        }
        browserMusicDeck?.let { d ->
            d.wrap.visibility = if (fbCategory == "audio" || visible) View.VISIBLE else View.GONE
            d.titleTv.text = if (visible) shownTitle else "Select a track to play"
            d.subTv.text = when {
                !visible -> "Tap any audio track above"
                loadingText != null -> loadingText
                meta != null -> "${meta.artist}${if (musicQueue.size > 1) " · ${musicIndex + 1}/${musicQueue.size}" else ""}"
                musicQueue.size > 1 -> "Track ${musicIndex + 1}/${musicQueue.size} · ${if (musicPlaying) "Playing" else "Paused"}"
                else -> if (musicPlaying) "Playing" else "Paused"
            }
            if (meta?.art != null) {
                d.discArtIv.setImageBitmap(meta.art)
                d.discArtIv.visibility = View.VISIBLE
                d.discNoteTv.visibility = View.GONE
            } else {
                d.discArtIv.visibility = View.GONE
                d.discNoteTv.visibility = View.VISIBLE
            }
            d.addPlBtn.visibility = if (currentTrackFile != null) View.VISIBLE else View.GONE
            d.playBtn.text = if (musicPlaying) "❚❚" else "▶"
            d.discBox.background = if (musicPlaying) {
                roundedBg(withAlpha(palette.accent, 0.26f), 10, palette.accent, 2)
            } else {
                roundedBg(withAlpha(palette.accent, 0.20f), 10, withAlpha(palette.accent, 0.42f), 1)
            }
            d.shuffleBtn.setTextColor(if (musicShuffle) palette.accent else palette.muted)
            d.shuffleBtn.background = if (musicShuffle) {
                roundedBg(withAlpha(palette.accent, 0.16f), 8, withAlpha(palette.accent, 0.45f), 1)
            } else {
                roundedBg(Color.TRANSPARENT, 8)
            }
            d.loopBtn.text = if (musicLoopMode == "one") "1↻" else "↻"
            d.loopBtn.setTextColor(if (musicLoopMode != "off") palette.accent else palette.muted)
            d.loopBtn.background = if (musicLoopMode != "off") {
                roundedBg(withAlpha(palette.accent, 0.16f), 8, withAlpha(palette.accent, 0.45f), 1)
            } else {
                roundedBg(Color.TRANSPARENT, 8)
            }
        }
        if (curFile != null && meta == null) {
            loadAudioTrackMeta(curFile) { syncMiniPlayerState() }
        }
        try { browserAudioAdapter?.notifyDataSetChanged() } catch (_: Exception) {}
        if (loadingText == null) syncMiniPlayerProgress()
        updateSystemMediaSession()
    }

    private fun syncMiniPlayerProgress() {
        val mp = musicPlayer
        val pos = try { if (mp != null) mp.currentPosition else 0 } catch (_: Exception) { 0 }
        val dur = musicDurationMs.coerceAtLeast(0)
        val frac = if (dur > 0) (pos.toFloat() / dur.toFloat()).coerceIn(0f, 1f) else 0f
        chatMiniPlayer?.let { p ->
            p.timeTv.text = if (dur > 0) "${fmtMsMusic(pos)}/${fmtMsMusic(dur)}" else fmtMsMusic(pos)
            val parentW = (p.progFill.parent as? View)?.width ?: 0
            if (parentW > 0) {
                p.progFill.layoutParams = FrameLayout.LayoutParams((parentW * frac).toInt(), ViewGroup.LayoutParams.MATCH_PARENT)
            }
        }
        browserMusicDeck?.let { d ->
            if (!musicDeckScrubbing) {
                d.seekBar.progress = (frac * 1000f).toInt().coerceIn(0, 1000)
                d.curTimeTv.text = fmtMsMusic(pos)
            }
            d.durTimeTv.text = fmtMsMusic(dur)
        }
    }

    private fun startMiniTicker() {
        miniTicker?.let { mainHandler.removeCallbacks(it) }
        val r = object : Runnable {
            override fun run() {
                if (musicPlaying && musicPlayer != null) {
                    syncMiniPlayerProgress()
                    mainHandler.postDelayed(this, 400L)
                }
            }
        }
        miniTicker = r
        mainHandler.post(r)
    }

    private fun playMusicTrack(file: File, queue: List<File>? = null) {
        if (queue != null && queue.isNotEmpty()) {
            musicQueue.clear()
            musicQueue.addAll(queue)
            musicIndex = musicQueue.indexOfFirst { it.absolutePath == file.absolutePath }.let { if (it >= 0) it else 0 }
        } else if (musicQueue.none { it.absolutePath == file.absolutePath }) {
            musicQueue.clear()
            musicQueue.add(file)
            musicIndex = 0
        } else {
            musicIndex = musicQueue.indexOfFirst { it.absolutePath == file.absolutePath }.coerceAtLeast(0)
        }

        try { activeAudioPlayer?.pause() } catch (_: Exception) {}
        activeAudioStopUi?.invoke()
        try { musicPlayer?.release() } catch (_: Exception) {}
        musicPlayer = null
        musicPlaying = false
        musicDurationMs = 0

        currentTrackFile = file
        currentTrackTitle = file.name
        syncMiniPlayerState("Loading…")

        bgExec.submit {
            try {
                val mp = MediaPlayer().apply {
                    setAudioAttributes(
                        android.media.AudioAttributes.Builder()
                            .setContentType(android.media.AudioAttributes.CONTENT_TYPE_MUSIC)
                            .setUsage(android.media.AudioAttributes.USAGE_MEDIA)
                            .build()
                    )
                }
                java.io.FileInputStream(file).use { fis -> mp.setDataSource(fis.fd) }
                mp.prepare()
                val v = effectiveMediaVolume()
                mp.setVolume(v, v)
                val dur = mp.duration.coerceAtLeast(0)
                mp.setOnCompletionListener {
                    mainHandler.post {
                        musicPlaying = false
                        if (musicLoopMode == "one" && currentTrackFile != null) {
                            playMusicTrack(currentTrackFile!!)
                        } else if (!stepMusicTrack(1, auto = true)) {
                            syncMiniPlayerState()
                        }
                    }
                }
                mainHandler.post {
                    musicPlayer = mp
                    musicDurationMs = dur
                    mp.start()
                    musicPlaying = true
                    syncMiniPlayerState()
                    startMiniTicker()
                }
            } catch (e: Exception) {
                mainHandler.post {
                    musicPlaying = false
                    syncMiniPlayerState("Playback error")
                    Toast.makeText(activity, "Audio error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun toggleMusicPlayPause() {
        val mp = musicPlayer ?: run {
            if (musicQueue.isNotEmpty()) {
                val idx = musicIndex.coerceIn(0, musicQueue.lastIndex)
                playMusicTrack(musicQueue[idx])
            }
            return
        }
        try {
            if (mp.isPlaying) {
                mp.pause()
                musicPlaying = false
                syncMiniPlayerState()
            } else {
                val v = effectiveMediaVolume()
                mp.setVolume(v, v)
                mp.start()
                musicPlaying = true
                syncMiniPlayerState()
                startMiniTicker()
            }
        } catch (_: Exception) {}
    }

    private fun stepMusicTrack(delta: Int, auto: Boolean = false): Boolean {
        if (musicQueue.isEmpty()) return false
        if (musicShuffle && musicQueue.size > 1) {
            val candidates = musicQueue.indices.filter { it != musicIndex }
            val pick = candidates[(Math.random() * candidates.size).toInt().coerceIn(0, candidates.lastIndex)]
            playMusicTrack(musicQueue[pick])
            return true
        }
        val nextIdx = musicIndex + delta
        if (nextIdx < 0 || nextIdx >= musicQueue.size) {
            if ((!auto || musicLoopMode == "all") && musicQueue.size > 1) {
                val wrapped = if (nextIdx < 0) musicQueue.lastIndex else 0
                playMusicTrack(musicQueue[wrapped])
                return true
            }
            return false
        }
        playMusicTrack(musicQueue[nextIdx])
        return true
    }

    private fun seekMusicByMs(deltaMs: Int) {
        val mp = musicPlayer ?: return
        try {
            val target = (mp.currentPosition + deltaMs).coerceIn(0, musicDurationMs.coerceAtLeast(0))
            mp.seekTo(target)
            syncMiniPlayerProgress()
            updateSystemMediaSession()
        } catch (_: Exception) {}
    }

    private fun ensureMediaSession(): android.media.session.MediaSession {
        mediaSession?.let { return it }
        val appCtx = activity.applicationContext
        val nm = appCtx.getSystemService(Context.NOTIFICATION_SERVICE) as android.app.NotificationManager
        val ch = android.app.NotificationChannel(
            "Atmosphere_media",
            "Media Playback",
            android.app.NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Playback controls for workspace audio"
            setShowBadge(false)
        }
        nm.createNotificationChannel(ch)

        if (mediaActionReceiver == null) {
            val rx = object : android.content.BroadcastReceiver() {
                override fun onReceive(ctx: Context?, intent: android.content.Intent?) {
                    when (intent?.action) {
                        "com.laikaxvi.atmosphere.MEDIA_PREV" -> mainHandler.post { stepMusicTrack(-1) }
                        "com.laikaxvi.atmosphere.MEDIA_PLAY_PAUSE" -> mainHandler.post { toggleMusicPlayPause() }
                        "com.laikaxvi.atmosphere.MEDIA_NEXT" -> mainHandler.post { stepMusicTrack(1) }
                        "com.laikaxvi.atmosphere.MEDIA_STOP" -> mainHandler.post { stopMusicPlayer() }
                    }
                }
            }
            val filter = android.content.IntentFilter().apply {
                addAction("com.laikaxvi.atmosphere.MEDIA_PREV")
                addAction("com.laikaxvi.atmosphere.MEDIA_PLAY_PAUSE")
                addAction("com.laikaxvi.atmosphere.MEDIA_NEXT")
                addAction("com.laikaxvi.atmosphere.MEDIA_STOP")
            }
            ContextCompat.registerReceiver(appCtx, rx, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
            mediaActionReceiver = rx
        }

        val session = android.media.session.MediaSession(appCtx, "AtmosphereMedia").apply {
            setCallback(object : android.media.session.MediaSession.Callback() {
                override fun onPlay() {
                    mainHandler.post { if (!musicPlaying) toggleMusicPlayPause() }
                }
                override fun onPause() {
                    mainHandler.post { if (musicPlaying) toggleMusicPlayPause() }
                }
                override fun onSkipToPrevious() {
                    mainHandler.post { stepMusicTrack(-1) }
                }
                override fun onSkipToNext() {
                    mainHandler.post { stepMusicTrack(1) }
                }
                override fun onSeekTo(pos: Long) {
                    mainHandler.post {
                        try {
                            musicPlayer?.seekTo(pos.toInt().coerceIn(0, musicDurationMs.coerceAtLeast(0)))
                            syncMiniPlayerProgress()
                            updateSystemMediaSession()
                        } catch (_: Exception) {}
                    }
                }
                override fun onStop() {
                    mainHandler.post { stopMusicPlayer() }
                }
            })
        }
        mediaSession = session
        return session
    }

    private fun updateSystemMediaSession() {
        val appCtx = activity.applicationContext
        val nm = appCtx.getSystemService(Context.NOTIFICATION_SERVICE) as android.app.NotificationManager
        if (currentTrackTitle.isEmpty()) {
            mediaSession?.let { s ->
                try {
                    s.setPlaybackState(
                        android.media.session.PlaybackState.Builder()
                            .setState(android.media.session.PlaybackState.STATE_STOPPED, 0L, 0f)
                            .build()
                    )
                    s.isActive = false
                } catch (_: Exception) {}
            }
            nm.cancel(4102)
            return
        }

        val session = ensureMediaSession()
        val metaObj = currentTrackFile?.let { audioMetaCache[it.absolutePath] }
        val shownTitle = metaObj?.title ?: currentTrackTitle
        val shownArtist = metaObj?.artist ?: "Atmosphere"
        val dur = musicDurationMs.toLong().coerceAtLeast(0L)
        val pos = try { (musicPlayer?.currentPosition ?: 0).toLong().coerceAtLeast(0L) } catch (_: Exception) { 0L }

        val mdBuilder = android.media.MediaMetadata.Builder()
            .putString(android.media.MediaMetadata.METADATA_KEY_TITLE, shownTitle)
            .putString(android.media.MediaMetadata.METADATA_KEY_ARTIST, shownArtist)
            .putLong(android.media.MediaMetadata.METADATA_KEY_DURATION, dur)
        metaObj?.art?.let { art ->
            mdBuilder.putBitmap(android.media.MediaMetadata.METADATA_KEY_ALBUM_ART, art)
            mdBuilder.putBitmap(android.media.MediaMetadata.METADATA_KEY_DISPLAY_ICON, art)
        }
        session.setMetadata(mdBuilder.build())

        val actions = android.media.session.PlaybackState.ACTION_PLAY or
            android.media.session.PlaybackState.ACTION_PAUSE or
            android.media.session.PlaybackState.ACTION_PLAY_PAUSE or
            android.media.session.PlaybackState.ACTION_SKIP_TO_PREVIOUS or
            android.media.session.PlaybackState.ACTION_SKIP_TO_NEXT or
            android.media.session.PlaybackState.ACTION_SEEK_TO or
            android.media.session.PlaybackState.ACTION_STOP

        val stateCode = if (musicPlaying) {
            android.media.session.PlaybackState.STATE_PLAYING
        } else {
            android.media.session.PlaybackState.STATE_PAUSED
        }
        session.setPlaybackState(
            android.media.session.PlaybackState.Builder()
                .setActions(actions)
                .setState(stateCode, pos, if (musicPlaying) 1.0f else 0f)
                .build()
        )
        session.isActive = true

        fun actionPi(action: String, reqCode: Int): android.app.PendingIntent {
            val intent = android.content.Intent(action).setPackage(appCtx.packageName)
            return android.app.PendingIntent.getBroadcast(
                appCtx,
                reqCode,
                intent,
                android.app.PendingIntent.FLAG_UPDATE_CURRENT or android.app.PendingIntent.FLAG_IMMUTABLE
            )
        }

        val openPi = android.app.PendingIntent.getActivity(
            appCtx,
            4100,
            android.content.Intent(appCtx, MainActivity::class.java).apply {
                flags = android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP or android.content.Intent.FLAG_ACTIVITY_CLEAR_TOP
            },
            android.app.PendingIntent.FLAG_UPDATE_CURRENT or android.app.PendingIntent.FLAG_IMMUTABLE
        )

        val playPauseIcon = if (musicPlaying) android.R.drawable.ic_media_pause else android.R.drawable.ic_media_play
        val playPauseLabel = if (musicPlaying) "Pause" else "Play"

        @Suppress("DEPRECATION")
        val notif = android.app.Notification.Builder(appCtx, "Atmosphere_media")
            .setSmallIcon(playPauseIcon)
            .setContentTitle(shownTitle)
            .setContentText(shownArtist)
            .setContentIntent(openPi)
            .setOnlyAlertOnce(true)
            .setOngoing(musicPlaying)
            .setVisibility(android.app.Notification.VISIBILITY_PUBLIC)
            .apply { metaObj?.art?.let { setLargeIcon(it) } }
            .addAction(android.R.drawable.ic_media_previous, "Previous", actionPi("com.laikaxvi.atmosphere.MEDIA_PREV", 4101))
            .addAction(playPauseIcon, playPauseLabel, actionPi("com.laikaxvi.atmosphere.MEDIA_PLAY_PAUSE", 4102))
            .addAction(android.R.drawable.ic_media_next, "Next", actionPi("com.laikaxvi.atmosphere.MEDIA_NEXT", 4103))
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Stop", actionPi("com.laikaxvi.atmosphere.MEDIA_STOP", 4104))
            .setStyle(
                android.app.Notification.MediaStyle()
                    .setMediaSession(session.sessionToken)
                    .setShowActionsInCompactView(0, 1, 2)
            )
            .build()
        try { nm.notify(4102, notif) } catch (_: Exception) {}
    }

    private fun stopMusicPlayer() {
        miniTicker?.let { mainHandler.removeCallbacks(it) }
        try { musicPlayer?.stop() } catch (_: Exception) {}
        try { musicPlayer?.release() } catch (_: Exception) {}
        musicPlayer = null
        musicPlaying = false
        musicDurationMs = 0
        currentTrackTitle = ""
        currentTrackFile = null
        syncMiniPlayerState()
    }

    private fun videoHasVisualTrack(f: File): Boolean {
        val size = f.length()
        if (size <= 0L) return false
        val ext = f.extension.lowercase(Locale.US)
        try {
            java.io.RandomAccessFile(f, "r").use { raf ->
                val headLen = minOf(131072L, size).toInt()
                val head = ByteArray(headLen)
                raf.readFully(head)
                val tail = if (size > 131072L) {
                    val tailStart = maxOf(0L, size - 131072L)
                    val tailLen = (size - tailStart).toInt()
                    raf.seek(tailStart)
                    ByteArray(tailLen).also { raf.readFully(it) }
                } else {
                    ByteArray(0)
                }
                fun containsBytes(hay: ByteArray, needle: ByteArray): Boolean {
                    if (needle.isEmpty() || hay.size < needle.size) return false
                    outer@ for (i in 0..(hay.size - needle.size)) {
                        for (j in needle.indices) {
                            if (hay[i + j] != needle[j]) continue@outer
                        }
                        return true
                    }
                    return false
                }
                fun anyContains(needle: ByteArray) = containsBytes(head, needle) || containsBytes(tail, needle)
                if (ext == "mp4" || ext == "m4v" || ext == "mov") {
                    val hasV = anyContains("vmhd".toByteArray(Charsets.US_ASCII)) || anyContains("vide".toByteArray(Charsets.US_ASCII))
                    val hasA = anyContains("smhd".toByteArray(Charsets.US_ASCII)) || anyContains("soun".toByteArray(Charsets.US_ASCII))
                    if (hasA && !hasV) return false
                } else if (ext == "webm" || ext == "mkv") {
                    val vTag = byteArrayOf(0x83.toByte(), 0x81.toByte(), 0x01.toByte())
                    val aTag = byteArrayOf(0x83.toByte(), 0x81.toByte(), 0x02.toByte())
                    if (anyContains(aTag) && !anyContains(vTag)) return false
                }
            }
        } catch (_: Exception) {
        }
        return true
    }

    private fun fbCategoryOf(f: File): String {
        val ext = f.extension.lowercase(Locale.US)
        return when (ext) {
            "png", "jpg", "jpeg", "webp", "gif", "bmp", "ico", "heic", "heif", "tiff", "tif" -> "images"
            "mp3", "wav", "ogg", "m4a", "aac", "flac", "opus", "amr", "aiff", "wma", "mid", "midi", "mka" -> "audio"
            "mp4", "webm", "mov", "mkv", "avi", "3gp", "m4v" -> if (videoHasVisualTrack(f)) "video" else "audio"
            else -> "files"
        }
    }

    private fun fbFormatSize(bytes: Long): String {
        return when {
            bytes < 1024L -> "$bytes B"
            bytes < 1024L * 1024L -> String.format(Locale.US, "%.1f KB", bytes / 1024.0)
            else -> String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
        }
    }

    private fun fbGuessMime(f: File): String {
        return when (f.extension.lowercase(Locale.US)) {
            "png" -> "image/png"
            "jpg", "jpeg" -> "image/jpeg"
            "webp" -> "image/webp"
            "gif" -> "image/gif"
            "bmp" -> "image/bmp"
            "heic", "heif" -> "image/heic"
            "mp3" -> "audio/mpeg"
            "wav" -> "audio/wav"
            "ogg", "opus" -> "audio/ogg"
            "m4a" -> "audio/mp4"
            "aac" -> "audio/aac"
            "flac" -> "audio/flac"
            "amr" -> "audio/amr"
            "mp4", "m4v" -> "video/mp4"
            "webm" -> "video/webm"
            "mov" -> "video/quicktime"
            "mkv" -> "video/x-matroska"
            "avi" -> "video/x-msvideo"
            "3gp" -> "video/3gpp"
            "json" -> "application/json"
            "md", "txt", "kt", "java", "py", "js", "ts", "html", "css", "xml", "sh", "c", "cpp", "h" -> "text/plain"
            else -> "application/octet-stream"
        }
    }

    private fun attachFileFromBrowser(f: File) {
        if (!f.exists() || !f.isFile) return
        if (f.length() > 250L * 1024L * 1024L) {
            Toast.makeText(activity, "File too large to attach (>250 MB).", Toast.LENGTH_SHORT).show()
            return
        }
        val mime = fbGuessMime(f)
        addPickedAttachmentFile(f.name, mime, f)
        Toast.makeText(activity, "Attached ${f.name} to chat", Toast.LENGTH_SHORT).show()
    }

    private fun saveFileToDownloads(f: File) {
        if (!f.exists() || !f.isFile) return
        bgExec.submit {
            try {
                val mime = fbGuessMime(f)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val values = android.content.ContentValues().apply {
                        put(android.provider.MediaStore.Downloads.DISPLAY_NAME, f.name)
                        put(android.provider.MediaStore.Downloads.MIME_TYPE, mime)
                        put(android.provider.MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/Atmosphere")
                    }
                    val resolver = activity.contentResolver
                    val uri = resolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                        ?: throw IllegalStateException("MediaStore rejected download")
                    resolver.openOutputStream(uri)?.use { out ->
                        f.inputStream().use { inp -> inp.copyTo(out, 64 * 1024) }
                    } ?: throw IllegalStateException("Could not open Downloads stream")
                } else {
                    @Suppress("DEPRECATION")
                    val dlDir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "Atmosphere").apply { mkdirs() }
                    val dst = File(dlDir, f.name)
                    f.inputStream().use { inp -> java.io.FileOutputStream(dst).use { out -> inp.copyTo(out, 64 * 1024) } }
                }
                mainHandler.post {
                    Toast.makeText(activity, "Saved to Downloads/Atmosphere/${f.name}", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                mainHandler.post {
                    Toast.makeText(activity, "Save failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun saveStreamToDownloads(fileName: String, mime: String, subPath: String = "Atmosphere", writer: (java.io.OutputStream) -> Unit): android.net.Uri? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val cleanSub = subPath.trim('/').ifBlank { "Atmosphere" }
            val values = android.content.ContentValues().apply {
                put(android.provider.MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(android.provider.MediaStore.Downloads.MIME_TYPE, mime)
                put(android.provider.MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$cleanSub")
            }
            val resolver = activity.contentResolver
            val uri = resolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("MediaStore rejected download")
            resolver.openOutputStream(uri)?.use { out -> writer(out) }
                ?: throw IllegalStateException("Could not open Downloads stream")
            uri
        } else {
            @Suppress("DEPRECATION")
            val dlDir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), subPath.trim('/')).apply { mkdirs() }
            val dst = File(dlDir, fileName)
            java.io.FileOutputStream(dst).use { out -> writer(out) }
            android.net.Uri.fromFile(dst)
        }
    }

    private fun exportFolderAsZipToDownloads(dir: File, shareAfter: Boolean = false) {
        if (!dir.exists() || !dir.isDirectory) return
        val safeStem = dir.name.trimStart('.').ifBlank { "folder" }.replace(Regex("[^A-Za-z0-9._-]"), "_")
        val stamp = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", java.util.Locale.US).format(java.util.Date())
        val zipName = "${safeStem}-${stamp}.zip"
        Toast.makeText(activity, "Zipping ${dir.name}…", Toast.LENGTH_SHORT).show()
        bgExec.submit {
            try {
                var fileCount = 0
                var totalBytes = 0L
                val rootCanon = dir.canonicalFile
                val uri = saveStreamToDownloads(zipName, "application/zip", "Atmosphere") { rawOut ->
                    java.util.zip.ZipOutputStream(java.io.BufferedOutputStream(rawOut, 64 * 1024)).use { zos ->
                        dir.walkTopDown().onFail { _, _ -> }.forEach { f ->
                            if (!f.isFile) return@forEach
                            val canon = try { f.canonicalFile } catch (_: Exception) { return@forEach }
                            if (!canon.path.startsWith(rootCanon.path + File.separator)) return@forEach
                            val rel = try { canon.relativeTo(rootCanon).path.replace(File.separatorChar, '/') } catch (_: Exception) { return@forEach }
                            val entryName = "${dir.name}/$rel"
                            zos.putNextEntry(java.util.zip.ZipEntry(entryName))
                            try {
                                f.inputStream().use { inp -> inp.copyTo(zos, 64 * 1024) }
                                fileCount++
                                totalBytes += f.length()
                            } finally {
                                zos.closeEntry()
                            }
                        }
                    }
                }
                mainHandler.post {
                    val sizeLabel = fbFormatSize(totalBytes)
                    Toast.makeText(
                        activity,
                        "Exported $fileCount files ($sizeLabel) → Downloads/Atmosphere/$zipName",
                        Toast.LENGTH_LONG
                    ).show()
                    if (shareAfter && uri != null) {
                        try {
                            val send = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                                type = "application/zip"
                                putExtra(android.content.Intent.EXTRA_STREAM, uri)
                                addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
                            }
                            activity.startActivity(android.content.Intent.createChooser(send, "Share $zipName"))
                        } catch (se: Exception) {
                            Toast.makeText(activity, "Saved to Downloads, share failed: ${se.message}", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            } catch (e: Exception) {
                mainHandler.post {
                    Toast.makeText(activity, "Export failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun copyFolderToDownloads(dir: File) {
        if (!dir.exists() || !dir.isDirectory) return
        val destFolderName = dir.name.ifBlank { "export" }
        Toast.makeText(activity, "Copying ${dir.name} to Downloads…", Toast.LENGTH_SHORT).show()
        bgExec.submit {
            try {
                var copied = 0
                var failed = 0
                val rootCanon = dir.canonicalFile
                dir.walkTopDown().onFail { _, _ -> }.forEach { f ->
                    if (!f.isFile) return@forEach
                    try {
                        val canon = f.canonicalFile
                        if (!canon.path.startsWith(rootCanon.path + File.separator)) return@forEach
                        val relParent = canon.parentFile?.let {
                            if (it == rootCanon) "" else it.relativeTo(rootCanon).path.replace(File.separatorChar, '/')
                        }.orEmpty()
                        val sub = if (relParent.isEmpty()) "Atmosphere/$destFolderName" else "Atmosphere/$destFolderName/$relParent"
                        saveStreamToDownloads(f.name, fbGuessMime(f), sub) { out ->
                            f.inputStream().use { inp -> inp.copyTo(out, 64 * 1024) }
                        }
                        copied++
                    } catch (_: Exception) {
                        failed++
                    }
                }
                mainHandler.post {
                    val extra = if (failed > 0) " ($failed skipped)" else ""
                    Toast.makeText(
                        activity,
                        "Copied $copied files$extra → Downloads/Atmosphere/$destFolderName",
                        Toast.LENGTH_LONG
                    ).show()
                }
            } catch (e: Exception) {
                mainHandler.post {
                    Toast.makeText(activity, "Copy failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun shareWorkspaceFile(file: File, rootDir: File) {
        if (!file.exists() || !file.isFile) return
        try {
            val docId = WorkspaceDocumentsProvider.docIdFor(rootDir, file)
            val uri = android.provider.DocumentsContract.buildDocumentUri("${activity.packageName}.documents", docId)
            val send = android.content.Intent(android.content.Intent.ACTION_SEND).apply {
                type = fbGuessMime(file)
                putExtra(android.content.Intent.EXTRA_STREAM, uri)
                addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            activity.startActivity(android.content.Intent.createChooser(send, "Share ${file.name}"))
        } catch (e: Exception) {
            Toast.makeText(activity, "Share failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun promptRenameFile(f: File, onChanged: () -> Unit) {
        val inp = styledInput("New name", f.name)
        val wrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(10), dp(18), dp(4))
            addView(inp)
        }
        AlertDialog.Builder(activity)
            .setTitle("Rename ${f.name}")
            .setView(wrap)
            .setPositiveButton("Rename") { _, _ ->
                val nn = inp.text?.toString()?.trim()?.replace('/', '_')?.replace('\\', '_').orEmpty()
                if (nn.isBlank() || nn == f.name) return@setPositiveButton
                val dst = File(f.parentFile ?: return@setPositiveButton, nn)
                if (dst.exists()) {
                    Toast.makeText(activity, "A file named \"$nn\" already exists", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                if (f.renameTo(dst)) {
                    Toast.makeText(activity, "Renamed to $nn", Toast.LENGTH_SHORT).show()
                    onChanged()
                } else {
                    Toast.makeText(activity, "Rename failed", Toast.LENGTH_SHORT).show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun openFileBrowserItem(f: File, rootDir: File, onChanged: () -> Unit) {
        if (!f.exists() || !f.isFile) return
        val cat = fbCategoryOf(f)
        val rel = try { f.relativeTo(rootDir).path.ifEmpty { f.name } } catch (_: Exception) { f.name }
        fun addActionRow(container: LinearLayout, dlgRef: () -> AlertDialog?) {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(10)
                }
            }
            row.addView(uiBtn("Save to Downloads") {
                saveFileToDownloads(f)
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) } })
            row.addView(uiBtn("Rename") {
                dlgRef()?.dismiss()
                promptRenameFile(f, onChanged)
            }.apply { layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f) })
            container.addView(row)
            if (VoiceEngine.isAudioFile(f.name)) {
                val trainBtn = uiBtn("Train Voice on This Clip", primary = true) {
                    dlgRef()?.dismiss()
                    Toast.makeText(activity, "Training voice on ${f.name}…", Toast.LENGTH_SHORT).show()
                    bgExec.submit {
                        val voice = VoiceEngine.shared(activity)
                        val (ok, msg) = voice.trainVoice(listOf(f))
                        mainHandler.post {
                            Toast.makeText(activity, if (ok) "Voice trained on ${f.name}" else msg.take(140), Toast.LENGTH_LONG).show()
                        }
                    }
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        topMargin = dp(6)
                    }
                }
                container.addView(trainBtn)
            }
            if (f.name.endsWith(".onnx", ignoreCase = true)) {
                val useOnnxBtn = uiBtn("Use as Offline Voice (.onnx)", primary = true) {
                    dlgRef()?.dismiss()
                    val voice = VoiceEngine.shared(activity)
                    voice.onnxModelPath = f.absolutePath
                    voice.onnxSpeakerId = 0
                    Toast.makeText(activity, "Active offline voice: ${f.name}", Toast.LENGTH_LONG).show()
                    voice.speak("Testing, testing. How do I sound now?")
                }.apply {
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        topMargin = dp(6)
                    }
                }
                container.addView(useOnnxBtn)
            }
        }
        when (cat) {
            "images" -> {
                bgExec.submit {
                    val bmp = try { BitmapFactory.decodeFile(f.absolutePath) } catch (_: Exception) { null }
                    mainHandler.post {
                        if (bmp != null) {
                            showImageLightbox(bmp, f.name)
                        } else {
                            Toast.makeText(activity, "Unable to decode image.", Toast.LENGTH_SHORT).show()
                        }
                    }
                }
            }
            "audio", "video" -> {
                val wrap = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(14), dp(12), dp(14), dp(10))
                }
                val mediaView = if (cat == "audio") {
                    buildAudioPlayerPill(f.name, f, null)
                } else {
                    buildVideoPlayerCard(f.name, f, null)
                }
                wrap.addView(mediaView)
                var dlg: AlertDialog? = null
                addActionRow(wrap) { dlg }
                dlg = AlertDialog.Builder(activity)
                    .setTitle(rel)
                    .setView(wrap)
                    .setPositiveButton("Attach to Chat") { _, _ -> attachFileFromBrowser(f) }
                    .setNegativeButton("Delete") { _, _ ->
                        AlertDialog.Builder(activity)
                            .setTitle("Delete ${f.name}?")
                            .setMessage("This cannot be undone.")
                            .setPositiveButton("Delete") { _, _ ->
                                if (f.delete()) onChanged()
                            }
                            .setNegativeButton("Cancel", null)
                            .show()
                    }
                    .setNeutralButton("Close", null)
                    .show()
            }
            else -> {
                val body = if (f.length() <= 256_000L) {
                    try { f.readText(Charsets.UTF_8).take(8000) } catch (e: Exception) { "Binary or unreadable file (${fbFormatSize(f.length())})" }
                } else {
                    "File size: ${fbFormatSize(f.length())}\nPath: ${f.absolutePath}"
                }
                val wrap = LinearLayout(activity).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(16), dp(10), dp(16), dp(8))
                }
                val msgScroll = ScrollView(activity).apply {
                    addView(TextView(activity).apply {
                        text = body
                        typeface = firaTypeface
                        setTextColor(palette.text)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                        setTextIsSelectable(true)
                    })
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(220))
                }
                wrap.addView(msgScroll)
                var dlg: AlertDialog? = null
                addActionRow(wrap) { dlg }
                dlg = AlertDialog.Builder(activity)
                    .setTitle(rel)
                    .setView(wrap)
                    .setPositiveButton("Attach to Chat") { _, _ -> attachFileFromBrowser(f) }
                    .setNegativeButton("Delete") { _, _ ->
                        AlertDialog.Builder(activity)
                            .setTitle("Delete ${f.name}?")
                            .setMessage("This cannot be undone.")
                            .setPositiveButton("Delete") { _, _ ->
                                if (f.delete()) onChanged()
                            }
                            .setNegativeButton("Cancel", null)
                            .show()
                    }
                    .setNeutralButton("Close", null)
                    .show()
            }
        }
    }

    private fun buildWorkspaceFilesTab(): View {
        val outer = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(2))
        }
        val ws = NodeForegroundService.liveRuntime?.agy?.workspaceDir
        @Suppress("DEPRECATION")
        val sharedRoot = try { Environment.getExternalStorageDirectory() } catch (_: Exception) { null }
        if (ws == null && sharedRoot == null) {
            outer.addView(TextView(activity).apply {
                text = "Storage not ready."
                typeface = uiTypeface
                setTextColor(palette.muted)
            })
            return outer
        }
        if (fbRootMode == "workspace" && ws == null) fbRootMode = "shared"

        val rootBar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val permBanner = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), dp(8), dp(10), dp(8))
            background = roundedBg(palette.bg, 10, palette.accent, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
            visibility = View.GONE
        }
        permBanner.addView(TextView(activity).apply {
            text = "Shared storage requires All Files Access"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        permBanner.addView(uiBtn("Grant", primary = true) { onRequestStorageAccess() })

        val controlsRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val searchBox = EditText(activity).apply {
            hint = "Search files and media"
            setText(fbQuery)
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            typeface = uiTypeface
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            isSingleLine = true
            setPadding(dp(10), dp(7), dp(10), dp(7))
            background = roundedBg(palette.bg, 9, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val filtersBtn = TextView(activity).apply {
            text = "Filters"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(10), dp(7), dp(10), dp(7))
            background = roundedBg(palette.bg, 9, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(6)
            }
        }
        val addBtn = TextView(activity).apply {
            text = "+"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            setPadding(dp(10), dp(4), dp(10), dp(5))
            background = roundedBg(palette.bg, 9, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(6)
            }
        }
        val refreshBtn = TextView(activity).apply {
            text = "↻"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setPadding(dp(10), dp(5), dp(10), dp(5))
            background = roundedBg(palette.bg, 9, palette.border, 1)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(6)
            }
        }
        controlsRow.addView(searchBox)
        controlsRow.addView(filtersBtn)
        controlsRow.addView(addBtn)
        controlsRow.addView(refreshBtn)

        val playlistScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val playlistRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        playlistScroll.addView(playlistRow)

        val crumbsScroll = HorizontalScrollView(activity).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
        }
        val crumbsRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        crumbsScroll.addView(crumbsRow)

        val headerWrap = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            visibility = if (fbHeaderCollapsed) View.GONE else View.VISIBLE
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        }
        headerWrap.addView(permBanner)
        headerWrap.addView(controlsRow)
        headerWrap.addView(playlistScroll)
        headerWrap.addView(crumbsScroll)

        val contentFrame = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            setBackgroundColor(Color.TRANSPARENT)
        }

        val fadePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = android.graphics.PorterDuffXfermode(android.graphics.PorterDuff.Mode.DST_IN)
        }
        val fadeWrap = object : FrameLayout(activity) {
            override fun dispatchDraw(canvas: Canvas) {
                val w = width.toFloat()
                val h = height.toFloat()
                if (w <= 0f || h <= 0f) {
                    super.dispatchDraw(canvas)
                    return
                }
                val fadePx = dp(24).toFloat().coerceAtMost(h * 0.18f)
                val save = canvas.saveLayer(0f, 0f, w, h, null)
                super.dispatchDraw(canvas)
                fadePaint.shader = LinearGradient(0f, 0f, 0f, fadePx, 0x00000000, 0xFF000000.toInt(), Shader.TileMode.CLAMP)
                canvas.drawRect(0f, 0f, w, fadePx, fadePaint)
                fadePaint.shader = LinearGradient(0f, h - fadePx, 0f, h, 0xFF000000.toInt(), 0x00000000, Shader.TileMode.CLAMP)
                canvas.drawRect(0f, h - fadePx, w, h, fadePaint)
                canvas.restoreToCount(save)
            }
        }.apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setBackgroundColor(Color.TRANSPARENT)
        }

        val listScroll = ScrollView(activity).apply {
            isVerticalFadingEdgeEnabled = false
            clipToPadding = false
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        val listCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(4), 0, dp(200))
        }
        listScroll.addView(listCol)

        val audioRecycler = RecyclerView(activity).apply {
            visibility = View.GONE
            isVerticalFadingEdgeEnabled = false
            layoutManager = LinearLayoutManager(activity)
            clipToPadding = false
            setPadding(0, dp(4), 0, dp(200))
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        fadeWrap.addView(listScroll)
        fadeWrap.addView(audioRecycler)

        var headerCollapsed = fbHeaderCollapsed
        fun setHeaderCollapsed(collapsed: Boolean) {
            if (headerCollapsed == collapsed) return
            headerCollapsed = collapsed
            fbHeaderCollapsed = collapsed
            try { android.transition.TransitionManager.beginDelayedTransition(outer) } catch (_: Exception) {}
            headerWrap.visibility = if (collapsed) View.GONE else View.VISIBLE
        }

        var pullStartY = 0f
        var trackingPull = false
        fun attachOverscrollReveal(target: View) {
            target.setOnTouchListener { v, ev ->
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        pullStartY = ev.y
                        trackingPull = !v.canScrollVertically(-1)
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (!v.canScrollVertically(-1)) {
                            if (!trackingPull) {
                                pullStartY = ev.y
                                trackingPull = true
                            } else if (headerCollapsed && (ev.y - pullStartY) > dp(22)) {
                                setHeaderCollapsed(false)
                            }
                        } else {
                            trackingPull = false
                        }
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        trackingPull = false
                    }
                }
                false
            }
        }
        attachOverscrollReveal(listScroll)
        attachOverscrollReveal(audioRecycler)

        listScroll.setOnScrollChangeListener { _, _, scrollY, _, oldScrollY ->
            val dy = scrollY - oldScrollY
            if (dy > dp(10) && scrollY > dp(36)) {
                setHeaderCollapsed(true)
            }
        }
        audioRecycler.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) {
                if (dy > dp(10) && rv.canScrollVertically(-1)) {
                    setHeaderCollapsed(true)
                }
            }
        })

        var deckRefs: MusicDeckRefs? = null
        deckRefs = buildMusicDeckCard {
            navigateSettingsPage("files")
        }
        browserMusicDeck = deckRefs
        val deckVisible = fbCategory == "audio" || currentTrackTitle.isNotEmpty()
        deckRefs.wrap.visibility = if (deckVisible) View.VISIBLE else View.GONE
        deckRefs.wrap.elevation = dp(8).toFloat()
        deckRefs.wrap.layoutParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM
        ).apply {
            bottomMargin = 0
        }
        syncMiniPlayerState()

        val deckBlur = createFrostedBackdropView(
            sourceView = fadeWrap,
            anchorView = deckRefs.wrap,
            radiusDp = 14
        ) { refresh ->
            listScroll.viewTreeObserver.addOnScrollChangedListener { refresh() }
            audioRecycler.addOnScrollListener(object : RecyclerView.OnScrollListener() {
                override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) { refresh() }
            })
        }

        contentFrame.addView(fadeWrap)
        contentFrame.addView(deckBlur)
        contentFrame.addView(deckRefs.wrap)

        outer.addView(headerWrap)
        outer.addView(contentFrame)

        fun renderBrowser() {
            val deckShown = fbCategory == "audio" || currentTrackTitle.isNotEmpty()
            deckRefs?.wrap?.visibility = if (deckShown) View.VISIBLE else View.GONE
            deckBlur.visibility = if (deckShown) View.VISIBLE else View.GONE
            val botPad = if (deckShown) dp(200) else dp(24)
            listCol.setPadding(0, dp(4), 0, botPad)
            audioRecycler.setPadding(0, dp(4), 0, botPad)
            val activeRoot = if (fbRootMode == "shared" && sharedRoot != null) sharedRoot else (ws ?: sharedRoot!!)
            val needsStoragePerm = fbRootMode == "shared" &&
                Build.VERSION.SDK_INT >= 30 &&
                !Environment.isExternalStorageManager()
            permBanner.visibility = if (needsStoragePerm) View.VISIBLE else View.GONE

            rootBar.removeAllViews()
            val roots = listOfNotNull(
                ws?.let { "workspace" to "Workspace" },
                sharedRoot?.let { "shared" to "Shared Storage" }
            )
            roots.forEachIndexed { idx, (key, label) ->
                val active = fbRootMode == key
                rootBar.addView(TextView(activity).apply {
                    text = label
                    typeface = uiTypeface
                    setTextColor(if (active) palette.accent else palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    gravity = Gravity.CENTER
                    setPadding(dp(12), dp(8), dp(12), dp(8))
                    background = roundedBg(palette.bg, 9, if (active) palette.accent else palette.border, if (active) 2 else 1)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (idx > 0) marginStart = dp(8)
                    }
                    setOnClickListener {
                        if (fbRootMode != key) {
                            fbRootMode = key
                            fbRelPath = ""
                            renderBrowser()
                        }
                    }
                })
            }

            val activeFilterCount = (if (fbCategory != "all") 1 else 0) +
                (if (fbRootMode == "shared") 1 else 0) +
                (if (fbSortMode != "custom") 1 else 0)
            filtersBtn.text = if (activeFilterCount > 0) "Filters ($activeFilterCount)" else "Filters"
            filtersBtn.setTextColor(if (activeFilterCount > 0) palette.accent else palette.text)
            filtersBtn.background = roundedBg(
                palette.bg,
                9,
                if (activeFilterCount > 0) palette.accent else palette.border,
                if (activeFilterCount > 0) 2 else 1
            )
            filtersBtn.setOnClickListener {
                val sortLabel = when (fbSortMode) {
                    "alpha" -> "Alphabetical"
                    "date" -> "Addition Date"
                    "artist" -> "Artist"
                    else -> "Custom Order"
                }
                val opts = mutableListOf(
                    "all" to "Category: All",
                    "media" to "Category: Media",
                    "images" to "Category: Images",
                    "audio" to "Category: Audio",
                    "video" to "Category: Video",
                    "files" to "Category: Files",
                    "__sort_by__" to "Sort by: $sortLabel",
                    "__toggle_view__" to if (fbGridMode) "View: Switch to List" else "View: Switch to Grid"
                )
                if (ws != null && sharedRoot != null) {
                    opts.add("__toggle_root__" to if (fbRootMode == "shared") "Location: Switch to Workspace" else "Location: Switch to Shared Storage")
                }
                val labels = opts.map { (k, label) ->
                    if (k == fbCategory) "✓ $label" else label
                }.toTypedArray()
                AlertDialog.Builder(activity)
                    .setTitle("Filters")
                    .setItems(labels) { _, idx ->
                        when (val picked = opts[idx].first) {
                            "__toggle_view__" -> {
                                fbGridMode = !fbGridMode
                                renderBrowser()
                            }
                            "__toggle_root__" -> {
                                fbRootMode = if (fbRootMode == "shared") "workspace" else "shared"
                                fbRelPath = ""
                                renderBrowser()
                            }
                            "__sort_by__" -> {
                                val sortOpts = listOf(
                                    "alpha" to "Alphabetically (A–Z)",
                                    "date" to "Addition Date (Newest)",
                                    "artist" to "Artist (A–Z)",
                                    "custom" to "Custom / Drag Order"
                                )
                                val sortLabels = sortOpts.map { (k, l) ->
                                    if (k == fbSortMode) "✓ $l" else l
                                }.toTypedArray()
                                AlertDialog.Builder(activity)
                                    .setTitle("Sort by:")
                                    .setItems(sortLabels) { _, sIdx ->
                                        fbSortMode = sortOpts[sIdx].first
                                        prefs.edit().putString("fb_sort_mode", fbSortMode).apply()
                                        renderBrowser()
                                    }
                                    .show()
                            }
                            else -> {
                                fbCategory = picked
                                renderBrowser()
                            }
                        }
                    }
                    .show()
            }

            val currentDir = if (fbRelPath.isEmpty()) activeRoot else File(activeRoot, fbRelPath)
            val safeDir = if (currentDir.exists() && currentDir.isDirectory) currentDir else {
                fbRelPath = ""
                activeRoot
            }
            addBtn.setOnClickListener {
                val actions = arrayOf("Import Files from Device (up to 250 MB)", "New Folder")
                AlertDialog.Builder(activity)
                    .setTitle("Add to ${if (fbRelPath.isEmpty()) "/" else fbRelPath}")
                    .setItems(actions) { _, which ->
                        when (which) {
                            0 -> onImportToWorkspace(safeDir) { renderBrowser() }
                            1 -> {
                                val inp = styledInput("Folder name")
                                val w = LinearLayout(activity).apply {
                                    orientation = LinearLayout.VERTICAL
                                    setPadding(dp(18), dp(10), dp(18), dp(4))
                                    addView(inp)
                                }
                                AlertDialog.Builder(activity)
                                    .setTitle("New Folder")
                                    .setView(w)
                                    .setPositiveButton("Create") { _, _ ->
                                        val nm = inp.text?.toString()?.trim()?.replace('/', '_')?.replace('\\', '_').orEmpty()
                                        if (nm.isBlank()) return@setPositiveButton
                                        val dir = File(safeDir, nm)
                                        if (dir.mkdirs() || dir.isDirectory) {
                                            Toast.makeText(activity, "Created $nm/", Toast.LENGTH_SHORT).show()
                                            renderBrowser()
                                        } else {
                                            Toast.makeText(activity, "Could not create folder", Toast.LENGTH_SHORT).show()
                                        }
                                    }
                                    .setNegativeButton("Cancel", null)
                                    .show()
                            }
                        }
                    }
                    .show()
            }

            crumbsRow.removeAllViews()
            if (fbRelPath.isNotEmpty()) {
                crumbsRow.addView(TextView(activity).apply {
                    text = "↑ Up"
                    typeface = uiTypeface
                    setTextColor(palette.accent)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    setPadding(dp(8), dp(4), dp(8), dp(4))
                    background = roundedBg(palette.bg, 7, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        marginEnd = dp(6)
                    }
                    setOnClickListener {
                        val parentRel = fbRelPath.substringBeforeLast('/', "")
                        fbRelPath = if (parentRel == fbRelPath) "" else parentRel
                        renderBrowser()
                    }
                })
            }
            val rootTitle = if (fbRootMode == "shared") "Shared Storage" else "Workspace"
            crumbsRow.addView(TextView(activity).apply {
                text = rootTitle
                typeface = uiTypeface
                setTextColor(if (fbRelPath.isEmpty()) palette.text else palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                setPadding(dp(6), dp(4), dp(6), dp(4))
                setOnClickListener {
                    if (fbRelPath.isNotEmpty()) {
                        fbRelPath = ""
                        renderBrowser()
                    }
                }
            })
            val segments = if (fbRelPath.isEmpty()) emptyList() else fbRelPath.split('/').filter { it.isNotEmpty() }
            var acc = ""
            segments.forEachIndexed { idx, seg ->
                acc = if (acc.isEmpty()) seg else "$acc/$seg"
                val targetAcc = acc
                crumbsRow.addView(TextView(activity).apply {
                    text = "›"
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    setPadding(dp(2), dp(4), dp(2), dp(4))
                })
                val isLast = idx == segments.lastIndex
                crumbsRow.addView(TextView(activity).apply {
                    text = seg
                    typeface = uiTypeface
                    setTextColor(if (isLast) palette.text else palette.accent)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                    setPadding(dp(6), dp(4), dp(6), dp(4))
                    setOnClickListener {
                        if (!isLast) {
                            fbRelPath = targetAcc
                            renderBrowser()
                        }
                    }
                })
            }

            listCol.removeAllViews()
            val q = fbQuery.trim().lowercase(Locale.US)
            val deepSearch = q.isNotEmpty() || fbCategory != "all"
            val rawItems = if (!deepSearch) {
                (safeDir.listFiles()?.toList() ?: emptyList())
                    .filter { it.name != "__pycache__" && !it.path.contains(".agents/pkg/root") }
            } else {
                safeDir.walkTopDown()
                    .maxDepth(3)
                    .onEnter { dir ->
                        val n = dir.name
                        n != "__pycache__" && n != ".git" && !dir.path.contains(".agents/pkg/root") &&
                            !dir.path.endsWith("/Android/data") && !dir.path.endsWith("/Android/obb")
                    }
                    .filter { it != safeDir }
                    .take(240)
                    .toList()
            }

            val filtered = rawItems.filter { item ->
                if (q.isNotEmpty() && !item.name.lowercase(Locale.US).contains(q)) return@filter false
                if (item.isDirectory) return@filter fbCategory == "all"
                val cat = fbCategoryOf(item)
                when (fbCategory) {
                    "all" -> true
                    "media" -> cat == "images" || cat == "audio" || cat == "video"
                    else -> cat == fbCategory
                }
            }.sortedWith(compareBy<File>({ !it.isDirectory }, { it.name.lowercase(Locale.US) })).take(160)

            if (filtered.isEmpty()) {
                listCol.addView(TextView(activity).apply {
                    text = if (needsStoragePerm) "Grant All Files Access above to browse Shared Storage." else "(empty)"
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    setPadding(dp(4), dp(14), dp(4), dp(8))
                })
                return
            }

            val dirs = filtered.filter { it.isDirectory }
            val allFiles = filtered.filter { it.isFile }
            ensurePlaylistsLoaded()
            val customArtistsJson = try {
                JSONObject(prefs.getString("ag_track_artists", "{}") ?: "{}")
            } catch (_: Exception) { JSONObject() }
            fun applyFileSort(list: List<File>, customOrderMap: Map<String, Int>?): List<File> {
                return when (fbSortMode) {
                    "alpha" -> list.sortedBy {
                        (audioMetaCache[it.absolutePath]?.title ?: it.nameWithoutExtension.ifBlank { it.name }).lowercase(Locale.US)
                    }
                    "date" -> list.sortedByDescending { it.lastModified() }
                    "artist" -> list.sortedBy { f ->
                        val cArt = customArtistsJson.optString(f.absolutePath).trim()
                        val mArt = audioMetaCache[f.absolutePath]?.artist?.trim().orEmpty()
                        val chosen = cArt.ifEmpty { mArt.ifEmpty { "zzz_unknown" } }
                        chosen.lowercase(Locale.US)
                    }
                    else -> if (customOrderMap != null) {
                        list.sortedBy { customOrderMap[it.absolutePath] ?: Int.MAX_VALUE }
                    } else list
                }
            }
            val files = if (fbCategory == "audio") {
                if (activePlaylistId != null) {
                    val pl = musicPlaylists.firstOrNull { it.id == activePlaylistId }
                    if (pl == null) {
                        activePlaylistId = null
                        val orderMap = loadAudioOrder().withIndex().associate { it.value to it.index }
                        applyFileSort(allFiles, orderMap)
                    } else {
                        val orderMap = pl.tracks.withIndex().associate { it.value to it.index }
                        applyFileSort(allFiles.filter { it.absolutePath in pl.tracks }, orderMap)
                    }
                } else {
                    val orderMap = loadAudioOrder().withIndex().associate { it.value to it.index }
                    applyFileSort(allFiles, orderMap)
                }
            } else {
                applyFileSort(allFiles, null)
            }

            if (fbCategory == "audio") {
                playlistScroll.visibility = View.VISIBLE
                playlistRow.removeAllViews()
                if (files.isNotEmpty()) {
                    playlistRow.addView(TextView(activity).apply {
                        text = "▶ Play All (${files.size})"
                        typeface = uiTypeface
                        setTextColor(palette.bg)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                        setPadding(dp(10), dp(5), dp(10), dp(5))
                        background = roundedBg(palette.accent, 8)
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            marginEnd = dp(6)
                        }
                        setOnClickListener {
                            playMusicTrack(files.first(), files)
                        }
                    })
                }
                fun addPlChip(label: String, selected: Boolean, onClick: () -> Unit, onLongClick: (() -> Unit)? = null) {
                    playlistRow.addView(TextView(activity).apply {
                        text = label
                        typeface = uiTypeface
                        setTextColor(if (selected) palette.accent else palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                        setPadding(dp(9), dp(5), dp(9), dp(5))
                        background = roundedBg(palette.bg, 8, if (selected) palette.accent else palette.border, if (selected) 2 else 1)
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            marginEnd = dp(6)
                        }
                        setOnClickListener { onClick() }
                        if (onLongClick != null) setOnLongClickListener { onLongClick(); true }
                    })
                }
                addPlChip("All Audio", activePlaylistId == null, {
                    activePlaylistId = null
                    renderBrowser()
                })
                for (pl in musicPlaylists) {
                    addPlChip("♪ ${pl.name} (${pl.tracks.size})", activePlaylistId == pl.id, {
                        activePlaylistId = pl.id
                        renderBrowser()
                    }, {
                        AlertDialog.Builder(activity)
                            .setTitle("Delete playlist \"${pl.name}\"?")
                            .setPositiveButton("Delete") { _, _ ->
                                musicPlaylists.removeAll { it.id == pl.id }
                                if (activePlaylistId == pl.id) activePlaylistId = null
                                savePlaylists()
                                renderBrowser()
                            }
                            .setNegativeButton("Cancel", null)
                            .show()
                    })
                }
                addPlChip("+ Playlist", false, {
                    val input = EditText(activity).apply {
                        hint = "Playlist name"
                        setSingleLine(true)
                    }
                    AlertDialog.Builder(activity)
                        .setTitle("New Playlist")
                        .setView(input)
                        .setPositiveButton("Create") { _, _ ->
                            val nm = input.text?.toString()?.trim().orEmpty()
                            if (nm.isNotEmpty()) {
                                val id = "pl_${System.currentTimeMillis()}"
                                musicPlaylists.add(MusicPlaylist(id, nm))
                                activePlaylistId = id
                                savePlaylists()
                                renderBrowser()
                            }
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                })
            } else {
                playlistScroll.visibility = View.GONE
            }

            fun bindItemActions(v: View, item: File) {
                v.setOnClickListener {
                    if (item.isDirectory) {
                        fbRelPath = try { item.relativeTo(activeRoot).path.replace('\\', '/') } catch (_: Exception) { fbRelPath }
                        renderBrowser()
                    } else if (fbCategory == "audio" && fbCategoryOf(item) == "audio") {
                        playMusicTrack(item, files)
                    } else {
                        openFileBrowserItem(item, activeRoot) { renderBrowser() }
                    }
                }
                if (item.isDirectory) {
                    v.setOnLongClickListener {
                        val opts = arrayOf(
                            "Export Folder as ZIP to Downloads",
                            "Copy Folder to Downloads/Atmosphere",
                            "Export & Share ZIP",
                            "Rename",
                            "Delete Folder"
                        )
                        AlertDialog.Builder(activity)
                            .setTitle(item.name)
                            .setItems(opts) { _, which ->
                                when (which) {
                                    0 -> exportFolderAsZipToDownloads(item, shareAfter = false)
                                    1 -> copyFolderToDownloads(item)
                                    2 -> exportFolderAsZipToDownloads(item, shareAfter = true)
                                    3 -> renameFileFromBrowser(item) { renderBrowser() }
                                    4 -> AlertDialog.Builder(activity)
                                        .setTitle("Delete folder ${item.name}?")
                                        .setMessage("All files inside ${item.name} will be permanently deleted.")
                                        .setPositiveButton("Delete") { _, _ ->
                                            if (item.deleteRecursively()) renderBrowser()
                                            else Toast.makeText(activity, "Failed to delete ${item.name}", Toast.LENGTH_SHORT).show()
                                        }
                                        .setNegativeButton("Cancel", null)
                                        .show()
                                }
                            }
                            .show()
                        true
                    }
                } else if (item.isFile) {
                    v.setOnLongClickListener {
                        val isAud = fbCategoryOf(item) == "audio"
                        val opts = if (isAud) {
                            arrayOf("Play in Mini-Player", "Open / Preview", "Save to Downloads", "Share", "Rename", "Add to Playlist", "Attach to Chat", "Delete")
                        } else {
                            arrayOf("Open / Preview", "Save to Downloads", "Share", "Rename", "Attach to Chat", "Delete")
                        }
                        AlertDialog.Builder(activity)
                            .setTitle(item.name)
                            .setItems(opts) { _, which ->
                                if (isAud) {
                                    when (which) {
                                        0 -> playMusicTrack(item, files)
                                        1 -> openFileBrowserItem(item, activeRoot) { renderBrowser() }
                                        2 -> saveFileToDownloads(item)
                                        3 -> shareWorkspaceFile(item, activeRoot)
                                        4 -> renameFileFromBrowser(item) { renderBrowser() }
                                        5 -> {
                                            ensurePlaylistsLoaded()
                                            if (musicPlaylists.isEmpty()) {
                                                Toast.makeText(activity, "Create a playlist first using + Playlist.", Toast.LENGTH_SHORT).show()
                                            } else {
                                                val names = musicPlaylists.map { it.name }.toTypedArray()
                                                AlertDialog.Builder(activity)
                                                    .setTitle("Add to Playlist")
                                                    .setItems(names) { _, pIdx ->
                                                        val pl = musicPlaylists[pIdx]
                                                        if (item.absolutePath !in pl.tracks) {
                                                            pl.tracks.add(item.absolutePath)
                                                            savePlaylists()
                                                        }
                                                        Toast.makeText(activity, "Added to ${pl.name}", Toast.LENGTH_SHORT).show()
                                                        renderBrowser()
                                                    }
                                                    .show()
                                            }
                                        }
                                        6 -> attachFileFromBrowser(item)
                                        7 -> AlertDialog.Builder(activity)
                                            .setTitle("Delete ${item.name}?")
                                            .setMessage("This cannot be undone.")
                                            .setPositiveButton("Delete") { _, _ ->
                                                if (item.delete()) renderBrowser()
                                            }
                                            .setNegativeButton("Cancel", null)
                                            .show()
                                    }
                                } else {
                                    when (which) {
                                        0 -> openFileBrowserItem(item, activeRoot) { renderBrowser() }
                                        1 -> saveFileToDownloads(item)
                                        2 -> shareWorkspaceFile(item, activeRoot)
                                        3 -> renameFileFromBrowser(item) { renderBrowser() }
                                        4 -> attachFileFromBrowser(item)
                                        5 -> AlertDialog.Builder(activity)
                                            .setTitle("Delete ${item.name}?")
                                            .setMessage("This cannot be undone.")
                                            .setPositiveButton("Delete") { _, _ ->
                                                if (item.delete()) renderBrowser()
                                            }
                                            .setNegativeButton("Cancel", null)
                                            .show()
                                    }
                                }
                            }
                            .show()
                        true
                    }
                }
            }

            for (dir in dirs) {
                val relName = try { dir.relativeTo(safeDir).path } catch (_: Exception) { dir.name }
                val row = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(10), dp(9), dp(10), dp(9))
                    background = roundedBg(palette.bg, 9, palette.border, 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(6)
                    }
                }
                row.addView(TextView(activity).apply {
                    text = "📁  $relName"
                    typeface = uiTypeface
                    setTextColor(palette.accent)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                    maxLines = 1
                    ellipsize = TextUtils.TruncateAt.END
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                row.addView(TextView(activity).apply {
                    text = "DIR"
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                bindItemActions(row, dir)
                listCol.addView(row)
            }

            if (fbCategory == "audio" && files.isNotEmpty()) {
                listScroll.visibility = View.GONE
                audioRecycler.visibility = View.VISIBLE
                val ordered = files.toMutableList()
                var helperRef: androidx.recyclerview.widget.ItemTouchHelper? = null

                class AudioRowVH(
                    val row: LinearLayout,
                    val artNote: TextView,
                    val artIv: ImageView,
                    val titleTv: TextView,
                    val artistTv: TextView,
                    val durTv: TextView,
                    val dragHandle: TextView
                ) : RecyclerView.ViewHolder(row)

                val adapter = object : RecyclerView.Adapter<AudioRowVH>() {
                    override fun getItemCount() = ordered.size

                    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): AudioRowVH {
                        val row = LinearLayout(activity).apply {
                            orientation = LinearLayout.HORIZONTAL
                            gravity = Gravity.CENTER_VERTICAL
                            setPadding(dp(10), dp(8), dp(10), dp(8))
                            layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                bottomMargin = dp(6)
                            }
                        }
                        val artBox = FrameLayout(activity).apply {
                            background = roundedBg(withAlpha(palette.accent, 0.16f), 8, withAlpha(palette.accent, 0.28f), 1)
                            clipToOutline = true
                            layoutParams = LinearLayout.LayoutParams(dp(46), dp(46)).apply { marginEnd = dp(10) }
                        }
                        val artNote = TextView(activity).apply {
                            text = "♪"
                            typeface = uiTypeface
                            setTextColor(palette.accent)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
                            gravity = Gravity.CENTER
                            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                        }
                        val artIv = ImageView(activity).apply {
                            scaleType = ImageView.ScaleType.CENTER_CROP
                            visibility = View.GONE
                            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                        }
                        artBox.addView(artNote)
                        artBox.addView(artIv)

                        val textCol = LinearLayout(activity).apply {
                            orientation = LinearLayout.VERTICAL
                            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                                marginEnd = dp(8)
                            }
                        }
                        val titleTv = TextView(activity).apply {
                            typeface = uiTypeface
                            setTypeface(uiTypeface, Typeface.BOLD)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                            maxLines = 1
                            ellipsize = TextUtils.TruncateAt.END
                        }
                        val artistTv = TextView(activity).apply {
                            typeface = uiTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            maxLines = 1
                            ellipsize = TextUtils.TruncateAt.END
                        }
                        textCol.addView(titleTv)
                        textCol.addView(artistTv)

                        val durTv = TextView(activity).apply {
                            typeface = firaTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            setPadding(0, 0, dp(6), 0)
                        }
                        val dragHandle = TextView(activity).apply {
                            text = "⠿"
                            typeface = uiTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
                            gravity = Gravity.CENTER
                            setPadding(dp(6), dp(6), dp(4), dp(6))
                        }

                        row.addView(artBox)
                        row.addView(textCol)
                        row.addView(durTv)
                        row.addView(dragHandle)
                        return AudioRowVH(row, artNote, artIv, titleTv, artistTv, durTv, dragHandle)
                    }

                    override fun onBindViewHolder(vh: AudioRowVH, pos: Int) {
                        val file = ordered[pos]
                        val isCurrent = currentTrackFile?.absolutePath == file.absolutePath
                        vh.row.background = roundedBg(
                            if (isCurrent) mixArgb(palette.bg, palette.accent, 0.12f) else palette.bg,
                            10,
                            if (isCurrent) palette.accent else palette.border,
                            if (isCurrent) 2 else 1
                        )
                        vh.artNote.text = if (isCurrent && musicPlaying) "▶" else "♪"
                        vh.artNote.visibility = View.VISIBLE
                        vh.artIv.visibility = View.GONE
                        vh.titleTv.text = file.nameWithoutExtension.ifBlank { file.name }
                        vh.titleTv.setTextColor(if (isCurrent) palette.accent else palette.text)
                        vh.artistTv.text = file.parentFile?.name?.takeIf { it.isNotBlank() } ?: "Audio track"
                        vh.durTv.text = fbFormatSize(file.length())

                        vh.row.setOnClickListener {
                            playMusicTrack(file, ordered)
                        }
                        vh.row.setOnLongClickListener {
                            val opts = arrayOf("Play in Mini-Player", "Open / Preview", "Rename", "Set Artist", "Add to Playlist", "Attach to Chat", "Delete")
                            AlertDialog.Builder(activity)
                                .setTitle(file.name)
                                .setItems(opts) { _, which ->
                                    when (which) {
                                        0 -> playMusicTrack(file, ordered)
                                        1 -> openFileBrowserItem(file, activeRoot) { renderBrowser() }
                                        2 -> renameFileFromBrowser(file) { renderBrowser() }
                                        3 -> setTrackArtistFromBrowser(file) { renderBrowser() }
                                        4 -> openAddTrackToPlaylistDialog(file) { renderBrowser() }
                                        5 -> attachFileFromBrowser(file)
                                        6 -> AlertDialog.Builder(activity)
                                            .setTitle("Delete ${file.name}?")
                                            .setMessage("This cannot be undone.")
                                            .setPositiveButton("Delete") { _, _ ->
                                                if (file.delete()) renderBrowser()
                                            }
                                            .setNegativeButton("Cancel", null)
                                            .show()
                                    }
                                }
                                .show()
                            true
                        }
                        vh.dragHandle.setOnTouchListener { _, ev ->
                            if (ev.actionMasked == MotionEvent.ACTION_DOWN) {
                                helperRef?.startDrag(vh)
                            }
                            false
                        }
                        loadAudioTrackMeta(file) { meta ->
                            val curPos = vh.bindingAdapterPosition
                            if (curPos != RecyclerView.NO_POSITION && ordered.getOrNull(curPos)?.absolutePath == file.absolutePath) {
                                vh.titleTv.text = meta.title
                                vh.artistTv.text = meta.artist
                                if (meta.durationMs > 0) vh.durTv.text = fmtMsMusic(meta.durationMs)
                                if (meta.art != null) {
                                    vh.artIv.setImageBitmap(meta.art)
                                    vh.artIv.visibility = View.VISIBLE
                                    vh.artNote.visibility = View.GONE
                                }
                            }
                        }
                    }
                }

                val touchCb = object : androidx.recyclerview.widget.ItemTouchHelper.SimpleCallback(
                    androidx.recyclerview.widget.ItemTouchHelper.UP or androidx.recyclerview.widget.ItemTouchHelper.DOWN,
                    0
                ) {
                    override fun isLongPressDragEnabled() = false

                    override fun onMove(
                        rv: RecyclerView,
                        source: RecyclerView.ViewHolder,
                        target: RecyclerView.ViewHolder
                    ): Boolean {
                        val from = source.bindingAdapterPosition
                        val to = target.bindingAdapterPosition
                        if (from == RecyclerView.NO_POSITION || to == RecyclerView.NO_POSITION) return false
                        java.util.Collections.swap(ordered, from, to)
                        adapter.notifyItemMoved(from, to)
                        return true
                    }

                    override fun clearView(rv: RecyclerView, viewHolder: RecyclerView.ViewHolder) {
                        super.clearView(rv, viewHolder)
                        val newPaths = ordered.map { it.absolutePath }
                        val plId = activePlaylistId
                        if (plId != null) {
                            val pl = musicPlaylists.firstOrNull { it.id == plId }
                            if (pl != null) {
                                pl.tracks.clear()
                                pl.tracks.addAll(newPaths)
                                savePlaylists()
                            }
                        } else {
                            saveAudioOrder(newPaths)
                        }
                        if (currentTrackFile != null && musicQueue.isNotEmpty()) {
                            musicQueue.clear()
                            musicQueue.addAll(ordered)
                            musicIndex = musicQueue.indexOfFirst { it.absolutePath == currentTrackFile?.absolutePath }.coerceAtLeast(0)
                        }
                    }

                    override fun onSwiped(viewHolder: RecyclerView.ViewHolder, direction: Int) {}
                }
                val ith = androidx.recyclerview.widget.ItemTouchHelper(touchCb)
                helperRef = ith
                browserAudioAdapter = adapter
                audioRecycler.adapter = adapter
                ith.attachToRecyclerView(audioRecycler)
            } else if (fbGridMode && files.isNotEmpty()) {
                audioRecycler.visibility = View.GONE
                listScroll.visibility = View.VISIBLE
                for (pair in files.chunked(2)) {
                    val gridRow = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            bottomMargin = dp(8)
                        }
                    }
                    pair.forEachIndexed { idx, file ->
                        val cat = fbCategoryOf(file)
                        val tile = LinearLayout(activity).apply {
                            orientation = LinearLayout.VERTICAL
                            background = roundedBg(palette.bg, 10, palette.border, 1)
                            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                                if (idx > 0) marginStart = dp(8)
                            }
                        }
                        if (cat == "images") {
                            val iv = ImageView(activity).apply {
                                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(105))
                                scaleType = ImageView.ScaleType.CENTER_CROP
                            }
                            tile.addView(iv)
                            bgExec.submit {
                                val opts = BitmapFactory.Options().apply { inSampleSize = 4 }
                                val bmp = try { BitmapFactory.decodeFile(file.absolutePath, opts) } catch (_: Exception) { null }
                                if (bmp != null) mainHandler.post { iv.setImageBitmap(bmp) }
                            }
                        } else {
                            val badge = when (cat) {
                                "audio" -> "🎵"
                                "video" -> "🎬"
                                else -> "📄"
                            }
                            val extLabel = file.extension.uppercase(Locale.US).ifEmpty { "FILE" }
                            val box = LinearLayout(activity).apply {
                                orientation = LinearLayout.VERTICAL
                                gravity = Gravity.CENTER
                                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(82))
                                addView(TextView(activity).apply {
                                    text = badge
                                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
                                    gravity = Gravity.CENTER
                                })
                                addView(TextView(activity).apply {
                                    text = extLabel
                                    typeface = firaTypeface
                                    setTextColor(palette.muted)
                                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                                    gravity = Gravity.CENTER
                                })
                            }
                            tile.addView(box)
                        }
                        tile.addView(TextView(activity).apply {
                            text = file.name
                            typeface = uiTypeface
                            setTextColor(palette.text)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                            maxLines = 1
                            ellipsize = TextUtils.TruncateAt.END
                            setPadding(dp(8), dp(6), dp(8), dp(1))
                        })
                        tile.addView(TextView(activity).apply {
                            text = fbFormatSize(file.length())
                            typeface = uiTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                            setPadding(dp(8), 0, dp(8), dp(7))
                        })
                        bindItemActions(tile, file)
                        gridRow.addView(tile)
                    }
                    if (pair.size == 1) {
                        gridRow.addView(View(activity).apply {
                            layoutParams = LinearLayout.LayoutParams(0, 1, 1f).apply { marginStart = dp(8) }
                        })
                    }
                    listCol.addView(gridRow)
                }
            } else {
                audioRecycler.visibility = View.GONE
                listScroll.visibility = View.VISIBLE
                for (file in files) {
                    val cat = fbCategoryOf(file)
                    val icon = when (cat) {
                        "images" -> "🖼"
                        "audio" -> "🎵"
                        "video" -> "🎬"
                        else -> "📄"
                    }
                    val display = try { file.relativeTo(safeDir).path } catch (_: Exception) { file.name }
                    val fRow = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        setPadding(dp(10), dp(8), dp(10), dp(8))
                        background = roundedBg(palette.bg, 8, palette.border, 1)
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            bottomMargin = dp(6)
                        }
                    }
                    fRow.addView(TextView(activity).apply {
                        text = "$icon  $display"
                        typeface = uiTypeface
                        setTextColor(palette.text)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    })
                    fRow.addView(TextView(activity).apply {
                        text = fbFormatSize(file.length())
                        typeface = uiTypeface
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                        setPadding(dp(8), 0, 0, 0)
                    })
                    bindItemActions(fRow, file)
                    listCol.addView(fRow)
                }
            }
        }

        searchBox.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: android.text.Editable?) {
                fbQuery = s?.toString() ?: ""
                renderBrowser()
            }
        })
        refreshBtn.setOnClickListener { renderBrowser() }

        renderBrowser()
        return outer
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

        val consoleInputRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(6), dp(8), dp(6))
            setBackgroundColor(Color.parseColor("#073642"))
        }
        consoleInputRow.addView(TextView(activity).apply {
            text = "▸ "
            typeface = firaTypeface
            setTextColor(Color.parseColor("#2AA198"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        })
        val consoleInput = EditText(activity).apply {
            hint = "Type input or auth code…"
            typeface = firaTypeface
            setTextColor(Color.parseColor("#EEE8D5"))
            setHintTextColor(Color.parseColor("#586E75"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setBackgroundColor(Color.parseColor("#002B36"))
            setPadding(dp(8), dp(6), dp(8), dp(6))
            isSingleLine = true
            imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_SEND
            isFocusableInTouchMode = true
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(6) }
        }
        fun submitConsoleInput() {
            val raw = consoleInput.text?.toString() ?: ""
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) return
            consoleInput.setText("")
            val rt = NodeForegroundService.liveRuntime
            if (rt != null && rt.agy.hasActiveAuthPty()) {
                rt.agy.sendAuthInput(trimmed)
                return
            }
            AgyConsoleHandler.emitRaw("▸ $trimmed")
            when (trimmed.lowercase()) {
                "clear" -> {
                    consoleLines.clear()
                    adapter.notifyDataSetChanged()
                }
                "/reload" -> {
                    rt?.let { r ->
                        bgExec.submit {
                            r.agy.closeProcess()
                            AgyConsoleHandler.emitRaw("Reloaded warm agy session.", "line-ok")
                        }
                    }
                }
                "/models" -> {
                    rt?.let { r ->
                        bgExec.submit {
                            val models = r.server.localGguf.discoverModels()
                            AgyConsoleHandler.emitRaw("Local GGUF models: ${models.size}", "line-ok")
                            models.forEach { AgyConsoleHandler.emitRaw("  • ${it.name} (${r.server.localGguf.formatSize(it.sizeBytes)})") }
                        }
                    }
                }
                else -> {
                    if (trimmed.lowercase().startsWith("/topk")) {
                        val arg = trimmed.substringAfter("/topk").trim()
                        val n = arg.toIntOrNull()
                        if (rt == null) {
                            AgyConsoleHandler.emitRaw("Start Host World first.", "line-err")
                        } else if (n == null || n < 0 || n > 32) {
                            val cur = rt.server.localGguf.moeTopKCap
                            AgyConsoleHandler.emitRaw("MoE top-K cap: ${if (cur == 0) "auto (model default)" else "$cur experts"}. Usage: /topk 6 (or 4, 8, 0=default), then reload model.", "line-ok")
                        } else {
                            rt.server.localGguf.moeTopKCap = n
                            AgyConsoleHandler.emitRaw("Set MoE top-K cap = ${if (n == 0) "auto (model default)" else "$n experts"}. Reload model to apply.", "line-ok")
                        }
                        return
                    }
                    if (rt == null) {
                        AgyConsoleHandler.emitRaw("Start Host World first to run commands.", "line-err")
                    } else {
                        bgExec.submit {
                            val argsList = trimmed.removePrefix("/agy").trim().split(Regex("\\s+")).filter { it.isNotBlank() }
                            val out = rt.agy.runDirectCli(if (argsList.isEmpty()) listOf("--help") else argsList)
                            out.lines().forEach { l -> if (l.isNotBlank()) AgyConsoleHandler.emitRaw(l) }
                        }
                    }
                }
            }
        }
        consoleInput.setOnEditorActionListener { _, actionId, event ->
            if (actionId == android.view.inputmethod.EditorInfo.IME_ACTION_SEND ||
                (event != null && event.keyCode == android.view.KeyEvent.KEYCODE_ENTER && event.action == android.view.KeyEvent.ACTION_DOWN)
            ) {
                submitConsoleInput()
                true
            } else false
        }
        consoleInputRow.addView(consoleInput)
        consoleInputRow.addView(TextView(activity).apply {
            text = "Send"
            typeface = firaTypeface
            setTextColor(Color.parseColor("#FDF6E3"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            gravity = Gravity.CENTER
            setPadding(dp(10), dp(6), dp(10), dp(6))
            background = roundedBg(Color.parseColor("#268BD2"), 7)
            setOnClickListener { submitConsoleInput() }
        })
        root.addView(consoleInputRow)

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
        mainHandler.postDelayed({
            try {
                consoleInput.requestFocus()
                val imm = activity.getSystemService(Context.INPUT_METHOD_SERVICE) as? android.view.inputmethod.InputMethodManager
                imm?.showSoftInput(consoleInput, android.view.inputmethod.InputMethodManager.SHOW_IMPLICIT)
            } catch (_: Exception) {}
        }, 140)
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
        mainHandler.removeCallbacks(clearLocalTypingRunnable)
        reportLocalTyping(false)
        AgyConsoleHandler.unsubscribe(consoleListener)
    }

    fun onResume() {
        refreshTopNodePill()
        refreshModelsAsync()
    }

    /** Called by MainActivity after a SAF .gguf import lands in workspace/models/. */
    fun onGgufModelsImported() {
        mainHandler.post {
            refreshModelsAsync()
            if (settingsDialog?.isShowing == true && settingsPage == "gguf") {
                navigateSettingsPage("gguf")
            }
        }
    }

    fun addPickedAttachment(name: String, mimeType: String, bytes: ByteArray) {
        mainHandler.post {
            pendingAttachments.add(PendingAttachment(name = name, mimeType = mimeType, bytes = bytes, sizeBytes = bytes.size.toLong()))
            renderAttachmentsRow()
        }
    }

    fun addPickedAttachmentFile(name: String, mimeType: String, file: File) {
        mainHandler.post {
            pendingAttachments.add(PendingAttachment(name = name, mimeType = mimeType, localFile = file, sizeBytes = file.length()))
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
                text = "${att.name} (${fbFormatSize(att.sizeBytes)}) ×"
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
        rt.server.convStore.upsertUser(currentSenderInfo())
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
            Toast.makeText(activity, "No models discovered yet. Check Storage Access in Settings → Host this world.", Toast.LENGTH_LONG).show()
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
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()

        if (isRemote) {
            val nowMs = System.currentTimeMillis()
            if (nowMs - lastRemoteHealthPollMs >= 6000L) {
                lastRemoteHealthPollMs = nowMs
                val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                val tok = NodeForegroundService.getRemoteToken(activity)
                bgExec.submit {
                    try {
                        val conn = (java.net.URL("$base/health").openConnection() as java.net.HttpURLConnection).apply {
                            requestMethod = "GET"
                            connectTimeout = 3500
                            readTimeout = 3500
                            if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                        }
                        val code = conn.responseCode
                        if (code in 200..299) {
                            val obj = JSONObject(conn.inputStream.bufferedReader().readText())
                            val fn = obj.optString("nodeName")
                                .ifBlank { obj.optString("name") }
                                .ifBlank { obj.optString("deviceName") }
                            if (fn.isNotBlank()) remoteFriendlyName = fn
                            val ast = obj.optString("agentStatus")
                            if (ast.isNotBlank()) remoteAgentStatusText = ast
                            remoteOnline = true
                        } else {
                            remoteOnline = false
                        }
                    } catch (_: Exception) {
                        remoteOnline = false
                    }
                    mainHandler.post { applyTopBarLabels(bat, running, isRemote = true) }
                }
            }
        }
        applyTopBarLabels(bat, running, isRemote)
    }

    private fun applyTopBarLabels(bat: Int, running: Boolean, isRemote: Boolean) {
        if (isRemote) {
            val epFallback = NodeForegroundService.getRemoteEndpoint(activity)
                .removePrefix("https://").removePrefix("http://").substringBefore("/").take(18)
            val displayName = remoteFriendlyName.ifBlank { epFallback.ifBlank { "Remote" } }
            topDot.background = roundedBg(if (remoteOnline) palette.ok else palette.danger, 999)
            topNodeLabel.text = displayName
        } else {
            topDot.background = roundedBg(if (running) palette.ok else palette.danger, 999)
            topNodeLabel.text = if (running) {
                if (bat >= 0) "Local · $bat%" else "Local"
            } else {
                "Stopped"
            }
        }
        if (::topWorldStatusTv.isInitialized) {
            val rt = NodeForegroundService.liveRuntime
            val mind = rt?.agy?.toolkit?.memoryStore?.loadMindState()
            val (bgCount, bgTitle) = rt?.agy?.toolkit?.backgroundTasks?.activeSummary() ?: (0 to "")
            val statusStr = when {
                turnInFlight -> {
                    val f = mind?.currentFocus?.takeIf { it.isNotBlank() }
                    if (f != null) "Working: $f" else "Thinking…"
                }
                isRemote -> remoteAgentStatusText.ifBlank { if (remoteOnline) "Ready" else "Offline" }
                bgCount > 0 -> "Running ${bgCount} task${if (bgCount > 1) "s" else ""}: $bgTitle"
                mind?.phase == "SLEEPING" -> "Sleeping"
                mind?.phase == "RESTING" -> "Resting"
                (mind?.wakingUpUntilMs ?: 0L) > System.currentTimeMillis() -> "Waking gently"
                !mind?.currentFocus.isNullOrBlank() -> mind!!.currentFocus
                running -> "Ready"
                else -> "Offline"
            }
            topWorldStatusTv.text = statusStr
            topWorldStatusTv.setTextColor(if (turnInFlight || bgCount > 0) palette.accent else palette.muted)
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
                val items = mutableListOf<JSONObject>()
                for (i in 0 until arr.length()) {
                    arr.optJSONObject(i)?.let { items.add(it) }
                }
                val folderNames = items.map { it.optString("folder", "").trim() }.filter { it.isNotBlank() }.distinct()
                val grouped = items.groupBy { it.optString("folder", "").trim() }

                fun buildConvRow(c: JSONObject): View {
                    val cid = c.optString("conversationId", c.optString("id"))
                    val title = c.optString("title", "Conversation").ifBlank { "Conversation" }
                    val count = c.optInt("messageCount", 0)
                    val folder = c.optString("folder", "").trim()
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
                        setOnLongClickListener {
                            showConversationContextMenu(cid, title, folder, folderNames)
                            true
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
                    return row
                }

                for (folderName in folderNames) {
                    val fList = grouped[folderName] ?: continue
                    val collapsed = folderName in collapsedFolders
                    val fHead = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        setPadding(dp(8), dp(7), dp(8), dp(7))
                        background = roundedBg(glassFill(palette.surface2, 0.55f), 8, glassStroke(), 1)
                        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                            topMargin = dp(4)
                            bottomMargin = dp(4)
                        }
                        setOnClickListener {
                            if (collapsed) collapsedFolders.remove(folderName) else collapsedFolders.add(folderName)
                            refreshConversationsDrawer()
                        }
                        setOnLongClickListener {
                            showFolderContextMenu(folderName)
                            true
                        }
                    }
                    fHead.addView(TextView(activity).apply {
                        text = if (collapsed) "▸" else "▾"
                        typeface = firaTypeface
                        setTextColor(palette.accent)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        setPadding(0, 0, dp(6), 0)
                    })
                    fHead.addView(TextView(activity).apply {
                        text = folderName
                        typeface = uiTypeface
                        setTypeface(uiTypeface, Typeface.BOLD)
                        setTextColor(palette.text)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    })
                    fHead.addView(TextView(activity).apply {
                        text = "${fList.size}"
                        typeface = firaTypeface
                        setTextColor(palette.muted)
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                    })
                    drawerConvList.addView(fHead)
                    if (!collapsed) {
                        val subCol = LinearLayout(activity).apply {
                            orientation = LinearLayout.VERTICAL
                            setPadding(dp(10), 0, 0, dp(2))
                        }
                        for (c in fList) subCol.addView(buildConvRow(c))
                        drawerConvList.addView(subCol)
                    }
                }

                val ungrouped = grouped[""].orEmpty()
                for (c in ungrouped) {
                    drawerConvList.addView(buildConvRow(c))
                }
            }

            val discToken = prefs.getString("discord_token", "")?.trim().orEmpty()
            if (discToken.isNotEmpty()) {
                if (discordDms.isEmpty() && !discordSyncInFlight) {
                    syncDiscordDmsAsync(force = false) { ok, _ ->
                        if (ok) refreshConversationsDrawer()
                    }
                }
                val discCollapsed = "Discord DMs" in collapsedFolders
                val dHead = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(8), dp(7), dp(8), dp(7))
                    background = roundedBg(glassFill(palette.surface2, 0.55f), 8, glassStroke(), 1)
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        topMargin = dp(8)
                        bottomMargin = dp(4)
                    }
                    setOnClickListener {
                        if (discCollapsed) collapsedFolders.remove("Discord DMs") else collapsedFolders.add("Discord DMs")
                        refreshConversationsDrawer()
                    }
                }
                dHead.addView(TextView(activity).apply {
                    text = if (discCollapsed) "▸" else "▾"
                    typeface = firaTypeface
                    setTextColor(palette.accent)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    setPadding(0, 0, dp(6), 0)
                })
                dHead.addView(TextView(activity).apply {
                    text = "Discord DMs"
                    typeface = uiTypeface
                    setTypeface(uiTypeface, Typeface.BOLD)
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                dHead.addView(TextView(activity).apply {
                    text = "${discordDms.size}"
                    typeface = firaTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                drawerConvList.addView(dHead)

                if (!discCollapsed) {
                    if (discordDms.isEmpty()) {
                        drawerConvList.addView(TextView(activity).apply {
                            text = if (discordSyncInFlight) "Syncing Discord DMs…" else "No DMs found (tap Settings → Profile to resync)"
                            typeface = uiTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            setPadding(dp(12), dp(4), dp(8), dp(6))
                        })
                    } else {
                        for (dm in discordDms) {
                            val chId = dm.optString("id")
                            val label = dm.optString("label", "Discord DM")
                            val isActive = activeDiscordChannelId == chId
                            val row = LinearLayout(activity).apply {
                                orientation = LinearLayout.VERTICAL
                                setPadding(dp(10), dp(8), dp(10), dp(8))
                                background = roundedBg(
                                    if (isActive) withAlpha(palette.accent, 0.14f) else Color.TRANSPARENT,
                                    8,
                                    if (isActive) palette.accent else Color.TRANSPARENT,
                                    if (isActive) 1 else 0
                                )
                                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                    marginStart = dp(10)
                                    bottomMargin = dp(4)
                                }
                                setOnClickListener {
                                    drawerLayout.closeDrawer(GravityCompat.START)
                                    openDiscordDm(chId, label)
                                }
                            }
                            row.addView(TextView(activity).apply {
                                text = label
                                typeface = firaTypeface
                                setTextColor(palette.text)
                                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                                maxLines = 1
                                ellipsize = TextUtils.TruncateAt.END
                            })
                            row.addView(TextView(activity).apply {
                                text = "Discord DM"
                                typeface = firaTypeface
                                setTextColor(palette.muted)
                                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            })
                            drawerConvList.addView(row)
                        }
                    }
                }
            }
        }
    }

    private fun discordHttpRequest(method: String, path: String, token: String, bodyJson: JSONObject? = null): Pair<Int, String> {
        val url = java.net.URL("https://discord.com/api/v10$path")
        val conn = (url.openConnection() as java.net.HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = 10_000
            readTimeout = 12_000
            setRequestProperty("Authorization", token)
            setRequestProperty("User-Agent", "atmosphere/1.0")
            setRequestProperty("Content-Type", "application/json")
            if (bodyJson != null) {
                doOutput = true
            }
        }
        if (bodyJson != null) {
            conn.outputStream.use { it.write(bodyJson.toString().toByteArray(Charsets.UTF_8)) }
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
        val txt = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
        return code to txt
    }

    private fun syncDiscordDmsAsync(force: Boolean = false, onDone: ((Boolean, String) -> Unit)? = null) {
        val tok = prefs.getString("discord_token", "")?.trim().orEmpty()
        if (tok.isEmpty()) {
            onDone?.invoke(false, "No Discord token configured.")
            return
        }
        if (discordSyncInFlight && !force) return
        discordSyncInFlight = true
        bgExec.submit {
            try {
                val (code, body) = discordHttpRequest("GET", "/users/@me/channels", tok)
                if (code !in 200..299) {
                    discordSyncInFlight = false
                    mainHandler.post { onDone?.invoke(false, "Discord API HTTP $code") }
                    return@submit
                }
                val arr = JSONArray(body)
                val parsed = mutableListOf<JSONObject>()
                for (i in 0 until arr.length()) {
                    val ch = arr.optJSONObject(i) ?: continue
                    val type = ch.optInt("type", -1)
                    if (type != 1 && type != 3) continue
                    val recips = ch.optJSONArray("recipients")
                    val names = mutableListOf<String>()
                    if (recips != null) {
                        for (j in 0 until recips.length()) {
                            val u = recips.optJSONObject(j) ?: continue
                            val n = u.optString("global_name").ifBlank { u.optString("username") }
                            if (n.isNotBlank()) names.add("@$n")
                        }
                    }
                    val chName = ch.optString("name").ifBlank { names.joinToString(", ").ifBlank { "Discord DM" } }
                    parsed.add(JSONObject().apply {
                        put("id", ch.optString("id"))
                        put("label", chName)
                        put("lastMsgId", ch.optString("last_message_id"))
                    })
                }
                parsed.sortByDescending { it.optString("lastMsgId") }
                mainHandler.post {
                    discordDms.clear()
                    discordDms.addAll(parsed)
                    discordSyncInFlight = false
                    onDone?.invoke(true, "Synced ${parsed.size} Discord DM(s).")
                }
            } catch (e: Exception) {
                discordSyncInFlight = false
                mainHandler.post { onDone?.invoke(false, "Sync error: ${e.message}") }
            }
        }
    }

    private fun openDiscordDm(channelId: String, label: String) {
        val tok = prefs.getString("discord_token", "")?.trim().orEmpty()
        if (tok.isEmpty()) return
        activeDiscordChannelId = channelId
        activeDiscordChannelName = label
        activeConversationId = null
        activeCustomTitle = label
        topConvTitle.text = label
        messages.clear()
        syncEmptyState()
        chatAdapter.notifyDataSetChanged()
        bgExec.submit {
            try {
                val (_, meBody) = discordHttpRequest("GET", "/users/@me", tok)
                val myId = try { JSONObject(meBody).optString("id") } catch (_: Exception) { "" }
                val (code, body) = discordHttpRequest("GET", "/channels/$channelId/messages?limit=35", tok)
                if (code !in 200..299) {
                    mainHandler.post {
                        Toast.makeText(activity, "Failed loading DM (HTTP $code)", Toast.LENGTH_SHORT).show()
                    }
                    return@submit
                }
                val arr = JSONArray(body)
                val loaded = mutableListOf<ChatMsg>()
                for (i in arr.length() - 1 downTo 0) {
                    val m = arr.optJSONObject(i) ?: continue
                    val author = m.optJSONObject("author")
                    val authorId = author?.optString("id").orEmpty()
                    val authorName = author?.optString("global_name").orEmpty().ifBlank { author?.optString("username").orEmpty() }
                    val content = m.optString("content")
                    if (content.isBlank()) continue
                    val isMe = myId.isNotEmpty() && authorId == myId
                    loaded.add(
                        ChatMsg(
                            id = "disc_${m.optString("id")}",
                            role = if (isMe) "user" else "assistant",
                            content = content,
                            senderName = if (isMe) currentSenderInfo().name else authorName.ifBlank { "Discord" }
                        )
                    )
                }
                mainHandler.post {
                    if (activeDiscordChannelId != channelId) return@post
                    messages.clear()
                    messages.addAll(loaded)
                    syncEmptyState()
                    chatAdapter.notifyDataSetChanged()
                    if (messages.isNotEmpty()) chatRecycler.scrollToPosition(messages.size - 1)
                }
            } catch (e: Exception) {
                mainHandler.post {
                    Toast.makeText(activity, "Discord DM error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun sendDiscordDmMessage(channelId: String, text: String) {
        val tok = prefs.getString("discord_token", "")?.trim().orEmpty()
        if (tok.isEmpty()) return
        val localMsg = ChatMsg(
            id = "disc_local_${System.currentTimeMillis()}",
            role = "user",
            content = text,
            senderName = currentSenderInfo().name
        )
        messages.add(localMsg)
        syncEmptyState()
        chatAdapter.notifyItemInserted(messages.size - 1)
        chatRecycler.scrollToPosition(messages.size - 1)
        bgExec.submit {
            try {
                val (code, _) = discordHttpRequest("POST", "/channels/$channelId/messages", tok, JSONObject().put("content", text))
                if (code !in 200..299) {
                    mainHandler.post {
                        Toast.makeText(activity, "Discord send failed (HTTP $code)", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (e: Exception) {
                mainHandler.post {
                    Toast.makeText(activity, "Discord send error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun buildLoginStyleDialog(titleText: String, subtitleText: String): Triple<Dialog, LinearLayout, FrameLayout> {
        val dlg = Dialog(activity, android.R.style.Theme_Translucent_NoTitleBar)
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE)
        val scrim = FrameLayout(activity).apply {
            setBackgroundColor(Color.argb(175, 8, 10, 14))
            setPadding(dp(20), dp(20), dp(20), dp(20))
            setOnClickListener { dlg.dismiss() }
        }
        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(palette.surface, 14, palette.border, 1)
            elevation = dp(18).toFloat()
            setPadding(dp(18), dp(20), dp(18), dp(18))
            isClickable = true
            layoutParams = FrameLayout.LayoutParams(dp(340).coerceAtMost(activity.resources.displayMetrics.widthPixels - dp(40)), ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER)
        }
        val brandRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(10)
            }
        }
        val logoBox = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34)).apply { marginEnd = dp(10) }
            background = roundedBg(withAlpha(palette.accent, 0.18f), 10, withAlpha(palette.accent, 0.40f), 1)
            addView(BrandMarkView(18, palette.accent).apply {
                layoutParams = FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER)
            })
        }
        val titleCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        titleCol.addView(TextView(activity).apply {
            text = titleText
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
        })
        if (subtitleText.isNotBlank()) {
            titleCol.addView(TextView(activity).apply {
                text = subtitleText
                typeface = uiTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            })
        }
        brandRow.addView(logoBox)
        brandRow.addView(titleCol)
        card.addView(brandRow)
        scrim.addView(card)
        dlg.setContentView(scrim)
        return Triple(dlg, card, scrim)
    }

    private fun showNewConversationDialog(defaultFolder: String = "") {
        val (dlg, card, _) = buildLoginStyleDialog(
            "New Conversation",
            "Name this chat, or leave blank to auto-title."
        )
        val input = EditText(activity).apply {
            hint = "Conversation name…"
            typeface = uiTypeface
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            isSingleLine = true
            background = roundedBg(palette.bg, 9, palette.border, 1)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        card.addView(input)

        val btnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
        }
        btnRow.addView(TextView(activity).apply {
            text = "Cancel"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setPadding(dp(14), dp(8), dp(14), dp(8))
            setOnClickListener { dlg.dismiss() }
        })
        btnRow.addView(TextView(activity).apply {
            text = "Create"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            background = roundedBg(palette.accent, 9)
            setPadding(dp(16), dp(8), dp(16), dp(8))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(8)
            }
            setOnClickListener {
                val chosen = input.text.toString().trim()
                dlg.dismiss()
                startNewChat(customTitle = chosen, folder = defaultFolder)
            }
        })
        card.addView(btnRow)
        input.setOnEditorActionListener { _, actionId, event ->
            if (actionId == EditorInfo.IME_ACTION_DONE || (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN)) {
                val chosen = input.text.toString().trim()
                dlg.dismiss()
                startNewChat(customTitle = chosen, folder = defaultFolder)
                true
            } else false
        }
        dlg.show()
        input.requestFocus()
    }

    private fun showConversationContextMenu(cid: String, currentTitle: String, currentFolder: String, existingFolders: List<String>) {
        val (dlg, card, _) = buildLoginStyleDialog(currentTitle, if (currentFolder.isNotBlank()) "Folder: $currentFolder" else "Conversation options")
        fun actionBtn(label: String, color: Int, onClick: () -> Unit): TextView {
            return TextView(activity).apply {
                text = label
                typeface = uiTypeface
                setTextColor(color)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                background = roundedBg(palette.bg, 9, palette.border, 1)
                setPadding(dp(14), dp(11), dp(14), dp(11))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(8)
                }
                setOnClickListener {
                    dlg.dismiss()
                    onClick()
                }
            }
        }
        card.addView(actionBtn("Rename conversation", palette.text) {
            showRenameConversationDialog(cid, currentTitle)
        })
        card.addView(actionBtn("Move to folder", palette.text) {
            showFolderPickerDialog(cid, currentFolder, existingFolders)
        })
        card.addView(actionBtn("Delete conversation", palette.danger) {
            val rt = NodeForegroundService.liveRuntime ?: return@actionBtn
            bgExec.submit {
                rt.server.convStore.deleteConversation(cid)
                mainHandler.post {
                    if (cid == activeConversationId) startNewChat()
                    refreshConversationsDrawer()
                }
            }
        })
        dlg.show()
    }

    private fun showRenameConversationDialog(cid: String, currentTitle: String) {
        val (dlg, card, _) = buildLoginStyleDialog("Rename Conversation", "Enter a new name for this chat.")
        val input = EditText(activity).apply {
            setText(currentTitle)
            setSelection(currentTitle.length)
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            isSingleLine = true
            background = roundedBg(palette.bg, 9, palette.border, 1)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(12)
            }
        }
        card.addView(input)
        val btnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
        }
        btnRow.addView(TextView(activity).apply {
            text = "Cancel"
            typeface = uiTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setPadding(dp(14), dp(8), dp(14), dp(8))
            setOnClickListener { dlg.dismiss() }
        })
        fun saveRename() {
            val next = input.text.toString().trim()
            if (next.isBlank()) return
            dlg.dismiss()
            val rt = NodeForegroundService.liveRuntime ?: return
            bgExec.submit {
                rt.server.convStore.renameConversation(cid, next)
                mainHandler.post {
                    if (cid == activeConversationId) {
                        activeCustomTitle = next
                        topConvTitle.text = next
                    }
                    refreshConversationsDrawer()
                }
            }
        }
        btnRow.addView(TextView(activity).apply {
            text = "Save"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            background = roundedBg(palette.accent, 9)
            setPadding(dp(16), dp(8), dp(16), dp(8))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(8)
            }
            setOnClickListener { saveRename() }
        })
        card.addView(btnRow)
        dlg.show()
        input.requestFocus()
    }

    private fun showFolderPickerDialog(cid: String, currentFolder: String, existingFolders: List<String>) {
        val (dlg, card, _) = buildLoginStyleDialog("Move to Folder", "Group this conversation into a folder.")
        val rt = NodeForegroundService.liveRuntime ?: return
        fun moveTo(folder: String) {
            dlg.dismiss()
            bgExec.submit {
                rt.server.convStore.setConversationFolder(cid, folder)
                mainHandler.post { refreshConversationsDrawer() }
            }
        }
        for (f in existingFolders) {
            val isCur = f == currentFolder
            card.addView(TextView(activity).apply {
                text = if (isCur) "$f  (current)" else f
                typeface = uiTypeface
                setTextColor(if (isCur) palette.accent else palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                background = roundedBg(palette.bg, 9, if (isCur) palette.accent else palette.border, 1)
                setPadding(dp(12), dp(10), dp(12), dp(10))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
                setOnClickListener { moveTo(f) }
            })
        }
        val newFolderInput = EditText(activity).apply {
            hint = "New folder name…"
            typeface = uiTypeface
            setHintTextColor(palette.muted)
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            isSingleLine = true
            background = roundedBg(palette.bg, 9, palette.border, 1)
            setPadding(dp(12), dp(9), dp(12), dp(9))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(4)
                bottomMargin = dp(10)
            }
        }
        card.addView(newFolderInput)
        val btnRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END
        }
        if (currentFolder.isNotBlank()) {
            btnRow.addView(TextView(activity).apply {
                text = "Ungroup"
                typeface = uiTypeface
                setTextColor(palette.danger)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                setPadding(dp(12), dp(8), dp(12), dp(8))
                setOnClickListener { moveTo("") }
            })
        }
        btnRow.addView(TextView(activity).apply {
            text = "Create & Move"
            typeface = uiTypeface
            setTypeface(uiTypeface, Typeface.BOLD)
            setTextColor(palette.accentFg)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            background = roundedBg(palette.accent, 9)
            setPadding(dp(14), dp(8), dp(14), dp(8))
            setOnClickListener {
                val fName = newFolderInput.text.toString().trim()
                if (fName.isNotBlank()) moveTo(fName)
            }
        })
        card.addView(btnRow)
        dlg.show()
    }

    private fun showFolderContextMenu(folderName: String) {
        val (dlg, card, _) = buildLoginStyleDialog(folderName, "Folder options")
        val rt = NodeForegroundService.liveRuntime ?: return
        card.addView(TextView(activity).apply {
            text = "Rename folder"
            typeface = uiTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            background = roundedBg(palette.bg, 9, palette.border, 1)
            setPadding(dp(14), dp(11), dp(14), dp(11))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8)
            }
            setOnClickListener {
                dlg.dismiss()
                val (rDlg, rCard, _) = buildLoginStyleDialog("Rename Folder", "Enter a new name for \"$folderName\".")
                val input = EditText(activity).apply {
                    setText(folderName)
                    setSelection(folderName.length)
                    typeface = uiTypeface
                    setTextColor(palette.text)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                    isSingleLine = true
                    background = roundedBg(palette.bg, 9, palette.border, 1)
                    setPadding(dp(12), dp(10), dp(12), dp(10))
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(12)
                    }
                }
                rCard.addView(input)
                val rBtns = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.END
                }
                rBtns.addView(TextView(activity).apply {
                    text = "Cancel"
                    typeface = uiTypeface
                    setTextColor(palette.muted)
                    setPadding(dp(14), dp(8), dp(14), dp(8))
                    setOnClickListener { rDlg.dismiss() }
                })
                rBtns.addView(TextView(activity).apply {
                    text = "Save"
                    typeface = uiTypeface
                    setTypeface(uiTypeface, Typeface.BOLD)
                    setTextColor(palette.accentFg)
                    background = roundedBg(palette.accent, 9)
                    setPadding(dp(16), dp(8), dp(16), dp(8))
                    setOnClickListener {
                        val next = input.text.toString().trim()
                        if (next.isBlank()) return@setOnClickListener
                        rDlg.dismiss()
                        bgExec.submit {
                            rt.server.convStore.renameFolder(folderName, next)
                            mainHandler.post { refreshConversationsDrawer() }
                        }
                    }
                })
                rCard.addView(rBtns)
                rDlg.show()
            }
        })
        card.addView(TextView(activity).apply {
            text = "Ungroup all chats in folder"
            typeface = uiTypeface
            setTextColor(palette.danger)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            background = roundedBg(palette.bg, 9, palette.border, 1)
            setPadding(dp(14), dp(11), dp(14), dp(11))
            setOnClickListener {
                dlg.dismiss()
                bgExec.submit {
                    rt.server.convStore.deleteFolder(folderName)
                    mainHandler.post { refreshConversationsDrawer() }
                }
            }
        })
        dlg.show()
    }

    private fun startNewChat(customTitle: String? = null, folder: String = "") {
        activeDiscordChannelId = null
        activeDiscordChannelName = null
        if (turnInFlight) activeCancelFlag?.set(true)
        messages.clear()
        val cleanTitle = customTitle?.trim()?.takeIf { it.isNotBlank() }
        if (cleanTitle != null) {
            activeCustomTitle = cleanTitle
            topConvTitle.text = cleanTitle
            val rt = NodeForegroundService.liveRuntime
            if (rt != null) {
                val created = rt.server.convStore.createConversation(cleanTitle, folder)
                activeConversationId = created.optString("id")
                refreshConversationsDrawer()
            } else {
                activeConversationId = null
            }
        } else {
            activeCustomTitle = null
            activeConversationId = null
            topConvTitle.text = "Atmosphere"
        }
        lastSyncedSignature = ""
        reportLocalTyping(false)
        updateTypingIndicator(emptyList())
        syncEmptyState()
        chatAdapter.notifyDataSetChanged()
    }

    private fun applyLoadedConversationJson(cid: String, conv: JSONObject, preserveScrollIfFar: Boolean = false) {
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
                    durationMs = m.optLong("durationMs", 0L),
                    userCancelled = m.optBoolean("userCancelled", false),
                    senderId = m.optString("senderId", ""),
                    senderName = m.optString("senderName", ""),
                    senderColor = m.optString("senderColor", ""),
                    senderAvatar = m.optString("senderAvatar", "")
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
                                id = to.optString("id", ""),
                                name = tNameLoaded,
                                status = tSt,
                                label = to.optString("label", tNameLoaded),
                                args = to.optJSONObject("args") ?: JSONObject(),
                                output = to.optString("output", ""),
                                durationMs = if (to.has("durationMs")) to.optLong("durationMs") else null,
                                detailOpen = false,
                                isEdit = to.optBoolean("isEdit", false),
                                added = to.optInt("added", 0),
                                removed = to.optInt("removed", 0),
                                diff = to.optString("diff", ""),
                                relPath = to.optString("relPath", "")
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
        val title = conv.optString("title", "Atmosphere").ifBlank { "Atmosphere" }
        val hasCustom = conv.optBoolean("customTitle", false) || (title != "Atmosphere" && title != "Conversation")
        val sig = buildConversationSignature(arr)
        val myId = currentSenderInfo().id
        val typingPeers = parseTypingArray(conv.optJSONArray("typing"), myId)
        mainHandler.post {
            if (preserveScrollIfFar && activeConversationId != cid) return@post
            val lm = chatRecycler.layoutManager as? LinearLayoutManager
            val wasNearBottom = !preserveScrollIfFar || messages.isEmpty() ||
                (lm != null && lm.findLastVisibleItemPosition() >= messages.size - 2)
            activeConversationId = cid
        NodeForegroundService.liveRuntime?.server?.mindLoop?.let { ml ->
            bgExec.submit { ml.setActiveConversationId(cid) }
        }
            activeCustomTitle = if (hasCustom) title else null
            topConvTitle.text = title
            lastSyncedSignature = sig
            messages.clear()
            messages.addAll(loaded)
            syncEmptyState()
            chatAdapter.notifyDataSetChanged()
            if (wasNearBottom && messages.isNotEmpty()) {
                chatRecycler.scrollToPosition(messages.size - 1)
            }
            if (conv.has("typing")) {
                updateTypingIndicator(typingPeers)
            }
        }
    }

    private fun loadConversation(cid: String) {
        activeDiscordChannelId = null
        activeDiscordChannelName = null
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        if (isRemote) {
            bgExec.submit {
                try {
                    val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                    val tok = NodeForegroundService.getRemoteToken(activity)
                    val enc = java.net.URLEncoder.encode(cid, "UTF-8")
                    val conn = (java.net.URL("$base/conversations/$enc").openConnection() as java.net.HttpURLConnection).apply {
                        connectTimeout = 5_000; readTimeout = 8_000
                        if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                    }
                    if (conn.responseCode in 200..299) {
                        val conv = JSONObject(conn.inputStream.bufferedReader().readText())
                        applyLoadedConversationJson(cid, conv, preserveScrollIfFar = false)
                    }
                    conn.disconnect()
                } catch (_: Exception) { }
            }
            return
        }
        val rt = NodeForegroundService.liveRuntime ?: return
        bgExec.submit {
            val conv = rt.server.convStore.getConversation(cid) ?: return@submit
            applyLoadedConversationJson(cid, conv, preserveScrollIfFar = false)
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
        val root = rt.agy.workspaceDir.canonicalFile
        val dir = File(root, "uploads").apply { mkdirs() }
        val sb = StringBuilder("[Attached files saved in workspace]\n")
        for (a in atts) {
            val safe = a.name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "file" }
            try {
                val src = a.localFile?.takeIf { it.exists() && it.isFile }
                val target = if (src != null && src.canonicalFile.path.startsWith(root.path + File.separator)) {
                    src.canonicalFile
                } else {
                    val dst = File(dir, "${System.currentTimeMillis()}_$safe")
                    if (src != null) {
                        src.inputStream().use { inp -> java.io.FileOutputStream(dst).use { out -> inp.copyTo(out, 64 * 1024) } }
                    } else {
                        dst.writeBytes(a.bytes)
                    }
                    dst
                }
                val rel = try { target.canonicalFile.relativeTo(root).path.replace('\\', '/') } catch (_: Exception) { "uploads/${target.name}" }
                val sz = target.length()
                sb.append("- File: ").append(a.name).append(" (").append(a.mimeType).append(", ").append(sz).append(" bytes)\n")
                sb.append("  Saved path: ").append(target.absolutePath).append(" (workspace relative: ").append(rel).append(")\n")
                val isText = a.mimeType.startsWith("text/") || safe.endsWith(".md") || safe.endsWith(".py") || safe.endsWith(".json") || safe.endsWith(".kt")
                if (isText && sz <= 40_000L) {
                    val snippet = target.readText(Charsets.UTF_8).take(12_000)
                    sb.append("  Content:\n```\n").append(snippet).append("\n```\n")
                } else {
                    val perceived = rt.agy.toolkit.senses.perceiveAttachment(target)
                    if (perceived.isNotBlank()) {
                        sb.append("  What you perceive in it (auto-analysis — form your own observations from this):\n")
                        perceived.lines().forEach { sb.append("    ").append(it).append("\n") }
                    }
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

        val isRemoteMode = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        val rt = NodeForegroundService.liveRuntime
        if (rt == null && !isRemoteMode) {
            Toast.makeText(activity, "Node service is still starting…", Toast.LENGTH_SHORT).show()
            return
        }

        val attsSnapshot = pendingAttachments.toList()
        pendingAttachments.clear()
        renderAttachmentsRow()
        inputEdit.setText("")

        val kaomojis = mapOf(
            "shrug" to "¯\\_(ツ)_/¯",
            "tableflip" to "(╯°□°）╯︵ ┻━┻",
            "unflip" to "┬─┬ノ( º _ ºノ)",
            "lenny" to "( ͡° ͜ʖ ͡°)",
            "disapprove" to "ಠ_ಠ"
        )
        val kMatch = Regex("^/(shrug|tableflip|unflip|lenny|disapprove)(?:\\s+([\\s\\S]+))?$", RegexOption.IGNORE_CASE).matchEntire(rawText)
        val effectiveText = if (kMatch != null) {
            val face = kaomojis[kMatch.groupValues[1].lowercase()] ?: ""
            val body = kMatch.groupValues[2].trim()
            if (body.isNotEmpty()) "$body $face" else face
        } else rawText

        val displayUser = effectiveText.ifBlank { "Please inspect the attached file(s)." }
        val discChId = activeDiscordChannelId
        if (discChId != null) {
            sendDiscordDmMessage(discChId, displayUser)
            return
        }
        if (messages.isEmpty() && activeCustomTitle.isNullOrBlank()) {
            topConvTitle.text = displayUser.replace(Regex("\\s+"), " ").take(40)
        }

        if (rawText.equals("/new", ignoreCase = true) || rawText.equals("/clear", ignoreCase = true)) {
            startNewChat()
            return
        }

        val localCmd = Regex("^/(coin|roll|8ball|time|export|help)(?:\\s+([\\s\\S]+))?$", RegexOption.IGNORE_CASE).matchEntire(rawText)
        if (localCmd != null) {
            val cmd = localCmd.groupValues[1].lowercase()
            val arg = localCmd.groupValues[2].trim()
            val nowCmd = System.currentTimeMillis()
            val replyText = when (cmd) {
                "coin" -> "Coin flip: **${if (Math.random() < 0.5) "Heads" else "Tails"}**"
                "roll" -> {
                    val m = Regex("^(\\d{1,2})d(\\d{1,4})$", RegexOption.IGNORE_CASE).matchEntire(arg.ifBlank { "1d6" })
                    if (m == null) {
                        "Usage: `/roll [NdM]` (e.g. `/roll 2d20`)"
                    } else {
                        val n = m.groupValues[1].toInt().coerceIn(1, 20)
                        val sides = m.groupValues[2].toInt().coerceIn(2, 1000)
                        val rolls = (1..n).map { 1 + (Math.random() * sides).toInt() }
                        "Rolled **${n}d${sides}**: [${rolls.joinToString(", ")}] = **${rolls.sum()}**"
                    }
                }
                "8ball" -> {
                    val answers = listOf(
                        "It is certain.", "Without a doubt.", "You may rely on it.",
                        "Yes, definitely.", "Most likely.", "Outlook good.",
                        "Ask again later.", "Cannot predict now.", "Concentrate and ask again.",
                        "Don't count on it.", "My reply is no.", "Outlook not so good."
                    )
                    val pick = answers[(Math.random() * answers.size).toInt().coerceIn(0, answers.lastIndex)]
                    if (arg.isNotEmpty()) "**Q:** $arg\n\n**8-Ball:** $pick" else "**8-Ball:** $pick"
                }
                "time" -> {
                    val fmt = java.text.SimpleDateFormat("EEE, MMM d, yyyy h:mm:ss a", java.util.Locale.getDefault())
                    "Local time: **${fmt.format(java.util.Date())}**"
                }
                "export" -> {
                    val md = messages.joinToString("\n\n") { m ->
                        "### ${if (m.role == "user") "User" else "Assistant"}\n${m.content}"
                    }.ifBlank { "(empty chat)" }
                    val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                    cm.setPrimaryClip(ClipData.newPlainText("Atmosphere Chat", md))
                    "Copied ${messages.size} message(s) to clipboard as Markdown."
                }
                else -> listOf(
                    "**Available Slash Commands:**",
                    "- `/system-prompt <prompt>` / `reset` — update or reset system prompt",
                    "- `/agy <prompt>` — run via agy CLI",
                    "- `/shrug [text]` — `¯\\_(ツ)_/¯`",
                    "- `/tableflip [text]` — `(╯°□°）╯︵ ┻━┻`",
                    "- `/unflip [text]` — `┬─┬ノ( º _ ºノ)`",
                    "- `/lenny [text]` — `( ͡° ͜ʖ ͡°)`",
                    "- `/disapprove [text]` — `ಠ_ಠ`",
                    "- `/coin` — flip a coin",
                    "- `/roll [NdM]` — roll dice (default `1d6`)",
                    "- `/8ball <question>` — ask the magic 8-ball",
                    "- `/time` — show local date & time",
                    "- `/export` — copy chat as Markdown",
                    "- `/new` or `/clear` — clear current chat"
                ).joinToString("\n")
            }
            messages.add(ChatMsg(role = "user", content = rawText, createdAt = nowCmd, startedAt = nowCmd))
            messages.add(ChatMsg(role = "assistant", content = replyText, createdAt = nowCmd, startedAt = nowCmd, completedAt = nowCmd))
            syncEmptyState()
            chatAdapter.notifyDataSetChanged()
            chatRecycler.scrollToPosition(messages.lastIndex)
            return
        }

        val spMatch = Regex("^/system(?:-prompt)?(?:\\s+([\\s\\S]+))?$", RegexOption.IGNORE_CASE).matchEntire(rawText)
        if (spMatch != null) {
            val spArg = spMatch.groupValues[1].trim()
            val nowSp = System.currentTimeMillis()
            messages.add(ChatMsg(role = "user", content = displayUser, createdAt = nowSp, startedAt = nowSp))
            val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
                NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
            if (!isRemote && rt != null) {
                val replyText = when {
                    spArg.isEmpty() -> "Current system prompt:\n\n${rt.agy.toolkit.getSystemPrompt()}"
                    spArg.equals("reset", ignoreCase = true) || spArg.equals("default", ignoreCase = true) -> {
                        rt.agy.toolkit.setSystemPrompt("")
                        "System prompt reset to default."
                    }
                    else -> {
                        rt.agy.toolkit.setSystemPrompt(spArg)
                        "Saved new system prompt."
                    }
                }
                messages.add(ChatMsg(role = "assistant", content = replyText, createdAt = nowSp, startedAt = nowSp, completedAt = nowSp))
                syncEmptyState()
                chatAdapter.notifyDataSetChanged()
                chatRecycler.scrollToPosition(messages.lastIndex)
                return
            } else {
                val replyMsg = ChatMsg(role = "assistant", content = "", status = "Updating system prompt…", createdAt = nowSp, startedAt = nowSp)
                messages.add(replyMsg)
                syncEmptyState()
                chatAdapter.notifyDataSetChanged()
                bgExec.submit {
                    val ep = NodeForegroundService.getRemoteEndpoint(activity).trimEnd('/')
                    val tok = NodeForegroundService.getRemoteToken(activity)
                    val out = try {
                        val url = java.net.URL("$ep/system-prompt")
                        val conn = (url.openConnection() as java.net.HttpURLConnection).apply {
                            connectTimeout = 10_000
                            readTimeout = 15_000
                            setRequestProperty("Authorization", "Bearer $tok")
                            if (spArg.isNotEmpty()) {
                                requestMethod = "POST"
                                doOutput = true
                                setRequestProperty("Content-Type", "application/json")
                                val payload = JSONObject().put("systemPrompt", if (spArg.equals("reset", true) || spArg.equals("default", true)) "" else spArg)
                                outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
                            } else {
                                requestMethod = "GET"
                            }
                        }
                        val body = conn.inputStream.bufferedReader().readText()
                        val j = JSONObject(body)
                        when {
                            spArg.isEmpty() -> "Current system prompt:\n\n${j.optString("systemPrompt")}"
                            spArg.equals("reset", true) || spArg.equals("default", true) -> "System prompt reset to default."
                            else -> "Saved new system prompt on remote node."
                        }
                    } catch (e: Exception) {
                        "Failed to update system prompt: ${e.message}"
                    }
                    mainHandler.post {
                        replyMsg.status = ""
                        replyMsg.content = out
                        replyMsg.completedAt = System.currentTimeMillis()
                        chatAdapter.notifyDataSetChanged()
                    }
                }
                return
            }
        }

        mainHandler.removeCallbacks(clearLocalTypingRunnable)
        reportLocalTyping(false)

        val mySender = currentSenderInfo()
        val priorJson = JSONArray()
        for (m in messages) {
            val obj = JSONObject()
                .put("role", m.role)
                .put("content", m.content)
            if (m.createdAt > 0L) obj.put("createdAt", m.createdAt)
            if (m.userCancelled) obj.put("userCancelled", true)
            if (m.senderId.isNotBlank()) obj.put("senderId", m.senderId)
            if (m.senderName.isNotBlank()) obj.put("senderName", m.senderName)
            if (m.senderColor.isNotBlank()) obj.put("senderColor", m.senderColor)
            if (m.senderAvatar.isNotBlank()) obj.put("senderAvatar", m.senderAvatar)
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
        val userMsg = ChatMsg(
            role = "user",
            content = displayUser,
            createdAt = now,
            startedAt = now,
            senderId = mySender.id,
            senderName = mySender.name,
            senderColor = mySender.color,
            senderAvatar = mySender.avatar
        )

        val cidSnapshot = activeConversationId
        val mentionsAi = Regex("(?:^|\\s)@(?:agy|ai)\\b", RegexOption.IGNORE_CASE).containsMatchIn(displayUser)
        val isSlashCli = displayUser.startsWith("/agy ") || displayUser == "/agy"
        if (rt != null && groupMentionOnly && !mentionsAi && !isSlashCli) {
            messages.add(userMsg)
            syncEmptyState()
            chatAdapter.notifyItemInserted(messages.lastIndex)
            chatRecycler.scrollToPosition(messages.lastIndex)
            bgExec.submit {
                val savedCid = rt.server.convStore.appendUserOnlyMessage(
                    requestedConversationId = cidSnapshot,
                    userText = displayUser,
                    sender = mySender,
                    priorMessages = priorJson
                )
                val updated = rt.server.convStore.getConversation(savedCid)
                lastSyncedSignature = buildConversationSignature(updated?.optJSONArray("messages"))
                mainHandler.post {
                    if (activeConversationId.isNullOrBlank()) activeConversationId = savedCid
                    refreshConversationsDrawer()
                }
            }
            return
        }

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

        turnExec.submit {
            if (isRemoteMode) {
                try {
                    val base = NodeForegroundService.getRemoteEndpoint(activity).removeSuffix("/chat").removeSuffix("/")
                    val tok = NodeForegroundService.getRemoteToken(activity)
                    val hasOtherSenders = messages.any { it.role == "user" && it.senderId.isNotBlank() && it.senderId != mySender.id }
                    val promptBody = if (hasOtherSenders && mySender.name.isNotBlank()) "[From ${mySender.name}]: $displayUser" else displayUser
                    val remoteAtts = JSONArray()
                    for ((idx, att) in attsSnapshot.withIndex()) {
                        val safe = att.name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "file_$idx" }.take(80)
                        val relTarget = "uploads/${System.currentTimeMillis()}_${idx}_$safe"
                        val encodedRel = relTarget.split("/").joinToString("/") { java.net.URLEncoder.encode(it, "UTF-8").replace("+", "%20") }
                        val f = att.localFile?.takeIf { it.exists() && it.isFile }
                        val len = f?.length() ?: att.bytes.size.toLong()
                        var uploadedRel = ""
                        try {
                            val upConn = (java.net.URL("$base/files/$encodedRel").openConnection() as java.net.HttpURLConnection).apply {
                                requestMethod = "PUT"
                                doOutput = true
                                connectTimeout = 15_000
                                readTimeout = 180_000
                                setFixedLengthStreamingMode(len)
                                setRequestProperty("Content-Type", att.mimeType.ifBlank { "application/octet-stream" })
                                if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                            }
                            upConn.outputStream.use { os ->
                                if (f != null) {
                                    f.inputStream().use { inp -> inp.copyTo(os, 64 * 1024) }
                                } else {
                                    os.write(att.bytes)
                                }
                            }
                            if (upConn.responseCode in 200..299) {
                                val upObj = try { JSONObject(upConn.inputStream.bufferedReader().readText()) } catch (_: Exception) { JSONObject() }
                                uploadedRel = upObj.optString("path", relTarget)
                            }
                            upConn.disconnect()
                        } catch (_: Exception) {}
                        if (uploadedRel.isNotBlank()) {
                            remoteAtts.put(JSONObject().apply {
                                put("name", att.name)
                                put("mimeType", att.mimeType)
                                put("size", len)
                                put("workspacePath", uploadedRel)
                            })
                        } else if (len <= 15L * 1024L * 1024L) {
                            val rawBytes = f?.readBytes() ?: att.bytes
                            remoteAtts.put(JSONObject().apply {
                                put("name", att.name)
                                put("mimeType", att.mimeType)
                                put("size", rawBytes.size)
                                put("dataBase64", android.util.Base64.encodeToString(rawBytes, android.util.Base64.NO_WRAP))
                            })
                        }
                    }
                    val payload = JSONObject().apply {
                        put("prompt", promptBody)
                        if (!cidSnapshot.isNullOrBlank()) put("conversationId", cidSnapshot)
                        if (!chosenModel.isNullOrBlank()) put("model", chosenModel)
                        if (remoteAtts.length() > 0) put("attachments", remoteAtts)
                        put("priorMessages", priorJson)
                        put("sender", JSONObject().apply {
                            put("id", mySender.id)
                            put("name", mySender.name)
                            put("color", mySender.color)
                            put("avatar", mySender.avatar)
                        })
                    }
                    val conn = (java.net.URL("$base/chat").openConnection() as java.net.HttpURLConnection).apply {
                        requestMethod = "POST"
                        doOutput = true
                        connectTimeout = 10000
                        readTimeout = 180000
                        setRequestProperty("Content-Type", "application/json")
                        if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                    }
                    conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
                    val code = conn.responseCode
                    val raw = (if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream))
                        .bufferedReader().readText()
                    val obj = try { JSONObject(raw) } catch (_: Exception) { JSONObject() }
                    if (code !in 200..299 || obj.optBoolean("ok", true) == false) {
                        val err = obj.optString("error").ifBlank { "HTTP $code: ${raw.take(200)}" }
                        mainHandler.post { finishAssistantMessage(assistantMsg, "Error: $err", isErr = true) }
                        return@submit
                    }
                    val finalCid = obj.optString("conversationId").ifBlank { cidSnapshot }
                    val finalReply = obj.optString("reply")
                        .ifBlank { obj.optString("text") }
                        .ifBlank { obj.optString("content") }
                    mainHandler.post {
                        if (!finalCid.isNullOrBlank()) activeConversationId = finalCid
                        finishAssistantMessage(assistantMsg, finalReply.ifBlank { "(No response)" }, isErr = false)
                        refreshConversationsDrawer()
                    }
                } catch (e: Exception) {
                    mainHandler.post { finishAssistantMessage(assistantMsg, "Error: ${e.message}", isErr = true) }
                }
                return@submit
            }

            val localRt = rt ?: run {
                mainHandler.post { finishAssistantMessage(assistantMsg, "Error: Node runtime not started.", isErr = true) }
                return@submit
            }
            val turnKey = localRt.server.convStore.startTurn(
                requestedConversationId = cidSnapshot,
                userText = displayUser,
                priorMessages = priorJson,
                sender = mySender,
                isGroup = true
            )
            val attPrefix = saveAttachmentsToWorkspace(localRt, attsSnapshot)
            val hasOtherSenders = messages.any { it.role == "user" && it.senderId.isNotBlank() && it.senderId != mySender.id }
            val promptBody = if (hasOtherSenders && mySender.name.isNotBlank()) "[From ${mySender.name}]: $displayUser" else displayUser
            val fullPrompt = attPrefix + promptBody

            try {
                if (isSlashCli) {
                    val rawArgs = displayUser.removePrefix("/agy").trim()
                    val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
                    val cliOut = localRt.agy.runDirectCli(argsList)
                    val reply = "```\n$cliOut\n```"
                    localRt.server.convStore.finishTurn(
                        turnKey = turnKey,
                        finalConversationId = cidSnapshot,
                        userText = displayUser,
                        reply = reply,
                        tools = null,
                        priorMessages = priorJson,
                        sender = mySender,
                        isGroup = true
                    )
                    mainHandler.post { finishAssistantMessage(assistantMsg, reply, isErr = false) }
                    return@submit
                }

                val onEventDirect: (JSONObject) -> Unit = { ev ->
                    val fText = ev.optString("followup", "").trim()
                    if (fText.isNotEmpty()) {
                        localRt.server.convStore.appendAutonomousAssistantMessage(cidSnapshot, fText, "FOLLOWUP")
                    }
                    localRt.server.convStore.updateLiveTurn(turnKey, ev)
                    handleDirectAgentEvent(assistantMsg, ev)
                }

                val isAblModel = chosenModel != null && chosenModel.startsWith("abl:")
                val useLocalGguf = chosenModel != null && chosenModel.startsWith("gguf:")
                localRt.server.mindLoop.onUserTurnStarted(chosenModel, cidSnapshot)
                var mindCid: String? = cidSnapshot
                var mindReply = ""
                val finalCid: String?
                val finalReply: String
                try {
                    val result = when {
                        isAblModel -> {
                            localRt.server.ablAgent.runTurn(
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
                            localRt.server.ggufAgent.runTurn(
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
                            localRt.agy.runTurn(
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

                    finalCid = result.optString("conversationId").ifBlank { cidSnapshot }
                    finalReply = result.optString("reply")
                    mindCid = finalCid
                    mindReply = finalReply
                    val wasCancelled = cancelFlag.get()
                    localRt.server.convStore.finishTurn(
                        turnKey = turnKey,
                        finalConversationId = finalCid,
                        userText = displayUser,
                        reply = finalReply,
                        tools = result.optJSONArray("tools"),
                        priorMessages = priorJson,
                        sender = mySender,
                        isGroup = true,
                        phases = result.optJSONArray("phases"),
                        steps = result.optJSONArray("steps"),
                        userCancelled = wasCancelled
                    )
                } finally {
                    localRt.server.mindLoop.onUserTurnFinished(mindCid, displayUser, mindReply, userCancelled = cancelFlag.get())
                }
                if (!finalCid.isNullOrBlank()) {
                    val saved = localRt.server.convStore.getConversation(finalCid)
                    lastSyncedSignature = buildConversationSignature(saved?.optJSONArray("messages"))
                }
                mainHandler.post {
                    if (!finalCid.isNullOrBlank()) activeConversationId = finalCid
                    val targetMsg = messages.getOrNull(streamingMsgIndex) ?: assistantMsg
                    val wasCancelled = cancelFlag.get()
                    val shown = if (wasCancelled && targetMsg.content.isBlank() && finalReply.isBlank()) "(Paused by user)" else finalReply.ifBlank { targetMsg.content }
                    finishAssistantMessage(targetMsg, shown, isErr = false, userCancelled = wasCancelled)
                }
            } catch (e: Exception) {
                mainHandler.post {
                    val targetMsg = messages.getOrNull(streamingMsgIndex) ?: assistantMsg
                    finishAssistantMessage(targetMsg, "Error: ${e.message}", isErr = true)
                }
            }
        }
    }

    private fun handleDirectAgentEvent(fallbackMsg: ChatMsg, ev: JSONObject) {
        val statusStr = ev.optString("status")
        val phaseObj = ev.optJSONObject("phase")
        val toolObj = ev.optJSONObject("tool")
        val stepsArr = ev.optJSONArray("steps")
        val delta = ev.optString("delta")
        val followupText = ev.optString("followup")
        val cid = ev.optString("conversationId")

        mainHandler.post {
            if (cid.isNotBlank()) activeConversationId = cid
            val msg = messages.getOrNull(streamingMsgIndex) ?: fallbackMsg
            if (followupText.isNotBlank()) {
                val now = System.currentTimeMillis()
                msg.status = ""
                msg.completedAt = now
                msg.durationMs = maxOf(0L, now - msg.startedAt)
                msg.content = followupText
                for (p in msg.phases) {
                    if (p.status == "running") {
                        p.status = "done"
                        p.durationMs = maxOf(0L, now - p.startedAt)
                    }
                }
                for (t in msg.tools) {
                    if (t.status == "running") {
                        t.status = "done"
                        t.durationMs = maxOf(0L, now - t.startedAt)
                    }
                }
                val prevIdx = streamingMsgIndex
                if (prevIdx in messages.indices) {
                    chatAdapter.notifyItemChanged(prevIdx)
                }
                val nextMsg = ChatMsg(
                    role = "assistant",
                    content = "",
                    status = "Continuing…",
                    createdAt = now,
                    startedAt = now
                )
                messages.add(nextMsg)
                streamingMsgIndex = messages.size - 1
                chatAdapter.notifyItemInserted(streamingMsgIndex)
                chatRecycler.scrollToPosition(streamingMsgIndex)
                return@post
            }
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
                val tId = toolObj.optString("id", "")
                val tName = toolObj.optString("name", "tool")
                val tStatus = toolObj.optString("status", "running")
                val runningIdx = if (tId.isNotBlank()) {
                    msg.tools.indexOfFirst { it.id == tId && it.status == "running" }
                        .takeIf { it >= 0 }
                        ?: msg.tools.indexOfFirst { it.name == tName && it.status == "running" }
                } else {
                    msg.tools.indexOfFirst { it.name == tName && it.status == "running" }
                }
                val now = System.currentTimeMillis()
                if (runningIdx >= 0 && tStatus != "running") {
                    val cur = msg.tools[runningIdx]
                    cur.status = tStatus
                    cur.label = toolObj.optString("label", cur.label)
                    toolObj.optJSONObject("args")?.let { cur.args = it }
                    cur.output = toolObj.optString("output", cur.output)
                    cur.durationMs = if (toolObj.has("durationMs")) toolObj.optLong("durationMs") else maxOf(0L, now - cur.startedAt)
                    if (toolObj.optBoolean("isEdit", false)) {
                        cur.isEdit = true
                        cur.added = toolObj.optInt("added", cur.added)
                        cur.removed = toolObj.optInt("removed", cur.removed)
                        cur.diff = toolObj.optString("diff", cur.diff)
                    }
                    toolObj.optString("relPath", "").takeIf { it.isNotBlank() }?.let { cur.relPath = it }
                } else {
                    msg.tools.add(
                        ToolItem(
                            id = tId,
                            name = tName,
                            status = tStatus,
                            label = toolObj.optString("label", tName),
                            args = toolObj.optJSONObject("args") ?: JSONObject(),
                            output = toolObj.optString("output", ""),
                            startedAt = now,
                            durationMs = if (tStatus == "running") null else if (toolObj.has("durationMs")) toolObj.optLong("durationMs") else 0L,
                            detailOpen = false,
                            isEdit = toolObj.optBoolean("isEdit", false),
                            added = toolObj.optInt("added", 0),
                            removed = toolObj.optInt("removed", 0),
                            diff = toolObj.optString("diff", ""),
                            relPath = toolObj.optString("relPath", "")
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

    private fun finishAssistantMessage(
        msg: ChatMsg,
        finalContent: String,
        isErr: Boolean,
        userCancelled: Boolean = false
    ) {
        val now = System.currentTimeMillis()
        msg.status = ""
        msg.completedAt = now
        msg.durationMs = maxOf(0L, now - msg.startedAt)
        msg.content = finalContent
        msg.isError = isErr
        msg.userCancelled = userCancelled
        for (p in msg.phases) {
            if (p.status == "running") {
                p.status = "done"
                p.durationMs = maxOf(0L, now - p.startedAt)
            }
        }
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
        if (!isErr && !userCancelled && finalContent.isNotBlank()) {
            runCatching {
                val voice = VoiceEngine.shared(activity)
                if (voice.autoSpeak) voice.speak(finalContent)
            }
        }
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
        val safeTs = if (ts > 0L) ts else System.currentTimeMillis()
        val diffSec = maxOf(0L, (System.currentTimeMillis() - safeTs) / 1000L)
        val rel = when {
            diffSec < 10 -> "Just now"
            diffSec < 60 -> "${diffSec}s ago"
            diffSec < 3600 -> "${diffSec / 60}m ago"
            diffSec < 86400 -> "${diffSec / 3600}h ago"
            else -> "${diffSec / 86400}d ago"
        }
        return try {
            val clock = java.text.SimpleDateFormat("h:mm a", java.util.Locale.US).format(java.util.Date(safeTs))
            "$clock · $rel"
        } catch (_: Exception) {
            rel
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

        fun firaSpan() = object : android.text.style.MetricAffectingSpan() {
            override fun updateDrawState(tp: android.text.TextPaint) { tp.typeface = firaTypeface }
            override fun updateMeasureState(tp: android.text.TextPaint) { tp.typeface = firaTypeface }
        }

        fun cleanProseSegment(seg: String): String {
            val out = mutableListOf<String>()
            for (line in seg.lines()) {
                val t = line.trim()
                if (t.startsWith("|") && t.endsWith("|")) {
                    val inner = t.trim('|').trim()
                    if (inner.isEmpty() || inner.all { it == '-' || it == ':' || it == '|' || it.isWhitespace() }) {
                        continue
                    }
                    val cells = t.trim('|').split('|').map { it.trim() }.filter { it.isNotEmpty() }
                    if (cells.isEmpty()) continue
                    if (cells.size >= 2) {
                        out.add("• **${cells[0]}:** ${cells.drop(1).joinToString(" · ")}")
                    } else {
                        out.add("• ${cells[0]}")
                    }
                    continue
                }
                val hMatch = Regex("^#{1,4}\\s+(.+)$").matchEntire(t)
                if (hMatch != null) {
                    out.add("**${hMatch.groupValues[1].trim()}**")
                    continue
                }
                out.add(line)
            }
            return out.joinToString("\n")
        }

        fun appendInline(rawSeg: String) {
            val seg = cleanProseSegment(rawSeg)
            val inlineRegex = Regex("(`[^`\\n]+`|\\*\\*[^*\\n]+\\*\\*)")
            var pos = 0
            for (m in inlineRegex.findAll(seg)) {
                if (m.range.first > pos) sb.append(seg.substring(pos, m.range.first))
                val tok = m.value
                val start = sb.length
                if (tok.startsWith("`")) {
                    sb.append(tok.substring(1, tok.length - 1))
                    sb.setSpan(firaSpan(), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                    sb.setSpan(BackgroundColorSpan(glassFill(palette.codeBg)), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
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
            sb.setSpan(firaSpan(), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
            sb.setSpan(BackgroundColorSpan(glassFill(palette.codeBg)), start, sb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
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

        private fun densityGapDp(): Int = when (prefs.getString("theme_density", "cozy")) {
            "compact" -> 9
            "spacious" -> 22
            else -> 15
        }

        private fun bubbleCornerDp(): Int = when (prefs.getString("theme_shape", "pill")) {
            "rounded" -> 12
            "sharp" -> 4
            else -> 18
        }

        private fun buildUserItemView(): LinearLayout {
            val row = LinearLayout(activity).apply {
                tag = "userRow"
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.END
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(densityGapDp())
                }
            }
            val senderRow = LinearLayout(activity).apply {
                tag = "senderRow"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(4)
                }
            }
            val avatarStart = AvatarRingView(22).apply {
                tag = "avatarStart"
                visibility = View.GONE
                layoutParams = LinearLayout.LayoutParams(dp(22), dp(22)).apply { marginEnd = dp(6) }
            }
            val senderNameTv = TextView(activity).apply {
                tag = "senderName"
                typeface = Typeface.create(uiTypeface, Typeface.BOLD)
                setTextColor(palette.accent)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            }
            val avatarEnd = AvatarRingView(22).apply {
                tag = "avatarEnd"
                visibility = View.GONE
                layoutParams = LinearLayout.LayoutParams(dp(22), dp(22)).apply { marginStart = dp(6) }
            }
            senderRow.addView(avatarStart)
            senderRow.addView(senderNameTv)
            senderRow.addView(avatarEnd)

            val bStyle = prefs.getString("theme_bubble_style", "gradient")
            val rDp = bubbleCornerDp()
            val userCorner = if (prefs.getString("theme_shape", "pill") == "rounded") "none" else "br"
            val bubbleBg: Drawable = when (bStyle) {
                "solid" -> roundedBg(palette.userBg, rDp)
                "minimal" -> roundedBg(Color.TRANSPARENT, rDp, palette.borderStrong, 1)
                "glass" -> roundedBg(withAlpha(palette.userBg, 0.35f), rDp, withAlpha(palette.accent, 0.45f), 1)
                else -> bubbleBg(palette.userBg, palette.userBg2, rDp, userCorner)
            }
            val bubbleFg = if (bStyle == "minimal") palette.text else palette.userFg
            val bubble = TextView(activity).apply {
                tag = "body"
                typeface = firaTypeface
                setTextColor(bubbleFg)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setLineSpacing(dp(3).toFloat(), 1.0f)
                gravity = Gravity.END
                setTextIsSelectable(true)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                background = bubbleBg
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                maxWidth = (activity.resources.displayMetrics.widthPixels * 0.86f).toInt()
            }
            val ts = TextView(activity).apply {
                tag = "ts"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.68f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(2), dp(3), dp(2), 0)
            }
            row.addView(senderRow)
            row.addView(bubble)
            row.addView(ts)
            return row
        }

        private fun buildAssistantItemView(): LinearLayout {
            val row = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.START
                layoutParams = RecyclerView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(densityGapDp())
                }
            }
            val bStyle = prefs.getString("theme_bubble_style", "gradient")
            val rDp = bubbleCornerDp()
            val asstCorner = if (prefs.getString("theme_shape", "pill") == "rounded") "none" else "bl"
            val cardBg: Drawable = when (bStyle) {
                "solid" -> bubbleBg(palette.surface, null, rDp, asstCorner, palette.border, 1)
                "minimal" -> bubbleBg(Color.TRANSPARENT, null, rDp, asstCorner, glassStroke(), 1)
                else -> bubbleBg(glassFill(palette.surface), null, rDp, asstCorner, glassStroke(), 1)
            }
            val maxW = (activity.resources.displayMetrics.widthPixels * 0.94f).toInt()
            val card = LinearLayout(activity).apply {
                tag = "card"
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                setPadding(dp(14), dp(10), dp(14), dp(10))
                background = cardBg
            }

            // Main reply body (top of assistant card)
            val body = TextView(activity).apply {
                tag = "body"
                typeface = firaTypeface
                setTextColor(palette.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                setLineSpacing(dp(4).toFloat(), 1.0f)
                setTextIsSelectable(true)
                maxWidth = maxW - dp(28)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(4)
                }
            }
            card.addView(body)

            // Inline media container (images & audio player pills) below message body
            val mediaCol = LinearLayout(activity).apply {
                tag = "mediaCol"
                orientation = LinearLayout.VERTICAL
                visibility = View.GONE
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
            }
            card.addView(mediaCol)

            // Work header below message content (`.work-group > summary`)
            val workHeader = LinearLayout(activity).apply {
                tag = "workHeader"
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                isClickable = true
                isFocusable = true
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(2)
                }
                setPadding(0, dp(2), 0, dp(2))
            }
            val workTitle = ShimmerTextView().apply {
                tag = "workTitle"
                typeface = firaTypeface
                setTextColor(palette.muted)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                maxWidth = (activity.resources.displayMetrics.widthPixels * 0.62f).toInt()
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

            // Collapsible command/steps accordion inside a max-height scroll box below shimmer text
            val stepsWrap = LinearLayout(activity).apply {
                tag = "stepsWrap"
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(4)
                    bottomMargin = dp(2)
                    marginStart = dp(4)
                }
            }
            val leftRail = View(activity).apply {
                layoutParams = LinearLayout.LayoutParams(dp(2), ViewGroup.LayoutParams.MATCH_PARENT).apply {
                    marginEnd = dp(10)
                }
                setBackgroundColor(palette.border)
            }
            val maxStepsH = dp(220)
            val stepsScroll = object : ScrollView(activity) {
                override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
                    val capped = MeasureSpec.makeMeasureSpec(maxStepsH, MeasureSpec.AT_MOST)
                    super.onMeasure(widthMeasureSpec, capped)
                }
            }.apply {
                isNestedScrollingEnabled = true
                isVerticalScrollBarEnabled = true
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                setOnTouchListener { v, _ ->
                    if (v.canScrollVertically(1) || v.canScrollVertically(-1)) {
                        v.parent?.requestDisallowInterceptTouchEvent(true)
                    }
                    false
                }
            }
            val stepsCol = LinearLayout(activity).apply {
                tag = "stepsCol"
                orientation = LinearLayout.VERTICAL
                layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            }
            // Multi-step checklist card (collapsible under shimmering status inside stepsScroll)
            val planCard = LinearLayout(activity).apply {
                tag = "planCard"
                orientation = LinearLayout.VERTICAL
                visibility = View.GONE
                setPadding(dp(10), dp(8), dp(10), dp(8))
                background = roundedBg(glassFill(palette.surface2, 0.65f), 10, glassStroke(), 1)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = dp(6)
                }
            }
            stepsCol.addView(planCard)
            stepsScroll.addView(stepsCol)
            stepsWrap.addView(leftRail)
            stepsWrap.addView(stepsScroll)
            card.addView(stepsWrap)
            row.addView(card)

            val metaRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val ts = TextView(activity).apply {
                tag = "ts"
                typeface = firaTypeface
                setTextColor(withAlpha(palette.muted, 0.68f))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                setPadding(dp(2), dp(3), dp(2), 0)
            }
            val speakBtn = TextView(activity).apply {
                tag = "speakBtn"
                text = "🔊"
                contentDescription = "Speak this reply aloud"
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                setPadding(dp(8), dp(3), dp(8), 0)
                alpha = 0.7f
                visibility = View.GONE
            }
            metaRow.addView(ts)
            metaRow.addView(speakBtn)
            row.addView(metaRow)
            return row
        }

        override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
            onBindViewHolder(holder, position, mutableListOf())
        }

        override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int, payloads: MutableList<Any>) {
            val msg = messages[position]
            if (payloads.contains(PAYLOAD_TS)) {
                if (holder is UserVH) holder.ts.text = formatRelativeAge(msg.createdAt)
                else if (holder is AssistantVH) holder.ts.text = formatRelativeAge(msg.createdAt)
                return
            }
            if (holder is UserVH) {
                val me = currentSenderInfo()
                val isPeer = msg.senderId.isNotBlank() && msg.senderId != me.id
                val displayLabel = when {
                    msg.senderName.isNotBlank() -> msg.senderName
                    isPeer -> {
                        val t = (kotlin.math.abs(msg.senderId.hashCode()) % 10000).toString().padStart(4, '0')
                        "Client#$t"
                    }
                    else -> me.name
                }
                val colorHex = when {
                    msg.senderColor.isNotBlank() -> msg.senderColor
                    !isPeer -> me.color
                    else -> "#8AB4F8"
                }
                val avatarUrl = when {
                    msg.senderAvatar.isNotBlank() -> msg.senderAvatar
                    !isPeer -> me.avatar
                    else -> ""
                }
                val accentInt = parseHexOrNull(colorHex) ?: palette.accent
                val bStyle = prefs.getString("theme_bubble_style", "gradient")
                val rDp = bubbleCornerDp()

                holder.row.gravity = if (isPeer) Gravity.START else Gravity.END
                holder.body.gravity = if (isPeer) Gravity.START else Gravity.END
                holder.senderRow.visibility = View.VISIBLE
                holder.senderName.text = displayLabel
                holder.senderName.setTextColor(accentInt)
                if (isPeer) {
                    holder.avatarStart.visibility = View.VISIBLE
                    holder.avatarEnd.visibility = View.GONE
                    holder.avatarStart.setAvatar(displayLabel, colorHex, avatarUrl)
                    holder.body.background = bubbleBg(
                        mixColor(accentInt, glassFill(palette.surface, 0.90f), 0.14f),
                        null,
                        rDp,
                        "bl",
                        withAlpha(accentInt, 0.52f),
                        1
                    )
                    holder.body.setTextColor(palette.text)
                } else {
                    holder.avatarStart.visibility = View.GONE
                    holder.avatarEnd.visibility = View.VISIBLE
                    holder.avatarEnd.setAvatar(displayLabel, colorHex, avatarUrl)
                    holder.body.background = when (bStyle) {
                        "solid" -> roundedBg(palette.userBg, rDp)
                        "minimal" -> roundedBg(Color.TRANSPARENT, rDp, palette.borderStrong, 1)
                        "glass" -> roundedBg(withAlpha(palette.userBg, 0.35f), rDp, withAlpha(palette.accent, 0.45f), 1)
                        else -> bubbleBg(palette.userBg, palette.userBg2, rDp, "br")
                    }
                    holder.body.setTextColor(if (bStyle == "minimal") palette.text else palette.userFg)
                }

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
                val canSpeak = msg.status.isEmpty() && !msg.isError && msg.content.isNotBlank()
                vh.speakBtn.visibility = if (canSpeak) View.VISIBLE else View.GONE
                vh.speakBtn.setOnClickListener {
                    val voice = VoiceEngine.shared(activity)
                    if (voice.speaking) voice.stop() else voice.speak(msg.content)
                }
                if (msg.status.isEmpty()) {
                    bindAssistantMedia(vh, msg.content)
                } else {
                    vh.mediaCol.visibility = View.GONE
                }
            }
        }

        private fun bindAssistantWork(vh: AssistantVH, msg: ChatMsg, pos: Int) {
            val isWorking = msg.status.isNotEmpty() || msg.tools.any { it.status == "running" }
            val hasTools = msg.tools.isNotEmpty()
            val hasPhases = msg.phases.isNotEmpty()
            val hasSteps = msg.steps.isNotEmpty()
            val durMs = if (msg.durationMs > 0) msg.durationMs else maxOf(0L, System.currentTimeMillis() - msg.startedAt)

            if (!isWorking && !hasTools && !hasPhases && !hasSteps && durMs < 1000L) {
                vh.workTitle.setShimmerActive(false)
                vh.workHeader.visibility = View.GONE
                vh.stepsWrap.visibility = View.GONE
                return
            }

            vh.workHeader.visibility = View.VISIBLE
            val heading = when {
                isWorking -> msg.tools.lastOrNull { it.status == "running" }?.label ?: msg.status.ifBlank { "Thinking…" }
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
                hasSteps -> {
                    val doneCount = msg.steps.count { it.status == "done" }
                    if (doneCount == msg.steps.size) "Completed ${msg.steps.size} steps"
                    else "${doneCount}/${msg.steps.size} steps"
                }
                else -> "Thought for ${formatElapsed(durMs)}"
            }
            vh.workTitle.text = heading
            vh.workTitle.setTextColor(palette.muted)
            vh.workTitle.setShimmerActive(isWorking)
            val stepProgress = if (hasSteps) {
                val doneCnt = msg.steps.count { it.status == "done" || it.status == "skipped" }
                "$doneCnt/${msg.steps.size}"
            } else ""
            vh.workDur.text = when {
                stepProgress.isNotEmpty() && (isWorking || hasTools) -> "$stepProgress · ${formatElapsed(durMs)}"
                stepProgress.isNotEmpty() -> stepProgress
                isWorking || hasTools -> formatElapsed(durMs)
                else -> ""
            }

            val hasDetails = hasTools || hasPhases || hasSteps
            val expanded = msg.workExpanded ?: false
            vh.workChev.text = if (!hasDetails) "" else if (expanded) "⌄" else "›"
            vh.workHeader.setOnClickListener {
                if (!hasDetails) return@setOnClickListener
                msg.workExpanded = !expanded
                val curPos = vh.bindingAdapterPosition.takeIf { it != RecyclerView.NO_POSITION } ?: pos
                notifyItemChanged(curPos, PAYLOAD_STATUS)
            }

            if (!hasDetails || !expanded) {
                vh.stepsWrap.visibility = View.GONE
                return
            }
            vh.stepsWrap.visibility = View.VISIBLE
            vh.stepsCol.removeAllViews()

            // Render multi-step checklist card inside collapsible stepsCol under the shimmer header
            if (hasSteps) {
                vh.planCard.visibility = View.VISIBLE
                vh.planCard.removeAllViews()
                val doneSteps = msg.steps.count { it.status == "done" || it.status == "skipped" }
                val totalSteps = msg.steps.size
                val allDone = doneSteps == totalSteps && msg.steps.none { it.status == "failed" }
                val planHead = LinearLayout(activity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = dp(5)
                    }
                }
                planHead.addView(TextView(activity).apply {
                    text = "TASKS"
                    typeface = firaTypeface
                    setTypeface(firaTypeface, Typeface.BOLD)
                    setTextColor(withAlpha(palette.muted, 0.85f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                    letterSpacing = 0.06f
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                planHead.addView(TextView(activity).apply {
                    text = "$doneSteps/$totalSteps"
                    typeface = firaTypeface
                    setTypeface(firaTypeface, Typeface.BOLD)
                    setTextColor(if (allDone) palette.ok else palette.accent)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                })
                vh.planCard.addView(planHead)

                val barTrack = FrameLayout(activity).apply {
                    layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(3)).apply {
                        bottomMargin = dp(8)
                    }
                    background = roundedBg(withAlpha(palette.border, 0.55f), 999)
                }
                val pct = if (totalSteps > 0) (doneSteps.toFloat() / totalSteps.toFloat()).coerceIn(0f, 1f) else 0f
                barTrack.addView(View(activity).apply {
                    layoutParams = FrameLayout.LayoutParams(
                        ((activity.resources.displayMetrics.widthPixels * 0.72f) * pct).toInt().coerceAtLeast(if (doneSteps > 0) dp(8) else 0),
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    background = roundedBg(if (allDone) palette.ok else palette.accent, 999)
                })
                vh.planCard.addView(barTrack)

                for ((idx, st) in msg.steps.withIndex()) {
                    val sRow = LinearLayout(activity).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        setPadding(0, if (idx == 0) 0 else dp(5), 0, 0)
                    }
                    sRow.addView(PlanIconView(st.status))
                    sRow.addView(TextView(activity).apply {
                        text = st.title
                        typeface = firaTypeface
                        if (st.status == "in_progress") setTypeface(firaTypeface, Typeface.BOLD)
                        setTextColor(
                            when (st.status) {
                                "done" -> palette.muted
                                "skipped" -> withAlpha(palette.muted, 0.58f)
                                "failed" -> palette.danger
                                "pending" -> withAlpha(palette.text, 0.72f)
                                else -> palette.text
                            }
                        )
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                    })
                    vh.planCard.addView(sRow)
                }
                (vh.planCard.parent as? ViewGroup)?.removeView(vh.planCard)
                vh.stepsCol.addView(vh.planCard)
            } else {
                vh.planCard.visibility = View.GONE
            }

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
                    setTextColor(withAlpha(palette.muted, 0.72f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                })
                pRow.addView(TextView(activity).apply {
                    text = p.label
                    typeface = firaTypeface
                    setTextColor(palette.muted)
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
                    setTextColor(withAlpha(palette.muted, 0.72f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                })
                tRow.addView(TextView(activity).apply {
                    text = labelText
                    typeface = firaTypeface
                    setTextColor(palette.muted)
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                })
                if (t.isEdit && (t.added > 0 || t.removed > 0)) {
                    if (t.added > 0) {
                        tRow.addView(TextView(activity).apply {
                            text = "+${t.added}"
                            typeface = firaTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                            setPadding(dp(4), dp(1), dp(4), dp(1))
                            background = roundedBg(withAlpha(palette.muted, 0.14f), 4)
                            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                marginStart = dp(4)
                            }
                        })
                    }
                    if (t.removed > 0) {
                        tRow.addView(TextView(activity).apply {
                            text = "-${t.removed}"
                            typeface = firaTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
                            setPadding(dp(4), dp(1), dp(4), dp(1))
                            background = roundedBg(withAlpha(palette.muted, 0.14f), 4)
                            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                                marginStart = dp(3)
                            }
                        })
                    }
                }
                tRow.addView(TextView(activity).apply {
                    text = "${t.durationMs?.let { formatStepElapsed(it) + " " } ?: ""}${if (t.detailOpen) "⌄" else "›"}"
                    typeface = firaTypeface
                    setTextColor(withAlpha(palette.muted, 0.65f))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                    setPadding(dp(6), 0, 0, 0)
                })
                tWrap.addView(tRow)

                if (t.detailOpen) {
                    val detailText: CharSequence = if (t.diff.isNotBlank()) {
                        val diffSb = SpannableStringBuilder()
                        val lines = t.diff.lines()
                        for ((li, dl) in lines.withIndex()) {
                            val st = diffSb.length
                            diffSb.append(dl)
                            val col = when {
                                dl.startsWith("+") -> palette.ok
                                dl.startsWith("-") -> palette.danger
                                dl.startsWith("@@") -> palette.accent
                                else -> palette.muted
                            }
                            diffSb.setSpan(ForegroundColorSpan(col), st, diffSb.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                            if (li < lines.lastIndex) diffSb.append("\n")
                        }
                        diffSb
                    } else {
                        buildString {
                            if (t.args.length() > 0) append(t.args.toString(2)).append("\n\n")
                            if (t.output.isNotBlank()) append(t.output.take(1600))
                        }.trim()
                    }
                    if (detailText.isNotEmpty()) {
                        tWrap.addView(TextView(activity).apply {
                            text = detailText
                            typeface = firaTypeface
                            setTextColor(palette.muted)
                            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                            setTextIsSelectable(true)
                            setPadding(dp(8), dp(6), dp(8), dp(6))
                            background = roundedBg(glassFill(palette.codeBg), 7, glassStroke(), 1)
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

    private inner class UserVH(val row: LinearLayout) : RecyclerView.ViewHolder(row) {
        val senderRow: LinearLayout = row.findViewWithTag("senderRow")
        val avatarStart: AvatarRingView = row.findViewWithTag("avatarStart")
        val senderName: TextView = row.findViewWithTag("senderName")
        val avatarEnd: AvatarRingView = row.findViewWithTag("avatarEnd")
        val body: TextView = row.findViewWithTag("body")
        val ts: TextView = row.findViewWithTag("ts")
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
        val mediaCol: LinearLayout = root.findViewWithTag("mediaCol")
        val ts: TextView = root.findViewWithTag("ts")
        val speakBtn: TextView = root.findViewWithTag("speakBtn")
    }

    private var activeAudioPlayer: MediaPlayer? = null
    private var activeAudioStopUi: (() -> Unit)? = null

    private fun extractMediaPaths(content: String): Triple<List<String>, List<String>, List<String>> {
        if (content.isBlank()) return Triple(emptyList(), emptyList(), emptyList())
        val imgExts = setOf("png", "jpg", "jpeg", "gif", "webp", "bmp", "avif", "heic", "heif", "ico")
        val audExts = setOf("mp3", "wav", "m4a", "aac", "ogg", "opus", "flac", "weba", "amr", "aiff", "aif", "wma", "mid", "midi", "mka")
        val vidExts = setOf("mp4", "m4v", "webm", "mov", "mkv", "avi", "3gp", "ogv")
        val imgs = linkedSetOf<String>()
        val auds = linkedSetOf<String>()
        val vids = linkedSetOf<String>()
        fun classify(raw: String) {
            val clean = raw.trim().trim('`', '"', '\'', '(', ')', '<', '>', ',', ';')
                .removePrefix("file://")
            if (clean.isEmpty()) return
            val noQuery = clean.substringBefore('?').substringBefore('#')
            val ext = noQuery.substringAfterLast('.', "").lowercase()
            when {
                ext in imgExts -> imgs.add(clean)
                ext in audExts -> auds.add(clean)
                ext in vidExts -> vids.add(clean)
            }
        }
        Regex("!\\[[^\\]]*\\]\\(([^)\\s]+)\\)").findAll(content).forEach { classify(it.groupValues[1]) }
        Regex("\\[[^\\]]+\\]\\(([^)\\s]+)\\)").findAll(content).forEach { classify(it.groupValues[1]) }
        Regex("`([^`\\n]+)`").findAll(content).forEach { classify(it.groupValues[1]) }
        Regex("(?:https?://|file:///|/workspace/|[A-Za-z0-9_./-]+/)?[A-Za-z0-9_.-]+\\.(?:png|jpe?g|gif|webp|bmp|avif|heic|heif|ico|mp3|wav|m4a|aac|ogg|opus|flac|weba|amr|aiff?|wma|midi?|mka|mp4|m4v|webm|mov|mkv|avi|3gp|ogv)(?:\\?[^\\s)]*)?", RegexOption.IGNORE_CASE)
            .findAll(content).forEach { classify(it.value) }
        return Triple(imgs.toList(), auds.toList(), vids.toList())
    }

    private fun resolveWorkspaceOrRemoteMedia(rawPath: String): Pair<File?, String?> {
        val clean = rawPath.trim()
        if (clean.startsWith("http://", true) || clean.startsWith("https://", true)) {
            return null to clean
        }
        val rt = NodeForegroundService.liveRuntime
        val isRemote = NodeForegroundService.getTargetMode(activity) == "remote" &&
            NodeForegroundService.getRemoteEndpoint(activity).isNotBlank()
        val wsIdx = clean.indexOf("/workspace/", ignoreCase = true)
        val relPath = when {
            wsIdx >= 0 -> clean.substring(wsIdx + "/workspace/".length).trimStart('/')
            clean.startsWith("/files/", ignoreCase = true) -> clean.substring("/files/".length).trimStart('/')
            else -> clean.trimStart('.', '/')
        }
        if (isRemote) {
            val ep = NodeForegroundService.getRemoteEndpoint(activity).trimEnd('/')
            val tok = NodeForegroundService.getRemoteToken(activity)
            val encRel = relPath.split('/').joinToString("/") { java.net.URLEncoder.encode(it, "UTF-8").replace("+", "%20") }
            val q = if (tok.isNotBlank()) "?token=${java.net.URLEncoder.encode(tok, "UTF-8")}" else ""
            return null to "$ep/files/$encRel$q"
        }
        if (rt != null) {
            val direct = if (clean.startsWith("/")) File(clean) else null
            if (direct != null && direct.exists() && direct.isFile) return direct to null
            val wsFile = File(rt.agy.workspaceDir, relPath)
            if (wsFile.exists() && wsFile.isFile) return wsFile to null
            val baseOnly = File(rt.agy.workspaceDir, relPath.substringAfterLast('/'))
            if (baseOnly.exists() && baseOnly.isFile) return baseOnly to null
        }
        return null to null
    }

    private fun bindAssistantMedia(vh: AssistantVH, content: String) {
        val (imgs, auds, vids) = extractMediaPaths(content)
        val key = (imgs + auds + vids).joinToString("|")
        if (vh.mediaCol.tag == "bound:$key" && vh.mediaCol.childCount > 0) {
            vh.mediaCol.visibility = if (imgs.isEmpty() && auds.isEmpty() && vids.isEmpty()) View.GONE else View.VISIBLE
            return
        }
        vh.mediaCol.removeAllViews()
        vh.mediaCol.tag = "bound:$key"
        if (imgs.isEmpty() && auds.isEmpty() && vids.isEmpty()) {
            vh.mediaCol.visibility = View.GONE
            return
        }
        vh.mediaCol.visibility = View.VISIBLE

        for (imgPath in imgs.take(6)) {
            val (localFile, remoteUrl) = resolveWorkspaceOrRemoteMedia(imgPath)
            if (localFile == null && remoteUrl == null) continue
            val title = imgPath.substringAfterLast('/').substringBefore('?')
            val thumb = ImageView(activity).apply {
                adjustViewBounds = true
                maxHeight = dp(220)
                scaleType = ImageView.ScaleType.FIT_CENTER
                background = roundedBg(glassFill(palette.surface, 0.7f), 10, glassStroke(), 1)
                setPadding(dp(2), dp(2), dp(2), dp(2))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = dp(6)
                }
            }
            vh.mediaCol.addView(thumb)
            bgExec.submit {
                val bmp = try {
                    if (localFile != null) {
                        BitmapFactory.decodeFile(localFile.absolutePath)
                    } else {
                        val conn = (java.net.URL(remoteUrl).openConnection() as java.net.HttpURLConnection).apply {
                            connectTimeout = 8_000
                            readTimeout = 15_000
                            val tok = NodeForegroundService.getRemoteToken(activity)
                            if (tok.isNotBlank()) setRequestProperty("Authorization", "Bearer $tok")
                        }
                        conn.inputStream.use { BitmapFactory.decodeStream(it) }
                    }
                } catch (_: Exception) { null }
                if (bmp != null) {
                    mainHandler.post {
                        thumb.setImageBitmap(bmp)
                        thumb.setOnClickListener { showImageLightbox(bmp, title) }
                    }
                } else {
                    mainHandler.post { thumb.visibility = View.GONE }
                }
            }
        }

        for (audPath in auds.take(6)) {
            val (localFile, remoteUrl) = resolveWorkspaceOrRemoteMedia(audPath)
            if (localFile == null && remoteUrl == null) continue
            val title = audPath.substringAfterLast('/').substringBefore('?')
            vh.mediaCol.addView(buildAudioPlayerPill(title, localFile, remoteUrl))
        }

        for (vidPath in vids.take(4)) {
            val (localFile, remoteUrl) = resolveWorkspaceOrRemoteMedia(vidPath)
            if (localFile == null && remoteUrl == null) continue
            val title = vidPath.substringAfterLast('/').substringBefore('?')
            if (localFile != null && !videoHasVisualTrack(localFile)) {
                vh.mediaCol.addView(buildAudioPlayerPill(title, localFile, remoteUrl))
            } else {
                vh.mediaCol.addView(buildVideoPlayerCard(title, localFile, remoteUrl))
            }
        }
    }

    private fun buildVideoPlayerCard(title: String, localFile: File?, remoteUrl: String?): View {
        val card = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(glassFill(palette.surface, 0.90f), 12, glassStroke(), 1)
            setPadding(dp(8), dp(8), dp(8), dp(8))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(6)
            }
        }
        val videoView = android.widget.VideoView(activity).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(210), Gravity.CENTER)
        }
        val frame = FrameLayout(activity).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(210))
            addView(videoView)
        }
        val mc = android.widget.MediaController(activity).apply {
            setAnchorView(frame)
        }
        videoView.setMediaController(mc)
        videoView.setOnPreparedListener { mp ->
            val v = effectiveMediaVolume()
            try { mp.setVolume(v, v) } catch (_: Exception) {}
        }
        if (localFile != null) {
            videoView.setVideoPath(localFile.absolutePath)
        } else if (remoteUrl != null) {
            val headers = mutableMapOf<String, String>()
            val tok = NodeForegroundService.getRemoteToken(activity)
            if (tok.isNotBlank()) headers["Authorization"] = "Bearer $tok"
            videoView.setVideoURI(android.net.Uri.parse(remoteUrl), headers)
        }
        val head = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(2), 0, dp(2), dp(6))
        }
        head.addView(TextView(activity).apply {
            text = title.ifBlank { "Video" }
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        head.addView(TextView(activity).apply {
            text = "Play"
            typeface = firaTypeface
            setTextColor(palette.accent)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(8), dp(3), dp(8), dp(3))
            background = roundedBg(withAlpha(palette.accent, 0.16f), 6)
            setOnClickListener {
                if (videoView.isPlaying) {
                    videoView.pause()
                    text = "Play"
                } else {
                    videoView.start()
                    text = "Pause"
                }
            }
        })
        card.addView(head)
        card.addView(frame)
        return card
    }

    private fun showImageLightbox(bitmap: Bitmap, title: String) {
        val dlg = Dialog(activity, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        val root = FrameLayout(activity).apply {
            setBackgroundColor(Color.argb(242, 8, 10, 14))
        }

        var currentScale = 1f
        var panX = 0f
        var panY = 0f
        lateinit var zoomBadge: TextView

        val zoomView = object : View(activity) {
            private val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
            private val drawMatrix = Matrix()
            private var lastX = 0f
            private var lastY = 0f
            private var dragging = false

            private val scaleDetector = ScaleGestureDetector(activity, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val prev = currentScale
                    currentScale = (currentScale * detector.scaleFactor).coerceIn(0.5f, 8f)
                    if (currentScale <= 1f) {
                        panX = 0f
                        panY = 0f
                    } else if (prev != currentScale) {
                        val ratio = currentScale / prev
                        panX = (panX - (detector.focusX - width / 2f)) * ratio + (detector.focusX - width / 2f)
                        panY = (panY - (detector.focusY - height / 2f)) * ratio + (detector.focusY - height / 2f)
                    }
                    zoomBadge.text = "${(currentScale * 100).toInt()}%"
                    invalidate()
                    return true
                }
            })

            private val gestureDetector = GestureDetector(activity, object : GestureDetector.SimpleOnGestureListener() {
                override fun onDoubleTap(e: MotionEvent): Boolean {
                    if (currentScale > 1.05f) {
                        currentScale = 1f
                        panX = 0f
                        panY = 0f
                    } else {
                        currentScale = 2.5f
                    }
                    zoomBadge.text = "${(currentScale * 100).toInt()}%"
                    invalidate()
                    return true
                }
            })

            override fun onTouchEvent(event: MotionEvent): Boolean {
                gestureDetector.onTouchEvent(event)
                scaleDetector.onTouchEvent(event)
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        lastX = event.x
                        lastY = event.y
                        dragging = true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        if (dragging && !scaleDetector.isInProgress && currentScale > 1f && event.pointerCount == 1) {
                            panX += event.x - lastX
                            panY += event.y - lastY
                            lastX = event.x
                            lastY = event.y
                            invalidate()
                        }
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> dragging = false
                }
                return true
            }

            override fun onDraw(canvas: Canvas) {
                super.onDraw(canvas)
                if (width <= 0 || height <= 0) return
                val baseScale = minOf(width.toFloat() / bitmap.width, height.toFloat() / bitmap.height)
                val totalScale = baseScale * currentScale
                drawMatrix.reset()
                drawMatrix.postTranslate(-bitmap.width / 2f, -bitmap.height / 2f)
                drawMatrix.postScale(totalScale, totalScale)
                drawMatrix.postTranslate(width / 2f + panX, height / 2f + panY)
                canvas.drawBitmap(bitmap, drawMatrix, paint)
            }
        }
        root.addView(zoomView, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))

        val topBar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(Color.argb(210, 15, 17, 21))
            setPadding(dp(14), dp(10), dp(14), dp(10))
        }
        val titleTv = TextView(activity).apply {
            text = title.ifBlank { "Image" }
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        zoomBadge = TextView(activity).apply {
            text = "100%"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
            setPadding(dp(8), 0, dp(8), 0)
        }
        val saveBtn = TextView(activity).apply {
            text = "Save"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            background = roundedBg(glassFill(palette.surface, 0.85f), 8, glassStroke(), 1)
            setPadding(dp(10), dp(5), dp(10), dp(5))
            setOnClickListener {
                bgExec.submit {
                    val saved = saveBitmapToGallery(bitmap, title.ifBlank { "Atmosphere_${System.currentTimeMillis()}.png" })
                    mainHandler.post {
                        Toast.makeText(activity, if (saved) "Saved image to Pictures" else "Failed to save image", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        val closeBtn = TextView(activity).apply {
            text = "×"
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
            background = roundedBg(glassFill(palette.surface, 0.85f), 8, glassStroke(), 1)
            setPadding(dp(10), dp(2), dp(10), dp(2))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                marginStart = dp(8)
            }
            setOnClickListener { dlg.dismiss() }
        }
        topBar.addView(titleTv)
        topBar.addView(zoomBadge)
        topBar.addView(saveBtn)
        topBar.addView(closeBtn)
        root.addView(topBar, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP))

        val settingsHostFrame = FrameLayout(activity)
        val src = rootMainCol
        if (src != null && src.width > 0 && src.height > 0) {
            val scale = 8
            val bw = (src.width / scale).coerceAtLeast(2)
            val bh = (src.height / scale).coerceAtLeast(2)
            val bgBmp = try {
                Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888).also { bmp ->
                    val c = Canvas(bmp)
                    c.drawColor(palette.bg)
                    c.scale(1f / scale, 1f / scale)
                    src.draw(c)
                    if (Build.VERSION.SDK_INT < 31) boxBlurSmallBitmap(bmp)
                }
            } catch (_: Exception) { null }
            if (bgBmp != null) {
                settingsHostFrame.addView(ImageView(activity).apply {
                    scaleType = ImageView.ScaleType.FIT_XY
                    setImageBitmap(bgBmp)
                    if (Build.VERSION.SDK_INT >= 31) {
                        try {
                            setRenderEffect(
                                android.graphics.RenderEffect.createBlurEffect(
                                    dp(22).toFloat(),
                                    dp(22).toFloat(),
                                    Shader.TileMode.CLAMP
                                )
                            )
                        } catch (_: Exception) {}
                    }
                    layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
                })
            }
        }
        settingsHostFrame.addView(root, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        dlg.setContentView(settingsHostFrame)
        dlg.show()
    }

    private fun saveBitmapToGallery(bitmap: Bitmap, fileName: String): Boolean {
        return try {
            val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]+"), "_").let {
                if (it.contains('.')) it else "$it.png"
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, safeName)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/Atmosphere")
                }
                val uri = activity.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return false
                activity.contentResolver.openOutputStream(uri)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                } ?: return false
                true
            } else {
                @Suppress("DEPRECATION")
                val dir = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "Atmosphere").apply { mkdirs() }
                File(dir, safeName).outputStream().use { out ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                }
                true
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun buildAudioPlayerPill(title: String, localFile: File?, remoteUrl: String?): View {
        val pill = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = roundedBg(glassFill(palette.surface, 0.88f), 999, glassStroke(), 1)
            setPadding(dp(8), dp(7), dp(12), dp(7))
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(6)
            }
        }

        var isPlaying = false
        var durationMs = 0
        var progressFrac = 0f
        var player: MediaPlayer? = null
        var tickerRunnable: Runnable? = null

        val playBtn = object : View(activity) {
            private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = withAlpha(palette.accent, 0.18f) }
            private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = dp(1).toFloat()
                color = withAlpha(palette.accent, 0.55f)
            }
            private val iconPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = palette.accent }
            private val tri = Path()
            override fun onDraw(canvas: Canvas) {
                val r = minOf(width, height) / 2f - dp(1)
                val cx = width / 2f
                val cy = height / 2f
                canvas.drawCircle(cx, cy, r, bgPaint)
                canvas.drawCircle(cx, cy, r, strokePaint)
                if (isPlaying) {
                    val d = activity.resources.displayMetrics.density
                    val bw = 3f * d
                    val bh = 11f * d
                    canvas.drawRoundRect(cx - bw - 1.5f * d, cy - bh / 2f, cx - 1.5f * d, cy + bh / 2f, 2f, 2f, iconPaint)
                    canvas.drawRoundRect(cx + 1.5f * d, cy - bh / 2f, cx + bw + 1.5f * d, cy + bh / 2f, 2f, 2f, iconPaint)
                } else {
                    val d = activity.resources.displayMetrics.density
                    tri.reset()
                    tri.moveTo(cx - 3.5f * d, cy - 5.5f * d)
                    tri.lineTo(cx + 6f * d, cy)
                    tri.lineTo(cx - 3.5f * d, cy + 5.5f * d)
                    tri.close()
                    canvas.drawPath(tri, iconPaint)
                }
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(dp(34), dp(34))
        }
        pill.addView(playBtn)

        val center = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(10)
            }
        }
        val metaRow = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val nameTv = TextView(activity).apply {
            text = title.ifBlank { "Audio" }
            typeface = firaTypeface
            setTextColor(palette.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val timeTv = TextView(activity).apply {
            text = "0:00 / 0:00"
            typeface = firaTypeface
            setTextColor(palette.muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f)
        }
        metaRow.addView(nameTv)
        metaRow.addView(timeTv)
        center.addView(metaRow)

        fun fmtMs(ms: Int): String {
            val totalSec = (ms / 1000).coerceAtLeast(0)
            return "%d:%02d".format(totalSec / 60, totalSec % 60)
        }

        val bars = FloatArray(32).also { arr ->
            var h = title.hashCode().takeIf { it != 0 } ?: 1337
            for (i in arr.indices) {
                h = h * 1664525 + 1013904223
                arr[i] = 0.24f + (kotlin.math.abs(h) % 74) / 100f
            }
        }

        var scrubbing = false
        val waveSeek = object : View(activity) {
            private val unplayedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = withAlpha(palette.muted, 0.36f) }
            private val playedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = palette.accent }
            private val bulbFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
            private val bulbStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                style = Paint.Style.STROKE
                strokeWidth = dp(2).toFloat()
                color = palette.accent
            }
            override fun onDraw(canvas: Canvas) {
                if (width <= 0 || height <= 0) return
                val padX = dp(6).toFloat()
                val usableW = (width - padX * 2).coerceAtLeast(1f)
                val step = usableW / bars.size
                val barW = (step * 0.58f).coerceAtLeast(2f)
                val maxH = height * 0.82f
                val cy = height / 2f
                val activeCount = (progressFrac * bars.size).toInt()
                for (i in bars.indices) {
                    val bh = maxH * bars[i]
                    val x = padX + i * step
                    val p = if (i < activeCount) playedPaint else unplayedPaint
                    canvas.drawRoundRect(x, cy - bh / 2f, x + barW, cy + bh / 2f, barW / 2f, barW / 2f, p)
                }
                val bx = padX + progressFrac.coerceIn(0f, 1f) * usableW
                val d = activity.resources.displayMetrics.density
                val br = if (scrubbing) 6.5f * d else 5f * d
                canvas.drawCircle(bx, cy, br, bulbFill)
                canvas.drawCircle(bx, cy, br, bulbStroke)
            }
            override fun onTouchEvent(event: MotionEvent): Boolean {
                val padX = dp(6).toFloat()
                val usableW = (width - padX * 2).coerceAtLeast(1f)
                val frac = ((event.x - padX) / usableW).coerceIn(0f, 1f)
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        parent?.requestDisallowInterceptTouchEvent(true)
                        scrubbing = true
                        progressFrac = frac
                        if (durationMs > 0) timeTv.text = "${fmtMs((frac * durationMs).toInt())} / ${fmtMs(durationMs)}"
                        invalidate()
                        return true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        progressFrac = frac
                        if (durationMs > 0) timeTv.text = "${fmtMs((frac * durationMs).toInt())} / ${fmtMs(durationMs)}"
                        invalidate()
                        return true
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        scrubbing = false
                        progressFrac = frac
                        player?.let { mp ->
                            if (durationMs > 0) mp.seekTo((frac * durationMs).toInt())
                        }
                        invalidate()
                        parent?.requestDisallowInterceptTouchEvent(false)
                        return true
                    }
                }
                return super.onTouchEvent(event)
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(24)).apply {
                topMargin = dp(2)
            }
        }
        center.addView(waveSeek)
        pill.addView(center)

        fun stopPlaybackUi() {
            isPlaying = false
            tickerRunnable?.let { mainHandler.removeCallbacks(it) }
            playBtn.invalidate()
        }

        fun startTicker() {
            tickerRunnable?.let { mainHandler.removeCallbacks(it) }
            val r = object : Runnable {
                override fun run() {
                    val mp = player ?: return
                    if (isPlaying && !scrubbing && durationMs > 0) {
                        val cur = mp.currentPosition.coerceIn(0, durationMs)
                        progressFrac = cur.toFloat() / durationMs
                        timeTv.text = "${fmtMs(cur)} / ${fmtMs(durationMs)}"
                        waveSeek.invalidate()
                    }
                    if (isPlaying) mainHandler.postDelayed(this, 60L)
                }
            }
            tickerRunnable = r
            mainHandler.post(r)
        }

        playBtn.setOnClickListener {
            if (isPlaying) {
                player?.pause()
                stopPlaybackUi()
                return@setOnClickListener
            }
            if (activeAudioPlayer != null && activeAudioPlayer !== player) {
                try { activeAudioPlayer?.pause() } catch (_: Exception) {}
                activeAudioStopUi?.invoke()
            }
            if (player != null) {
                activeAudioPlayer = player
                activeAudioStopUi = ::stopPlaybackUi
                player?.start()
                isPlaying = true
                playBtn.invalidate()
                startTicker()
                return@setOnClickListener
            }
            bgExec.submit {
                try {
                    val mp = MediaPlayer().apply {
                        setAudioAttributes(
                            android.media.AudioAttributes.Builder()
                                .setContentType(android.media.AudioAttributes.CONTENT_TYPE_MUSIC)
                                .setUsage(android.media.AudioAttributes.USAGE_MEDIA)
                                .build()
                        )
                    }
                    if (localFile != null) {
                        java.io.FileInputStream(localFile).use { fis ->
                            mp.setDataSource(fis.fd)
                        }
                    } else if (remoteUrl != null) {
                        val headers = mutableMapOf<String, String>()
                        val tok = NodeForegroundService.getRemoteToken(activity)
                        if (tok.isNotBlank()) headers["Authorization"] = "Bearer $tok"
                        mp.setDataSource(activity, android.net.Uri.parse(remoteUrl), headers)
                    }
                    mp.prepare()
                    val v = effectiveMediaVolume()
                    mp.setVolume(v, v)
                    durationMs = mp.duration.coerceAtLeast(0)
                    mp.setOnCompletionListener {
                        mainHandler.post {
                            stopPlaybackUi()
                            progressFrac = 0f
                            timeTv.text = "0:00 / ${fmtMs(durationMs)}"
                            waveSeek.invalidate()
                        }
                    }
                    mainHandler.post {
                        player = mp
                        activeAudioPlayer = mp
                        activeAudioStopUi = ::stopPlaybackUi
                        if (progressFrac > 0f && durationMs > 0) {
                            mp.seekTo((progressFrac * durationMs).toInt())
                        }
                        mp.start()
                        isPlaying = true
                        timeTv.text = "${fmtMs(mp.currentPosition)} / ${fmtMs(durationMs)}"
                        playBtn.invalidate()
                        waveSeek.invalidate()
                        startTicker()
                    }
                } catch (_: Exception) {
                    mainHandler.post {
                        Toast.makeText(activity, "Could not play $title", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        return pill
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

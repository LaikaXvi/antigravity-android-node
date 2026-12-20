package com.laikaxvi.atmosphere

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.graphics.Bitmap
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.provider.Settings
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.MimeTypeMap
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.color.DynamicColors
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private var webView: WebView? = null
    private var nativeChat: NativeChatController? = null
    private var agyManager: AgyProcessManager? = null
    private lateinit var hardwareManager: DeviceHardwareManager
    private val consoleExec = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val pendingAttachments = ConcurrentHashMap<String, String>()
    @Volatile private var webReady = false

    private val qrImagePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) decodeQrFromUri(uri)
    }

    private val chatFilePicker = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        if (uris.isNotEmpty()) loadChatAttachments(uris)
    }

    private val avatarImagePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadProfileAvatar(uri)
    }

    private var onVoiceClipsImported: ((List<File>) -> Unit)? = null
    private var pendingImportTargetDir: File? = null
    private var onWorkspaceFilesImported: (() -> Unit)? = null

    private val voiceClipPicker = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        val cb = onVoiceClipsImported
        onVoiceClipsImported = null
        if (uris.isNotEmpty()) importVoiceClips(uris, cb)
    }

    private val workspaceImportPicker = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        val dir = pendingImportTargetDir
        val cb = onWorkspaceFilesImported
        pendingImportTargetDir = null
        onWorkspaceFilesImported = null
        if (uris.isNotEmpty() && dir != null) importFilesToDirectory(uris, dir, cb)
    }

    private var onOnnxVoiceImported: ((File?) -> Unit)? = null

    private val onnxVoicePicker = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        val cb = onOnnxVoiceImported
        onOnnxVoiceImported = null
        if (uris.isNotEmpty()) importOnnxVoiceFiles(uris, cb)
    }

    /**
     * SAF import for local GGUF models. This is the scoped-storage escape hatch:
     * the user picks a .gguf anywhere they can browse (USB/SD/Downloads/PC via
     * wireless ADB file transfer, etc.) and we stream-copy it into the app-private
     * workspace/models/, which is always readable and which LocalGgufManager
     * already scans first. Copying is required, not optional: the native engines
     * (atmosphere-engine gguf.cpp, llama-server) mmap() a *real filesystem path*,
     * and a SAF content:// grant does not make that raw /storage/... path
     * openable by path. No 250 MB cap here (unlike attachments) — models are
     * routinely 1-8 GB; the copy is size-checked against free internal space
     * only by the failure of the write itself.
     */
    private val ggufPicker = registerForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        if (uris.isNotEmpty()) importGgufModels(uris)
    }

    private fun importGgufModels(uris: List<Uri>) {
        consoleExec.submit {
            val modelsDir = File(File(filesDir, "workspace"), "models").apply { mkdirs() }
            var imported = 0
            var skipped = 0
            for (uri in uris) {
                try {
                    val rawName = resolveDisplayName(uri)
                    if (!rawName.endsWith(".gguf", ignoreCase = true)) {
                        skipped++
                        NodeLog.add("[gguf] Skipped non-.gguf pick: $rawName")
                        continue
                    }
                    val safeName = rawName.replace('/', '_').replace('\\', '_')
                        .ifBlank { "model_${System.currentTimeMillis()}.gguf" }
                    var target = File(modelsDir, safeName)
                    if (target.exists()) {
                        val stem = safeName.dropLast(".gguf".length)
                        var n = 2
                        while (target.exists() && n < 1000) {
                            target = File(modelsDir, "$stem ($n).gguf")
                            n++
                        }
                    }
                    var lastLoggedMb = 0L
                    val bytes = streamUriToFile(uri, target, maxBytes = Long.MAX_VALUE, onProgressBytes = { copied ->
                        val mb = copied / (1024L * 1024L)
                        if (mb - lastLoggedMb >= 256L) {
                            lastLoggedMb = mb
                            NodeLog.add("[gguf] Importing $safeName… ${mb} MB copied")
                        }
                    })
                    NodeLog.add("[gguf] Imported $safeName (${bytes / (1024L * 1024L)} MB) -> ${target.absolutePath}")
                    imported++
                } catch (e: Exception) {
                    NodeLog.add("[gguf] Import failed: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "GGUF import failed: ${e.message}", Toast.LENGTH_LONG).show()
                    }
                }
            }
            runOnUiThread {
                val msg = when {
                    imported > 0 && skipped > 0 -> "Imported $imported .gguf model(s), skipped $skipped non-.gguf file(s)"
                    imported > 0 -> "Imported $imported .gguf model(s) into workspace/models/"
                    skipped > 0 -> "No .gguf files in that selection"
                    else -> "GGUF import failed — see AGY Console logs"
                }
                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                if (imported > 0) nativeChat?.onGgufModelsImported()
            }
        }
    }

    private fun loadProfileAvatar(uri: Uri) {
        consoleExec.submit {
            try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
                    throw IllegalStateException("Could not read image dimensions")
                }
                var sample = 1
                val minDim = minOf(bounds.outWidth, bounds.outHeight)
                while (minDim / (sample * 2) >= 240) sample *= 2
                val opts = BitmapFactory.Options().apply { inSampleSize = sample }
                val decoded = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
                    ?: throw IllegalStateException("Could not decode image")
                val side = minOf(decoded.width, decoded.height)
                val x = (decoded.width - side) / 2
                val y = (decoded.height - side) / 2
                val cropped = Bitmap.createBitmap(decoded, x, y, side, side)
                if (cropped !== decoded) decoded.recycle()
                val scaled = Bitmap.createScaledBitmap(cropped, 160, 160, true)
                if (scaled !== cropped) cropped.recycle()
                val baos = ByteArrayOutputStream()
                scaled.compress(Bitmap.CompressFormat.JPEG, 82, baos)
                scaled.recycle()
                val dataUrl = "data:image/jpeg;base64," + Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
                runOnUiThread {
                    nativeChat?.onAvatarPicked(dataUrl)
                }
            } catch (e: Exception) {
                NodeLog.add("Avatar pick failed: ${e.message}")
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "Failed to load profile picture: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun resolveDisplayName(uri: Uri): String {
        try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) {
                        val name = c.getString(idx)
                        if (!name.isNullOrBlank()) return name
                    }
                }
            }
        } catch (_: Exception) {}
        return uri.lastPathSegment?.substringAfterLast('/')?.ifBlank { null } ?: "attachment"
    }

    private fun resolveMimeType(uri: Uri, name: String): String {
        val fromResolver = try { contentResolver.getType(uri) } catch (_: Exception) { null }
        if (!fromResolver.isNullOrBlank() && fromResolver != "application/octet-stream") return fromResolver
        val ext = name.substringAfterLast('.', "").lowercase(Locale.US)
        if (ext.isNotEmpty()) {
            MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext)?.let { return it }
        }
        return fromResolver ?: "application/octet-stream"
    }

    private fun buildImageThumbDataUrl(bytes: ByteArray): String {
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
            var sample = 1
            val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
            while (maxDim / sample > 160) sample *= 2
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts) ?: return ""
            val baos = ByteArrayOutputStream()
            bmp.compress(Bitmap.CompressFormat.JPEG, 75, baos)
            bmp.recycle()
            "data:image/jpeg;base64," + Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
        } catch (_: Exception) {
            ""
        }
    }

    private fun streamUriToFile(uri: Uri, target: File, maxBytes: Long = 250L * 1024L * 1024L, onProgressBytes: ((Long) -> Unit)? = null): Long {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, ".import_${System.nanoTime()}_${target.name}.tmp")
        try {
            var total = 0L
            contentResolver.openInputStream(uri)?.use { stream ->
                java.io.FileOutputStream(tmp).use { fos ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = stream.read(buf)
                        if (n <= 0) break
                        total += n.toLong()
                        if (total > maxBytes) {
                            throw IllegalStateException("${target.name} exceeds ${maxBytes / (1024 * 1024)} MB limit")
                        }
                        onProgressBytes?.invoke(total)
                        fos.write(buf, 0, n)
                    }
                }
            } ?: throw IllegalStateException("Cannot read ${target.name}")
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            return total
        } catch (e: Exception) {
            runCatching { tmp.delete() }
            throw e
        }
    }

    private fun importVoiceClips(uris: List<Uri>, onDone: ((List<File>) -> Unit)?) {
        consoleExec.submit {
            val samplesDir = File(File(filesDir, "workspace"), ".agents/voice/samples").apply { mkdirs() }
            val imported = mutableListOf<File>()
            for (uri in uris) {
                try {
                    val rawName = resolveDisplayName(uri)
                    val safeName = rawName.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "clip_${System.currentTimeMillis()}.wav" }
                    val target = File(samplesDir, safeName)
                    streamUriToFile(uri, target, maxBytes = 250L * 1024L * 1024L)
                    imported.add(target)
                } catch (e: Exception) {
                    NodeLog.add("Voice clip import error: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, e.message ?: "Failed to import clip", Toast.LENGTH_LONG).show()
                    }
                }
            }
            if (imported.isNotEmpty()) {
                runOnUiThread { onDone?.invoke(imported) }
            }
        }
    }

    private fun importOnnxVoiceFiles(uris: List<Uri>, onDone: ((File?) -> Unit)?) {
        consoleExec.submit {
            val voiceModelsDir = File(File(filesDir, "workspace"), "models/voice").apply { mkdirs() }
            var importedOnnx: File? = null
            var count = 0
            for (uri in uris) {
                try {
                    val rawName = resolveDisplayName(uri)
                    val safeName = rawName.replace('/', '_').replace('\\', '_').ifBlank { "voice_${System.currentTimeMillis()}.onnx" }
                    val target = File(voiceModelsDir, safeName)
                    streamUriToFile(uri, target, maxBytes = 250L * 1024L * 1024L)
                    if (target.name.endsWith(".onnx", ignoreCase = true)) {
                        importedOnnx = target
                    }
                    count++
                } catch (e: Exception) {
                    NodeLog.add("ONNX voice import error: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, e.message ?: "Failed to import ONNX voice", Toast.LENGTH_LONG).show()
                    }
                }
            }
            if (count > 0) {
                runOnUiThread {
                    Toast.makeText(
                        this@MainActivity,
                        if (importedOnnx != null) "Imported ${importedOnnx.name}" else "Imported $count voice config file(s)",
                        Toast.LENGTH_SHORT
                    ).show()
                    onDone?.invoke(importedOnnx)
                }
            }
        }
    }

    private fun importFilesToDirectory(uris: List<Uri>, targetDir: File, onDone: (() -> Unit)?) {
        consoleExec.submit {
            targetDir.mkdirs()
            var count = 0
            for (uri in uris) {
                try {
                    val rawName = resolveDisplayName(uri)
                    val safeName = rawName.replace('/', '_').replace('\\', '_').ifBlank { "file_${System.currentTimeMillis()}" }
                    var target = File(targetDir, safeName)
                    if (target.exists()) {
                        val dot = safeName.lastIndexOf('.')
                        val stem = if (dot > 0) safeName.substring(0, dot) else safeName
                        val ext = if (dot > 0) safeName.substring(dot) else ""
                        var n = 2
                        while (target.exists() && n < 1000) {
                            target = File(targetDir, "$stem ($n)$ext")
                            n++
                        }
                    }
                    streamUriToFile(uri, target, maxBytes = 250L * 1024L * 1024L)
                    count++
                } catch (e: Exception) {
                    NodeLog.add("Workspace import error: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, e.message ?: "Import failed", Toast.LENGTH_LONG).show()
                    }
                }
            }
            if (count > 0) {
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "Imported $count file${if (count == 1) "" else "s"}", Toast.LENGTH_SHORT).show()
                    onDone?.invoke()
                }
            }
        }
    }

    private fun loadChatAttachments(uris: List<Uri>) {
        val maxBytes = 250L * 1024L * 1024L
        consoleExec.submit {
            val wsUploads = File(File(filesDir, "workspace"), "uploads").apply { mkdirs() }
            for (uri in uris) {
                try {
                    val name = resolveDisplayName(uri)
                    val mime = resolveMimeType(uri, name)
                    val safeName = name.replace(Regex("[^A-Za-z0-9._-]"), "_").ifBlank { "attachment" }.take(80)
                    val staged = File(wsUploads, "${System.currentTimeMillis()}_$safeName")
                    val total = streamUriToFile(uri, staged, maxBytes = maxBytes)

                    val activeNative = nativeChat
                    if (activeNative != null) {
                        activeNative.addPickedAttachmentFile(name, mime, staged)
                        continue
                    }

                    if (total > 20L * 1024L * 1024L) {
                        throw IllegalStateException("$name saved to uploads/${staged.name} (${total / (1024 * 1024)} MB)")
                    }
                    val bytes = staged.readBytes()
                    val id = UUID.randomUUID().toString()
                    val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
                    val previewUrl = if (mime.startsWith("image/")) buildImageThumbDataUrl(bytes) else ""
                    val obj = JSONObject().apply {
                        put("id", id)
                        put("name", name)
                        put("mimeType", mime)
                        put("size", bytes.size)
                        put("dataBase64", b64)
                        if (previewUrl.isNotEmpty()) put("previewUrl", previewUrl)
                    }
                    pendingAttachments[id] = obj.toString()
                    runOnUiThread {
                        if (webReady) {
                            webView?.evaluateJavascript("window.onNativeAttachmentReady(${JSONObject.quote(id)});", null)
                        }
                    }
                } catch (e: Exception) {
                    NodeLog.add("Attach error: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, e.message ?: "Failed to attach file", Toast.LENGTH_LONG).show()
                    }
                }
            }
        }
    }

    private fun decodeQrFromUri(uri: Uri) {
        consoleExec.submit {
            try {
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
                var sample = 1
                val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
                while (maxDim / sample > 1600) sample *= 2

                val opts = BitmapFactory.Options().apply { inSampleSize = sample }
                val bmp = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
                    ?: throw IllegalStateException("Could not decode image")
                val decoded = try {
                    PairingHelper.decodeQrBitmap(bmp)
                } finally {
                    bmp.recycle()
                }

                if (decoded.isNullOrBlank()) {
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "No QR code found in image", Toast.LENGTH_LONG).show()
                    }
                    return@submit
                }
                applyPairedCode(decoded)
            } catch (e: Exception) {
                NodeLog.add("QR image import failed: ${e.message}")
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "QR import failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private data class CachedShortPair(
        val result: PairingHelper.ShortPairResult,
        val createdAtMs: Long
    )

    private val shortPairCache = ConcurrentHashMap<String, CachedShortPair>()

    private fun applyPairedCode(raw: String, onDone: ((Boolean, String) -> Unit)? = null) {
        val quick = PairingHelper.parsePairingString(raw)
        if (quick != null) {
            runOnUiThread {
                NodeForegroundService.saveRemoteNode(this@MainActivity, quick.first, quick.second)
                NodeLog.add("Paired to remote node: ${quick.first}")
                Toast.makeText(this@MainActivity, "Paired to remote node!", Toast.LENGTH_SHORT).show()
                pushNativeState()
                nativeChat?.onPairingUpdated()
                onDone?.invoke(true, quick.first)
            }
            return
        }

        runOnUiThread {
            Toast.makeText(this@MainActivity, "Resolving short pairing code…", Toast.LENGTH_SHORT).show()
        }
        consoleExec.submit {
            val resolved = try {
                PairingHelper.resolvePairingInput(raw)
            } catch (_: Exception) {
                null
            }
            runOnUiThread {
                if (resolved == null) {
                    Toast.makeText(this@MainActivity, "Invalid or expired pairing code", Toast.LENGTH_LONG).show()
                    onDone?.invoke(false, "Invalid or expired pairing code")
                    return@runOnUiThread
                }
                NodeForegroundService.saveRemoteNode(this@MainActivity, resolved.first, resolved.second)
                NodeLog.add("Paired to remote node: ${resolved.first}")
                Toast.makeText(this@MainActivity, "Paired to remote node!", Toast.LENGTH_SHORT).show()
                pushNativeState()
                nativeChat?.onPairingUpdated()
                onDone?.invoke(true, resolved.first)
            }
        }
    }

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

    private val tunnelStateListener: (String?, String) -> Unit = { _, _ ->
        shortPairCache.clear()
        runOnUiThread {
            if (webReady) pushNativeState()
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        NodeForegroundService.addTunnelListener(tunnelStateListener)
        DynamicColors.applyToActivityIfAvailable(this)
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.parseColor("#0F1115")
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.parseColor("#0F1115")

        hardwareManager = DeviceHardwareManager(this)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.POST_NOTIFICATIONS), 100)
        }

        // Auto-start the node service so the chat UI works immediately on open
        if (!NodeForegroundService.isRunning) {
            NodeForegroundService.markStartRequested()
            ContextCompat.startForegroundService(
                this,
                Intent(this, NodeForegroundService::class.java)
            )
        }

        val ctrl = NativeChatController(
            activity = this,
            hardware = hardwareManager,
            onPickAttachments = {
                try {
                    chatFilePicker.launch(arrayOf("*/*"))
                } catch (e: Exception) {
                    Toast.makeText(this, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            },
            onPickAvatar = {
                try {
                    avatarImagePicker.launch("image/*")
                } catch (e: Exception) {
                    Toast.makeText(this, "Image picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            },
            onRequestStorageAccess = { openStoragePermissionSettings() },
            onToggleNodeService = { toggleNodeService() },
            onPickVoiceClips = { onImported ->
                try {
                    onVoiceClipsImported = onImported
                    voiceClipPicker.launch(arrayOf("audio/*", "video/mp4", "video/webm"))
                } catch (e: Exception) {
                    onVoiceClipsImported = null
                    Toast.makeText(this, "Audio picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            },
            onImportToWorkspace = { dir, onDone ->
                try {
                    pendingImportTargetDir = dir
                    onWorkspaceFilesImported = onDone
                    workspaceImportPicker.launch(arrayOf("*/*"))
                } catch (e: Exception) {
                    pendingImportTargetDir = null
                    onWorkspaceFilesImported = null
                    Toast.makeText(this, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            },
            onPickOnnxVoice = { onImported ->
                try {
                    onOnnxVoiceImported = onImported
                    onnxVoicePicker.launch(arrayOf("*/*"))
                } catch (e: Exception) {
                    onOnnxVoiceImported = null
                    Toast.makeText(this, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            },
            onPickGgufModels = {
                try {
                    // .gguf has no standard MIME type on many OEM file managers,
                    // so offer */* and filter by extension during import.
                    ggufPicker.launch(arrayOf("*/*", "application/octet-stream"))
                } catch (e: Exception) {
                    Toast.makeText(this, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        )
        nativeChat = ctrl
        setContentView(ctrl.buildRootView())
        return

        agyManager = NodeForegroundService.liveRuntime?.agy ?: AgyProcessManager(this)
        val wv = WebView(this).apply {
            setBackgroundColor(Color.parseColor("#0F1115"))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.mediaPlaybackRequiresUserGesture = false
            settings.mixedContentMode = android.webkit.WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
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
        webView = wv
        setContentView(wv)
    }

    private fun toggleNodeService() {
        if (NodeForegroundService.isRunning) {
            startService(Intent(this, NodeForegroundService::class.java).apply {
                action = NodeForegroundService.ACTION_STOP
            })
        } else {
            NodeForegroundService.markStartRequested()
            ContextCompat.startForegroundService(
                this,
                Intent(this, NodeForegroundService::class.java)
            )
        }
    }

    private fun openStoragePermissionSettings() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val intent = Intent(
                    Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:$packageName")
                )
                try {
                    startActivity(intent)
                } catch (_: Exception) {
                    startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
                }
            } else {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(
                        Manifest.permission.READ_EXTERNAL_STORAGE,
                        Manifest.permission.WRITE_EXTERNAL_STORAGE
                    ),
                    101
                )
            }
        } catch (e: Exception) {
            Toast.makeText(this, "Storage settings error: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onStart() {
        super.onStart()
        val nc = nativeChat
        if (nc != null) {
            nc.onStart()
            return
        }
        AgyConsoleHandler.subscribe(consoleListener)
        mainHandler.post(periodicRefresh)
    }

    override fun onResume() {
        super.onResume()
        val nc = nativeChat
        if (nc != null) {
            nc.onResume()
            return
        }
        pushNativeState()
    }

    override fun onStop() {
        val nc = nativeChat
        if (nc != null) {
            nc.onStop()
            super.onStop()
            return
        }
        mainHandler.removeCallbacks(periodicRefresh)
        AgyConsoleHandler.unsubscribe(consoleListener)
        super.onStop()
    }

    override fun onDestroy() {
        NodeForegroundService.removeTunnelListener(tunnelStateListener)
        super.onDestroy()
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
        webView?.evaluateJavascript("window.appendConsoleLine($jsHtml, $jsCls);", null)
    }

    private val qrCache = LinkedHashMap<String, String>(6, 0.75f, true)

    private fun getOrBuildQr(content: String): String {
        if (content.isBlank()) return ""
        qrCache[content]?.let { return it }
        val generated = try {
            PairingHelper.generateQrDataUrl(content, 340)
        } catch (_: Exception) {
            ""
        }
        if (generated.isNotEmpty()) {
            if (qrCache.size >= 8) {
                val oldest = qrCache.keys.firstOrNull()
                if (oldest != null) qrCache.remove(oldest)
            }
            qrCache[content] = generated
        }
        return generated
    }

    private fun resolveNodeForScope(scope: String): Triple<String, String, String> {
        val localEp = NodeForegroundService.currentEndpoint()
        val localTok = NodeForegroundService.getOrCreateToken(this)
        val remoteEp = NodeForegroundService.getRemoteEndpoint(this)
        val remoteTok = NodeForegroundService.getRemoteToken(this)
        val mode = NodeForegroundService.getTargetMode(this)
        val deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifBlank { "Android Node" }

        return when (scope) {
            "local" -> Triple(localEp, localTok, deviceLabel)
            "remote" -> if (remoteEp.isNotBlank()) Triple(remoteEp, remoteTok, "Atmosphere")
                        else Triple(localEp, localTok, deviceLabel)
            else -> if (mode == "remote" && remoteEp.isNotBlank()) Triple(remoteEp, remoteTok, "Atmosphere")
                    else Triple(localEp, localTok, deviceLabel)
        }
    }

    private fun pushNativeState() {
        if (!webReady) return
        val tel = hardwareManager.getTelemetry()
        val localEp = NodeForegroundService.currentEndpoint()
        val localTok = NodeForegroundService.getOrCreateToken(this)
        val targetMode = NodeForegroundService.getTargetMode(this)
        val remoteEp = NodeForegroundService.getRemoteEndpoint(this)
        val remoteTok = NodeForegroundService.getRemoteToken(this)
        val isRemoteActive = targetMode == "remote" && remoteEp.isNotBlank()

        val deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL}".trim().ifBlank { "Android Node" }
        val localLan = NodeForegroundService.reachableLanEndpoint()
        val localPairUrl = PairingHelper.buildPairUrl(localEp, localTok, deviceLabel, localLan)
        val localPairCode = PairingHelper.buildPairCode(localEp, localTok, deviceLabel, localLan)
        val localQr = getOrBuildQr(localPairUrl)

        val remotePairUrl = if (remoteEp.isNotBlank()) PairingHelper.buildPairUrl(remoteEp, remoteTok, "Atmosphere") else ""
        val remotePairCode = if (remoteEp.isNotBlank()) PairingHelper.buildPairCode(remoteEp, remoteTok, "Atmosphere") else ""
        val remoteQr = if (remotePairUrl.isNotBlank()) getOrBuildQr(remotePairUrl) else ""

        val activeEp = if (isRemoteActive) remoteEp else localEp
        val activeTok = if (isRemoteActive) remoteTok else localTok
        val activePairUrl = if (isRemoteActive) remotePairUrl else localPairUrl
        val activePairCode = if (isRemoteActive) remotePairCode else localPairCode
        val activeQr = if (isRemoteActive) remoteQr else localQr

        tel.put("port", NodeForegroundService.PORT)
        tel.put("token", localTok)
        tel.put("localEndpoint", localEp)
        tel.put("localPairCode", localPairCode)
        tel.put("localPairUrl", localPairUrl)
        tel.put("localQrDataUrl", localQr)
        tel.put("remotePairCode", remotePairCode)
        tel.put("remotePairUrl", remotePairUrl)
        tel.put("remoteQrDataUrl", remoteQr)
        tel.put("activeEndpoint", activeEp)
        tel.put("activeToken", activeTok)
        tel.put("activeIsRemote", isRemoteActive)
        tel.put("pairCode", activePairCode)
        tel.put("pairUrl", activePairUrl)
        tel.put("qrDataUrl", activeQr)
        tel.put("skipPermissions", NodeForegroundService.getSkipPermissions(this))
        tel.put("cfToken", NodeForegroundService.getCloudflareToken(this))
        tel.put("cfHostname", NodeForegroundService.getCloudflareHostname(this))
        tel.put("targetMode", targetMode)
        tel.put("remoteEndpoint", remoteEp)
        tel.put("remoteToken", remoteTok)
        tel.put("storageGranted", hasAllFilesAccess())
        tel.put("materialYou", readMaterialYouPalette())
        webView?.evaluateJavascript("window.applyNativeState(${tel});", null)
    }

    internal fun hasAllFilesAccessPublic(): Boolean = hasAllFilesAccess()

    internal fun readMaterialYouColorsNative(): JSONObject = readMaterialYouPalette()

    internal fun applySystemBarsNative(bgColor: Int, isLight: Boolean) {
        runOnUiThread {
            try {
                @Suppress("DEPRECATION")
                window.statusBarColor = bgColor
                @Suppress("DEPRECATION")
                window.navigationBarColor = bgColor
                val ctrl = WindowInsetsControllerCompat(window, window.decorView)
                ctrl.isAppearanceLightStatusBars = isLight
                ctrl.isAppearanceLightNavigationBars = isLight
            } catch (_: Exception) {}
        }
    }

    internal fun copyTextNative(text: String, toastMsg: String) {
        runOnUiThread {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("Atmosphere", text))
            Toast.makeText(this@MainActivity, toastMsg, Toast.LENGTH_SHORT).show()
        }
    }

    internal fun saveCloudflareTunnelNative(token: String, hostname: String) {
        NodeForegroundService.saveCloudflareConfig(this, token, hostname)
        shortPairCache.clear()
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
        }
    }

    internal fun refreshTunnelNative() {
        shortPairCache.clear()
        NodeLog.add("[tunnel] Manual tunnel refresh requested…")
        runOnUiThread {
            if (NodeForegroundService.isRunning) {
                startService(Intent(this@MainActivity, NodeForegroundService::class.java).apply {
                    action = NodeForegroundService.ACTION_RESTART_TUNNEL
                })
                Toast.makeText(this@MainActivity, "Refreshing Cloudflare tunnel…", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this@MainActivity, "Start Host Node first", Toast.LENGTH_SHORT).show()
            }
        }
    }

    internal fun requestBatteryExemptNative() {
        runOnUiThread {
            try {
                val pm = getSystemService(Context.POWER_SERVICE) as android.os.PowerManager
                if (pm.isIgnoringBatteryOptimizations(packageName)) {
                    Toast.makeText(this@MainActivity, "Already exempt from battery optimization", Toast.LENGTH_SHORT).show()
                    return@runOnUiThread
                }
                startActivity(
                    Intent(
                        Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        Uri.parse("package:$packageName")
                    )
                )
            } catch (_: Exception) {
                try {
                    startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                } catch (_: Exception) {
                    Toast.makeText(this@MainActivity, "Open Android Battery settings manually", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    internal fun scanQrNative() {
        runOnUiThread {
            try {
                val scanner = GmsBarcodeScanning.getClient(this@MainActivity)
                scanner.startScan()
                    .addOnSuccessListener { barcode ->
                        val raw = barcode.rawValue ?: ""
                        if (raw.isNotBlank()) applyPairedCode(raw)
                    }
                    .addOnFailureListener { e ->
                        Toast.makeText(
                            this@MainActivity,
                            "QR scan unavailable (${e.message}); paste atmpair:// code instead.",
                            Toast.LENGTH_LONG
                        ).show()
                    }
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Scanner error: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    internal fun pickQrImageNative() {
        runOnUiThread {
            try {
                qrImagePicker.launch("image/*")
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }
    }

    internal fun pairFromCodeNative(raw: String, onDone: (Boolean, String) -> Unit) {
        applyPairedCode(raw, onDone)
    }

    internal fun resolveNodeForScopeNative(scope: String): Triple<String, String, String> =
        resolveNodeForScope(scope)

    private fun awaitVerifiedLocalTunnel(maxWaitMs: Long = 22_000L) {
        val deadline = System.currentTimeMillis() + maxWaitMs
        while (System.currentTimeMillis() < deadline && NodeForegroundService.isTunnelStarting()) {
            try { Thread.sleep(350L) } catch (_: InterruptedException) { break }
        }
    }

    internal fun requestShortPairNative(
        scope: String,
        forceRefresh: Boolean,
        onResult: (String, String, String?) -> Unit
    ) {
        val isLocalTarget = scope == "local" || (scope == "active" && (NodeForegroundService.getTargetMode(this) != "remote" || NodeForegroundService.getRemoteEndpoint(this).isBlank()))
        if (!isLocalTarget || !NodeForegroundService.isTunnelStarting()) {
            val (ep, tok, _) = resolveNodeForScope(scope)
            if (ep.isBlank() || tok.isBlank()) {
                runOnUiThread { onResult("", "", "World Endpoint not ready yet") }
                return
            }
            val cacheKey = "$ep|$tok"
            val cached = if (!forceRefresh) shortPairCache[cacheKey] else null
            if (cached != null && System.currentTimeMillis() - cached.createdAtMs < 12 * 60_000L) {
                runOnUiThread { onResult(cached.result.code, cached.result.shortUrl, null) }
                return
            }
        }
        consoleExec.submit {
            try {
                if (isLocalTarget && NodeForegroundService.isTunnelStarting()) {
                    awaitVerifiedLocalTunnel()
                }
                val (ep, tok, label) = resolveNodeForScope(scope)
                if (ep.isBlank() || tok.isBlank()) {
                    runOnUiThread { onResult("", "", "World Endpoint not ready yet") }
                    return@submit
                }
                if (isLocalTarget && ep.startsWith("http://127.0.0.1")) {
                    runOnUiThread { onResult("", "", "Waiting for Cloudflare tunnel or Wi-Fi…") }
                    return@submit
                }
                val cacheKey = "$ep|$tok"
                val cached = if (!forceRefresh) shortPairCache[cacheKey] else null
                if (cached != null && System.currentTimeMillis() - cached.createdAtMs < 12 * 60_000L) {
                    runOnUiThread { onResult(cached.result.code, cached.result.shortUrl, null) }
                    return@submit
                }
                val res = PairingHelper.createShortPairLink(
                    ep,
                    tok,
                    label,
                    isLocalNode = isLocalTarget,
                    lanUrl = if (isLocalTarget) NodeForegroundService.reachableLanEndpoint() else null
                )
                if (!ep.startsWith("http://127.0.0.1")) {
                    shortPairCache[cacheKey] = CachedShortPair(res, System.currentTimeMillis())
                }
                runOnUiThread { onResult(res.code, res.shortUrl, null) }
            } catch (e: Exception) {
                runOnUiThread { onResult("", "", e.message ?: "Short link unavailable") }
            }
        }
    }

    internal fun shareNodeNative(scope: String) {
        val (ep, tok, label) = resolveNodeForScope(scope)
        val cached = shortPairCache["$ep|$tok"]?.takeIf { System.currentTimeMillis() - it.createdAtMs < 12 * 60_000L }
        val shareText = if (cached != null) {
            val linkLine = if (cached.result.shortUrl.isNotBlank()) "\nShort Link: ${cached.result.shortUrl}" else ""
            "$label — Pair Code: ${cached.result.code}$linkLine\n\n${PairingHelper.buildShareText(ep, tok, label)}"
        } else {
            PairingHelper.buildShareText(ep, tok, label)
        }
        runOnUiThread {
            try {
                val sendIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_SUBJECT, "Pair with $label")
                    putExtra(Intent.EXTRA_TEXT, shareText)
                }
                startActivity(Intent.createChooser(sendIntent, "Share Atmosphere"))
            } catch (_: Exception) {
                copyTextNative(shareText, "Copied shareable pairing info")
            }
        }
    }

    internal fun downloadQrNative(scope: String) {
        AndroidNodeBridge().downloadQr(scope)
    }

    internal fun copyPairingScopedNative(asJson: Boolean, scope: String) {
        AndroidNodeBridge().copyPairingScoped(asJson, scope)
    }

    internal fun copyPairCodeScopedNative(scope: String) {
        AndroidNodeBridge().copyPairCodeScoped(scope)
    }

    internal fun copyPairUrlScopedNative(scope: String) {
        AndroidNodeBridge().copyPairUrlScoped(scope)
    }

    private fun hasAllFilesAccess(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            android.os.Environment.isExternalStorageManager()
        } else {
            ContextCompat.checkSelfPermission(this, Manifest.permission.READ_EXTERNAL_STORAGE) ==
                PackageManager.PERMISSION_GRANTED &&
                ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) ==
                PackageManager.PERMISSION_GRANTED
        }
    }

    inner class AndroidNodeBridge {
        @JavascriptInterface
        fun switchToNativeUi() {
            runOnUiThread {
                NodeForegroundService.setUseNativeUi(this@MainActivity, true)
                recreate()
            }
        }

        @JavascriptInterface
        fun setSystemBars(bgHex: String, isLight: Boolean) {
            runOnUiThread {
                try {
                    val color = Color.parseColor(bgHex)
                    @Suppress("DEPRECATION")
                    window.statusBarColor = color
                    @Suppress("DEPRECATION")
                    window.navigationBarColor = color
                    webView?.setBackgroundColor(color)
                    val ctrl = WindowInsetsControllerCompat(window, window.decorView)
                    ctrl.isAppearanceLightStatusBars = isLight
                    ctrl.isAppearanceLightNavigationBars = isLight
                } catch (_: Exception) {}
            }
        }

        @JavascriptInterface
        fun requestStorageAccess() {
            runOnUiThread { openStoragePermissionSettings() }
        }

        @JavascriptInterface
        fun requestStateRefresh() {
            runOnUiThread { pushNativeState() }
        }

        @JavascriptInterface
        fun toggleNode() {
            runOnUiThread {
                toggleNodeService()
                mainHandler.postDelayed({ pushNativeState() }, 400)
            }
        }

        @JavascriptInterface
        fun startSignIn() {
            NodeLog.add("Starting Google AI Ultra auth flow…")
            val agy = agyManager ?: return
            agy.triggerAuthFlow(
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
            agyManager?.closeProcess()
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
            requestBatteryExemptNative()
        }

        @JavascriptInterface
        fun copyPairCode() {
            copyPairCodeScoped("active")
        }

        @JavascriptInterface
        fun copyPairCodeScoped(scope: String) {
            val (ep, tok, label) = resolveNodeForScope(scope)
            val isLocal = scope == "local" || (scope != "remote" && (NodeForegroundService.getTargetMode(this@MainActivity) != "remote" || NodeForegroundService.getRemoteEndpoint(this@MainActivity).isBlank()))
            val lan = if (isLocal) NodeForegroundService.reachableLanEndpoint() else null
            copyText(PairingHelper.buildPairCode(ep, tok, label, lan), "Copied atmpair:// code")
        }

        @JavascriptInterface
        fun copyPairUrlScoped(scope: String) {
            val (ep, tok, label) = resolveNodeForScope(scope)
            val isLocal = scope == "local" || (scope != "remote" && (NodeForegroundService.getTargetMode(this@MainActivity) != "remote" || NodeForegroundService.getRemoteEndpoint(this@MainActivity).isBlank()))
            val lan = if (isLocal) NodeForegroundService.reachableLanEndpoint() else null
            copyText(PairingHelper.buildPairUrl(ep, tok, label, lan), "Copied /pair# link")
        }

        @JavascriptInterface
        fun requestShortPair(scope: String, forceRefresh: Boolean) {
            val isRemoteActive = NodeForegroundService.getTargetMode(this@MainActivity) == "remote" &&
                NodeForegroundService.getRemoteEndpoint(this@MainActivity).isNotBlank()
            val isLocalTarget = scope == "local" || (scope != "remote" && !isRemoteActive)

            if (isLocalTarget && !NodeForegroundService.isRunning) {
                val (ep, _, _) = resolveNodeForScope(scope)
                val payload = JSONObject().apply {
                    put("ok", false)
                    put("notRunning", true)
                    put("scope", scope)
                    put("endpoint", ep)
                    put("error", "Tap Start Node above to generate a 6-char code")
                }
                runOnUiThread {
                    if (webReady) webView?.evaluateJavascript("window.onShortPairState($payload);", null)
                }
                return
            }

            if (!isLocalTarget || !NodeForegroundService.isTunnelStarting()) {
                val (ep, tok, _) = resolveNodeForScope(scope)
                val cacheKey = "$ep|$tok"
                val now = System.currentTimeMillis()
                val cached = if (!forceRefresh) shortPairCache[cacheKey] else null
                if (cached != null && now - cached.createdAtMs < 10 * 60_000L) {
                    val payload = JSONObject().apply {
                        put("ok", true)
                        put("scope", scope)
                        put("endpoint", ep)
                        put("code", cached.result.code)
                        put("shortUrl", cached.result.shortUrl)
                        put("provider", cached.result.provider)
                    }
                    runOnUiThread {
                        if (webReady) webView?.evaluateJavascript("window.onShortPairState($payload);", null)
                    }
                    return
                }
            }

            consoleExec.submit {
                var epForErr = ""
                try {
                    if (isLocalTarget && NodeForegroundService.isTunnelStarting()) {
                        awaitVerifiedLocalTunnel()
                    }
                    val (ep, tok, label) = resolveNodeForScope(scope)
                    epForErr = ep
                    val cacheKey = "$ep|$tok"
                    val res = if (!forceRefresh) {
                        shortPairCache[cacheKey]?.takeIf { System.currentTimeMillis() - it.createdAtMs < 10 * 60_000L }?.result
                    } else null
                    val finalRes = res ?: PairingHelper.createShortPairLink(ep, tok, label, isLocalNode = isLocalTarget).also {
                        shortPairCache[cacheKey] = CachedShortPair(it, System.currentTimeMillis())
                    }
                    val payload = JSONObject().apply {
                        put("ok", true)
                        put("scope", scope)
                        put("endpoint", ep)
                        put("code", finalRes.code)
                        put("shortUrl", finalRes.shortUrl)
                        put("provider", finalRes.provider)
                    }
                    runOnUiThread {
                        if (webReady) webView?.evaluateJavascript("window.onShortPairState($payload);", null)
                    }
                } catch (e: Exception) {
                    val payload = JSONObject().apply {
                        put("ok", false)
                        put("scope", scope)
                        put("endpoint", epForErr)
                        put("error", e.message ?: "Could not create short code")
                    }
                    runOnUiThread {
                        if (webReady) webView?.evaluateJavascript("window.onShortPairState($payload);", null)
                    }
                }
            }
        }

        @JavascriptInterface
        fun shareNode(scope: String) {
            val (ep, tok, label) = resolveNodeForScope(scope)
            val cached = shortPairCache["$ep|$tok"]?.takeIf { System.currentTimeMillis() - it.createdAtMs < 12 * 60_000L }
            val shareText = if (cached != null) {
                val isWebLink = cached.result.provider in setOf("spoo.me", "dpaste.org", "is.gd", "da.gd")
                val linkLine = if (isWebLink) "\nhttps://${cached.result.shortUrl}" else ""
                "$label — Pair Code: ${cached.result.code}$linkLine\n\n${PairingHelper.buildShareText(ep, tok, label)}"
            } else {
                PairingHelper.buildShareText(ep, tok, label)
            }
            runOnUiThread {
                try {
                    val sendIntent = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_SUBJECT, "Pair with $label")
                        putExtra(Intent.EXTRA_TEXT, shareText)
                    }
                    startActivity(Intent.createChooser(sendIntent, "Share Active Atmosphere"))
                } catch (e: Exception) {
                    copyText(shareText, "Copied shareable pairing info")
                }
            }
        }

        @JavascriptInterface
        fun downloadQr(scope: String) {
            val (ep, tok, label) = resolveNodeForScope(scope)
            val pairUrl = PairingHelper.buildPairUrl(ep, tok, label)
            consoleExec.submit {
                try {
                    val pngBytes = PairingHelper.generateQrPngBytes(pairUrl, sizePx = 640, margin = 4)
                    val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
                    val fileName = "atmosphere-world-qr-$stamp.png"
                    val savedLabel: String

                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        val values = ContentValues().apply {
                            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
                            put(MediaStore.MediaColumns.MIME_TYPE, "image/png")
                            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                            put(MediaStore.MediaColumns.IS_PENDING, 1)
                        }
                        val resolver = applicationContext.contentResolver
                        val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                            ?: throw IllegalStateException("Could not create Downloads entry")
                        resolver.openOutputStream(uri)?.use { os ->
                            os.write(pngBytes)
                            os.flush()
                        } ?: throw IllegalStateException("Could not open Downloads stream")
                        values.clear()
                        values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                        resolver.update(uri, values, null, null)
                        savedLabel = "Downloads/$fileName"
                    } else {
                        val dir = getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: filesDir
                        dir.mkdirs()
                        val outFile = File(dir, fileName)
                        outFile.writeBytes(pngBytes)
                        savedLabel = outFile.absolutePath
                    }

                    NodeLog.add("Saved node QR PNG to $savedLabel")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "Saved QR to $savedLabel", Toast.LENGTH_LONG).show()
                    }
                } catch (e: Exception) {
                    NodeLog.add("QR download failed: ${e.message}")
                    runOnUiThread {
                        Toast.makeText(this@MainActivity, "QR save failed: ${e.message}", Toast.LENGTH_LONG).show()
                    }
                }
            }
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
                                "QR scan unavailable (${e.message}); paste atmpair:// code instead.",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                } catch (e: Exception) {
                    Toast.makeText(this@MainActivity, "Scanner error: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun uploadNodeQr() {
            runOnUiThread {
                try {
                    qrImagePicker.launch("image/*")
                } catch (e: Exception) {
                    Toast.makeText(this@MainActivity, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun pickChatFiles() {
            runOnUiThread {
                try {
                    chatFilePicker.launch(arrayOf("*/*"))
                } catch (e: Exception) {
                    Toast.makeText(this@MainActivity, "File picker unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
                }
            }
        }

        @JavascriptInterface
        fun consumePendingAttachment(id: String): String {
            return pendingAttachments.remove(id) ?: ""
        }

        @JavascriptInterface
        fun pairFromCode(raw: String) {
            applyPairedCode(raw)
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
            copyPairingScoped(asJson, "active")
        }

        @JavascriptInterface
        fun copyPairingScoped(asJson: Boolean, scope: String) {
            val (ep, tok, _) = resolveNodeForScope(scope)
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
                cm.setPrimaryClip(ClipData.newPlainText("Atmosphere", text))
                Toast.makeText(this@MainActivity, toastMsg, Toast.LENGTH_SHORT).show()
            }
        }

        @JavascriptInterface
        fun onConsoleInput(rawText: String) {
            val agy = agyManager ?: NodeForegroundService.liveRuntime?.agy ?: return
            val text = rawText.trim()
            AgyConsoleHandler.emitUserEcho(text)
            if (agy.hasActiveAuthPty()) {
                agy.sendAuthInput(text)
                return
            }
            if (text.isEmpty()) return
            consoleExec.submit {
                try {
                    when {
                        text.equals("/models", ignoreCase = true) -> {
                            val models = agy.listModels(force = true)
                            if (models.isEmpty()) AgyConsoleHandler.emitRaw("No models returned.", "line-err")
                            else models.forEach { (id, label) -> AgyConsoleHandler.emitRaw("  • $label ($id)") }
                        }
                        text.equals("/reload", ignoreCase = true) || text.equals("/reset", ignoreCase = true) -> {
                            agy.closeProcess()
                            AgyConsoleHandler.emitRaw("Reloaded warm agy session.", "line-ok")
                        }
                        text.startsWith("/agy") -> {
                            val rawArgs = text.removePrefix("/agy").trim()
                            val argsList = if (rawArgs.isEmpty()) listOf("--help") else rawArgs.split(Regex("\\s+"))
                            AgyConsoleHandler.emitRaw(agy.runDirectCli(argsList))
                        }
                        else -> {
                            val res = agy.runTurn(text, null) { ev ->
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
            val agy = agyManager ?: NodeForegroundService.liveRuntime?.agy ?: return
            AgyConsoleHandler.emitUserEcho("^C")
            if (agy.hasActiveAuthPty()) agy.sendAuthCtrlC()
            else {
                agy.closeProcess()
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

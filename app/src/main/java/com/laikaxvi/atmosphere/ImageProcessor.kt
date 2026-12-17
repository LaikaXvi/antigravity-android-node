package com.laikaxvi.atmosphere

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.util.Base64
import androidx.exifinterface.media.ExifInterface
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Bundled on-device image inspection, neural visual observation, and chainable photo editing
 * available to ALL models (Local GGUF, Abliteration/OpenAI remote, and AGY CLI).
 *
 * Inspection combines:
 *  - On-device ML Kit Image Labeling (400+ scenes/objects, 100% offline)
 *  - On-device ML Kit Text Recognition (OCR, 100% offline)
 *  - On-device ML Kit Face & Expression Detection (count, smile/eyes/pose, 100% offline)
 *  - Pure-Kotlin pixel analysis (dominant named color palette, lighting, contrast, saturation,
 *    warmth, sharpness, and 3x3 spatial composition)
 *  - EXIF camera metadata & automatic orientation correction
 *  - Optional Vision-LLM captioning when a vision-capable endpoint is configured
 *
 * Editing supports chainable offline Bitmap/Canvas/ColorMatrix operations:
 *  resize, crop, rotate, flip, border/pad, brightness, contrast, saturation, warmth,
 *  named filters (grayscale, sepia, invert, vintage, vivid, noir, cool, warm),
 *  blur, sharpen, pixelate, vignette, text/caption overlays, draw_box annotations,
 *  and image compositing/overlaying.
 */
class ImageProcessor(
    private val context: Context,
    private val workspaceDir: File
) {
    data class ColorSwatch(
        val name: String,
        val hex: String,
        val pct: Int
    )

    data class PixelStats(
        val width: Int,
        val height: Int,
        val orientation: String,
        val aspectRatio: String,
        val brightnessDesc: String,
        val meanLuma: Int,
        val contrastDesc: String,
        val saturationDesc: String,
        val temperatureDesc: String,
        val sharpnessDesc: String,
        val dominantColors: List<ColorSwatch>,
        val brightestRegion: String,
        val busiestRegion: String
    )

    companion object {
        val IMAGE_EXTENSIONS = setOf("png", "jpg", "jpeg", "webp", "bmp", "gif", "heic", "heif")

        fun isImageFile(nameOrPath: String, mimeType: String = ""): Boolean {
            if (mimeType.lowercase(Locale.US).startsWith("image/")) return true
            val ext = nameOrPath.substringAfterLast('.', "").lowercase(Locale.US)
            return ext in IMAGE_EXTENSIONS
        }

        /**
         * Pure-Kotlin (JVM unit-testable) color classifier mapping RGB -> readable human color name.
         */
        fun classifyColorName(r: Int, g: Int, b: Int): String {
            val rf = r / 255.0
            val gf = g / 255.0
            val bf = b / 255.0
            val maxC = maxOf(rf, gf, bf)
            val minC = minOf(rf, gf, bf)
            val delta = maxC - minC
            val luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
            val sat = if (maxC <= 0.001) 0.0 else delta / maxC

            if (luma < 0.12) return "near-black"
            if (luma > 0.90 && sat < 0.12) return "white"
            if (sat < 0.14) {
                return when {
                    luma < 0.30 -> "charcoal gray"
                    luma < 0.58 -> "medium gray"
                    else -> "light gray"
                }
            }
            var hue = when {
                delta < 0.0001 -> 0.0
                maxC == rf -> 60.0 * (((gf - bf) / delta) % 6.0)
                maxC == gf -> 60.0 * (((bf - rf) / delta) + 2.0)
                else -> 60.0 * (((rf - gf) / delta) + 4.0)
            }
            if (hue < 0.0) hue += 360.0

            val prefix = when {
                luma < 0.28 -> "dark "
                luma > 0.74 -> "light "
                sat > 0.65 -> "vivid "
                sat < 0.32 -> "muted "
                else -> ""
            }
            val base = when {
                hue < 14.0 || hue >= 345.0 -> "red"
                hue < 36.0 -> if (luma < 0.45) "brown" else "orange"
                hue < 58.0 -> if (luma < 0.45) "olive" else "yellow"
                hue < 160.0 -> "green"
                hue < 195.0 -> "teal"
                hue < 252.0 -> "blue"
                hue < 292.0 -> "purple"
                else -> "pink"
            }
            return "$prefix$base".trim()
        }

        /**
         * Pure-Kotlin (JVM unit-testable) pixel analysis on a flat ARGB pixel buffer of size [sampleW]x[sampleH]
         * representing an image of original size [origW]x[origH].
         */
        fun analyzePixels(
            pixels: IntArray,
            sampleW: Int,
            sampleH: Int,
            origW: Int = sampleW,
            origH: Int = sampleH
        ): PixelStats {
            val count = max(1, min(pixels.size, sampleW * sampleH))
            var sumLuma = 0.0
            var sumLumaSq = 0.0
            var sumSat = 0.0
            var sumWarmth = 0.0
            var edgeSum = 0.0
            var edgeCount = 0

            val regionLuma = DoubleArray(9)
            val regionEdge = DoubleArray(9)
            val regionCount = IntArray(9)
            val buckets = HashMap<Int, LongArray>() // key -> [count, rSum, gSum, bSum]

            for (y in 0 until sampleH) {
                val gy = ((y * 3) / max(1, sampleH)).coerceIn(0, 2)
                for (x in 0 until sampleW) {
                    val idx = y * sampleW + x
                    if (idx >= pixels.size) break
                    val px = pixels[idx]
                    val r = (px ushr 16) and 0xFF
                    val g = (px ushr 8) and 0xFF
                    val b = px and 0xFF

                    val luma = 0.299 * r + 0.587 * g + 0.114 * b
                    sumLuma += luma
                    sumLumaSq += luma * luma

                    val mx = maxOf(r, g, b)
                    val mn = minOf(r, g, b)
                    val sat = if (mx == 0) 0.0 else (mx - mn).toDouble() / mx.toDouble()
                    sumSat += sat
                    sumWarmth += (r - b).toDouble()

                    val gx = ((x * 3) / max(1, sampleW)).coerceIn(0, 2)
                    val reg = gy * 3 + gx
                    regionLuma[reg] += luma
                    regionCount[reg]++

                    if (x + 1 < sampleW && y + 1 < sampleH) {
                        val pxR = pixels[idx + 1]
                        val pxD = pixels[idx + sampleW]
                        val lR = 0.299 * ((pxR ushr 16) and 0xFF) + 0.587 * ((pxR ushr 8) and 0xFF) + 0.114 * (pxR and 0xFF)
                        val lD = 0.299 * ((pxD ushr 16) and 0xFF) + 0.587 * ((pxD ushr 8) and 0xFF) + 0.114 * (pxD and 0xFF)
                        val grad = abs(luma - lR) + abs(luma - lD)
                        edgeSum += grad
                        edgeCount++
                        regionEdge[reg] += grad
                    }

                    // 4-bit per channel quantization (4096 bins) for fast dominant palette extraction
                    val key = ((r ushr 4) shl 8) or ((g ushr 4) shl 4) or (b ushr 4)
                    val acc = buckets.getOrPut(key) { LongArray(4) }
                    acc[0]++
                    acc[1] += r
                    acc[2] += g
                    acc[3] += b
                }
            }

            val meanLuma = (sumLuma / count).roundToInt().coerceIn(0, 255)
            val variance = max(0.0, (sumLumaSq / count) - (sumLuma / count) * (sumLuma / count))
            val stdLuma = sqrt(variance)
            val meanSat = sumSat / count
            val meanWarmth = sumWarmth / count
            val meanEdge = if (edgeCount > 0) edgeSum / edgeCount else 0.0

            // Merge close dominant color names
            val topBuckets = buckets.values.sortedByDescending { it[0] }.take(24)
            val mergedByName = LinkedHashMap<String, LongArray>()
            for (acc in topBuckets) {
                val c = max(1L, acc[0])
                val r = (acc[1] / c).toInt().coerceIn(0, 255)
                val g = (acc[2] / c).toInt().coerceIn(0, 255)
                val b = (acc[3] / c).toInt().coerceIn(0, 255)
                val name = classifyColorName(r, g, b)
                val slot = mergedByName.getOrPut(name) { LongArray(4) }
                slot[0] += acc[0]
                slot[1] += acc[1]
                slot[2] += acc[2]
                slot[3] += acc[3]
            }
            val swatches = mergedByName.entries
                .sortedByDescending { it.value[0] }
                .take(5)
                .map { (name, acc) ->
                    val c = max(1L, acc[0])
                    val r = (acc[1] / c).toInt().coerceIn(0, 255)
                    val g = (acc[2] / c).toInt().coerceIn(0, 255)
                    val b = (acc[3] / c).toInt().coerceIn(0, 255)
                    val pct = ((acc[0].toDouble() / count.toDouble()) * 100.0).roundToInt().coerceIn(1, 100)
                    ColorSwatch(name, String.format(Locale.US, "#%02X%02X%02X", r, g, b), pct)
                }

            val regionNames = arrayOf(
                "top-left", "top-center", "top-right",
                "middle-left", "center", "middle-right",
                "bottom-left", "bottom-center", "bottom-right"
            )
            var bestBrightIdx = 4
            var bestBrightVal = -1.0
            var bestBusyIdx = 4
            var bestBusyVal = -1.0
            for (i in 0 until 9) {
                val rc = max(1, regionCount[i])
                val rl = regionLuma[i] / rc
                val re = regionEdge[i] / rc
                if (rl > bestBrightVal) { bestBrightVal = rl; bestBrightIdx = i }
                if (re > bestBusyVal) { bestBusyVal = re; bestBusyIdx = i }
            }

            val orientation = when {
                origW > origH * 1.08 -> "landscape"
                origH > origW * 1.08 -> "portrait"
                else -> "square"
            }
            val gcdVal = gcd(max(1, origW), max(1, origH))
            val rw = origW / gcdVal
            val rh = origH / gcdVal
            val aspectStr = if (rw <= 24 && rh <= 24) "$rw:$rh" else String.format(Locale.US, "%.2f:1", origW.toDouble() / max(1, origH).toDouble())

            val brightnessDesc = when {
                meanLuma < 45 -> "very dark / low-key"
                meanLuma < 90 -> "dim / moody"
                meanLuma < 165 -> "balanced"
                meanLuma < 210 -> "bright"
                else -> "very bright / high-key"
            }
            val contrastDesc = when {
                stdLuma < 28.0 -> "low / soft contrast"
                stdLuma < 58.0 -> "moderate contrast"
                else -> "high / dramatic contrast"
            }
            val saturationDesc = when {
                meanSat < 0.08 -> "monochrome / grayscale"
                meanSat < 0.24 -> "muted / subtle colors"
                meanSat < 0.50 -> "natural saturation"
                else -> "vibrant / rich colors"
            }
            val tempDesc = when {
                meanWarmth > 18.0 -> "warm tones"
                meanWarmth < -18.0 -> "cool tones"
                else -> "neutral color temperature"
            }
            val sharpnessDesc = when {
                meanEdge < 10.0 -> "soft / smooth"
                meanEdge < 28.0 -> "moderately sharp"
                else -> "crisp / highly detailed"
            }

            return PixelStats(
                width = origW,
                height = origH,
                orientation = orientation,
                aspectRatio = aspectStr,
                brightnessDesc = brightnessDesc,
                meanLuma = meanLuma,
                contrastDesc = contrastDesc,
                saturationDesc = saturationDesc,
                temperatureDesc = tempDesc,
                sharpnessDesc = sharpnessDesc,
                dominantColors = swatches,
                brightestRegion = regionNames[bestBrightIdx],
                busiestRegion = regionNames[bestBusyIdx]
            )
        }

        private fun gcd(a: Int, b: Int): Int {
            var x = a
            var y = b
            while (y != 0) {
                val t = x % y
                x = y
                y = t
            }
            return max(1, x)
        }
    }

    private fun resolveWorkspaceFile(rawPath: String): File? {
        val cleaned = rawPath.trim().replace('\\', '/')
        if (cleaned.isBlank()) return null
        val direct = when {
            cleaned.startsWith("/workspace/") -> File(workspaceDir, cleaned.removePrefix("/workspace/").trimStart('/'))
            cleaned.startsWith("/") -> File(cleaned)
            else -> File(workspaceDir, cleaned.trimStart('/'))
        }
        val wsCanon = try { workspaceDir.canonicalPath } catch (_: Exception) { workspaceDir.absolutePath }
        val dCanon = try { direct.canonicalPath } catch (_: Exception) { direct.absolutePath }
        if (dCanon.startsWith("$wsCanon${File.separator}") || dCanon == wsCanon) {
            if (direct.exists() && direct.isFile) return direct
        }
        // Fallback: search common workspace subfolders (uploads, generated, edited, experiments)
        val base = File(cleaned).name
        for (sub in listOf("uploads", "generated", "edited", "experiments", "")) {
            val cand = if (sub.isEmpty()) File(workspaceDir, base) else File(File(workspaceDir, sub), base)
            if (cand.exists() && cand.isFile) return cand
        }
        return null
    }

    private fun safeOutputFile(rawPath: String, defaultBase: String, defaultExt: String): File {
        val cleaned = rawPath.trim().replace('\\', '/')
            .removePrefix("/workspace/")
            .trimStart('/')
            .ifBlank { "edited/${defaultBase}_${UUID.randomUUID().toString().take(6)}.$defaultExt" }
        val normalized = if (cleaned.substringAfterLast('/').contains('.')) cleaned else "$cleaned.$defaultExt"
        val target = File(workspaceDir, normalized)
        val wsCanon = try { workspaceDir.canonicalPath } catch (_: Exception) { workspaceDir.absolutePath }
        val tCanon = try { target.canonicalPath } catch (_: Exception) { target.absolutePath }
        val finalFile = if (tCanon.startsWith("$wsCanon${File.separator}")) target
        else File(workspaceDir, "edited/${defaultBase}_${UUID.randomUUID().toString().take(6)}.$defaultExt")
        finalFile.parentFile?.mkdirs()
        return finalFile
    }

    private fun relPath(file: File): String {
        return try {
            file.relativeTo(workspaceDir).path.replace('\\', '/')
        } catch (_: Exception) {
            file.name
        }
    }

    /**
     * Decodes a bitmap safely with downsampling to [maxSide] and applies EXIF rotation.
     */
    private fun loadOrientedBitmap(file: File, maxSide: Int = 2048): Pair<Bitmap?, Pair<Int, Int>> {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        val origW = bounds.outWidth
        val origH = bounds.outHeight
        if (origW <= 0 || origH <= 0) return null to (0 to 0)

        var sample = 1
        while (max(origW / sample, origH / sample) > maxSide) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = BitmapFactory.decodeFile(file.absolutePath, opts) ?: return null to (origW to origH)

        var rotDeg = 0f
        var flipH = false
        try {
            val exif = ExifInterface(file.absolutePath)
            when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> rotDeg = 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> rotDeg = 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> rotDeg = 270f
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> flipH = true
                ExifInterface.ORIENTATION_TRANSPOSE -> { rotDeg = 90f; flipH = true }
                ExifInterface.ORIENTATION_TRANSVERSE -> { rotDeg = 270f; flipH = true }
            }
        } catch (_: Exception) {}

        if (rotDeg == 0f && !flipH) {
            return raw to (origW to origH)
        }
        val m = Matrix().apply {
            if (flipH) postScale(-1f, 1f)
            if (rotDeg != 0f) postRotate(rotDeg)
        }
        val rotated = try {
            Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also {
                if (it !== raw) raw.recycle()
            }
        } catch (_: Exception) {
            raw
        }
        val (finalW, finalH) = if (rotDeg == 90f || rotDeg == 270f) origH to origW else origW to origH
        return rotated to (finalW to finalH)
    }

    // -------------------------------------------------------------------------
    // 1. INSPECT & ANALYZE PHOTOS (Bundled On-Device ML Kit + Pixels + EXIF + Optional Vision-LLM)
    // -------------------------------------------------------------------------

    fun inspectImageTool(args: JSONObject): Pair<Boolean, String> {
        val rawPath = args.optString("path", args.optString("image_path", args.optString("file", ""))).trim()
        if (rawPath.isBlank()) return false to "Missing required `path` argument for inspect_image."
        val file = resolveWorkspaceFile(rawPath)
            ?: return false to "Image file not found in workspace: $rawPath"
        val question = args.optString("question", args.optString("prompt", "")).trim()
        val report = inspectImageFile(file, question, includeVisionApi = true)
        return true to report
    }

    fun inspectImageFile(
        file: File,
        question: String = "",
        includeVisionApi: Boolean = true
    ): String {
        val (bmp, origDims) = loadOrientedBitmap(file, maxSide = 1280)
        if (bmp == null) return "Unable to decode image file `${relPath(file)}` (${file.length()} bytes)."

        try {
            // 1. Pixel / color / lighting / composition stats on a fast 160px thumbnail
            val thumbScale = 160.0 / max(1, max(bmp.width, bmp.height)).toDouble()
            val tw = max(1, (bmp.width * min(1.0, thumbScale)).roundToInt())
            val th = max(1, (bmp.height * min(1.0, thumbScale)).roundToInt())
            val thumb = Bitmap.createScaledBitmap(bmp, tw, th, true)
            val px = IntArray(tw * th)
            thumb.getPixels(px, 0, tw, 0, 0, tw, th)
            if (thumb !== bmp) thumb.recycle()
            val stats = analyzePixels(px, tw, th, origDims.first, origDims.second)

            // 2. EXIF camera metadata
            val exifBits = mutableListOf<String>()
            try {
                val exif = ExifInterface(file.absolutePath)
                val make = exif.getAttribute(ExifInterface.TAG_MAKE)?.trim().orEmpty()
                val model = exif.getAttribute(ExifInterface.TAG_MODEL)?.trim().orEmpty()
                val dt = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)?.trim()
                    ?: exif.getAttribute(ExifInterface.TAG_DATETIME)?.trim().orEmpty()
                if (make.isNotBlank() || model.isNotBlank()) {
                    exifBits.add("camera=${listOf(make, model).filter { it.isNotBlank() }.distinct().joinToString(" ")}")
                }
                if (dt.isNotBlank()) exifBits.add("taken=$dt")
            } catch (_: Exception) {}

            // 3. Bundled on-device ML Kit Vision (100% offline: labels + OCR + faces/expressions)
            val inputImage = InputImage.fromBitmap(bmp, 0)
            val labels = runMlKitLabels(inputImage)
            val ocrText = runMlKitOcr(inputImage)
            val faceNotes = runMlKitFaces(inputImage, bmp.width, bmp.height)

            // 4. Optional Vision-LLM caption if a vision-capable endpoint is configured
            val visionCaption = if (includeVisionApi) tryVisionLlmDescribe(bmp, question) else ""

            return buildString {
                append("Image Analysis (`").append(relPath(file)).append("`):\n")
                append("- Size & Format: ").append(stats.width).append("x").append(stats.height)
                    .append(" (").append(stats.orientation).append(", ").append(stats.aspectRatio)
                    .append(", ").append(file.length() / 1024L).append(" KB)")
                if (exifBits.isNotEmpty()) append(" | ").append(exifBits.joinToString(", "))
                append("\n")
                if (visionCaption.isNotBlank()) {
                    append("- Scene Observation: ").append(visionCaption).append("\n")
                }
                if (labels.isNotEmpty()) {
                    append("- Detected Subjects & Scene (on-device ML): ").append(labels.joinToString(", ")).append("\n")
                }
                if (faceNotes.isNotEmpty()) {
                    append("- Faces & Expressions: ").append(faceNotes.joinToString("; ")).append("\n")
                }
                if (ocrText.isNotBlank()) {
                    append("- Visible Text (OCR): \"").append(ocrText.take(900)).append("\"\n")
                }
                val paletteStr = stats.dominantColors.joinToString(", ") { "${it.name} (${it.hex}, ${it.pct}%)" }
                append("- Dominant Palette: ").append(paletteStr).append("\n")
                append("- Lighting & Tone: ").append(stats.brightnessDesc)
                    .append(" (luma ").append(stats.meanLuma).append("/255), ")
                    .append(stats.contrastDesc).append(", ")
                    .append(stats.saturationDesc).append(", ")
                    .append(stats.temperatureDesc).append(", ")
                    .append(stats.sharpnessDesc).append("\n")
                append("- Composition: brightest area in ").append(stats.brightestRegion)
                    .append("; highest detail/activity in ").append(stats.busiestRegion).append(".")
            }
        } finally {
            try { bmp.recycle() } catch (_: Exception) {}
        }
    }

    private fun runMlKitLabels(img: InputImage): List<String> {
        return try {
            val client = ImageLabeling.getClient(
                ImageLabelerOptions.Builder().setConfidenceThreshold(0.50f).build()
            )
            val res = Tasks.await(client.process(img), 6, TimeUnit.SECONDS)
            try { client.close() } catch (_: Exception) {}
            res.sortedByDescending { it.confidence }
                .take(12)
                .map { "${it.text} (${(it.confidence * 100).roundToInt()}%)" }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun runMlKitOcr(img: InputImage): String {
        return try {
            val client = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
            val res = Tasks.await(client.process(img), 6, TimeUnit.SECONDS)
            try { client.close() } catch (_: Exception) {}
            res.text.trim().replace(Regex("\n{3,}"), "\n\n").take(1200)
        } catch (_: Exception) {
            ""
        }
    }

    private fun runMlKitFaces(img: InputImage, w: Int, h: Int): List<String> {
        return try {
            val opts = FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .build()
            val client = FaceDetection.getClient(opts)
            val faces = Tasks.await(client.process(img), 6, TimeUnit.SECONDS)
            try { client.close() } catch (_: Exception) {}
            if (faces.isEmpty()) return emptyList()
            faces.take(6).mapIndexed { idx, f ->
                val box = f.boundingBox
                val cx = (box.centerX().toDouble() / max(1, w).toDouble())
                val pos = when {
                    cx < 0.35 -> "left"
                    cx > 0.65 -> "right"
                    else -> "center"
                }
                val traits = mutableListOf<String>()
                f.smilingProbability?.let { sp ->
                    when {
                        sp >= 0.70f -> traits.add("smiling (${(sp * 100).roundToInt()}%)")
                        sp <= 0.20f -> traits.add("neutral/serious")
                    }
                }
                val lEye = f.leftEyeOpenProbability
                val rEye = f.rightEyeOpenProbability
                if (lEye != null && rEye != null && lEye < 0.25f && rEye < 0.25f) {
                    traits.add("eyes closed")
                }
                if (abs(f.headEulerAngleZ) > 15f) {
                    traits.add("head tilted ${f.headEulerAngleZ.roundToInt()}°")
                }
                val detail = if (traits.isEmpty()) "" else " — ${traits.joinToString(", ")}"
                "Face #${idx + 1} ($pos$detail)"
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun tryVisionLlmDescribe(bmp: Bitmap, question: String): String {
        val prefs = context.getSharedPreferences("Atmosphere_node_prefs", Context.MODE_PRIVATE)
        val customVision = (prefs.getString("ag_vision_url", "") ?: "").trim()
            .ifBlank { (System.getenv("AG_VISION_URL") ?: "").trim() }
        val gguf = NodeForegroundService.liveRuntime?.server?.localGguf
        val ablBase = gguf?.ablBaseUrl?.trim()?.trimEnd('/') ?: ""
        val key = gguf?.ablApiKey?.trim() ?: ""
        val visionModel = (prefs.getString("ag_vision_model", "") ?: "").trim()
            .ifBlank { gguf?.ablModels?.firstOrNull { it.contains("vl", true) || it.contains("vision", true) || it.contains("4o", true) || it.contains("gemini", true) } ?: "" }

        val targetUrl = when {
            customVision.isNotBlank() -> if (customVision.endsWith("/chat/completions")) customVision else "${customVision.trimEnd('/')}/chat/completions"
            ablBase.isNotBlank() && key.isNotBlank() && visionModel.isNotBlank() -> "$ablBase/chat/completions"
            else -> return ""
        }

        return try {
            val maxSide = 768
            val scale = min(1.0, maxSide.toDouble() / max(1, max(bmp.width, bmp.height)).toDouble())
            val resized = Bitmap.createScaledBitmap(bmp, max(1, (bmp.width * scale).roundToInt()), max(1, (bmp.height * scale).roundToInt()), true)
            val baos = ByteArrayOutputStream()
            resized.compress(Bitmap.CompressFormat.JPEG, 82, baos)
            if (resized !== bmp) resized.recycle()
            val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)

            val promptText = if (question.isNotBlank()) {
                "Observe this image carefully and answer concisely: $question"
            } else {
                "Describe what you see in this image concisely (subject, setting, actions, objects, text, mood) in 2-4 plain sentences."
            }
            val contentArr = JSONArray()
                .put(JSONObject().put("type", "text").put("text", promptText))
                .put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64")))
            val payload = JSONObject()
                .put("model", visionModel.ifBlank { "vision" })
                .put("max_tokens", 280)
                .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", contentArr)))

            val conn = (URL(targetUrl).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 6_000
                readTimeout = 25_000
                setRequestProperty("Content-Type", "application/json")
                if (key.isNotBlank()) setRequestProperty("Authorization", "Bearer $key")
            }
            conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) {
                conn.disconnect()
                return ""
            }
            val body = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            val j = JSONObject(body)
            j.optJSONArray("choices")?.optJSONObject(0)?.optJSONObject("message")?.optString("content", "")?.trim().orEmpty().take(700)
        } catch (_: Exception) {
            ""
        }
    }

    // -------------------------------------------------------------------------
    // 2. EDIT EXISTING IMAGES (100% Offline Chainable Photo Editor + Optional AI img2img)
    // -------------------------------------------------------------------------

    fun editImageTool(args: JSONObject): Pair<Boolean, String> {
        val rawPath = args.optString("path", args.optString("image_path", args.optString("input_path", ""))).trim()
        if (rawPath.isBlank()) return false to "Missing required `path` argument for edit_image."
        val srcFile = resolveWorkspaceFile(rawPath)
            ?: return false to "Source image not found in workspace: $rawPath"

        val baseName = srcFile.nameWithoutExtension.take(36).ifBlank { "edited" }
        val rawOut = args.optString("output_path", args.optString("out", "")).trim()
        val outExt = rawOut.substringAfterLast('.', "").lowercase(Locale.US).takeIf { it in setOf("png", "jpg", "jpeg", "webp") } ?: "png"
        val outFile = safeOutputFile(rawOut, "${baseName}_edit", outExt)

        // Build list of operations (either `operations` array or single top-level `operation` / `filter` / `prompt`)
        val ops = mutableListOf<JSONObject>()
        val opsArr = args.optJSONArray("operations")
        if (opsArr != null) {
            for (i in 0 until opsArr.length()) {
                opsArr.optJSONObject(i)?.let { ops.add(it) }
            }
        }
        val singleOp = args.optString("operation", "").trim()
        if (ops.isEmpty() && singleOp.isNotBlank()) {
            ops.add(args)
        }
        if (ops.isEmpty() && args.optString("filter", "").isNotBlank()) {
            ops.add(JSONObject().put("operation", "filter").put("filter", args.optString("filter")))
        }
        // Optional AI img2img if only an edit prompt was supplied
        val aiPrompt = args.optString("prompt", "").trim()
        if (ops.isEmpty() && aiPrompt.isNotBlank()) {
            val aiRes = tryAiImageEdit(srcFile, aiPrompt)
            if (aiRes != null) {
                val bmp = BitmapFactory.decodeByteArray(aiRes, 0, aiRes.size)
                if (bmp != null) {
                    saveBitmap(bmp, outFile, outExt)
                    val rel = relPath(outFile)
                    val w = bmp.width
                    val h = bmp.height
                    bmp.recycle()
                    return true to "AI-edited image saved to $rel (${w}x${h}). Include `![Edited image]($rel)` in your reply to display it."
                }
            }
            return false to "No AI image-to-image endpoint is configured for prompt-only edits. Pass concrete `operations` (e.g. crop, resize, brightness, contrast, saturation, filter, blur, sharpen, rotate, flip, text, draw_box, vignette, pixelate, composite) to edit directly on-device!"
        }
        if (ops.isEmpty()) {
            return false to "Missing `operation` or `operations` list (supported: resize, crop, rotate, flip, brightness, contrast, saturation, warmth, filter, blur, sharpen, pixelate, vignette, border, text, draw_box, composite)."
        }

        val (initialBmp, _) = loadOrientedBitmap(srcFile, maxSide = 2048)
        if (initialBmp == null) return false to "Could not decode image: ${relPath(srcFile)}"

        var current: Bitmap = initialBmp
        val applied = mutableListOf<String>()
        try {
            for (opObj in ops) {
                val opName = opObj.optString("operation", opObj.optString("op", opObj.optString("type", ""))).trim().lowercase(Locale.US)
                val next = when (opName) {
                    "resize", "scale" -> {
                        val tw = opObj.optInt("width", 0)
                        val th = opObj.optInt("height", 0)
                        val (nw, nh) = when {
                            tw > 0 && th > 0 -> tw.coerceIn(16, 4096) to th.coerceIn(16, 4096)
                            tw > 0 -> tw.coerceIn(16, 4096) to max(16, (current.height * (tw.toDouble() / current.width)).roundToInt())
                            th > 0 -> max(16, (current.width * (th.toDouble() / current.height)).roundToInt()) to th.coerceIn(16, 4096)
                            else -> current.width to current.height
                        }
                        applied.add("resize(${nw}x${nh})")
                        Bitmap.createScaledBitmap(current, nw, nh, true)
                    }
                    "crop" -> {
                        val aspect = opObj.optString("aspect", "").trim()
                        val (cx, cy, cw, ch) = if (aspect.contains(':')) {
                            val parts = aspect.split(':')
                            val aw = parts.getOrNull(0)?.toDoubleOrNull() ?: 1.0
                            val ah = parts.getOrNull(1)?.toDoubleOrNull() ?: 1.0
                            val targetRatio = (aw / max(0.01, ah))
                            val curRatio = current.width.toDouble() / max(1, current.height).toDouble()
                            if (curRatio > targetRatio) {
                                val newW = (current.height * targetRatio).roundToInt().coerceIn(1, current.width)
                                Quad((current.width - newW) / 2, 0, newW, current.height)
                            } else {
                                val newH = (current.width / targetRatio).roundToInt().coerceIn(1, current.height)
                                Quad(0, (current.height - newH) / 2, current.width, newH)
                            }
                        } else {
                            val rawX = opObj.optDouble("x", 0.0)
                            val rawY = opObj.optDouble("y", 0.0)
                            val rawW = opObj.optDouble("width", current.width.toDouble())
                            val rawH = opObj.optDouble("height", current.height.toDouble())
                            val xPx = (if (rawX in 0.0..1.0 && rawW <= 1.0) rawX * current.width else rawX).roundToInt().coerceIn(0, current.width - 1)
                            val yPx = (if (rawY in 0.0..1.0 && rawH <= 1.0) rawY * current.height else rawY).roundToInt().coerceIn(0, current.height - 1)
                            val wPx = (if (rawW in 0.01..1.0) rawW * current.width else rawW).roundToInt().coerceIn(1, current.width - xPx)
                            val hPx = (if (rawH in 0.01..1.0) rawH * current.height else rawH).roundToInt().coerceIn(1, current.height - yPx)
                            Quad(xPx, yPx, wPx, hPx)
                        }
                        applied.add("crop(${cw}x${ch})")
                        Bitmap.createBitmap(current, cx, cy, cw, ch)
                    }
                    "rotate" -> {
                        val deg = opObj.optDouble("degrees", opObj.optDouble("angle", 90.0)).toFloat()
                        val m = Matrix().apply { postRotate(deg) }
                        applied.add("rotate(${deg.roundToInt()}°)")
                        Bitmap.createBitmap(current, 0, 0, current.width, current.height, m, true)
                    }
                    "flip", "mirror" -> {
                        val dir = opObj.optString("direction", "horizontal").trim().lowercase(Locale.US)
                        val m = Matrix().apply {
                            if (dir.startsWith("v")) postScale(1f, -1f) else postScale(-1f, 1f)
                        }
                        applied.add("flip($dir)")
                        Bitmap.createBitmap(current, 0, 0, current.width, current.height, m, true)
                    }
                    "brightness" -> {
                        val raw = opObj.optDouble("amount", opObj.optDouble("value", 0.2))
                        val shift = (if (abs(raw) <= 1.5) raw * 255.0 else raw).toFloat().coerceIn(-200f, 200f)
                        val cm = ColorMatrix(floatArrayOf(
                            1f, 0f, 0f, 0f, shift,
                            0f, 1f, 0f, 0f, shift,
                            0f, 0f, 1f, 0f, shift,
                            0f, 0f, 0f, 1f, 0f
                        ))
                        applied.add("brightness(${String.format(Locale.US, "%.2f", shift / 255f)})")
                        applyColorMatrix(current, cm)
                    }
                    "contrast" -> {
                        val raw = opObj.optDouble("amount", opObj.optDouble("value", 1.25))
                        val scale = (if (raw < 0.0) 1.0 + (raw / 100.0) else if (raw > 4.0) 1.0 + (raw / 100.0) else raw).toFloat().coerceIn(0.2f, 3.0f)
                        val t = (-0.5f * scale + 0.5f) * 255f
                        val cm = ColorMatrix(floatArrayOf(
                            scale, 0f, 0f, 0f, t,
                            0f, scale, 0f, 0f, t,
                            0f, 0f, scale, 0f, t,
                            0f, 0f, 0f, 1f, 0f
                        ))
                        applied.add("contrast(${String.format(Locale.US, "%.2f", scale)})")
                        applyColorMatrix(current, cm)
                    }
                    "saturation" -> {
                        val sat = opObj.optDouble("amount", opObj.optDouble("value", 1.35)).toFloat().coerceIn(0f, 3.0f)
                        val cm = ColorMatrix().apply { setSaturation(sat) }
                        applied.add("saturation(${String.format(Locale.US, "%.2f", sat)})")
                        applyColorMatrix(current, cm)
                    }
                    "warmth", "temperature" -> {
                        val amt = opObj.optDouble("amount", opObj.optDouble("value", 0.25)).toFloat().coerceIn(-1f, 1f)
                        val rShift = amt * 40f
                        val bShift = -amt * 40f
                        val cm = ColorMatrix(floatArrayOf(
                            1f + amt * 0.1f, 0f, 0f, 0f, rShift,
                            0f, 1f, 0f, 0f, amt * 8f,
                            0f, 0f, 1f - amt * 0.1f, 0f, bShift,
                            0f, 0f, 0f, 1f, 0f
                        ))
                        applied.add("warmth(${String.format(Locale.US, "%.2f", amt)})")
                        applyColorMatrix(current, cm)
                    }
                    "filter", "grayscale", "sepia", "invert", "vintage", "vivid", "noir", "cool", "warm" -> {
                        val fName = if (opName == "filter") opObj.optString("filter", opObj.optString("name", "vivid")).trim().lowercase(Locale.US) else opName
                        applied.add("filter($fName)")
                        applyNamedFilter(current, fName)
                    }
                    "blur" -> {
                        val radius = opObj.optInt("radius", opObj.optInt("amount", 6)).coerceIn(1, 25)
                        applied.add("blur(r=$radius)")
                        applyBoxBlur(current, radius)
                    }
                    "sharpen" -> {
                        val strength = opObj.optDouble("strength", opObj.optDouble("amount", 0.8)).toFloat().coerceIn(0.2f, 2.0f)
                        applied.add("sharpen(${String.format(Locale.US, "%.1f", strength)})")
                        applySharpen(current, strength)
                    }
                    "pixelate" -> {
                        val block = opObj.optInt("block_size", opObj.optInt("size", 12)).coerceIn(3, 64)
                        val smallW = max(1, current.width / block)
                        val smallH = max(1, current.height / block)
                        val tiny = Bitmap.createScaledBitmap(current, smallW, smallH, false)
                        val out = Bitmap.createScaledBitmap(tiny, current.width, current.height, false)
                        tiny.recycle()
                        applied.add("pixelate($block)")
                        out
                    }
                    "vignette" -> {
                        val strength = opObj.optDouble("strength", opObj.optDouble("amount", 0.55)).toFloat().coerceIn(0.1f, 1.0f)
                        applied.add("vignette")
                        applyVignette(current, strength)
                    }
                    "border", "pad" -> {
                        val size = opObj.optInt("size", 24).coerceIn(2, 240)
                        val col = parseColorSafe(opObj.optString("color", "#FFFFFF"), Color.WHITE)
                        val out = Bitmap.createBitmap(current.width + size * 2, current.height + size * 2, Bitmap.Config.ARGB_8888)
                        val c = Canvas(out)
                        c.drawColor(col)
                        c.drawBitmap(current, size.toFloat(), size.toFloat(), null)
                        applied.add("border(${size}px)")
                        out
                    }
                    "text", "caption", "watermark" -> {
                        val text = opObj.optString("text", opObj.optString("label", "")).trim()
                        if (text.isNotBlank()) {
                            applied.add("text(\"${text.take(20)}\")")
                            drawCaptionOverlay(current, opObj, text)
                        } else current
                    }
                    "draw_box", "highlight", "annotate" -> {
                        applied.add("draw_box")
                        drawHighlightBox(current, opObj)
                    }
                    "composite", "overlay" -> {
                        val ovPath = opObj.optString("overlay_path", opObj.optString("overlay", "")).trim()
                        val ovFile = resolveWorkspaceFile(ovPath)
                        if (ovFile != null) {
                            applied.add("composite(${ovFile.name})")
                            applyOverlay(current, ovFile, opObj)
                        } else current
                    }
                    else -> current
                }
                if (next !== current) {
                    current.recycle()
                    current = next
                }
            }

            saveBitmap(current, outFile, outExt)
            val rel = relPath(outFile)
            val w = current.width
            val h = current.height
            return true to "Edited image saved to $rel (${w}x${h}, ops: ${applied.joinToString(" -> ")}). Include `![Edited image]($rel)` in your reply to display it."
        } catch (e: Exception) {
            return false to "Image edit failed: ${e.message}"
        } finally {
            try { current.recycle() } catch (_: Exception) {}
        }
    }

    private data class Quad(val a: Int, val b: Int, val c: Int, val d: Int)

    private fun saveBitmap(bmp: Bitmap, outFile: File, ext: String) {
        val fmt = when (ext.lowercase(Locale.US)) {
            "jpg", "jpeg" -> Bitmap.CompressFormat.JPEG
            "webp" -> @Suppress("DEPRECATION") Bitmap.CompressFormat.WEBP
            else -> Bitmap.CompressFormat.PNG
        }
        FileOutputStream(outFile).use { fos ->
            bmp.compress(fmt, 94, fos)
        }
    }

    private fun parseColorSafe(raw: String, fallback: Int): Int {
        return try {
            val s = raw.trim()
            if (s.isBlank()) fallback else Color.parseColor(if (s.startsWith("#")) s else "#$s")
        } catch (_: Exception) {
            fallback
        }
    }

    private fun applyColorMatrix(src: Bitmap, cm: ColorMatrix): Bitmap {
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val c = Canvas(out)
        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { colorFilter = ColorMatrixColorFilter(cm) }
        c.drawBitmap(src, 0f, 0f, p)
        return out
    }

    private fun applyNamedFilter(src: Bitmap, name: String): Bitmap {
        val cm = when (name) {
            "grayscale", "bw", "monochrome" -> ColorMatrix().apply { setSaturation(0f) }
            "sepia" -> ColorMatrix(floatArrayOf(
                0.393f, 0.769f, 0.189f, 0f, 0f,
                0.349f, 0.686f, 0.168f, 0f, 0f,
                0.272f, 0.534f, 0.131f, 0f, 0f,
                0f, 0f, 0f, 1f, 0f
            ))
            "invert", "negative" -> ColorMatrix(floatArrayOf(
                -1f, 0f, 0f, 0f, 255f,
                0f, -1f, 0f, 0f, 255f,
                0f, 0f, -1f, 0f, 255f,
                0f, 0f, 0f, 1f, 0f
            ))
            "vintage", "retro" -> ColorMatrix(floatArrayOf(
                0.95f, 0.12f, 0.04f, 0f, 14f,
                0.04f, 0.90f, 0.06f, 0f, 8f,
                0.02f, 0.08f, 0.76f, 0f, 10f,
                0f, 0f, 0f, 1f, 0f
            ))
            "noir" -> {
                val bw = ColorMatrix().apply { setSaturation(0f) }
                val hi = ColorMatrix(floatArrayOf(
                    1.45f, 0f, 0f, 0f, -48f,
                    0f, 1.45f, 0f, 0f, -48f,
                    0f, 0f, 1.45f, 0f, -48f,
                    0f, 0f, 0f, 1f, 0f
                ))
                hi.preConcat(bw)
                hi
            }
            "cool" -> ColorMatrix(floatArrayOf(
                0.92f, 0f, 0f, 0f, -8f,
                0f, 1.0f, 0f, 0f, 4f,
                0f, 0f, 1.12f, 0f, 16f,
                0f, 0f, 0f, 1f, 0f
            ))
            "warm" -> ColorMatrix(floatArrayOf(
                1.10f, 0f, 0f, 0f, 16f,
                0f, 1.02f, 0f, 0f, 6f,
                0f, 0f, 0.88f, 0f, -12f,
                0f, 0f, 0f, 1f, 0f
            ))
            else -> { // vivid
                val sat = ColorMatrix().apply { setSaturation(1.42f) }
                val con = ColorMatrix(floatArrayOf(
                    1.12f, 0f, 0f, 0f, -12f,
                    0f, 1.12f, 0f, 0f, -12f,
                    0f, 0f, 1.12f, 0f, -12f,
                    0f, 0f, 0f, 1f, 0f
                ))
                con.preConcat(sat)
                con
            }
        }
        return applyColorMatrix(src, cm)
    }

    private fun applyBoxBlur(src: Bitmap, radius: Int): Bitmap {
        val w = src.width
        val h = src.height
        val pix = IntArray(w * h)
        src.getPixels(pix, 0, w, 0, 0, w, h)
        val tmp = IntArray(w * h)
        val out = IntArray(w * h)
        val div = radius * 2 + 1

        // Horizontal pass
        for (y in 0 until h) {
            val rowOff = y * w
            var rSum = 0; var gSum = 0; var bSum = 0
            for (k in -radius..radius) {
                val p = pix[rowOff + k.coerceIn(0, w - 1)]
                rSum += (p ushr 16) and 0xFF
                gSum += (p ushr 8) and 0xFF
                bSum += p and 0xFF
            }
            for (x in 0 until w) {
                tmp[rowOff + x] = (0xFF shl 24) or ((rSum / div) shl 16) or ((gSum / div) shl 8) or (bSum / div)
                val addP = pix[rowOff + (x + radius + 1).coerceIn(0, w - 1)]
                val remP = pix[rowOff + (x - radius).coerceIn(0, w - 1)]
                rSum += ((addP ushr 16) and 0xFF) - ((remP ushr 16) and 0xFF)
                gSum += ((addP ushr 8) and 0xFF) - ((remP ushr 8) and 0xFF)
                bSum += (addP and 0xFF) - (remP and 0xFF)
            }
        }
        // Vertical pass
        for (x in 0 until w) {
            var rSum = 0; var gSum = 0; var bSum = 0
            for (k in -radius..radius) {
                val p = tmp[k.coerceIn(0, h - 1) * w + x]
                rSum += (p ushr 16) and 0xFF
                gSum += (p ushr 8) and 0xFF
                bSum += p and 0xFF
            }
            for (y in 0 until h) {
                out[y * w + x] = (0xFF shl 24) or ((rSum / div) shl 16) or ((gSum / div) shl 8) or (bSum / div)
                val addP = tmp[(y + radius + 1).coerceIn(0, h - 1) * w + x]
                val remP = tmp[(y - radius).coerceIn(0, h - 1) * w + x]
                rSum += ((addP ushr 16) and 0xFF) - ((remP ushr 16) and 0xFF)
                gSum += ((addP ushr 8) and 0xFF) - ((remP ushr 8) and 0xFF)
                bSum += (addP and 0xFF) - (remP and 0xFF)
            }
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun applySharpen(src: Bitmap, strength: Float): Bitmap {
        val blurred = applyBoxBlur(src, 1)
        val w = src.width
        val h = src.height
        val sPix = IntArray(w * h)
        val bPix = IntArray(w * h)
        val out = IntArray(w * h)
        src.getPixels(sPix, 0, w, 0, 0, w, h)
        blurred.getPixels(bPix, 0, w, 0, 0, w, h)
        blurred.recycle()
        for (i in sPix.indices) {
            val sr = (sPix[i] ushr 16) and 0xFF
            val sg = (sPix[i] ushr 8) and 0xFF
            val sb = sPix[i] and 0xFF
            val br = (bPix[i] ushr 16) and 0xFF
            val bg = (bPix[i] ushr 8) and 0xFF
            val bb = bPix[i] and 0xFF
            val nr = (sr + (sr - br) * strength).roundToInt().coerceIn(0, 255)
            val ng = (sg + (sg - bg) * strength).roundToInt().coerceIn(0, 255)
            val nb = (sb + (sb - bb) * strength).roundToInt().coerceIn(0, 255)
            out[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
        }
        return Bitmap.createBitmap(out, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun applyVignette(src: Bitmap, strength: Float): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val cx = out.width / 2f
        val cy = out.height / 2f
        val radius = max(out.width, out.height) * 0.72f
        val edgeAlpha = (strength * 210f).roundToInt().coerceIn(25, 220)
        val shader = RadialGradient(
            cx, cy, radius,
            intArrayOf(Color.TRANSPARENT, Color.TRANSPARENT, Color.argb(edgeAlpha, 0, 0, 0)),
            floatArrayOf(0f, 0.55f, 1f),
            Shader.TileMode.CLAMP
        )
        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { this.shader = shader }
        c.drawRect(0f, 0f, out.width.toFloat(), out.height.toFloat(), p)
        return out
    }

    private fun drawCaptionOverlay(src: Bitmap, opObj: JSONObject, text: String): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val textSize = opObj.optDouble("size", (min(out.width, out.height) * 0.065).coerceIn(24.0, 96.0)).toFloat()
        val color = parseColorSafe(opObj.optString("color", "#FFFFFF"), Color.WHITE)
        val strokeColor = parseColorSafe(opObj.optString("stroke_color", "#000000"), Color.BLACK)
        val pos = opObj.optString("position", "bottom").trim().lowercase(Locale.US)

        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            this.textSize = textSize
            this.typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            this.textAlign = Paint.Align.CENTER
        }
        val strokePaint = Paint(fillPaint).apply {
            style = Paint.Style.STROKE
            strokeWidth = max(3f, textSize * 0.09f)
            this.color = strokeColor
        }

        val maxLineW = out.width * 0.88f
        val words = text.split(Regex("\\s+"))
        val lines = mutableListOf<String>()
        var cur = ""
        for (w in words) {
            val cand = if (cur.isEmpty()) w else "$cur $w"
            if (fillPaint.measureText(cand) <= maxLineW) {
                cur = cand
            } else {
                if (cur.isNotEmpty()) lines.add(cur)
                cur = w
            }
        }
        if (cur.isNotEmpty()) lines.add(cur)

        val lineH = textSize * 1.24f
        val totalH = lineH * lines.size
        val cx = if (opObj.has("x")) opObj.optDouble("x").toFloat() else out.width / 2f
        val startY = when {
            opObj.has("y") -> opObj.optDouble("y").toFloat()
            pos == "top" -> textSize * 1.4f
            pos == "center" -> (out.height - totalH) / 2f + textSize
            else -> out.height - totalH - textSize * 0.45f + textSize
        }

        if (opObj.optString("bg_color", "").isNotBlank()) {
            val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                this.color = parseColorSafe(opObj.optString("bg_color"), Color.argb(150, 0, 0, 0))
            }
            c.drawRect(0f, startY - textSize * 1.15f, out.width.toFloat(), startY + totalH - textSize * 0.75f, bgPaint)
        }

        lines.forEachIndexed { idx, ln ->
            val y = startY + idx * lineH
            c.drawText(ln, cx, y, strokePaint)
            c.drawText(ln, cx, y, fillPaint)
        }
        return out
    }

    private fun drawHighlightBox(src: Bitmap, opObj: JSONObject): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val rawX = opObj.optDouble("x", 0.25)
        val rawY = opObj.optDouble("y", 0.25)
        val rawW = opObj.optDouble("width", 0.5)
        val rawH = opObj.optDouble("height", 0.5)
        val x = (if (rawX in 0.0..1.0 && rawW <= 1.0) rawX * out.width else rawX).toFloat()
        val y = (if (rawY in 0.0..1.0 && rawH <= 1.0) rawY * out.height else rawY).toFloat()
        val w = (if (rawW in 0.01..1.0) rawW * out.width else rawW).toFloat()
        val h = (if (rawH in 0.01..1.0) rawH * out.height else rawH).toFloat()
        val col = parseColorSafe(opObj.optString("color", "#FFEA00"), Color.YELLOW)
        val thick = opObj.optDouble("thickness", max(4.0, min(out.width, out.height) * 0.008)).toFloat()

        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = col
            style = Paint.Style.STROKE
            strokeWidth = thick
        }
        c.drawRect(RectF(x, y, x + w, y + h), p)
        val label = opObj.optString("label", "").trim()
        if (label.isNotBlank()) {
            val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = col
                textSize = max(24f, min(out.width, out.height) * 0.04f)
                typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
            }
            c.drawText(label, x + 6f, max(tp.textSize + 4f, y - 8f), tp)
        }
        return out
    }

    private fun applyOverlay(src: Bitmap, overlayFile: File, opObj: JSONObject): Bitmap {
        val (ovBmp, _) = loadOrientedBitmap(overlayFile, maxSide = max(src.width, src.height))
        if (ovBmp == null) return src
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val rawX = opObj.optDouble("x", 0.0)
        val rawY = opObj.optDouble("y", 0.0)
        val x = (if (rawX in 0.0..1.0 && rawX > 0.0 && rawX < 1.0) rawX * out.width else rawX).toFloat()
        val y = (if (rawY in 0.0..1.0 && rawY > 0.0 && rawY < 1.0) rawY * out.height else rawY).toFloat()
        val w = opObj.optInt("width", ovBmp.width).coerceIn(16, out.width)
        val h = opObj.optInt("height", ovBmp.height).coerceIn(16, out.height)
        val alpha = (opObj.optDouble("alpha", 1.0).coerceIn(0.05, 1.0) * 255.0).roundToInt()
        val p = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply { this.alpha = alpha }
        c.drawBitmap(ovBmp, Rect(0, 0, ovBmp.width, ovBmp.height), RectF(x, y, x + w, y + h), p)
        ovBmp.recycle()
        return out
    }

    private fun tryAiImageEdit(srcFile: File, prompt: String): ByteArray? {
        val prefs = context.getSharedPreferences("Atmosphere_node_prefs", Context.MODE_PRIVATE)
        val customBridge = (prefs.getString("ag_image_bridge_url", "") ?: "").trim()
            .ifBlank { (System.getenv("AG_IMAGE_BRIDGE_URL") ?: "").trim() }
        if (customBridge.isBlank()) return null
        return try {
            val imgB64 = Base64.encodeToString(srcFile.readBytes(), Base64.NO_WRAP)
            val targetUrl = when {
                customBridge.endsWith("/img2img") -> customBridge
                customBridge.endsWith("/txt2img") -> customBridge.removeSuffix("/txt2img") + "/img2img"
                else -> "${customBridge.trimEnd('/')}/img2img"
            }
            val payload = JSONObject()
                .put("prompt", prompt)
                .put("init_images", JSONArray().put(imgB64))
                .put("denoising_strength", 0.6)
            val conn = (URL(targetUrl).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 10_000
                readTimeout = 90_000
                setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) {
                conn.disconnect()
                return null
            }
            val body = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            val j = JSONObject(body)
            j.optJSONArray("images")?.optString(0)?.takeIf { it.isNotBlank() }?.let { raw ->
                return Base64.decode(raw.substringAfter(","), Base64.DEFAULT)
            }
            j.optString("base64", "").takeIf { it.isNotBlank() }?.let { raw ->
                return Base64.decode(raw, Base64.DEFAULT)
            }
            null
        } catch (_: Exception) {
            null
        }
    }
}

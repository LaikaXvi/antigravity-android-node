package com.laikaxvi.atmosphere

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.nio.ByteBuffer
import java.util.Locale
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin

/**
 * Multimodal generation tools (image, audio, video) for ABL and on-device agents.
 * Saves outputs directly inside `/workspace/` so chat UIs render them inline.
 */
class MultimodalGenerator(
    private val context: Context,
    private val workspaceDir: File
) {
    companion object {
        val MULTIMODAL_TOOL_NAMES = setOf("generate_image", "generate_audio", "generate_video")
    }

    private fun safeOutputFile(rawPath: String, defaultPrefix: String, defaultExt: String): File {
        val cleaned = rawPath.trim().replace('\\', '/')
            .removePrefix("/workspace/")
            .trimStart('/')
            .ifBlank { "generated/${defaultPrefix}_${UUID.randomUUID().toString().take(8)}.$defaultExt" }
        val normalized = if (cleaned.contains('.')) cleaned else "$cleaned.$defaultExt"
        val target = File(workspaceDir, normalized)
        val wsCanon = try { workspaceDir.canonicalPath } catch (_: Exception) { workspaceDir.absolutePath }
        val tCanon = try { target.canonicalPath } catch (_: Exception) { target.absolutePath }
        val finalFile = if (tCanon.startsWith("$wsCanon${File.separator}")) target
        else File(workspaceDir, "generated/${defaultPrefix}_${UUID.randomUUID().toString().take(8)}.$defaultExt")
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

    fun executeTool(name: String, args: JSONObject): Pair<Boolean, String> {
        return when (name) {
            "generate_image" -> generateImage(args)
            "generate_audio" -> generateAudio(args)
            "generate_video" -> generateVideo(args)
            else -> false to "Unknown multimodal tool: $name"
        }
    }

    private fun tryOpenAiImageEndpoint(prompt: String, width: Int, height: Int): ByteArray? {
        val prefs = context.getSharedPreferences("Atmosphere_node_prefs", Context.MODE_PRIVATE)
        val customBridge = (prefs.getString("ag_image_bridge_url", "") ?: "").trim()
            .ifBlank { (System.getenv("AG_IMAGE_BRIDGE_URL") ?: "").trim() }
        val gguf = NodeForegroundService.liveRuntime?.server?.localGguf
        val ablBase = gguf?.ablBaseUrl?.trim()?.trimEnd('/') ?: ""
        val key = gguf?.ablApiKey?.trim() ?: ""

        val endpoint = when {
            customBridge.isNotBlank() -> customBridge.trimEnd('/')
            ablBase.isNotBlank() && key.isNotBlank() && !ablBase.contains("abliteration.ai", ignoreCase = true) -> "$ablBase/images/generations"
            else -> return null
        }

        return try {
            val (targetUrl, payload) = when {
                endpoint.endsWith("/txt2img") -> endpoint to JSONObject()
                    .put("prompt", prompt).put("width", width).put("height", height).put("steps", 24)
                endpoint.endsWith("/image/generate") -> endpoint to JSONObject()
                    .put("prompt", prompt).put("width", width).put("height", height)
                else -> {
                    val u = if (endpoint.endsWith("/images/generations")) endpoint else "$endpoint/images/generations"
                    u to JSONObject().put("prompt", prompt).put("n", 1).put("size", "${width}x${height}").put("response_format", "b64_json")
                }
            }
            val conn = (URL(targetUrl).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 10_000
                readTimeout = 90_000
                setRequestProperty("Content-Type", "application/json")
                if (key.isNotBlank()) setRequestProperty("Authorization", "Bearer $key")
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
            val item = j.optJSONArray("data")?.optJSONObject(0) ?: return null
            val b64 = item.optString("b64_json", "").trim()
            if (b64.isNotEmpty()) return Base64.decode(b64, Base64.DEFAULT)
            val imgUrl = item.optString("url", "").trim()
            if (imgUrl.isNotEmpty()) return downloadBytes(imgUrl, 45_000)
            null
        } catch (_: Exception) {
            null
        }
    }

    private fun downloadBytes(urlStr: String, readTimeoutMs: Int = 45_000): ByteArray? {
        return try {
            val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                connectTimeout = 12_000
                readTimeout = readTimeoutMs
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "atmosphere/1.0")
            }
            if (conn.responseCode !in 200..299) {
                conn.disconnect()
                return null
            }
            conn.inputStream.use { it.readBytes() }.also { conn.disconnect() }
        } catch (_: Exception) {
            null
        }
    }

    private fun generateImage(args: JSONObject): Pair<Boolean, String> {
        val prompt = args.optString("prompt").trim()
        if (prompt.isBlank()) return false to "Missing image prompt"
        val width = args.optInt("width", 1024).coerceIn(256, 1536)
        val height = args.optInt("height", 1024).coerceIn(256, 1536)
        val outFile = safeOutputFile(args.optString("output_path", args.optString("path")), "img", "png")

        val bytes = tryOpenAiImageEndpoint(prompt, width, height)
            ?: downloadBytes(
                "https://image.pollinations.ai/prompt/${URLEncoder.encode(prompt, "UTF-8").replace("+", "%20")}?width=$width&height=$height&nologo=true&seed=${(System.currentTimeMillis() % 100000)}",
                60_000
            )
            ?: return false to "Image generation failed: could not reach image endpoint."

        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: return false to "Image generation returned invalid image data."
        FileOutputStream(outFile).use { fos ->
            bmp.compress(Bitmap.CompressFormat.PNG, 95, fos)
        }
        val rel = relPath(outFile)
        return true to "Generated image saved to $rel (${bmp.width}x${bmp.height}). Include `![${prompt.take(40)}]($rel)` in your reply to display it."
    }

    private fun generateAudio(args: JSONObject): Pair<Boolean, String> {
        val text = args.optString("text", args.optString("prompt")).trim()
        if (text.isBlank()) return false to "Missing audio text or prompt"
        val mode = args.optString("mode", "speech").trim().lowercase()
        val durationSec = args.optDouble("duration_sec", 4.0).coerceIn(1.0, 20.0)
        val outFile = safeOutputFile(args.optString("output_path", args.optString("path")), "audio", "wav")

        if (mode == "speech" || mode == "tts" || mode == "voice") {
            val ttsOk = (runCatching { VoiceEngine.shared(context).synthesizeToFile(text, outFile) }.getOrDefault(false))
                || synthesizeTtsWav(text, outFile)
            if (ttsOk && outFile.exists() && outFile.length() > 44L) {
                val rel = relPath(outFile)
                return true to "Generated speech audio saved to $rel (${outFile.length()} bytes). Mention `$rel` in your reply so it renders as a playable audio pill."
            }
        }

        // Fallback / synth music/SFX WAV generator
        val sampleRate = 22050
        val totalSamples = (sampleRate * durationSec).toInt()
        val pcm = ByteArray(totalSamples * 2)
        val seed = text.hashCode().toLong()
        val baseFreq = 220.0 + (kotlin.math.abs(seed) % 180)
        val scale = doubleArrayOf(1.0, 1.125, 1.25, 1.5, 1.667, 2.0)
        val stepLen = (sampleRate * 0.35).toInt().coerceAtLeast(1)

        for (i in 0 until totalSamples) {
            val t = i.toDouble() / sampleRate
            val noteIdx = ((i / stepLen) + kotlin.math.abs(seed).toInt()) % scale.size
            val f = baseFreq * scale[noteIdx]
            val localT = (i % stepLen).toDouble() / stepLen
            val env = kotlin.math.min(1.0, localT * 12.0) * kotlin.math.max(0.0, 1.0 - localT * 0.75)
            val fadeEnd = kotlin.math.min(1.0, (totalSamples - i).toDouble() / (sampleRate * 0.25))
            val sample = (0.45 * sin(2.0 * PI * f * t) + 0.20 * sin(2.0 * PI * (f * 0.5) * t)) * env * fadeEnd
            val s16 = (sample * 28000.0).toInt().coerceIn(-32768, 32767)
            pcm[i * 2] = (s16 and 0xFF).toByte()
            pcm[i * 2 + 1] = ((s16 ushr 8) and 0xFF).toByte()
        }
        writeWavFile(outFile, pcm, sampleRate, 1, 16)
        val rel = relPath(outFile)
        return true to "Generated audio saved to $rel (${durationSec}s, ${outFile.length()} bytes). Mention `$rel` in your reply so it renders as a playable audio pill."
    }

    private fun synthesizeTtsWav(text: String, outFile: File): Boolean {
        val initLatch = CountDownLatch(1)
        val doneLatch = CountDownLatch(1)
        var ready = false
        var success = false
        var ttsRef: TextToSpeech? = null
        val uttId = "ag_tts_${UUID.randomUUID().toString().take(8)}"

        val handler = android.os.Handler(android.os.Looper.getMainLooper())
        handler.post {
            ttsRef = TextToSpeech(context) { status ->
                ready = (status == TextToSpeech.SUCCESS)
                initLatch.countDown()
            }
        }
        if (!initLatch.await(5, TimeUnit.SECONDS) || !ready) {
            handler.post { try { ttsRef?.shutdown() } catch (_: Exception) {} }
            return false
        }
        val tts = ttsRef ?: return false
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {}
            override fun onDone(utteranceId: String?) {
                if (utteranceId == uttId) {
                    success = true
                    doneLatch.countDown()
                }
            }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                if (utteranceId == uttId) doneLatch.countDown()
            }
            override fun onError(utteranceId: String?, errorCode: Int) {
                if (utteranceId == uttId) doneLatch.countDown()
            }
        })
        handler.post {
            try {
                tts.language = Locale.getDefault()
                tts.synthesizeToFile(text.take(1200), Bundle(), outFile, uttId)
            } catch (_: Exception) {
                doneLatch.countDown()
            }
        }
        doneLatch.await(20, TimeUnit.SECONDS)
        handler.post { try { tts.shutdown() } catch (_: Exception) {} }
        return success
    }

    private fun writeWavFile(file: File, pcm: ByteArray, sampleRate: Int, channels: Int, bitsPerSample: Int) {
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val dataLen = pcm.size
        val totalLen = 36 + dataLen
        FileOutputStream(file).use { out ->
            fun writeStr(s: String) = out.write(s.toByteArray(Charsets.US_ASCII))
            fun writeIntLE(v: Int) = out.write(byteArrayOf((v and 0xFF).toByte(), ((v ushr 8) and 0xFF).toByte(), ((v ushr 16) and 0xFF).toByte(), ((v ushr 24) and 0xFF).toByte()))
            fun writeShortLE(v: Int) = out.write(byteArrayOf((v and 0xFF).toByte(), ((v ushr 8) and 0xFF).toByte()))
            writeStr("RIFF"); writeIntLE(totalLen); writeStr("WAVE")
            writeStr("fmt "); writeIntLE(16); writeShortLE(1); writeShortLE(channels)
            writeIntLE(sampleRate); writeIntLE(byteRate); writeShortLE(blockAlign); writeShortLE(bitsPerSample)
            writeStr("data"); writeIntLE(dataLen); out.write(pcm)
        }
    }

    private fun generateVideo(args: JSONObject): Pair<Boolean, String> {
        val prompt = args.optString("prompt").trim()
        if (prompt.isBlank()) return false to "Missing video prompt"
        val width = (args.optInt("width", 640).coerceIn(320, 1280) / 16) * 16
        val height = (args.optInt("height", 360).coerceIn(240, 720) / 16) * 16
        val durationSec = args.optDouble("duration_sec", 4.0).coerceIn(2.0, 12.0)
        val fps = args.optInt("fps", 24).coerceIn(12, 30)
        val outFile = safeOutputFile(args.optString("output_path", args.optString("path")), "video", "mp4")

        val imgBytes = tryOpenAiImageEndpoint(prompt, width, height)
            ?: downloadBytes(
                "https://image.pollinations.ai/prompt/${URLEncoder.encode(prompt, "UTF-8").replace("+", "%20")}?width=$width&height=$height&nologo=true",
                50_000
            )
        val baseBmp = imgBytes?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }
            ?: Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { bmp ->
                val c = Canvas(bmp)
                val p = Paint(Paint.ANTI_ALIAS_FLAG)
                p.shader = LinearGradient(0f, 0f, width.toFloat(), height.toFloat(), Color.rgb(24, 48, 86), Color.rgb(92, 42, 118), Shader.TileMode.CLAMP)
                c.drawRect(0f, 0f, width.toFloat(), height.toFloat(), p)
            }

        val ok = encodeKenBurnsMp4(baseBmp, outFile, width, height, durationSec, fps)
        if (!ok || !outFile.exists() || outFile.length() == 0L) {
            return false to "Video encoding failed on this device."
        }
        val rel = relPath(outFile)
        return true to "Generated MP4 video saved to $rel (${width}x${height}, ${durationSec}s, ${outFile.length()} bytes)."
    }

    private fun encodeKenBurnsMp4(src: Bitmap, outFile: File, width: Int, height: Int, durationSec: Double, fps: Int): Boolean {
        return try {
            val totalFrames = (durationSec * fps).toInt().coerceAtLeast(24)
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, width * height * 4)
                setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val surface = encoder.createInputSurface()
            val muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            var muxerStarted = false
            encoder.start()

            val info = MediaCodec.BufferInfo()
            val frameBmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            val frameCanvas = Canvas(frameBmp)
            val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

            fun drain(eos: Boolean) {
                if (eos) encoder.signalEndOfInputStream()
                while (true) {
                    val outIdx = encoder.dequeueOutputBuffer(info, if (eos) 10_000L else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> if (!eos) break
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            trackIndex = muxer.addTrack(encoder.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            val encoded = encoder.getOutputBuffer(outIdx)
                            if (encoded != null && info.size > 0 && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && muxerStarted) {
                                encoded.position(info.offset)
                                encoded.limit(info.offset + info.size)
                                muxer.writeSampleData(trackIndex, encoded, info)
                            }
                            encoder.releaseOutputBuffer(outIdx, false)
                            if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                        }
                    }
                }
            }

            for (f in 0 until totalFrames) {
                val t = f.toFloat() / maxOf(1, totalFrames - 1)
                val zoom = 1.0f + 0.14f * t
                val cropW = (src.width / zoom).toInt().coerceAtLeast(1)
                val cropH = (src.height / zoom).toInt().coerceAtLeast(1)
                val left = ((src.width - cropW) * t * 0.5f).toInt().coerceIn(0, src.width - cropW)
                val top = ((src.height - cropH) * t * 0.5f).toInt().coerceIn(0, src.height - cropH)
                frameCanvas.drawColor(Color.BLACK)
                frameCanvas.drawBitmap(src, Rect(left, top, left + cropW, top + cropH), RectF(0f, 0f, width.toFloat(), height.toFloat()), paint)
                val sCanvas = surface.lockHardwareCanvas()
                sCanvas.drawBitmap(frameBmp, 0f, 0f, null)
                surface.unlockCanvasAndPost(sCanvas)
                drain(false)
            }
            drain(true)
            encoder.stop()
            encoder.release()
            surface.release()
            if (muxerStarted) muxer.stop()
            muxer.release()
            true
        } catch (_: Exception) {
            false
        }
    }
}

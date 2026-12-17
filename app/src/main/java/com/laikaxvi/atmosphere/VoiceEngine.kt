package com.laikaxvi.atmosphere

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteOrder
import java.util.Locale
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * The agent's voice: speaking (TTS), listening (STT) and learning a target voice from audio clips.
 *
 * Output path priority for speech:
 *   1. A user-configured cloning endpoint (`ag_voice_clone_url`) that receives the stored reference clip,
 *      for true timbre matching (XTTS / F5 / OpenAI-style `/audio/speech` bridges).
 *   2. Android's on-device TextToSpeech, steered by the trained [VoiceProfile] (pitch, tempo, chosen voice).
 *
 * Input path priority for transcription of files:
 *   1. `ag_stt_url` (OpenAI-compatible `/audio/transcriptions`, e.g. a Whisper server) or the remote model base URL.
 *   2. Android 13+ on-device recogniser fed from decoded PCM.
 * Live mic dictation always uses Android's SpeechRecognizer.
 */
class VoiceEngine private constructor(private val context: Context) {

    companion object {
        const val PREFS = "Atmosphere_node_prefs"
        const val PREF_AUTO_SPEAK = "voice_auto_speak"
        const val PREF_VOICE_NAME = "voice_name"
        const val PREF_PITCH = "voice_pitch"
        const val PREF_RATE = "voice_rate"
        const val PREF_STT_URL = "ag_stt_url"
        const val PREF_STT_MODEL = "ag_stt_model"
        const val PREF_CLONE_URL = "ag_voice_clone_url"
        const val PREF_CLONE_VOICE = "ag_voice_clone_voice"
        const val PREF_ONNX_MODEL_PATH = "ag_voice_onnx_path"
        const val PREF_ONNX_SPEAKER_ID = "ag_voice_onnx_speaker_id"
        const val PREF_ONNX_RADIO_FX = "ag_voice_onnx_radio_fx"
        val AUDIO_EXTENSIONS = setOf("wav", "mp3", "m4a", "aac", "ogg", "oga", "opus", "flac", "3gp", "amr", "webm", "mp4")

        @Volatile private var instance: VoiceEngine? = null
        fun shared(context: Context): VoiceEngine =
            instance ?: synchronized(this) { instance ?: VoiceEngine(context.applicationContext).also { instance = it } }

        fun isAudioFile(name: String): Boolean = name.substringAfterLast('.', "").lowercase() in AUDIO_EXTENSIONS
    }

    private val main = Handler(Looper.getMainLooper())
    private val prefs get() = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
    val workspaceDir: File get() = File(context.filesDir, "workspace").apply { mkdirs() }
    val onnx: OnnxVoiceEngine = OnnxVoiceEngine(context)
    private val voiceDir: File get() = File(workspaceDir, ".agents/voice").apply { mkdirs() }
    private val samplesDir: File get() = File(voiceDir, "samples").apply { mkdirs() }
    private val referenceFile: File get() = File(voiceDir, "reference.wav")
    private val profileFile: File get() = File(voiceDir, "profile.json")

    @Volatile private var tts: TextToSpeech? = null
    @Volatile private var ttsReady = false
    private val ttsWaiters = mutableListOf<(Boolean) -> Unit>()
    private var player: MediaPlayer? = null
    @Volatile var speaking: Boolean = false
        private set
    var onSpeakingChanged: ((Boolean) -> Unit)? = null

    // ---------- settings ----------

    var autoSpeak: Boolean
        get() = prefs.getBoolean(PREF_AUTO_SPEAK, false)
        set(v) { prefs.edit().putBoolean(PREF_AUTO_SPEAK, v).apply() }

    var onnxModelPath: String
        get() = (prefs.getString(PREF_ONNX_MODEL_PATH, "") ?: "").trim()
        set(v) {
            val clean = v.trim()
            prefs.edit().putString(PREF_ONNX_MODEL_PATH, clean).apply()
            if (clean.isBlank()) onnx.release()
        }

    var onnxSpeakerId: Int
        get() = prefs.getInt(PREF_ONNX_SPEAKER_ID, 0).coerceAtLeast(0)
        set(v) { prefs.edit().putInt(PREF_ONNX_SPEAKER_ID, v.coerceAtLeast(0)).apply() }

    var onnxRadioFx: Boolean
        get() = prefs.getBoolean(PREF_ONNX_RADIO_FX, false)
        set(v) { prefs.edit().putBoolean(PREF_ONNX_RADIO_FX, v).apply() }

    fun activeOnnxModelFile(): File? {
        val p = onnxModelPath
        if (p.isBlank()) return null
        val f = File(p)
        return if (f.exists() && f.isFile) f else null
    }

    fun onnxStatusSummary(): String {
        val f = activeOnnxModelFile()
            ?: return "Offline .onnx voice: none selected (using Android TTS). Import a Piper .onnx + .onnx.json for true offline character vocals."
        val (cfg, hasJson) = PiperVoiceConfig.loadForModel(f)
        val jsonNote = if (hasJson) "config OK" else "no .onnx.json (using default IPA map)"
        val spkNote = if (cfg.numSpeakers > 1) ", speaker #$onnxSpeakerId/${cfg.numSpeakers}" else ""
        val fxNote = if (onnxRadioFx) ", 1997 Radio FX ON" else ""
        val phNote = if (onnx.hasEspeakBinary()) "espeak-ng" else "built-in G2P"
        return "Offline .onnx voice: ${f.name} (${cfg.sampleRate} Hz, $jsonNote, $phNote$spkNote$fxNote)"
    }

    fun loadProfile(): VoiceProfile = try {
        if (profileFile.exists()) VoiceProfile.fromJson(JSONObject(profileFile.readText())) else VoiceProfile()
    } catch (_: Exception) { VoiceProfile() }

    fun saveProfile(p: VoiceProfile) {
        profileFile.parentFile?.mkdirs()
        profileFile.writeText(p.toJson().toString(2))
        prefs.edit().putFloat(PREF_PITCH, p.ttsPitch).putFloat(PREF_RATE, p.ttsRate)
            .putString(PREF_VOICE_NAME, p.voiceName).apply()
    }

    /** Manual overrides from settings; persisted into the profile so both stay in sync. */
    fun setTuning(pitch: Float? = null, rate: Float? = null, voiceName: String? = null) {
        val p = loadProfile()
        saveProfile(p.copy(
            ttsPitch = (pitch ?: p.ttsPitch).coerceIn(0.5f, 2.0f),
            ttsRate = (rate ?: p.ttsRate).coerceIn(0.5f, 2.2f),
            voiceName = voiceName ?: p.voiceName
        ))
        applyTuning()
    }

    private fun cloneUrl(): String = (prefs.getString(PREF_CLONE_URL, "") ?: "").trim()
        .ifBlank { (System.getenv("AG_VOICE_CLONE_URL") ?: "").trim() }

    // ---------- on-device TTS ----------

    private fun withTts(cb: (Boolean) -> Unit) {
        main.post {
            val existing = tts
            if (existing != null && ttsReady) { cb(true); return@post }
            synchronized(ttsWaiters) { ttsWaiters.add(cb) }
            if (existing != null) return@post
            tts = TextToSpeech(context) { status ->
                ttsReady = status == TextToSpeech.SUCCESS
                if (ttsReady) {
                    applyTuning()
                    tts?.setOnUtteranceProgressListener(progressListener)
                }
                val pending = synchronized(ttsWaiters) { ttsWaiters.toList().also { ttsWaiters.clear() } }
                pending.forEach { runCatching { it(ttsReady) } }
                if (!ttsReady) tts = null
            }
        }
    }

    private fun awaitTts(timeoutSec: Long = 6): Boolean {
        if (Looper.myLooper() == Looper.getMainLooper()) return ttsReady
        val latch = CountDownLatch(1)
        var ok = false
        withTts { ok = it; latch.countDown() }
        latch.await(timeoutSec, TimeUnit.SECONDS)
        return ok
    }

    private fun applyTuning() {
        val engine = tts ?: return
        val p = loadProfile()
        runCatching { engine.language = Locale.getDefault() }
        runCatching { engine.setPitch(p.ttsPitch) }
        runCatching { engine.setSpeechRate(p.ttsRate) }
        if (p.voiceName.isNotBlank()) {
            runCatching { engine.voices?.firstOrNull { it.name == p.voiceName }?.let { engine.voice = it } }
        }
    }

    private val utteranceDone = mutableMapOf<String, (Boolean) -> Unit>()

    private val progressListener = object : UtteranceProgressListener() {
        override fun onStart(utteranceId: String?) { markSpeaking(true) }
        override fun onDone(utteranceId: String?) { finish(utteranceId, true) }
        @Deprecated("Deprecated in Java")
        override fun onError(utteranceId: String?) { finish(utteranceId, false) }
        override fun onError(utteranceId: String?, errorCode: Int) { finish(utteranceId, false) }
        private fun finish(id: String?, ok: Boolean) {
            val cb = synchronized(utteranceDone) { id?.let { utteranceDone.remove(it) } }
            cb?.invoke(ok)
            if (id?.startsWith("live_") == true && id.endsWith("_last")) markSpeaking(false)
        }
    }

    private fun markSpeaking(v: Boolean) {
        if (speaking == v) return
        speaking = v
        main.post { runCatching { onSpeakingChanged?.invoke(v) } }
    }

    data class VoiceInfo(val name: String, val locale: String, val offline: Boolean, val quality: Int)

    fun listVoices(): List<VoiceInfo> {
        if (!awaitTts()) return emptyList()
        return runCatching {
            tts?.voices.orEmpty()
                .map { VoiceInfo(it.name, it.locale.toLanguageTag(), !it.isNetworkConnectionRequired, it.quality) }
                .sortedWith(compareBy<VoiceInfo>({ !it.locale.startsWith(Locale.getDefault().language) }, { it.name }))
        }.getOrDefault(emptyList())
    }

    // ---------- speaking ----------

    /** Speaks text aloud right now (interrupting anything already playing). Safe from any thread. */
    fun speak(raw: String, onDone: ((Boolean) -> Unit)? = null): Boolean {
        val text = VoiceAcoustics.speakableText(raw)
        if (text.isBlank()) { onDone?.invoke(false); return false }
        stop()
        val onnxFile = activeOnnxModelFile()
        if (onnxFile != null) {
            Thread {
                val tmp = File(context.cacheDir, "voice_onnx_${UUID.randomUUID().toString().take(6)}.wav")
                val rate = loadProfile().ttsRate.coerceIn(0.5f, 2.2f)
                val (ok, _) = onnx.synthesizeToWav(
                    rawText = raw,
                    modelFile = onnxFile,
                    outFile = tmp,
                    speedMultiplier = rate,
                    speakerId = onnxSpeakerId,
                    radioFx = onnxRadioFx
                )
                if (ok && tmp.exists() && tmp.length() > 44L) {
                    playFile(tmp, onDone)
                } else {
                    runCatching { tmp.delete() }
                    if (cloneUrl().isNotBlank() && referenceFile.exists()) {
                        val tmp2 = File(context.cacheDir, "voice_live_${UUID.randomUUID().toString().take(6)}.wav")
                        if (cloneSynthesize(text, tmp2)) playFile(tmp2, onDone) else speakOnDevice(text, onDone)
                    } else {
                        speakOnDevice(text, onDone)
                    }
                }
            }.apply { isDaemon = true }.start()
            return true
        }
        if (cloneUrl().isNotBlank() && referenceFile.exists()) {
            Thread {
                val tmp = File(context.cacheDir, "voice_live_${UUID.randomUUID().toString().take(6)}.wav")
                val ok = cloneSynthesize(text, tmp)
                if (ok) playFile(tmp, onDone) else speakOnDevice(text, onDone)
            }.apply { isDaemon = true }.start()
            return true
        }
        speakOnDevice(text, onDone)
        return true
    }

    private fun speakOnDevice(text: String, onDone: ((Boolean) -> Unit)?) {
        withTts { ready ->
            val engine = tts
            if (!ready || engine == null) { onDone?.invoke(false); return@withTts }
            applyTuning()
            val chunks = VoiceAcoustics.chunkForSpeech(text)
            val batch = UUID.randomUUID().toString().take(6)
            chunks.forEachIndexed { i, chunk ->
                val last = i == chunks.lastIndex
                val id = "live_${batch}_$i" + if (last) "_last" else ""
                if (last && onDone != null) synchronized(utteranceDone) { utteranceDone[id] = onDone }
                engine.speak(chunk, if (i == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD, Bundle(), id)
            }
        }
    }

    private fun playFile(file: File, onDone: ((Boolean) -> Unit)?) {
        main.post {
            runCatching { player?.release() }
            val mp = MediaPlayer()
            player = mp
            try {
                mp.setAudioAttributes(AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                mp.setDataSource(file.absolutePath)
                mp.setOnCompletionListener { markSpeaking(false); it.release(); if (player === it) player = null; file.delete(); onDone?.invoke(true) }
                mp.setOnErrorListener { p, _, _ -> markSpeaking(false); p.release(); if (player === p) player = null; onDone?.invoke(false); true }
                mp.prepare()
                markSpeaking(true)
                mp.start()
            } catch (_: Exception) {
                markSpeaking(false)
                runCatching { mp.release() }
                player = null
                onDone?.invoke(false)
            }
        }
    }

    fun stop() {
        main.post {
            runCatching { tts?.stop() }
            runCatching { player?.stop(); player?.release() }
            player = null
            markSpeaking(false)
        }
    }

    /**
     * Renders speech into a WAV file (used by generate_audio and the HTTP route).
     * Blocking; call from a worker thread.
     */
    fun synthesizeToFile(raw: String, outFile: File): Boolean {
        val text = VoiceAcoustics.speakableText(raw).ifBlank { raw.trim() }
        if (text.isBlank()) return false
        outFile.parentFile?.mkdirs()
        val onnxFile = activeOnnxModelFile()
        if (onnxFile != null) {
            val rate = loadProfile().ttsRate.coerceIn(0.5f, 2.2f)
            val (ok, _) = onnx.synthesizeToWav(
                rawText = raw,
                modelFile = onnxFile,
                outFile = outFile,
                speedMultiplier = rate,
                speakerId = onnxSpeakerId,
                radioFx = onnxRadioFx
            )
            if (ok && outFile.exists() && outFile.length() > 44L) return true
        }
        if (cloneUrl().isNotBlank() && referenceFile.exists() && cloneSynthesize(text, outFile)) return true
        if (!awaitTts()) return false
        val id = "file_${UUID.randomUUID().toString().take(8)}"
        val latch = CountDownLatch(1)
        var ok = false
        synchronized(utteranceDone) { utteranceDone[id] = { r -> ok = r; latch.countDown() } }
        main.post {
            try {
                applyTuning()
                val res = tts?.synthesizeToFile(text.take(3800), Bundle(), outFile, id) ?: TextToSpeech.ERROR
                if (res != TextToSpeech.SUCCESS) latch.countDown()
            } catch (_: Exception) { latch.countDown() }
        }
        latch.await(45, TimeUnit.SECONDS)
        synchronized(utteranceDone) { utteranceDone.remove(id) }
        return ok && outFile.exists() && outFile.length() > 44L
    }

    /**
     * Sends text + the trained reference clip to an external cloning server.
     * Contract (OpenAI `/audio/speech` superset): JSON {model, input, voice, response_format:"wav",
     * speaker_wav:<base64 wav>}. Servers that keep their own speaker registry can ignore speaker_wav and use `voice`.
     */
    private fun cloneSynthesize(text: String, outFile: File): Boolean {
        val base = cloneUrl().trimEnd('/')
        if (base.isBlank()) return false
        val target = if (base.endsWith("/audio/speech") || base.endsWith("/tts") || base.endsWith("/synthesize")) base else "$base/audio/speech"
        return try {
            val profile = loadProfile()
            val payload = JSONObject()
                .put("model", "voice-clone")
                .put("input", text.take(4000))
                .put("text", text.take(4000))
                .put("voice", (prefs.getString(PREF_CLONE_VOICE, "") ?: "").ifBlank { profile.name })
                .put("response_format", "wav")
                .put("language", Locale.getDefault().language)
            if (referenceFile.exists()) payload.put("speaker_wav", Base64.encodeToString(referenceFile.readBytes(), Base64.NO_WRAP))
            val key = NodeForegroundService.liveRuntime?.server?.localGguf?.ablApiKey?.trim().orEmpty()
            val conn = (URL(target).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"; doOutput = true
                connectTimeout = 10_000; readTimeout = 120_000
                setRequestProperty("Content-Type", "application/json")
                if (key.isNotBlank() && !target.contains("abliteration.ai")) setRequestProperty("Authorization", "Bearer $key")
            }
            conn.outputStream.use { it.write(payload.toString().toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) { conn.disconnect(); return false }
            val ctype = conn.contentType.orEmpty()
            val bytes = conn.inputStream.use { it.readBytes() }
            conn.disconnect()
            val audio = if (ctype.contains("json")) {
                val j = JSONObject(String(bytes, Charsets.UTF_8))
                val b64 = j.optString("audio", j.optString("b64_json", j.optString("wav", "")))
                if (b64.isBlank()) return false
                Base64.decode(b64.substringAfter(","), Base64.DEFAULT)
            } else bytes
            if (audio.size < 64) return false
            outFile.parentFile?.mkdirs()
            outFile.writeBytes(audio)
            true
        } catch (_: Exception) { false }
    }

    // ---------- audio decoding ----------

    data class DecodedAudio(val pcm: ShortArray, val sampleRate: Int)

    /** Decodes any platform-supported audio container to mono 16-bit PCM (capped at [maxSec]). */
    fun decodeToMono(file: File, maxSec: Int = 180): DecodedAudio? {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(file.absolutePath)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
            } ?: return null
            extractor.selectTrack(track)
            val fmt = extractor.getTrackFormat(track)
            val mime = fmt.getString(MediaFormat.KEY_MIME) ?: return null
            var rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val dec = MediaCodec.createDecoderByType(mime)
            codec = dec
            dec.configure(fmt, null, null, 0)
            dec.start()
            val info = MediaCodec.BufferInfo()
            val collected = java.io.ByteArrayOutputStream()
            val byteCap = maxSec.toLong() * rate * channels * 2
            var inputDone = false
            var outputDone = false
            var idle = 0
            while (!outputDone && idle < 400) {
                if (!inputDone) {
                    val inIdx = dec.dequeueInputBuffer(10_000)
                    if (inIdx >= 0) {
                        val buf = dec.getInputBuffer(inIdx)!!
                        val n = extractor.readSampleData(buf, 0)
                        if (n < 0) {
                            dec.queueInputBuffer(inIdx, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            dec.queueInputBuffer(inIdx, 0, n, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIdx = dec.dequeueOutputBuffer(info, 10_000)
                when {
                    outIdx >= 0 -> {
                        idle = 0
                        if (info.size > 0) {
                            val ob = dec.getOutputBuffer(outIdx)!!
                            ob.position(info.offset); ob.limit(info.offset + info.size)
                            val chunk = ByteArray(info.size)
                            ob.get(chunk)
                            collected.write(chunk)
                        }
                        dec.releaseOutputBuffer(outIdx, false)
                        if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                        if (collected.size() >= byteCap) outputDone = true
                    }
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val of = dec.outputFormat
                        rate = of.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        channels = of.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                    }
                    else -> idle++
                }
            }
            val bytes = collected.toByteArray()
            val shorts = ShortArray(bytes.size / 2)
            java.nio.ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(shorts)
            return DecodedAudio(VoiceAcoustics.downmix(shorts, channels), rate)
        } catch (_: Exception) {
            return null
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    private fun resample(pcm: ShortArray, from: Int, to: Int): ShortArray {
        if (from == to || pcm.isEmpty()) return pcm
        val outLen = (pcm.size.toLong() * to / from).toInt()
        val ratio = from.toDouble() / to
        return ShortArray(outLen) { i ->
            val pos = i * ratio
            val a = pos.toInt().coerceAtMost(pcm.size - 1)
            val b = (a + 1).coerceAtMost(pcm.size - 1)
            val frac = pos - a
            (pcm[a] * (1 - frac) + pcm[b] * frac).toInt().toShort()
        }
    }

    // ---------- voice training ----------

    /**
     * Learns from reference recordings: stores them, measures pitch / intonation / tempo, re-tunes the
     * on-device voice and rebuilds the reference clip handed to a cloning endpoint.
     */
    fun trainVoice(sources: List<File>, profileName: String? = null, reset: Boolean = false): Pair<Boolean, String> {
        val existing = if (reset) VoiceProfile() else loadProfile()
        if (reset) samplesDir.listFiles()?.forEach { it.delete() }
        val traits = existing.clips.associateBy { it.name }.toMutableMap()
        val notes = mutableListOf<String>()
        for (src in sources) {
            if (!src.exists() || !src.isFile) { notes.add("${src.name}: not found"); continue }
            if (!isAudioFile(src.name)) { notes.add("${src.name}: not an audio file"); continue }
            val stored = File(samplesDir, src.name)
            if (src.canonicalPath != stored.canonicalPath) src.copyTo(stored, overwrite = true)
            val audio = decodeToMono(stored)
            if (audio == null || audio.pcm.size < audio.sampleRate / 2) { notes.add("${src.name}: could not decode (or under 0.5s)"); continue }
            val t = VoiceAcoustics.analyzeClip(stored.name, audio.pcm, audio.sampleRate)
            traits[t.name] = t
            notes.add(if (t.voicedSec < 0.3) "${t.name}: almost no clear voiced speech detected"
                      else "${t.name}: ${"%.1f".format(t.durationSec)}s, ~${"%.0f".format(t.medianF0)} Hz, ${"%.1f".format(t.syllablesPerSec)} syl/s")
        }
        if (traits.isEmpty()) return false to "No usable voice clips. " + notes.joinToString("; ")
        val profile = VoiceProfile.aggregate(
            name = profileName?.trim()?.takeIf { it.isNotBlank() } ?: existing.name,
            clips = traits.values.toList(),
            referenceHz = existing.referenceHz,
            voiceName = existing.voiceName
        )
        saveProfile(profile)
        rebuildReference(profile)
        main.post { applyTuning() }
        val cloneNote = if (cloneUrl().isNotBlank()) " Reference clip refreshed for the cloning endpoint, so spoken output will use the learned timbre."
            else " Without a voice-clone endpoint configured, on-device speech only approximates this voice through pitch/tempo; set one in Settings → Voice for true timbre matching."
        return true to profile.describe() + " Clips: " + notes.joinToString("; ") + "." + cloneNote
    }

    /** Concatenates the clearest stretches of the stored samples into a ~15s 22.05 kHz reference WAV. */
    private fun rebuildReference(profile: VoiceProfile) {
        val target = 22050
        val budget = target * 15
        val ordered = profile.clips.sortedByDescending { it.voicedSec }
        val out = ArrayList<Short>(budget)
        for (c in ordered) {
            if (out.size >= budget) break
            val f = File(samplesDir, c.name)
            val a = decodeToMono(f, maxSec = 30) ?: continue
            val pcm = resample(a.pcm, a.sampleRate, target)
            val frame = target / 50
            var i = 0
            while (i + frame <= pcm.size && out.size < budget) {
                if (VoiceAcoustics.rms(pcm, i, frame) > 0.01) for (k in i until i + frame) out.add(pcm[k])
                i += frame
            }
        }
        if (out.size > target) referenceFile.writeBytes(VoiceAcoustics.wavBytes(out.toShortArray(), target))
    }

    fun clearVoiceTraining() {
        samplesDir.listFiles()?.forEach { it.delete() }
        referenceFile.delete()
        val p = loadProfile()
        saveProfile(VoiceProfile(name = p.name, voiceName = p.voiceName))
        main.post { applyTuning() }
    }

    fun sampleFiles(): List<File> = samplesDir.listFiles()?.filter { it.isFile }?.sortedBy { it.name } ?: emptyList()

    // ---------- listening: files ----------

    private fun sttEndpoint(): Pair<String, String>? {
        val custom = (prefs.getString(PREF_STT_URL, "") ?: "").trim().ifBlank { (System.getenv("AG_STT_URL") ?: "").trim() }
        val gguf = NodeForegroundService.liveRuntime?.server?.localGguf
        val key = gguf?.ablApiKey?.trim().orEmpty()
        if (custom.isNotBlank()) {
            val u = custom.trimEnd('/')
            return (if (u.endsWith("/transcriptions") || u.endsWith("/asr") || u.endsWith("/inference")) u else "$u/audio/transcriptions") to key
        }
        val base = gguf?.ablBaseUrl?.trim()?.trimEnd('/').orEmpty()
        if (base.isNotBlank() && key.isNotBlank() && !base.contains("abliteration.ai", ignoreCase = true)) return "$base/audio/transcriptions" to key
        return null
    }

    private fun remoteTranscribe(file: File): String? {
        val (endpoint, key) = sttEndpoint() ?: return null
        val boundary = "----agvoice" + UUID.randomUUID().toString().replace("-", "")
        return try {
            val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"; doOutput = true
                connectTimeout = 10_000; readTimeout = 180_000
                setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
                if (key.isNotBlank()) setRequestProperty("Authorization", "Bearer $key")
            }
            val model = (prefs.getString(PREF_STT_MODEL, "") ?: "").ifBlank { "whisper-1" }
            conn.outputStream.use { os ->
                fun field(name: String, value: String) {
                    os.write("--$boundary\r\nContent-Disposition: form-data; name=\"$name\"\r\n\r\n$value\r\n".toByteArray())
                }
                field("model", model)
                field("response_format", "json")
                os.write("--$boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"${file.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".toByteArray())
                file.inputStream().use { it.copyTo(os) }
                os.write("\r\n--$boundary--\r\n".toByteArray())
            }
            if (conn.responseCode !in 200..299) { conn.disconnect(); return null }
            val body = conn.inputStream.bufferedReader().readText()
            conn.disconnect()
            val trimmed = body.trim()
            if (trimmed.startsWith("{")) JSONObject(trimmed).optString("text").trim().ifBlank { null } else trimmed.ifBlank { null }
        } catch (_: Exception) { null }
    }

    /** Android 13+: feed decoded PCM to the on-device recogniser through a pipe. */
    private fun onDeviceTranscribe(file: File): String? {
        if (Build.VERSION.SDK_INT < 33) return null
        if (!SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) return null
        val audio = decodeToMono(file, maxSec = 120) ?: return null
        val pcm16k = resample(audio.pcm, audio.sampleRate, 16000)
        val pipe = ParcelFileDescriptor.createPipe()
        val result = AtomicReference<String?>(null)
        val latch = CountDownLatch(1)
        var recognizer: SpeechRecognizer? = null
        main.post {
            try {
                val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
                recognizer = r
                r.setRecognitionListener(object : SimpleListener() {
                    override fun onResults(results: Bundle?) {
                        result.set(results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull())
                        latch.countDown()
                    }
                    override fun onError(error: Int) { latch.countDown() }
                })
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
                    putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, pipe[0])
                    putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
                    putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, android.media.AudioFormat.ENCODING_PCM_16BIT)
                    putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, 16000)
                    putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, false)
                }
                r.startListening(intent)
            } catch (_: Exception) { latch.countDown() }
        }
        Thread {
            try {
                ParcelFileDescriptor.AutoCloseOutputStream(pipe[1]).use { os ->
                    val bb = java.nio.ByteBuffer.allocate(pcm16k.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                    bb.asShortBuffer().put(pcm16k)
                    os.write(bb.array())
                }
            } catch (_: Exception) {}
        }.apply { isDaemon = true }.start()
        latch.await(45, TimeUnit.SECONDS)
        main.post { runCatching { recognizer?.destroy() }; runCatching { pipe[0].close() } }
        return result.get()?.trim()?.ifBlank { null }
    }

    /** Speech-to-text for a stored audio file. Returns (ok, transcript or reason). Blocking. */
    fun transcribeFile(file: File): Pair<Boolean, String> {
        if (!file.exists()) return false to "Audio file not found: ${file.name}"
        if (!isAudioFile(file.name)) return false to "Not a recognised audio file: ${file.name}"
        remoteTranscribe(file)?.let { return true to it }
        onDeviceTranscribe(file)?.let { return true to it }
        return false to "Transcription unavailable: no speech-to-text endpoint is configured (Settings → Voice → STT URL, any Whisper/OpenAI-compatible server) and this phone's on-device recogniser could not process the file."
    }

    fun sttAvailable(): Boolean = sttEndpoint() != null ||
        (Build.VERSION.SDK_INT >= 33 && runCatching { SpeechRecognizer.isOnDeviceRecognitionAvailable(context) }.getOrDefault(false))

    // ---------- listening: live microphone ----------

    private open class SimpleListener : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onError(error: Int) {}
        override fun onResults(results: Bundle?) {}
        override fun onPartialResults(partialResults: Bundle?) {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
    }

    private var dictation: SpeechRecognizer? = null

    fun dictationAvailable(): Boolean = SpeechRecognizer.isRecognitionAvailable(context)

    /**
     * Starts live dictation from the microphone (caller must hold RECORD_AUDIO). Must be called on the main thread.
     * [onPartial] streams interim text, [onFinal] delivers the final transcript (null on failure).
     */
    fun startDictation(onPartial: (String) -> Unit, onFinal: (String?) -> Unit, onLevel: ((Float) -> Unit)? = null) {
        stopDictation()
        stop()
        val r = try { SpeechRecognizer.createSpeechRecognizer(context) } catch (_: Exception) { null }
        if (r == null) { onFinal(null); return }
        dictation = r
        var delivered = false
        fun deliver(text: String?) { if (!delivered) { delivered = true; onFinal(text) } }
        r.setRecognitionListener(object : SimpleListener() {
            override fun onRmsChanged(rmsdB: Float) { onLevel?.invoke(rmsdB) }
            override fun onPartialResults(partialResults: Bundle?) {
                partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                    ?.takeIf { it.isNotBlank() }?.let(onPartial)
            }
            override fun onResults(results: Bundle?) {
                deliver(results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.trim())
                releaseDictation()
            }
            override fun onError(error: Int) { deliver(null); releaseDictation() }
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2500L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2000L)
        }
        try { r.startListening(intent) } catch (_: Exception) { deliver(null); releaseDictation() }
    }

    /** Ends listening; the recogniser still delivers whatever it heard via onFinal. */
    fun finishDictation() { runCatching { dictation?.stopListening() } }

    fun stopDictation() { runCatching { dictation?.cancel() }; releaseDictation() }

    private fun releaseDictation() {
        val d = dictation ?: return
        dictation = null
        main.post { runCatching { d.destroy() } }
    }
}

package com.laikaxvi.atmosphere

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.Environment
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.text.Normalizer
import java.util.Locale
import java.util.zip.ZipInputStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tanh

/**
 * Piper VITS `.onnx.json` configuration model (pure Kotlin so JVM unit tests can exercise it).
 */
data class PiperVoiceConfig(
    val sampleRate: Int = 22050,
    val espeakVoice: String = "en-us",
    val phonemeType: String = "espeak",
    val noiseScale: Float = 0.667f,
    val lengthScale: Float = 1.0f,
    val noiseW: Float = 0.8f,
    val numSpeakers: Int = 1,
    val speakerIdMap: Map<String, Int> = emptyMap(),
    val phonemeIdMap: Map<String, List<Long>> = DEFAULT_PIPER_PHONEME_ID_MAP
) {
    companion object {
        /**
         * Standard Piper espeak-ng IPA phoneme-to-ID map used by virtually all English Piper VITS
         * checkpoints when a companion `.onnx.json` isn't supplied.
         */
        val DEFAULT_PIPER_PHONEME_ID_MAP: Map<String, List<Long>> = mapOf(
            "_" to listOf(0L), "^" to listOf(1L), "$" to listOf(2L), " " to listOf(3L),
            "!" to listOf(4L), "'" to listOf(5L), "(" to listOf(6L), ")" to listOf(7L),
            "," to listOf(8L), "-" to listOf(9L), "." to listOf(10L), ":" to listOf(11L),
            ";" to listOf(12L), "?" to listOf(13L),
            "a" to listOf(14L), "b" to listOf(15L), "c" to listOf(16L), "d" to listOf(17L),
            "e" to listOf(18L), "f" to listOf(19L), "h" to listOf(20L), "i" to listOf(21L),
            "j" to listOf(22L), "k" to listOf(23L), "l" to listOf(24L), "m" to listOf(25L),
            "n" to listOf(26L), "o" to listOf(27L), "p" to listOf(28L), "q" to listOf(29L),
            "r" to listOf(30L), "s" to listOf(31L), "t" to listOf(32L), "u" to listOf(33L),
            "v" to listOf(34L), "w" to listOf(35L), "x" to listOf(36L), "y" to listOf(37L),
            "z" to listOf(38L),
            "æ" to listOf(39L), "ç" to listOf(40L), "ð" to listOf(41L), "ø" to listOf(42L),
            "ħ" to listOf(43L), "ŋ" to listOf(44L), "œ" to listOf(45L),
            "ɐ" to listOf(50L), "ɑ" to listOf(51L), "ɒ" to listOf(52L), "ɓ" to listOf(53L),
            "ɔ" to listOf(54L), "ɕ" to listOf(55L), "ɖ" to listOf(56L), "ɗ" to listOf(57L),
            "ɘ" to listOf(58L), "ə" to listOf(59L), "ɚ" to listOf(60L), "ɛ" to listOf(61L),
            "ɜ" to listOf(62L), "ɝ" to listOf(63L), "ɞ" to listOf(64L), "ɟ" to listOf(65L),
            "ɠ" to listOf(66L), "ɡ" to listOf(67L), "ɢ" to listOf(68L), "ɣ" to listOf(69L),
            "ɤ" to listOf(70L), "ɥ" to listOf(71L), "ɦ" to listOf(72L), "ɧ" to listOf(73L),
            "ɨ" to listOf(74L), "ɪ" to listOf(75L), "ɫ" to listOf(76L), "ɬ" to listOf(77L),
            "ɭ" to listOf(78L), "ɮ" to listOf(79L), "ɯ" to listOf(80L), "ɰ" to listOf(81L),
            "ɱ" to listOf(82L), "ɲ" to listOf(83L), "ɳ" to listOf(84L), "ɴ" to listOf(85L),
            "ɵ" to listOf(86L), "ɶ" to listOf(87L), "ɸ" to listOf(88L), "ɹ" to listOf(89L),
            "ɺ" to listOf(90L), "ɻ" to listOf(91L), "ɽ" to listOf(92L), "ɾ" to listOf(93L),
            "ʀ" to listOf(94L), "ʁ" to listOf(95L), "ʂ" to listOf(96L), "ʃ" to listOf(97L),
            "ʄ" to listOf(98L), "ʈ" to listOf(99L), "ʉ" to listOf(100L), "ʊ" to listOf(101L),
            "ʋ" to listOf(102L), "ʌ" to listOf(103L), "ʍ" to listOf(104L), "ʎ" to listOf(105L),
            "ʏ" to listOf(106L), "ʐ" to listOf(107L), "ʑ" to listOf(108L), "ʒ" to listOf(109L),
            "ʔ" to listOf(110L), "ʕ" to listOf(111L), "ˈ" to listOf(120L), "ˌ" to listOf(121L),
            "ː" to listOf(122L), "ˑ" to listOf(123L), "̩" to listOf(128L), "̪" to listOf(129L),
            "̃" to listOf(130L), "ʲ" to listOf(131L), "g" to listOf(67L)
        )

        fun fromJson(raw: String): PiperVoiceConfig {
            val j = JSONObject(raw)
            val audio = j.optJSONObject("audio")
            val espeak = j.optJSONObject("espeak")
            val inf = j.optJSONObject("inference")
            val mapObj = j.optJSONObject("phoneme_id_map")
            val idMap = linkedMapOf<String, List<Long>>()
            if (mapObj != null) {
                val keys = mapObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    val arr = mapObj.optJSONArray(k) ?: continue
                    val ids = ArrayList<Long>(arr.length())
                    for (i in 0 until arr.length()) ids.add(arr.optLong(i))
                    if (ids.isNotEmpty()) idMap[k] = ids
                }
            }
            val spkObj = j.optJSONObject("speaker_id_map")
            val spkMap = linkedMapOf<String, Int>()
            if (spkObj != null) {
                val keys = spkObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    spkMap[k] = spkObj.optInt(k, 0)
                }
            }
            return PiperVoiceConfig(
                sampleRate = audio?.optInt("sample_rate", 22050)?.coerceIn(8000, 48000) ?: 22050,
                espeakVoice = espeak?.optString("voice", "en-us")?.ifBlank { "en-us" } ?: "en-us",
                phonemeType = j.optString("phoneme_type", "espeak").ifBlank { "espeak" },
                noiseScale = inf?.optDouble("noise_scale", 0.667)?.toFloat() ?: 0.667f,
                lengthScale = inf?.optDouble("length_scale", 1.0)?.toFloat() ?: 1.0f,
                noiseW = inf?.optDouble("noise_w", 0.8)?.toFloat() ?: 0.8f,
                numSpeakers = j.optInt("num_speakers", 1).coerceAtLeast(1),
                speakerIdMap = spkMap,
                phonemeIdMap = if (idMap.isNotEmpty()) idMap else DEFAULT_PIPER_PHONEME_ID_MAP
            )
        }

        fun findConfigFile(onnxFile: File): File? {
            val direct = File(onnxFile.parentFile, "${onnxFile.name}.json")
            if (direct.isFile) return direct
            val stem = onnxFile.nameWithoutExtension
            val alt = File(onnxFile.parentFile, "$stem.json")
            if (alt.isFile) return alt
            val cfg = File(onnxFile.parentFile, "config.json")
            if (cfg.isFile) return cfg
            return null
        }

        fun loadForModel(onnxFile: File): Pair<PiperVoiceConfig, Boolean> {
            val cfgFile = findConfigFile(onnxFile)
            if (cfgFile != null) {
                return try {
                    fromJson(cfgFile.readText(Charsets.UTF_8)) to true
                } catch (_: Exception) {
                    PiperVoiceConfig() to false
                }
            }
            return PiperVoiceConfig() to false
        }
    }
}

/**
 * Pure-Kotlin Piper text normalization, phoneme encoding, fallback English G2P, and optional
 * vintage 1997 radio/salesman DSP filter. Runs directly in JVM unit tests.
 */
object PiperCodec {
    private val KNOWN_ACRONYMS = setOf(
        "AI", "API", "USB", "CPU", "GPU", "NPU", "URL", "URI", "TTS", "STT",
        "HTTP", "HTTPS", "JSON", "HTML", "CSS", "SQL", "RAM", "ROM", "PDF",
        "WAV", "MP3", "MP4", "ONNX", "OK", "ID", "TV", "PC", "UK", "US", "USA",
        "FAQ", "DIY", "VIP", "CEO", "DM", "PM", "AM", "OS", "UI", "UX", "APK", "CLI"
    )

    private val ALL_CAPS_WORD_RE = Regex("\\b[A-Z]{2,}\\b")
    private val BRACKET_ASIDE_RE = Regex("\\[([^\\]]+)\\]")
    private val SENTENCE_SPLIT_RE = Regex("(?<=[.!?])\\s+|\\n+")

    /**
     * Prepares text for `espeak-ng` phonemization so stylized ALL-CAPS words (like Spamton's
     * `[BIG SHOT]`, `KROMER`, `HYPERLINK BLOCKED`) are pronounced naturally as words rather than
     * spelled out letter-by-letter, while preserving genuine acronyms like `AI`, `USB`, `TTS`.
     */
    fun normalizeForPhonemizer(raw: String): String {
        var s = VoiceAcoustics.speakableText(raw)
        if (s.isBlank()) return ""
        // Turn [BRACKETED ASIDES] into subtle paused clauses instead of speaking "left bracket".
        s = BRACKET_ASIDE_RE.replace(s) { m ->
            val inner = m.groupValues[1].trim()
            if (inner.isEmpty()) "" else ", $inner, "
        }
        s = ALL_CAPS_WORD_RE.replace(s) { m ->
            val word = m.value
            if (word in KNOWN_ACRONYMS) word else word.lowercase(Locale.US)
        }
        return s.replace(Regex("\\s+"), " ").trim()
    }

    /** Splits normalized text into concise sentences/clauses for fast, responsive ONNX passes. */
    fun splitSentences(text: String): List<String> {
        val clean = text.trim()
        if (clean.isEmpty()) return emptyList()
        val rawParts = clean.split(SENTENCE_SPLIT_RE).map { it.trim() }.filter { it.isNotEmpty() }
        val out = mutableListOf<String>()
        for (p in rawParts) {
            if (p.length <= 240) {
                out.add(p)
            } else {
                out.addAll(VoiceAcoustics.chunkForSpeech(p, 220))
            }
        }
        return out
    }

    /**
     * Encodes an IPA phoneme string (or raw text when `config.phonemeType == "text"`) into a
     * Piper VITS `input` tensor ID sequence: `[BOS, PAD, p1, PAD, p2, PAD, ..., EOS]`.
     */
    fun encodePhonemesToIds(ipaOrText: String, config: PiperVoiceConfig): LongArray {
        val map = config.phonemeIdMap
        val bos = map["^"] ?: listOf(1L)
        val eos = map["$"] ?: listOf(2L)
        val pad = map["_"] ?: listOf(0L)

        // Strip espeak tie characters (\u200d ZWJ, \u0361 tie bar) and NFD-normalize per Piper spec.
        val stripped = ipaOrText
            .replace("\u200d", "")
            .replace("\u0361", "")
            .replace("\r", " ")
            .replace("\n", " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        val normalized = Normalizer.normalize(stripped, Normalizer.Form.NFD)

        val ids = ArrayList<Long>(normalized.length * 2 + 4)
        ids.addAll(bos)
        ids.addAll(pad)

        var i = 0
        while (i < normalized.length) {
            val cp = normalized.codePointAt(i)
            val ch = String(Character.toChars(cp))
            i += Character.charCount(cp)
            val mapped = map[ch]
                ?: if (ch == "g") map["ɡ"] else null
                ?: if (ch == "r") map["ɹ"] else null
            if (mapped != null) {
                ids.addAll(mapped)
                ids.addAll(pad)
            }
        }
        ids.addAll(eos)
        return ids.toLongArray()
    }

    /**
     * Lightweight pure-Kotlin English grapheme-to-IPA fallback used only if the bundled native
     * `espeak-ng` binary or `espeak-ng-data` is unavailable.
     */
    fun fallbackEnglishToIpa(text: String): String {
        val sb = StringBuilder()
        val words = text.lowercase(Locale.US).split(Regex("\\s+"))
        for ((idx, raw) in words.withIndex()) {
            if (idx > 0) sb.append(' ')
            var w = raw
            var tail = ""
            while (w.isNotEmpty() && w.last() in ".,!?;:") {
                tail = w.last() + tail
                w = w.dropLast(1)
            }
            var head = ""
            while (w.isNotEmpty() && w.first() in "\"'(") {
                head += w.first()
                w = w.drop(1)
            }
            sb.append(head)
            sb.append(wordToApproxIpa(w))
            sb.append(tail)
        }
        return sb.toString().trim()
    }

    private fun wordToApproxIpa(w: String): String {
        if (w.isEmpty()) return ""
        val common = mapOf(
            "the" to "ðə", "a" to "ə", "an" to "æn", "and" to "ænd", "to" to "tuː",
            "of" to "ʌv", "in" to "ɪn", "is" to "ɪz", "it" to "ɪt", "you" to "juː",
            "your" to "jʊɹ", "are" to "ɑːɹ", "was" to "wʌz", "be" to "biː", "have" to "hæv",
            "this" to "ðɪs", "that" to "ðæt", "with" to "wɪð", "for" to "fɔːɹ", "not" to "nɑːt",
            "on" to "ɑːn", "but" to "bʌt", "what" to "wʌt", "all" to "ɔːl", "we" to "wiː",
            "can" to "kæn", "now" to "naʊ", "big" to "bɪɡ", "shot" to "ʃɑːt",
            "hello" to "həloʊ", "hey" to "heɪ", "deal" to "diːl", "kromer" to "kɹoʊmɚ",
            "spamton" to "spæmtən", "voice" to "vɔɪs", "testing" to "tɛstɪŋ",
            "chance" to "tʃæns", "hyperlink" to "haɪpɚlɪŋk", "blocked" to "blɑːkt"
        )
        common[w]?.let { return it }
        val out = StringBuilder()
        var i = 0
        while (i < w.length) {
            val rest = w.substring(i)
            when {
                rest.startsWith("tion") -> { out.append("ʃən"); i += 4 }
                rest.startsWith("ch") -> { out.append("tʃ"); i += 2 }
                rest.startsWith("sh") -> { out.append("ʃ"); i += 2 }
                rest.startsWith("th") -> { out.append("θ"); i += 2 }
                rest.startsWith("ph") -> { out.append("f"); i += 2 }
                rest.startsWith("ng") -> { out.append("ŋ"); i += 2 }
                rest.startsWith("ee") || rest.startsWith("ea") -> { out.append("iː"); i += 2 }
                rest.startsWith("oo") -> { out.append("uː"); i += 2 }
                rest.startsWith("ou") || rest.startsWith("ow") -> { out.append("aʊ"); i += 2 }
                rest.startsWith("ai") || rest.startsWith("ay") -> { out.append("eɪ"); i += 2 }
                rest.startsWith("oi") || rest.startsWith("oy") -> { out.append("ɔɪ"); i += 2 }
                rest.startsWith("er") || rest.startsWith("ir") || rest.startsWith("ur") -> { out.append("ɚ"); i += 2 }
                rest.startsWith("ck") -> { out.append("k"); i += 2 }
                rest.startsWith("qu") -> { out.append("kw"); i += 2 }
                else -> {
                    when (val c = w[i]) {
                        'a' -> out.append('æ')
                        'c' -> out.append(if (i + 1 < w.length && w[i + 1] in "eiy") 's' else 'k')
                        'e' -> if (i < w.lastIndex || w.length <= 2) out.append('ɛ')
                        'g' -> out.append('ɡ')
                        'i' -> out.append('ɪ')
                        'j' -> out.append("dʒ")
                        'o' -> out.append('ɑ')
                        'q' -> out.append('k')
                        'r' -> out.append('ɹ')
                        'u' -> out.append('ʌ')
                        'x' -> out.append("ks")
                        'y' -> out.append(if (i == 0) 'j' else 'i')
                        in 'a'..'z' -> out.append(c)
                        '\'' -> {}
                    }
                    i++
                }
            }
        }
        return out.toString()
    }

    /**
     * Converts normalized float32 samples (`-1..1`) to 16-bit PCM with optional vintage 1997
     * infomercial/radio speaker FX (bandpass 320 Hz–3.6 kHz + gentle analog saturation).
     */
    fun floatToPcm16(samples: FloatArray, sampleRate: Int, radioFx: Boolean = false): ShortArray {
        if (samples.isEmpty()) return ShortArray(0)
        val work = samples.copyOf()
        if (radioFx && sampleRate >= 8000) {
            applyRadioFxInPlace(work, sampleRate)
        }
        var peak = 0f
        for (v in work) {
            val a = abs(v)
            if (a > peak) peak = a
        }
        val gain = if (peak > 0.96f) 0.94f / peak else 1.0f
        return ShortArray(work.size) { idx ->
            val scaled = (work[idx] * gain).coerceIn(-1.0f, 1.0f)
            (scaled * 32767.0f).toInt().coerceIn(-32768, 32767).toShort()
        }
    }

    private fun applyRadioFxInPlace(buf: FloatArray, sr: Int) {
        // 1st-order high-pass (~320 Hz) + 1st-order low-pass (~3.6 kHz) + gentle saturation
        val hpRc = 1.0 / (2.0 * PI * 320.0)
        val dt = 1.0 / sr.toDouble()
        val hpAlpha = (hpRc / (hpRc + dt)).toFloat()
        val lpRc = 1.0 / (2.0 * PI * 3600.0)
        val lpAlpha = (dt / (lpRc + dt)).toFloat()
        // Subtle 1.8 kHz presence boost via simple biquad peaking filter
        val f0 = 1800.0
        val w0 = 2.0 * PI * f0 / sr
        val alpha = sin(w0) / (2.0 * 1.2)
        val aGain = 1.35 // ~+2.6 dB presence
        val b0 = (1.0 + alpha * aGain) / (1.0 + alpha / aGain)
        val b1 = (-2.0 * cos(w0)) / (1.0 + alpha / aGain)
        val b2 = (1.0 - alpha * aGain) / (1.0 + alpha / aGain)
        val a1 = (-2.0 * cos(w0)) / (1.0 + alpha / aGain)
        val a2 = (1.0 - alpha / aGain) / (1.0 + alpha / aGain)

        var hpPrevOut = 0f
        var hpPrevIn = 0f
        var lpPrev = 0f
        var x1 = 0.0; var x2 = 0.0; var y1 = 0.0; var y2 = 0.0
        for (i in buf.indices) {
            val x = buf[i]
            val hp = hpAlpha * (hpPrevOut + x - hpPrevIn)
            hpPrevIn = x
            hpPrevOut = hp
            val lp = lpPrev + lpAlpha * (hp - lpPrev)
            lpPrev = lp
            val y = b0 * lp + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2 = x1; x1 = lp.toDouble(); y2 = y1; y1 = y
            // Mild vintage speaker overdrive
            buf[i] = (tanh(y * 1.45) / tanh(1.45)).toFloat()
        }
    }
}

/**
 * Local offline Piper `.onnx` neural TTS runtime on Android ARM64 powered by Microsoft ONNX
 * Runtime + bundled native `libespeak_ng.so` + `espeak-ng-data.zip`.
 */
class OnnxVoiceEngine(private val context: Context) {

    data class DiscoveredModel(
        val onnxFile: File,
        val configFile: File?,
        val config: PiperVoiceConfig,
        val sizeBytes: Long
    ) {
        val displayName: String get() = onnxFile.nameWithoutExtension
    }

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var loadedPath: String = ""
    private var loadedMtime: Long = 0L
    private var loadedConfig: PiperVoiceConfig = PiperVoiceConfig()

    private val espeakBin: File get() = File(context.applicationInfo.nativeLibraryDir, "libespeak_ng.so")
    private val espeakDataDir: File get() = File(context.filesDir, "espeak-ng-data")
    private val espeakMarker: File get() = File(espeakDataDir, ".extracted_v1")

    fun hasEspeakBinary(): Boolean = espeakBin.exists() && espeakBin.canExecute()

    fun voiceModelsDir(): File = File(File(context.filesDir, "workspace"), "models/voice").apply { mkdirs() }

    /** Scans workspace and shared Downloads/Models folders for `.onnx` Piper voice checkpoints. */
    fun discoverModels(): List<DiscoveredModel> {
        val roots = linkedSetOf<File>()
        val ws = File(context.filesDir, "workspace")
        roots.add(File(ws, "models/voice"))
        roots.add(File(ws, "models"))
        roots.add(File(ws, "uploads"))
        roots.add(File(ws, ".agents/voice"))
        roots.add(ws)
        runCatching {
            @Suppress("DEPRECATION")
            val ext = Environment.getExternalStorageDirectory()
            if (ext != null && ext.exists()) {
                roots.add(File(ext, "Download"))
                roots.add(File(ext, "Download/Atmosphere"))
                roots.add(File(ext, "Models"))
                roots.add(File(ext, "Models/voice"))
            }
        }
        val seen = linkedMapOf<String, File>()
        for (dir in roots) {
            if (!dir.exists() || !dir.isDirectory) continue
            val depth = if (dir == ws) 1 else 2
            dir.walkTopDown().maxDepth(depth)
                .filter { it.isFile && it.name.endsWith(".onnx", ignoreCase = true) && it.length() > 100_000L }
                .forEach { f ->
                    val key = runCatching { f.canonicalPath }.getOrDefault(f.absolutePath)
                    seen.putIfAbsent(key, f)
                }
        }
        return seen.values
            .sortedByDescending { it.lastModified() }
            .map { f ->
                val cfgFile = PiperVoiceConfig.findConfigFile(f)
                val (cfg, _) = PiperVoiceConfig.loadForModel(f)
                DiscoveredModel(f, cfgFile, cfg, f.length())
            }
    }

    /** Extracts bundled `assets/espeak-ng-data.zip` once to `filesDir/espeak-ng-data`. */
    private fun ensureEspeakData(): File? {
        if (espeakMarker.exists() && File(espeakDataDir, "phontab").exists()) return espeakDataDir
        return try {
            espeakDataDir.mkdirs()
            context.assets.open("espeak-ng-data.zip").use { raw ->
                ZipInputStream(raw).use { zis ->
                    val buf = ByteArray(32 * 1024)
                    val parentRoot = context.filesDir.canonicalFile
                    while (true) {
                        val entry = zis.nextEntry ?: break
                        val name = entry.name.trimStart('/')
                        if (name.isEmpty()) continue
                        val out = File(parentRoot, name).canonicalFile
                        if (!out.path.startsWith(parentRoot.path + File.separator)) continue
                        if (entry.isDirectory) {
                            out.mkdirs()
                        } else {
                            out.parentFile?.mkdirs()
                            FileOutputStream(out).use { fos ->
                                while (true) {
                                    val n = zis.read(buf)
                                    if (n <= 0) break
                                    fos.write(buf, 0, n)
                                }
                            }
                        }
                        zis.closeEntry()
                    }
                }
            }
            if (File(espeakDataDir, "phontab").exists()) {
                espeakMarker.writeText("1")
                espeakDataDir
            } else {
                null
            }
        } catch (e: Exception) {
            NodeLog.add("[onnx-voice] espeak-ng-data extract skipped: ${e.message}")
            null
        }
    }

    /** Calls bundled native `libespeak_ng.so` to convert text into IPA phonemes for Piper. */
    private fun phonemize(sentence: String, config: PiperVoiceConfig): String {
        if (config.phonemeType.equals("text", ignoreCase = true)) {
            return sentence
        }
        val bin = espeakBin
        val dataDir = if (bin.exists()) ensureEspeakData() else null
        if (bin.exists() && dataDir != null) {
            try {
                val pb = ProcessBuilder(
                    bin.absolutePath,
                    "--path=${dataDir.parentFile?.absolutePath ?: dataDir.absolutePath}",
                    "-q",
                    "--ipa",
                    "-v",
                    config.espeakVoice,
                    "--stdin"
                )
                pb.redirectErrorStream(false)
                val proc = pb.start()
                proc.outputStream.use { os ->
                    os.write(sentence.toByteArray(Charsets.UTF_8))
                    os.write('\n'.code)
                    os.flush()
                }
                val ipa = proc.inputStream.bufferedReader(Charsets.UTF_8).readText().trim()
                val exit = proc.waitFor()
                if (exit == 0 && ipa.isNotBlank()) {
                    return ipa
                }
            } catch (e: Exception) {
                NodeLog.add("[onnx-voice] espeak-ng fallback: ${e.message}")
            }
        }
        return PiperCodec.fallbackEnglishToIpa(sentence)
    }

    private fun getOrLoadSession(modelFile: File): Pair<OrtSession, PiperVoiceConfig> {
        val canon = modelFile.canonicalPath
        val mtime = modelFile.lastModified()
        val existing = session
        if (existing != null && loadedPath == canon && loadedMtime == mtime) {
            return existing to loadedConfig
        }
        runCatching { existing?.close() }
        session = null
        val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
        val opts = OrtSession.SessionOptions().apply {
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val (cfg, hasCfg) = PiperVoiceConfig.loadForModel(modelFile)
        val created = ortEnv.createSession(modelFile.absolutePath, opts)
        session = created
        loadedPath = canon
        loadedMtime = mtime
        loadedConfig = cfg
        NodeLog.add("[onnx-voice] Loaded ${modelFile.name} (${cfg.sampleRate} Hz, voice=${cfg.espeakVoice}, config=${if (hasCfg) "json" else "default"})")
        return created to cfg
    }

    /**
     * Synthesizes [rawText] locally using [modelFile] into a mono 16-bit PCM WAV file at [outFile].
     * Returns `(ok, message)`.
     */
    fun synthesizeToWav(
        rawText: String,
        modelFile: File,
        outFile: File,
        speedMultiplier: Float = 1.0f,
        speakerId: Int = 0,
        radioFx: Boolean = false
    ): Pair<Boolean, String> {
        if (!modelFile.exists() || !modelFile.isFile) {
            return false to "ONNX voice model not found: ${modelFile.path}"
        }
        val cleanText = PiperCodec.normalizeForPhonemizer(rawText)
        if (cleanText.isBlank()) return false to "Nothing to speak."

        synchronized(lock) {
            return try {
                val (sess, cfg) = getOrLoadSession(modelFile)
                val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
                val sentences = PiperCodec.splitSentences(cleanText)
                if (sentences.isEmpty()) return false to "Nothing to speak."

                val effectiveLengthScale = (cfg.lengthScale / speedMultiplier.coerceIn(0.5f, 2.2f)).coerceIn(0.4f, 2.5f)
                val scalesArr = floatArrayOf(cfg.noiseScale, effectiveLengthScale, cfg.noiseW)
                val needsSid = cfg.numSpeakers > 1 || sess.inputNames.contains("sid")
                val safeSid = speakerId.coerceIn(0, (cfg.numSpeakers - 1).coerceAtLeast(0)).toLong()
                val pauseSamples = (cfg.sampleRate * 0.16).toInt()
                val allPcm = ArrayList<Short>(cfg.sampleRate * 4)

                for ((sIdx, sentence) in sentences.withIndex()) {
                    val ipa = phonemize(sentence, cfg)
                    val ids = PiperCodec.encodePhonemesToIds(ipa, cfg)
                    if (ids.size <= 2) continue

                    val tInput = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(ids), longArrayOf(1L, ids.size.toLong()))
                    val tLen = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(ids.size.toLong())), longArrayOf(1L))
                    val tScales = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(scalesArr), longArrayOf(3L))
                    val tSid = if (needsSid) {
                        OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(safeSid)), longArrayOf(1L))
                    } else null

                    val inputs = linkedMapOf<String, OnnxTensor>(
                        "input" to tInput,
                        "input_lengths" to tLen,
                        "scales" to tScales
                    )
                    if (tSid != null) inputs["sid"] = tSid

                    try {
                        sess.run(inputs).use { res ->
                            val outTensor = res[0] as OnnxTensor
                            val fb = outTensor.floatBuffer
                            val floatSamples = FloatArray(fb.remaining())
                            fb.get(floatSamples)
                            val pcm = PiperCodec.floatToPcm16(floatSamples, cfg.sampleRate, radioFx = radioFx)
                            for (sample in pcm) allPcm.add(sample)
                            if (sIdx < sentences.lastIndex && pcm.isNotEmpty()) {
                                repeat(pauseSamples) { allPcm.add(0) }
                            }
                        }
                    } finally {
                        runCatching { tInput.close() }
                        runCatching { tLen.close() }
                        runCatching { tScales.close() }
                        runCatching { tSid?.close() }
                    }
                }

                if (allPcm.isEmpty()) {
                    return false to "ONNX voice produced empty audio."
                }
                val finalPcm = ShortArray(allPcm.size) { allPcm[it] }
                writeWav(outFile, finalPcm, cfg.sampleRate)
                true to "Synthesized ${"%.1f".format(finalPcm.size.toDouble() / cfg.sampleRate)}s via ${modelFile.name}"
            } catch (e: Throwable) {
                NodeLog.add("[onnx-voice] Synthesis error: ${e.message}")
                false to "ONNX synthesis failed: ${e.message ?: e.javaClass.simpleName}"
            }
        }
    }

    fun release() {
        synchronized(lock) {
            runCatching { session?.close() }
            session = null
            loadedPath = ""
            loadedMtime = 0L
        }
    }

    private fun writeWav(outFile: File, pcm: ShortArray, sampleRate: Int) {
        outFile.parentFile?.mkdirs()
        val dataBytes = pcm.size * 2
        val totalLen = 36 + dataBytes
        BufferedOutputStream(FileOutputStream(outFile)).use { out ->
            fun le32(v: Int) {
                out.write(v and 0xff); out.write((v shr 8) and 0xff)
                out.write((v shr 16) and 0xff); out.write((v shr 24) and 0xff)
            }
            fun le16(v: Int) {
                out.write(v and 0xff); out.write((v shr 8) and 0xff)
            }
            out.write("RIFF".toByteArray(Charsets.US_ASCII))
            le32(totalLen)
            out.write("WAVEfmt ".toByteArray(Charsets.US_ASCII))
            le32(16); le16(1); le16(1)
            le32(sampleRate); le32(sampleRate * 2)
            le16(2); le16(16)
            out.write("data".toByteArray(Charsets.US_ASCII))
            le32(dataBytes)
            for (s in pcm) le16(s.toInt())
        }
    }
}

package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Pure-Kotlin acoustic analysis used for "voice training".
 *
 * Reference clips are decoded to mono 16-bit PCM elsewhere (Android side); this file only does math,
 * so it runs in plain JVM unit tests. The measured traits are folded into a [VoiceProfile] which the
 * on-device speech engine uses to steer pitch / tempo / voice choice, and which an external cloning
 * endpoint can use alongside the stored reference clips.
 */
data class ClipTraits(
    val name: String,
    val durationSec: Double,
    val voicedSec: Double,
    val medianF0: Double,
    val f0SpreadSemitones: Double,
    val syllablesPerSec: Double,
    val loudnessDb: Double
) {
    fun toJson(): JSONObject = JSONObject()
        .put("name", name)
        .put("duration_sec", round2(durationSec))
        .put("voiced_sec", round2(voicedSec))
        .put("median_f0_hz", round2(medianF0))
        .put("f0_spread_semitones", round2(f0SpreadSemitones))
        .put("syllables_per_sec", round2(syllablesPerSec))
        .put("loudness_db", round2(loudnessDb))

    companion object {
        fun fromJson(j: JSONObject) = ClipTraits(
            name = j.optString("name"),
            durationSec = j.optDouble("duration_sec", 0.0),
            voicedSec = j.optDouble("voiced_sec", 0.0),
            medianF0 = j.optDouble("median_f0_hz", 0.0),
            f0SpreadSemitones = j.optDouble("f0_spread_semitones", 0.0),
            syllablesPerSec = j.optDouble("syllables_per_sec", 0.0),
            loudnessDb = j.optDouble("loudness_db", -60.0)
        )
    }
}

data class VoiceProfile(
    val name: String = "default",
    val clips: List<ClipTraits> = emptyList(),
    val medianF0: Double = 0.0,
    val f0SpreadSemitones: Double = 0.0,
    val syllablesPerSec: Double = 0.0,
    val ttsPitch: Float = 1.0f,
    val ttsRate: Float = 1.0f,
    val voiceName: String = "",
    val referenceHz: Double = VoiceProfile.DEFAULT_REFERENCE_HZ,
    val updatedAt: Long = 0L
) {
    val trained: Boolean get() = clips.any { it.voicedSec > 0.3 }

    fun toJson(): JSONObject {
        val arr = JSONArray()
        clips.forEach { arr.put(it.toJson()) }
        return JSONObject()
            .put("name", name)
            .put("median_f0_hz", round2(medianF0))
            .put("f0_spread_semitones", round2(f0SpreadSemitones))
            .put("syllables_per_sec", round2(syllablesPerSec))
            .put("tts_pitch", round2(ttsPitch.toDouble()))
            .put("tts_rate", round2(ttsRate.toDouble()))
            .put("voice_name", voiceName)
            .put("reference_hz", referenceHz)
            .put("updated_at", updatedAt)
            .put("clips", arr)
    }

    fun describe(): String {
        if (!trained) return "Voice profile '$name': untrained (pitch ${"%.2f".format(ttsPitch)}, rate ${"%.2f".format(ttsRate)})."
        val register = when {
            medianF0 < 120 -> "low"
            medianF0 < 175 -> "mid-low"
            medianF0 < 230 -> "mid-high"
            else -> "high"
        }
        val liveliness = when {
            f0SpreadSemitones < 2.0 -> "flat / monotone"
            f0SpreadSemitones < 4.5 -> "moderately expressive"
            else -> "very animated"
        }
        return "Voice profile '$name' from ${clips.size} clip(s): median pitch ${"%.0f".format(medianF0)} Hz ($register register), " +
            "intonation $liveliness (${"%.1f".format(f0SpreadSemitones)} st spread), ~${"%.1f".format(syllablesPerSec)} syllables/s. " +
            "On-device mapping: pitch ${"%.2f".format(ttsPitch)}, rate ${"%.2f".format(ttsRate)}" +
            (if (voiceName.isNotBlank()) ", voice $voiceName." else ".")
    }

    companion object {
        /** Typical fundamental of a stock TTS voice at pitch=1.0 (rough midpoint across engines). */
        const val DEFAULT_REFERENCE_HZ = 165.0
        /** Typical conversational syllable rate of a stock TTS voice at rate=1.0. */
        const val DEFAULT_SYLLABLE_RATE = 4.4

        fun fromJson(j: JSONObject): VoiceProfile {
            val clips = mutableListOf<ClipTraits>()
            val arr = j.optJSONArray("clips") ?: JSONArray()
            for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { clips.add(ClipTraits.fromJson(it)) }
            return VoiceProfile(
                name = j.optString("name", "default"),
                clips = clips,
                medianF0 = j.optDouble("median_f0_hz", 0.0),
                f0SpreadSemitones = j.optDouble("f0_spread_semitones", 0.0),
                syllablesPerSec = j.optDouble("syllables_per_sec", 0.0),
                ttsPitch = j.optDouble("tts_pitch", 1.0).toFloat(),
                ttsRate = j.optDouble("tts_rate", 1.0).toFloat(),
                voiceName = j.optString("voice_name", ""),
                referenceHz = j.optDouble("reference_hz", DEFAULT_REFERENCE_HZ),
                updatedAt = j.optLong("updated_at", 0L)
            )
        }

        /**
         * Folds per-clip traits into one profile. Clips are weighted by how much voiced audio they
         * contain so a long clean sample counts more than a short noisy one.
         */
        fun aggregate(name: String, clips: List<ClipTraits>, referenceHz: Double = DEFAULT_REFERENCE_HZ,
                      voiceName: String = "", now: Long = System.currentTimeMillis()): VoiceProfile {
            val useful = clips.filter { it.voicedSec > 0.3 && it.medianF0 > 0.0 }
            if (useful.isEmpty()) return VoiceProfile(name = name, clips = clips, voiceName = voiceName, referenceHz = referenceHz, updatedAt = now)
            val totalW = useful.sumOf { it.voicedSec }
            // Average pitch in the log domain (perceptually even), then convert back.
            val logF0 = useful.sumOf { ln(it.medianF0) * it.voicedSec } / totalW
            val f0 = kotlin.math.exp(logF0)
            val spread = useful.sumOf { it.f0SpreadSemitones * it.voicedSec } / totalW
            val rateClips = useful.filter { it.syllablesPerSec > 0.0 }
            val syl = if (rateClips.isEmpty()) 0.0 else rateClips.sumOf { it.syllablesPerSec * it.voicedSec } / rateClips.sumOf { it.voicedSec }
            return VoiceProfile(
                name = name,
                clips = clips,
                medianF0 = f0,
                f0SpreadSemitones = spread,
                syllablesPerSec = syl,
                ttsPitch = mapPitch(f0, referenceHz),
                ttsRate = mapRate(syl),
                voiceName = voiceName,
                referenceHz = referenceHz,
                updatedAt = now
            )
        }

        fun mapPitch(f0: Double, referenceHz: Double = DEFAULT_REFERENCE_HZ): Float {
            if (f0 <= 0.0 || referenceHz <= 0.0) return 1.0f
            return (f0 / referenceHz).coerceIn(0.5, 2.0).toFloat()
        }

        fun mapRate(syllablesPerSec: Double): Float {
            if (syllablesPerSec <= 0.0) return 1.0f
            return (syllablesPerSec / DEFAULT_SYLLABLE_RATE).coerceIn(0.5, 2.2).toFloat()
        }
    }
}

private fun round2(v: Double): Double = if (v.isNaN() || v.isInfinite()) 0.0 else Math.round(v * 100.0) / 100.0

/**
 * Signal measurements over mono PCM. All functions are allocation-light and pure.
 */
object VoiceAcoustics {
    const val MIN_F0 = 60.0
    const val MAX_F0 = 500.0

    /** Root-mean-square of a window, normalised to 0..1. */
    fun rms(pcm: ShortArray, start: Int, len: Int): Double {
        val end = (start + len).coerceAtMost(pcm.size)
        if (end <= start) return 0.0
        var acc = 0.0
        for (i in start until end) { val v = pcm[i] / 32768.0; acc += v * v }
        return sqrt(acc / (end - start))
    }

    /**
     * Estimates the fundamental frequency of one frame with normalised autocorrelation.
     * Returns 0.0 when the frame is not clearly periodic (silence, noise, fricatives).
     */
    fun frameF0(pcm: ShortArray, start: Int, len: Int, sampleRate: Int, clarity: Double = 0.5): Double {
        val end = (start + len).coerceAtMost(pcm.size)
        val n = end - start
        val minLag = (sampleRate / MAX_F0).toInt().coerceAtLeast(2)
        val maxLag = (sampleRate / MIN_F0).toInt()
        if (n < maxLag * 2) return 0.0
        var mean = 0.0
        for (i in start until end) mean += pcm[i]
        mean /= n
        val x = DoubleArray(n) { pcm[start + it] - mean }
        val corr = DoubleArray(maxLag + 2)
        for (lag in minLag..maxLag + 1) {
            var num = 0.0; var e1 = 0.0; var e2 = 0.0
            val m = n - lag
            for (i in 0 until m) { val a = x[i]; val b = x[i + lag]; num += a * b; e1 += a * a; e2 += b * b }
            val den = sqrt(e1 * e2)
            corr[lag] = if (den > 1e-9) num / den else 0.0
        }
        val globalMax = (minLag..maxLag).maxOf { corr[it] }
        if (globalMax < clarity) return 0.0
        // Prefer the first strong peak to avoid octave-down errors.
        var best = -1
        for (lag in minLag + 1..maxLag) {
            if (corr[lag] >= 0.9 * globalMax && corr[lag] >= corr[lag - 1] && corr[lag] >= corr[lag + 1]) { best = lag; break }
        }
        if (best < 0) return 0.0
        // Parabolic interpolation for sub-sample lag precision.
        val y0 = corr[best - 1]; val y1 = corr[best]; val y2 = corr[best + 1]
        val denom = y0 - 2 * y1 + y2
        val shift = if (abs(denom) > 1e-12) (0.5 * (y0 - y2) / denom).coerceIn(-0.5, 0.5) else 0.0
        return sampleRate / (best + shift)
    }

    /** Counts syllable-like energy bursts per second of voiced audio. */
    fun syllableRate(envelope: DoubleArray, hopSec: Double, voicedSec: Double): Double {
        if (envelope.size < 5 || voicedSec <= 0.2) return 0.0
        // 3-tap smoothing.
        val sm = DoubleArray(envelope.size) { i ->
            val a = envelope[(i - 1).coerceAtLeast(0)]; val b = envelope[i]; val c = envelope[(i + 1).coerceAtMost(envelope.size - 1)]
            (a + 2 * b + c) / 4.0
        }
        val peak = sm.maxOrNull() ?: 0.0
        if (peak <= 0.0) return 0.0
        val floor = peak * 0.18
        val minGap = (0.11 / hopSec).toInt().coerceAtLeast(1)
        var count = 0
        var lastIdx = -minGap
        var valley = Double.MAX_VALUE
        for (i in 1 until sm.size - 1) {
            valley = minOf(valley, sm[i])
            val isPeak = sm[i] > floor && sm[i] >= sm[i - 1] && sm[i] > sm[i + 1]
            // Require a dip between bursts so one long vowel isn't counted twice.
            if (isPeak && i - lastIdx >= minGap && (count == 0 || sm[i] - valley > peak * 0.08)) {
                count++; lastIdx = i; valley = Double.MAX_VALUE
            }
        }
        return count / voicedSec
    }

    /** Full analysis of one clip. */
    fun analyzeClip(name: String, pcm: ShortArray, sampleRate: Int): ClipTraits {
        val duration = if (sampleRate > 0) pcm.size.toDouble() / sampleRate else 0.0
        if (pcm.isEmpty() || sampleRate < 4000) return ClipTraits(name, duration, 0.0, 0.0, 0.0, 0.0, -90.0)
        val frame = (sampleRate * 0.04).toInt()      // 40 ms analysis window
        val hop = (sampleRate * 0.01).toInt().coerceAtLeast(1) // 10 ms hop
        val frames = ((pcm.size - frame) / hop).coerceAtLeast(0)
        val env = DoubleArray(frames)
        for (f in 0 until frames) env[f] = rms(pcm, f * hop, frame)
        val loudest = env.maxOrNull() ?: 0.0
        val gate = maxOf(loudest * 0.12, 0.004)
        val f0s = ArrayList<Double>()
        var voicedFrames = 0
        var activeFrames = 0
        for (f in 0 until frames) {
            if (env[f] < gate) continue
            activeFrames++
            // Pitch every 2nd active hop is plenty and halves the cost.
            if (f % 2 != 0) continue
            val hz = frameF0(pcm, f * hop, frame, sampleRate)
            if (hz in MIN_F0..MAX_F0) { f0s.add(hz); voicedFrames += 2 }
        }
        val voicedSec = minOf(voicedFrames, activeFrames) * hop.toDouble() / sampleRate
        val activeSec = activeFrames * hop.toDouble() / sampleRate
        val median = median(f0s)
        val spread = if (f0s.size >= 3 && median > 0) {
            val st = f0s.map { 12.0 * ln(it / median) / ln(2.0) }
            val mu = st.average()
            sqrt(st.sumOf { (it - mu).pow(2) } / st.size)
        } else 0.0
        val gatedEnv = DoubleArray(frames) { if (env[it] >= gate) env[it] else 0.0 }
        val syl = syllableRate(gatedEnv, hop.toDouble() / sampleRate, activeSec)
        val loud = if (loudest > 0) 20.0 * log10(loudest) else -90.0
        return ClipTraits(name, duration, voicedSec, median, spread, syl, loud)
    }

    fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val s = values.sorted()
        val mid = s.size / 2
        return if (s.size % 2 == 1) s[mid] else (s[mid - 1] + s[mid]) / 2.0
    }

    /** Converts interleaved PCM to mono by averaging channels. */
    fun downmix(interleaved: ShortArray, channels: Int): ShortArray {
        if (channels <= 1) return interleaved
        val frames = interleaved.size / channels
        return ShortArray(frames) { f ->
            var acc = 0
            for (c in 0 until channels) acc += interleaved[f * channels + c]
            (acc / channels).toShort()
        }
    }

    /** Builds a minimal RIFF/WAVE header + body for 16-bit mono PCM. */
    fun wavBytes(pcm: ShortArray, sampleRate: Int): ByteArray {
        val dataLen = pcm.size * 2
        val out = java.io.ByteArrayOutputStream(44 + dataLen)
        fun i32(v: Int) { out.write(v and 0xFF); out.write((v ushr 8) and 0xFF); out.write((v ushr 16) and 0xFF); out.write((v ushr 24) and 0xFF) }
        fun i16(v: Int) { out.write(v and 0xFF); out.write((v ushr 8) and 0xFF) }
        out.write("RIFF".toByteArray(Charsets.US_ASCII)); i32(36 + dataLen)
        out.write("WAVE".toByteArray(Charsets.US_ASCII))
        out.write("fmt ".toByteArray(Charsets.US_ASCII)); i32(16); i16(1); i16(1); i32(sampleRate); i32(sampleRate * 2); i16(2); i16(16)
        out.write("data".toByteArray(Charsets.US_ASCII)); i32(dataLen)
        for (s in pcm) i16(s.toInt())
        return out.toByteArray()
    }

    /** Strips markdown / tool chatter so the speech engine only voices prose. */
    fun speakableText(raw: String): String {
        var t = raw
        t = t.replace(Regex("```[\\s\\S]*?```"), " ")
        t = t.replace(Regex("!\\[[^\\]]*]\\([^)]*\\)"), " ")
        t = t.replace(Regex("\\[([^\\]]+)]\\((?:https?|file)[^)]*\\)"), "$1")
        t = t.replace(Regex("\\[\\[([^\\]]*)]]"), "$1")
        t = t.replace(Regex("https?://\\S+"), " link ")
        t = t.replace(Regex("`([^`]*)`"), "$1")
        t = t.replace(Regex("(?m)^\\s{0,3}#{1,6}\\s*"), "")
        t = t.replace(Regex("(?m)^\\s*[-*+]\\s+"), "")
        t = t.replace(Regex("[*_~]{1,3}"), "")
        t = t.replace(Regex("<[^>]{1,40}>"), " ")
        t = t.replace(Regex("\\s+"), " ")
        return t.trim()
    }

    /** Splits long text on sentence boundaries into chunks the TTS engine accepts. */
    fun chunkForSpeech(text: String, maxLen: Int = 3500): List<String> {
        if (text.length <= maxLen) return listOf(text).filter { it.isNotBlank() }
        val parts = text.split(Regex("(?<=[.!?])\\s+"))
        val out = mutableListOf<String>()
        val sb = StringBuilder()
        for (p in parts) {
            if (sb.length + p.length + 1 > maxLen && sb.isNotEmpty()) { out.add(sb.toString()); sb.setLength(0) }
            if (p.length > maxLen) { p.chunked(maxLen).forEach { out.add(it) }; continue }
            if (sb.isNotEmpty()) sb.append(' ')
            sb.append(p)
        }
        if (sb.isNotEmpty()) out.add(sb.toString())
        return out
    }
}

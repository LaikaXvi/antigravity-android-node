package com.laikaxvi.atmosphere

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

/** Pure-JVM tests for the vision math, voice analysis and senses tool plumbing. */
class SensesTest {

    private fun tone(hz: Double, seconds: Double, rate: Int = 16000, amp: Double = 0.5): ShortArray =
        ShortArray((seconds * rate).toInt()) { i -> (sin(2 * PI * hz * i / rate) * amp * 32767).toInt().toShort() }

    /** Tone bursts separated by silence — a crude stand-in for syllables. */
    private fun syllables(count: Int, hz: Double, burstSec: Double, gapSec: Double, rate: Int = 16000): ShortArray {
        val out = ArrayList<Short>()
        repeat(count) {
            val n = (burstSec * rate).toInt()
            for (i in 0 until n) {
                val env = sin(PI * i / n) // smooth attack/decay
                out.add((sin(2 * PI * hz * i / rate) * env * 0.6 * 32767).toInt().toShort())
            }
            repeat((gapSec * rate).toInt()) { out.add(0) }
        }
        return out.toShortArray()
    }

    @Test
    fun frameF0_detectsSinePitch() {
        for (hz in listOf(110.0, 165.0, 220.0, 330.0)) {
            val pcm = tone(hz, 0.2)
            val est = VoiceAcoustics.frameF0(pcm, 0, 640, 16000)
            assertTrue("expected ~$hz got $est", abs(est - hz) / hz < 0.03)
        }
    }

    @Test
    fun frameF0_rejectsSilenceAndNoise() {
        assertEquals(0.0, VoiceAcoustics.frameF0(ShortArray(2000), 0, 640, 16000), 0.0)
        val rnd = java.util.Random(7)
        val noise = ShortArray(2000) { (rnd.nextGaussian() * 8000).toInt().toShort() }
        assertEquals(0.0, VoiceAcoustics.frameF0(noise, 0, 640, 16000), 0.0)
    }

    @Test
    fun analyzeClip_measuresPitchAndTempo() {
        val pcm = syllables(count = 10, hz = 200.0, burstSec = 0.14, gapSec = 0.08)
        val t = VoiceAcoustics.analyzeClip("burst.wav", pcm, 16000)
        assertTrue("median f0 ${t.medianF0}", abs(t.medianF0 - 200.0) < 8.0)
        assertTrue("voiced ${t.voicedSec}", t.voicedSec > 0.5)
        // 10 bursts over ~1.4s of active audio ≈ 7 syllables/s; accept a broad band.
        assertTrue("syl/s ${t.syllablesPerSec}", t.syllablesPerSec in 4.0..11.0)
        assertTrue(t.f0SpreadSemitones < 1.0)
    }

    @Test
    fun analyzeClip_handlesEmptyAndSilent() {
        val empty = VoiceAcoustics.analyzeClip("e", ShortArray(0), 16000)
        assertEquals(0.0, empty.voicedSec, 0.0)
        val silent = VoiceAcoustics.analyzeClip("s", ShortArray(16000), 16000)
        assertEquals(0.0, silent.medianF0, 0.0)
    }

    @Test
    fun profile_aggregatesAndMapsToTts() {
        val a = ClipTraits("a", 3.0, 2.0, 220.0, 3.0, 5.5, -12.0)
        val b = ClipTraits("b", 3.0, 2.0, 220.0, 5.0, 5.5, -10.0)
        val junk = ClipTraits("junk", 1.0, 0.0, 0.0, 0.0, 0.0, -80.0)
        val p = VoiceProfile.aggregate("spam", listOf(a, b, junk), now = 1L)
        assertTrue(p.trained)
        assertEquals(220.0, p.medianF0, 0.5)
        assertEquals(4.0, p.f0SpreadSemitones, 0.01)
        assertEquals((220.0 / VoiceProfile.DEFAULT_REFERENCE_HZ).toFloat(), p.ttsPitch, 0.01f)
        assertEquals((5.5 / VoiceProfile.DEFAULT_SYLLABLE_RATE).toFloat(), p.ttsRate, 0.01f)
        assertEquals(3, p.clips.size)
        // JSON round trip keeps the learned numbers.
        val back = VoiceProfile.fromJson(JSONObject(p.toJson().toString()))
        assertEquals(p.ttsPitch, back.ttsPitch, 0.01f)
        assertEquals(3, back.clips.size)
        assertTrue(back.describe().contains("220"))
    }

    @Test
    fun profile_mappingIsClamped() {
        assertEquals(2.0f, VoiceProfile.mapPitch(900.0), 0.0f)
        assertEquals(0.5f, VoiceProfile.mapPitch(20.0), 0.0f)
        assertEquals(1.0f, VoiceProfile.mapPitch(0.0), 0.0f)
        assertEquals(1.0f, VoiceProfile.mapRate(0.0), 0.0f)
        assertEquals(2.2f, VoiceProfile.mapRate(40.0), 0.0f)
        assertFalse(VoiceProfile().trained)
    }

    @Test
    fun wavBytes_hasValidHeader() {
        val wav = VoiceAcoustics.wavBytes(ShortArray(100) { it.toShort() }, 22050)
        assertEquals(244, wav.size)
        assertEquals("RIFF", String(wav, 0, 4))
        assertEquals("WAVE", String(wav, 8, 4))
        assertEquals("data", String(wav, 36, 4))
    }

    @Test
    fun downmix_averagesChannels() {
        val mono = VoiceAcoustics.downmix(shortArrayOf(100, 300, -50, 50), 2)
        assertEquals(2, mono.size)
        assertEquals(200.toShort(), mono[0])
        assertEquals(0.toShort(), mono[1])
    }

    @Test
    fun speakableText_stripsMarkupAndCode() {
        val raw = "## Hey!\n**BIG** deal at [this link](https://x.y/z). ![pic](edited/a.png)\n```kotlin\nval x = 1\n```\n- `item` [[NUMBER 1]]"
        val s = VoiceAcoustics.speakableText(raw)
        assertFalse(s.contains("**"))
        assertFalse(s.contains("```"))
        assertFalse(s.contains("val x"))
        assertFalse(s.contains("a.png"))
        assertFalse(s.contains("https"))
        assertTrue(s.contains("BIG deal at this link"))
        assertTrue(s.contains("NUMBER 1"))
    }

    @Test
    fun chunkForSpeech_respectsLimit() {
        val text = (1..200).joinToString(" ") { "Sentence number $it is here." }
        val chunks = VoiceAcoustics.chunkForSpeech(text, 300)
        assertTrue(chunks.size > 1)
        assertTrue(chunks.all { it.length <= 300 })
        assertEquals(text.replace(" ", ""), chunks.joinToString("").replace(" ", ""))
    }

    @Test
    fun colorNames_classifyBasics() {
        assertTrue(ImageProcessor.classifyColorName(230, 20, 20).contains("red", ignoreCase = true))
        assertTrue(ImageProcessor.classifyColorName(250, 250, 250).contains("white", ignoreCase = true))
        assertTrue(ImageProcessor.classifyColorName(5, 5, 5).contains("black", ignoreCase = true))
        assertTrue(ImageProcessor.classifyColorName(20, 40, 220).contains("blue", ignoreCase = true))
    }

    @Test
    fun analyzePixels_reportsDominantColorAndShape() {
        val w = 40; val h = 20
        val red = (0xFF shl 24) or (220 shl 16) or (25 shl 8) or 25
        val px = IntArray(w * h) { red }
        val st = ImageProcessor.analyzePixels(px, w, h, 4000, 2000)
        assertTrue(st.dominantColors.first().name.contains("red", ignoreCase = true))
        assertTrue(st.dominantColors.first().pct >= 90)
        assertTrue(st.orientation.contains("landscape", ignoreCase = true))
        assertEquals(4000, st.width)
    }

    @Test
    fun imageAndAudioDetection() {
        assertTrue(ImageProcessor.isImageFile("uploads/IMG_1.JPG"))
        assertTrue(ImageProcessor.isImageFile("blob", "image/webp"))
        assertFalse(ImageProcessor.isImageFile("notes.txt"))
        assertTrue(VoiceEngine.isAudioFile("voice_1.m4a"))
        assertTrue(VoiceEngine.isAudioFile("clip.WAV"))
        assertFalse(VoiceEngine.isAudioFile("photo.png"))
    }

    @Test
    fun senseToolAliases_canonicalize() {
        assertEquals("inspect_image", SensesToolkit.canonicalAlias("describe_image"))
        assertEquals("inspect_image", SensesToolkit.canonicalAlias("Vision"))
        assertEquals("edit_image", SensesToolkit.canonicalAlias("photo-edit"))
        assertEquals("speak", SensesToolkit.canonicalAlias("say"))
        assertEquals("transcribe_audio", SensesToolkit.canonicalAlias("speech_to_text"))
        assertEquals("train_voice", SensesToolkit.canonicalAlias("clone_voice"))
        assertNull(SensesToolkit.canonicalAlias("make_coffee"))
        assertTrue(SensesToolkit.SENSES_TOOL_NAMES.all { SensesToolkit.canonicalAlias(it) == it })
    }
}

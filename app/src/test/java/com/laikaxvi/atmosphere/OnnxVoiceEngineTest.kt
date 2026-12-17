package com.laikaxvi.atmosphere

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class OnnxVoiceEngineTest {

    @get:Rule
    val tmpDir = TemporaryFolder()

    @Test
    fun piperConfigParsesJsonAndPairsCompanionConfig() {
        val dir = tmpDir.newFolder("voice_models")
        val onnx = File(dir, "spamton-medium.onnx").apply { writeBytes(ByteArray(64)) }
        val json = File(dir, "spamton-medium.onnx.json").apply {
            writeText(
                """
                {
                  "audio": { "sample_rate": 22050 },
                  "espeak": { "voice": "en-us" },
                  "inference": { "noise_scale": 0.72, "length_scale": 0.95, "noise_w": 0.85 },
                  "phoneme_type": "espeak",
                  "num_speakers": 2,
                  "speaker_id_map": { "spamton": 0, "neo": 1 },
                  "phoneme_id_map": { "_": [0], "^": [1], "$": [2], " ": [3], "h": [20], "i": [21] }
                }
                """.trimIndent()
            )
        }
        assertEquals(json, PiperVoiceConfig.findConfigFile(onnx))
        val (cfg, hasJson) = PiperVoiceConfig.loadForModel(onnx)
        assertTrue(hasJson)
        assertEquals(22050, cfg.sampleRate)
        assertEquals("en-us", cfg.espeakVoice)
        assertEquals(0.72f, cfg.noiseScale, 0.001f)
        assertEquals(0.95f, cfg.lengthScale, 0.001f)
        assertEquals(2, cfg.numSpeakers)
        assertEquals(1, cfg.speakerIdMap["neo"])
        assertEquals(listOf(20L), cfg.phonemeIdMap["h"])
    }

    @Test
    fun normalizeForPhonemizerHandlesSpamtonCapsAndKeepsAcronyms() {
        val raw = "HEY EVERY !! IT'S ME!! NOW'S YOUR CHANCE TO BE A [BIG SHOT] WITH AI AND ONNX TTS!"
        val norm = PiperCodec.normalizeForPhonemizer(raw)
        assertFalse("Should not keep [brackets]: $norm", norm.contains('[') || norm.contains(']'))
        assertTrue("Shouting words should be lowercased for natural pronunciation: $norm", norm.contains("big shot"))
        assertTrue("Acronyms should stay uppercase: $norm", norm.contains("AI") && norm.contains("ONNX") && norm.contains("TTS"))
    }

    @Test
    fun encodePhonemesToIdsFollowsPiperBosPadEosContract() {
        val cfg = PiperVoiceConfig()
        val ids = PiperCodec.encodePhonemesToIds("nˈa\u200dʊz bɪɡ ʃˈɑːt", cfg)
        // Starts with BOS (1), PAD (0) and ends with EOS (2)
        assertTrue("Expected > 10 phoneme IDs", ids.size > 10)
        assertEquals(1L, ids[0])
        assertEquals(0L, ids[1])
        assertEquals(2L, ids.last())
        // Every phoneme is followed by PAD (0) before EOS
        for (idx in 1 until ids.lastIndex step 2) {
            assertEquals("Expected PAD at index $idx", 0L, ids[idx])
        }
    }

    @Test
    fun fallbackEnglishG2pProducesEncodablePhonemes() {
        val ipa = PiperCodec.fallbackEnglishToIpa("Testing spamton voice deal!")
        assertTrue(ipa.isNotBlank())
        val ids = PiperCodec.encodePhonemesToIds(ipa, PiperVoiceConfig())
        assertTrue("Expected encodable IDs from fallback G2P, got ${ids.size}", ids.size > 12)
    }

    @Test
    fun floatToPcm16AndRadioFxProduceBoundedNonSilentAudio() {
        val sr = 22050
        val sine = FloatArray(sr / 2) { i -> (0.8 * sin(2.0 * PI * 440.0 * i / sr)).toFloat() }
        val dry = PiperCodec.floatToPcm16(sine, sr, radioFx = false)
        val fx = PiperCodec.floatToPcm16(sine, sr, radioFx = true)
        assertEquals(sine.size, dry.size)
        assertEquals(sine.size, fx.size)
        assertTrue("Dry signal should be audible", dry.maxOf { abs(it.toInt()) } > 10000)
        assertTrue("Radio FX signal should remain audible and bounded", fx.maxOf { abs(it.toInt()) } in 5000..32767)
    }
}

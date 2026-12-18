package com.laikaxvi.atmosphere

import android.content.Intent
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

class ApkUpdateReconnectTest {

    private fun expectedHmacHex(secret: String, message: String): String {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(secret.toByteArray(Charsets.UTF_8), "HmacSHA256"))
        return mac.doFinal(message.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }
    }

    @Test
    fun bootReceiverHandlesBootAndMyPackageReplaced() {
        assertTrue(BootReceiver.shouldAutoStartService(Intent.ACTION_BOOT_COMPLETED))
        assertTrue(BootReceiver.shouldAutoStartService(Intent.ACTION_MY_PACKAGE_REPLACED))
        assertFalse(BootReceiver.shouldAutoStartService(Intent.ACTION_AIRPLANE_MODE_CHANGED))
        assertFalse(BootReceiver.shouldAutoStartService(null))
    }

    @Test
    fun manifestRegistersMyPackageReplacedOnBootReceiver() {
        val candidates = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
            File("C:/Users/Layla Branom/Documents/remote/antigravity-android-node/app/src/main/AndroidManifest.xml")
        )
        val manifestFile = candidates.firstOrNull { it.isFile }
        assertNotNull("Expected AndroidManifest.xml to exist", manifestFile)
        val xml = manifestFile!!.readText(Charsets.UTF_8)
        assertTrue(xml.contains("android.intent.action.BOOT_COMPLETED"))
        assertTrue(xml.contains("android.intent.action.MY_PACKAGE_REPLACED"))
    }

    @Test
    fun signedBeaconPayloadIncludesCompatibleTunnelAndLanSignatures() {
        val token = "test-secret-token-123"
        val ts = 1_765_000_000_000L
        val raw = PairingHelper.buildSignedBeaconPayload(
            endpointUrl = "https://alpha-bravo-charlie-delta.trycloudflare.com",
            token = token,
            lanUrl = "http://192.168.1.44:8766",
            tsMs = ts
        )
        assertNotNull(raw)
        val obj = JSONObject(raw!!)
        val expectedUrl = "https://alpha-bravo-charlie-delta.trycloudflare.com/chat"
        val expectedLan = "http://192.168.1.44:8766/chat"
        assertEquals(expectedUrl, obj.optString("url"))
        assertEquals(ts, obj.optLong("ts"))
        assertEquals(expectedHmacHex(token, "$expectedUrl|$ts"), obj.optString("sig"))
        assertEquals(expectedLan, obj.optString("lanUrl"))
        assertEquals(expectedHmacHex(token, "$expectedLan|$ts"), obj.optString("lanSig"))
    }

    @Test
    fun signedBeaconPayloadOmitsLoopbackLanAndRejectsNonHttpsTunnel() {
        val raw = PairingHelper.buildSignedBeaconPayload(
            endpointUrl = "https://fresh-words-here-now.trycloudflare.com/chat/",
            token = "tok-abc",
            lanUrl = "http://127.0.0.1:8766/chat",
            tsMs = 1_765_000_000_123L
        )
        assertNotNull(raw)
        val obj = JSONObject(raw!!)
        assertEquals("https://fresh-words-here-now.trycloudflare.com/chat", obj.optString("url"))
        assertEquals("", obj.optString("lanUrl"))
        assertEquals("", obj.optString("lanSig"))

        assertNull(
            PairingHelper.buildSignedBeaconPayload(
                endpointUrl = "http://192.168.1.44:8766/chat",
                token = "tok-abc"
            )
        )
    }

    @Test
    fun offlinePairUrlAndCodeCarryTokenAndLanFallbackWithoutNetworkFetch() {
        val ep = "https://steady-robot-world-now.trycloudflare.com/chat"
        val tok = "persistent-token-xyz"
        val lan = "http://192.168.1.77:8766/chat"
        val pairUrl = PairingHelper.buildPairUrl(ep, tok, "Spamton World", lan)
        val pairCode = PairingHelper.buildPairCode(ep, tok, "Spamton World", lan)

        assertTrue(pairUrl.startsWith("https://steady-robot-world-now.trycloudflare.com/pair#"))
        assertTrue(pairCode.startsWith("atmpair://"))
        assertEquals(ep to tok, PairingHelper.parsePairingString(pairUrl))
        assertEquals(ep to tok, PairingHelper.parsePairingString(pairCode))

        val frag = pairUrl.substringAfter("#")
        val decodedJson = JSONObject(String(java.util.Base64.getUrlDecoder().decode(frag), Charsets.UTF_8))
        assertEquals(ep, decodedJson.optString("url"))
        assertEquals(tok, decodedJson.optString("token"))
        assertEquals(lan, decodedJson.optString("lanUrl"))
    }
}

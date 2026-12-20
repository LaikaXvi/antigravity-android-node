package com.laikaxvi.atmosphere

import android.graphics.Bitmap
import android.graphics.Color
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.EncodeHintType
import com.google.zxing.RGBLuminanceSource
import com.google.zxing.common.GlobalHistogramBinarizer
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeReader
import com.google.zxing.qrcode.QRCodeWriter
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.security.SecureRandom

object PairingHelper {

    data class ShortPairResult(
        val code: String,
        val shortUrl: String,
        val provider: String,
        val expiresInSec: Int = 900
    )

    private val shortRandom = SecureRandom()
    private const val CLEAN_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"

    private fun generateCleanCode6(): String = buildString(6) {
        repeat(6) { append(CLEAN_ALPHABET[shortRandom.nextInt(CLEAN_ALPHABET.length)]) }
    }

    fun encodePayload(
        endpointUrl: String,
        token: String,
        name: String = "Android Node",
        lanUrl: String? = null
    ): String {
        val json = JSONObject().apply {
            put("url", endpointUrl)
            put("token", token)
            put("name", name)
            val cleanLan = lanUrl?.trim()?.takeIf {
                it.startsWith("http://") && !it.startsWith("http://127.0.0.1") && !it.startsWith("http://localhost")
            }
            if (cleanLan != null && cleanLan != endpointUrl) {
                put("lanUrl", cleanLan)
            }
        }.toString()
        return java.util.Base64.getUrlEncoder()
            .withoutPadding()
            .encodeToString(json.toByteArray(Charsets.UTF_8))
    }

    fun buildPairCode(
        endpointUrl: String,
        token: String,
        name: String = "Android Node",
        lanUrl: String? = null
    ): String =
        "atmpair://${encodePayload(endpointUrl, token, name, lanUrl)}"

    fun buildPairUrl(
        endpointUrl: String,
        token: String,
        name: String = "Android Node",
        lanUrl: String? = null
    ): String {
        val base = endpointUrl.removeSuffix("/chat").removeSuffix("/")
        return "$base/pair#${encodePayload(endpointUrl, token, name, lanUrl)}"
    }

    fun buildShareText(
        endpointUrl: String,
        token: String,
        label: String = "Atmosphere",
        lanUrl: String? = null
    ): String {
        val code = buildPairCode(endpointUrl, token, label, lanUrl)
        val url = buildPairUrl(endpointUrl, token, label, lanUrl)
        return buildString {
            append(label).append(" — Quick Pair\n")
            append(code).append("\n\n")
            append("Browser / Sidebar link:\n")
            append(url)
        }
    }

    private fun httpRequest(
        urlStr: String,
        method: String = "GET",
        headers: Map<String, String> = emptyMap(),
        body: String? = null,
        contentType: String? = null,
        timeoutMs: Int = 10_000
    ): Pair<Int, String> {
        var conn: HttpURLConnection? = null
        return try {
            val payloadBytes = body?.toByteArray(Charsets.UTF_8) ?: ByteArray(0)
            conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                instanceFollowRedirects = true
                useCaches = false
                setRequestProperty("User-Agent", "atmosphere/1.0")
                if (contentType != null) setRequestProperty("Content-Type", contentType)
                for ((k, v) in headers) setRequestProperty(k, v)
                if (method == "POST" || method == "PUT") {
                    doOutput = true
                    setRequestProperty("Content-Length", payloadBytes.size.toString())
                }
            }
            if (method == "POST" || method == "PUT") {
                conn.outputStream.use {
                    if (payloadBytes.isNotEmpty()) it.write(payloadBytes)
                    it.flush()
                }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val resp = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
            code to resp.trim()
        } finally {
            try { conn?.disconnect() } catch (_: Exception) {}
        }
    }

    private fun mintTicketOrFallbackUrl(
        endpointUrl: String,
        token: String,
        label: String,
        isLocalNode: Boolean = false
    ): String {
        val hdrs = if (token.isNotBlank()) mapOf("Authorization" to "Bearer $token") else emptyMap()
        // For the local host node, hit 127.0.0.1 directly (instant, avoids Quick Tunnel DNS propagation lag)
        if (isLocalNode) {
            try {
                val (code, body) = httpRequest(
                    "http://127.0.0.1:${NodeForegroundService.PORT}/pair-ticket",
                    method = "POST",
                    headers = hdrs,
                    timeoutMs = 5_000
                )
                if (code in 200..299 && body.startsWith("{")) {
                    val tUrl = JSONObject(body).optString("ticketUrl")
                    if (tUrl.startsWith("http")) return tUrl
                }
            } catch (_: Exception) {}
        }
        val base = endpointUrl.removeSuffix("/chat").removeSuffix("/")
        try {
            val (code, body) = httpRequest("$base/pair-ticket", method = "POST", headers = hdrs, timeoutMs = 8_000)
            if (code in 200..299 && body.startsWith("{")) {
                val tUrl = JSONObject(body).optString("ticketUrl")
                if (tUrl.startsWith("http")) return tUrl
            }
        } catch (_: Exception) {}
        return buildPairUrl(endpointUrl, token, label)
    }

    /**
     * Generates a <= 6 character typable pairing code & short link (e.g. `k7m4p9` / `spoo.me/k7m4p9`)
     * backed by a self-contained `/pair#<base64>` payload so Slideout & Android clients decode
     * `{ url, token, name, lanUrl }` 100% offline after expanding the short code (zero extra fetch
     * to `*.trycloudflare.com/p/<ticket>` that could fail during DNS propagation or tunnel rotation).
     */
    fun createShortPairLink(
        endpointUrl: String,
        token: String,
        label: String = "Atmosphere",
        isLocalNode: Boolean = false,
        lanUrl: String? = null
    ): ShortPairResult {
        val isPrivateHost = Regex(
            "^https?://(127\\.0\\.0\\.1|localhost|10\\.|192\\.168\\.|172\\.(1[6-9]|2\\d|3[01])\\.|100\\.(6[4-9]|[7-9]\\d|1[01]\\d|12[0-7])\\.|\\[(::1|fc|fd|fe80))",
            RegexOption.IGNORE_CASE
        ).containsMatchIn(endpointUrl.trim())

        // Privacy guard: NEVER broadcast a raw phone/LAN IP address to public third-party services
        // (spoo.me, ntfy.sh, dpaste.org). Direct LAN pairing works offline via QR or atmpair://.
        if (isPrivateHost) {
            return ShortPairResult(
                code = "",
                shortUrl = "",
                provider = "",
                error = "Refused to broadcast local IP externally. Use QR / Copy atmpair:// on LAN, or enable the HTTPS tunnel first."
            )
        }

        // Strip lanUrl before encoding anything sent to external services so your local IP never leaves the device.
        val pairUrl = buildPairUrl(endpointUrl, token, label, lanUrl = null)
        val pairCode = buildPairCode(endpointUrl, token, label, lanUrl = null)
        val encoded = URLEncoder.encode(pairUrl, "UTF-8")
        val preferredCode = generateCleanCode6()

        // 1. Primary: spoo.me (preserves full /pair#<base64> fragment for instant offline decode!)
        for (alias in listOf(preferredCode, "")) {
            try {
                val form = if (alias.isNotEmpty()) "url=$encoded&alias=$alias" else "url=$encoded"
                val (code, body) = httpRequest(
                    "https://spoo.me/",
                    method = "POST",
                    headers = mapOf("Accept" to "application/json"),
                    body = form,
                    contentType = "application/x-www-form-urlencoded"
                )
                if (code in 200..299 && body.startsWith("{")) {
                    val shortUrl = JSONObject(body).optString("short_url").trim()
                    val slug = shortUrl.substringAfterLast('/').trim()
                    if (shortUrl.contains("spoo.me/") && slug.length in 1..6) {
                        // Mirror self-contained atmpair:// payload (tunnel URL only, no LAN IP) to ntfy.sh as backup
                        try {
                            httpRequest(
                                "https://ntfy.sh/atmpair-${slug.lowercase()}",
                                method = "POST",
                                headers = mapOf("X-Cache" to "yes"),
                                body = pairCode,
                                contentType = "text/plain; charset=utf-8",
                                timeoutMs = 5_000
                            )
                        } catch (_: Exception) {}
                        return ShortPairResult(
                            code = slug,
                            shortUrl = "spoo.me/$slug",
                            provider = "spoo.me"
                        )
                    }
                }
            } catch (_: Exception) {}
        }

        // 2. Universal fallback: ntfy.sh rendezvous with tunnel-only atmpair:// payload (no LAN IP)
        try {
            val (code, _) = httpRequest(
                "https://ntfy.sh/atmpair-$preferredCode",
                method = "POST",
                headers = mapOf("X-Cache" to "yes"),
                body = pairCode,
                contentType = "text/plain; charset=utf-8"
            )
            if (code in 200..299) {
                return ShortPairResult(
                    code = preferredCode,
                    shortUrl = "Type code $preferredCode",
                    provider = "ntfy.sh"
                )
            }
        } catch (_: Exception) {}

        // 3. Secondary fallback: dpaste.org with self-contained atmpair:// payload
        val encodedCode = URLEncoder.encode(pairCode, "UTF-8")
        try {
            val form = "content=$encodedCode&expires=3600&format=url"
            val (code, body) = httpRequest(
                "https://dpaste.org/api/",
                method = "POST",
                body = form,
                contentType = "application/x-www-form-urlencoded"
            )
            val shortUrl = body.lineSequence().firstOrNull()?.trim()?.trimEnd('/') ?: ""
            val slug = shortUrl.substringAfterLast('/').trim()
            if (code in 200..299 && shortUrl.contains("dpaste.org/") && slug.length in 1..6) {
                return ShortPairResult(
                    code = slug,
                    shortUrl = "dpaste.org/$slug",
                    provider = "dpaste.org"
                )
            }
        } catch (_: Exception) {}

        throw IllegalStateException("Could not reach pairing relay — check internet connection or use QR.")
    }

    private fun redeemTicketUrl(ticketUrl: String): Pair<String, String>? {
        val sep = if (ticketUrl.contains("?")) "&" else "?"
        val (code, body) = httpRequest(
            "${ticketUrl}${sep}format=json",
            method = "GET",
            headers = mapOf("Accept" to "application/json"),
            timeoutMs = 10_000
        )
        if (code in 200..299 && body.startsWith("{")) {
            val obj = JSONObject(body)
            val u = obj.optString("url").ifBlank { obj.optString("endpointUrl") }
            val t = obj.optString("token").ifBlank { obj.optString("apiKey") }
            if (u.startsWith("http")) return u to t
        }
        return null
    }

    private fun expandSpooMe(slug: String): String? {
        val enc = URLEncoder.encode(slug, "UTF-8")
        try {
            val (code, body) = httpRequest(
                "https://spoo.me/stats/$enc",
                method = "POST",
                headers = mapOf("Accept" to "application/json"),
                timeoutMs = 8_000
            )
            if (code in 200..299 && body.startsWith("{")) {
                JSONObject(body).optString("url").takeIf { it.startsWith("http") }?.let { return it }
            }
        } catch (_: Exception) {}
        // Fallback: inspect HTTP 302 Location header directly if /stats/ is rate-limited
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL("https://spoo.me/$enc").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 8_000
                readTimeout = 8_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "atmosphere/1.0")
            }
            val loc = conn.getHeaderField("Location")?.trim().orEmpty()
            if (loc.startsWith("http")) loc else null
        } catch (_: Exception) {
            null
        } finally {
            try { conn?.disconnect() } catch (_: Exception) {}
        }
    }

    private fun expandNtfy(code6: String): String? {
        val enc = URLEncoder.encode(code6.lowercase(), "UTF-8")
        val topics = listOf("atmpair-$enc", "agpair-$enc")
        fun pollOnce(): String? {
            for (topic in topics) {
                try {
                    val (code, body) = httpRequest(
                        "https://ntfy.sh/$topic/json?poll=1&since=all",
                        method = "GET",
                        headers = mapOf("Accept" to "application/x-ndjson"),
                        timeoutMs = 8_000
                    )
                    if (code !in 200..299 || body.isBlank()) continue
                    var latest: String? = null
                    for (line in body.lineSequence()) {
                        val t = line.trim()
                        if (!t.startsWith("{")) continue
                        try {
                            val obj = JSONObject(t)
                            if (obj.optString("event") == "message") {
                                val msg = obj.optString("message").trim()
                                if (msg.startsWith("http") || msg.startsWith("atmpair://") || msg.startsWith("agpair://")) latest = msg
                            }
                        } catch (_: Exception) {}
                    }
                    if (latest != null) return latest
                } catch (_: Exception) {}
            }
            return null
        }
        pollOnce()?.let { return it }
        try { Thread.sleep(1200L) } catch (_: InterruptedException) {}
        return pollOnce()
    }

    private fun expandDpaste(slug: String): String? {
        return try {
            val enc = URLEncoder.encode(slug, "UTF-8")
            val (code, body) = httpRequest("https://dpaste.org/$enc/raw", timeoutMs = 8_000)
            val expanded = body.lineSequence().firstOrNull()?.trim() ?: ""
            if (code in 200..299 && (expanded.startsWith("http") || expanded.startsWith("atmpair://") || expanded.startsWith("agpair://"))) expanded else null
        } catch (_: Exception) {
            null
        }
    }

    private fun expandIsGd(slug: String): String? {
        return try {
            val enc = URLEncoder.encode(slug, "UTF-8")
            val (code, body) = httpRequest("https://is.gd/forward.php?format=json&shorturl=$enc", timeoutMs = 6_000)
            if (code in 200..299 && body.startsWith("{")) {
                JSONObject(body).optString("url").takeIf { it.startsWith("http") }
            } else null
        } catch (_: Exception) {
            null
        }
    }

    private fun expandDaGd(slug: String): String? {
        return try {
            val enc = URLEncoder.encode(slug, "UTF-8")
            val (code, body) = httpRequest("https://da.gd/coshorten/$enc", timeoutMs = 6_000)
            val expanded = body.lineSequence().firstOrNull()?.trim() ?: ""
            if (code in 200..299 && expanded.startsWith("http")) expanded else null
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Resolves any pairing input — offline codes (`atmpair://`, `/pair#`, JSON, URL+Token),
     * direct `/p/<ticket>` URLs, short links (`spoo.me/k7m4p9`, `dpaste.org/o88C1`, `is.gd/...`),
     * or bare 4-6 char codes (`k7m4p9`). May perform network I/O; call off the main thread.
     */
    fun resolvePairingInput(raw: String): Pair<String, String>? {
        parsePairingString(raw)?.let { return it }
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null

        // Direct ticket URL: https://.../p/<ticket>
        val directTicket = Regex("https?://\\S+/p/[A-Za-z0-9_-]+").find(trimmed)?.value
        if (directTicket != null) {
            return try { redeemTicketUrl(directTicket) } catch (_: Exception) { null }
        }

        // Short link, hint text, or bare <= 6 char code
        var expandedUrl: String? = null
        val spooMatch = Regex("(?:https?://)?(?:www\\.)?spoo\\.me/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)
        val dpasteMatch = Regex("(?:https?://)?(?:www\\.)?dpaste\\.org/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)
        val isGdMatch = Regex("(?:https?://)?(?:www\\.)?is\\.gd/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)
        val daGdMatch = Regex("(?:https?://)?(?:www\\.)?da\\.gd/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)
        val hintCodeMatch = Regex("(?:pair\\s*code\\s*:|wi-fi\\s*code\\s*[·:-]\\s*(?:type\\s+)?|type(?:\\s+code)?\\s+)\\s*([A-Za-z0-9]{4,6})\\b", RegexOption.IGNORE_CASE).find(trimmed)

        when {
            spooMatch != null -> {
                val slug = spooMatch.groupValues[1]
                expandedUrl = expandSpooMe(slug)
                    ?: (if (slug != slug.lowercase()) expandSpooMe(slug.lowercase()) else null)
                    ?: expandNtfy(slug.lowercase())
            }
            dpasteMatch != null -> {
                expandedUrl = expandDpaste(dpasteMatch.groupValues[1])
            }
            isGdMatch != null -> {
                expandedUrl = expandIsGd(isGdMatch.groupValues[1])
            }
            daGdMatch != null -> {
                expandedUrl = expandDaGd(daGdMatch.groupValues[1])
            }
            Regex("^[A-Za-z0-9]{4,6}$").matches(trimmed) || hintCodeMatch != null -> {
                val code = if (Regex("^[A-Za-z0-9]{4,6}$").matches(trimmed)) trimmed else hintCodeMatch!!.groupValues[1]
                val lower = code.lowercase()
                expandedUrl = expandSpooMe(code)
                    ?: (if (lower != code) expandSpooMe(lower) else null)
                    ?: expandNtfy(lower)
                    ?: expandDpaste(code)
                    ?: expandIsGd(code)
                    ?: expandDaGd(code)
            }
        }

        val target = expandedUrl ?: return null
        parsePairingString(target)?.let { return it }
        if (target.contains("/p/")) {
            return try { redeemTicketUrl(target) } catch (_: Exception) { null }
        }
        return null
    }

    fun parsePairingString(raw: String): Pair<String, String>? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null

        // 1. atmpair://<b64> (or legacy agpair://<b64>) or https://.../pair#<b64> anywhere in pasted/shared text
        val agPairMatch = Regex("(?:atm|ag)pair://([A-Za-z0-9_\\-+/=]+)", RegexOption.IGNORE_CASE).find(trimmed)?.groupValues?.getOrNull(1)
        val urlFragMatch = Regex("/pair#([A-Za-z0-9_\\-+/=]+)").find(trimmed)?.groupValues?.getOrNull(1)
        val b64 = agPairMatch ?: urlFragMatch
        if (!b64.isNullOrBlank()) {
            try {
                val normalized = b64.replace('-', '+').replace('_', '/').let { s ->
                    val rem = s.length % 4
                    if (rem == 0) s else s + "=".repeat(4 - rem)
                }
                val decoded = String(java.util.Base64.getDecoder().decode(normalized), Charsets.UTF_8)
                val obj = JSONObject(decoded)
                val u = obj.optString("url").ifBlank { obj.optString("endpointUrl") }
                val t = obj.optString("token").ifBlank { obj.optString("apiKey") }
                if (u.startsWith("http")) return u to t
            } catch (_: Exception) {}
        }

        // 2. Raw JSON
        if (trimmed.startsWith("{")) {
            try {
                val obj = JSONObject(trimmed)
                val u = obj.optString("url").ifBlank { obj.optString("endpointUrl") }
                val t = obj.optString("token").ifBlank { obj.optString("apiKey") }
                if (u.startsWith("http")) return u to t
            } catch (_: Exception) {}
        }

        // 3. Two-line "https://.../chat\nToken: ..."
        val urlMatch = Regex("https?://\\S+").find(trimmed)?.value
        val tokMatch = Regex("Token:\\s*(\\S+)", RegexOption.IGNORE_CASE).find(trimmed)?.groupValues?.getOrNull(1)
        if (urlMatch != null && tokMatch != null) return urlMatch to tokMatch

        return null
    }

    fun generateQrPngBytes(content: String, sizePx: Int = 640, margin: Int = 4): ByteArray {
        val hints = mapOf(EncodeHintType.MARGIN to margin)
        val matrix = QRCodeWriter().encode(content, BarcodeFormat.QR_CODE, sizePx, sizePx, hints)
        val bmp = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        for (y in 0 until sizePx) {
            for (x in 0 until sizePx) {
                bmp.setPixel(x, y, if (matrix.get(x, y)) Color.BLACK else Color.WHITE)
            }
        }
        val baos = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, baos)
        bmp.recycle()
        return baos.toByteArray()
    }

    fun generateQrDataUrl(content: String, sizePx: Int = 360): String {
        val bytes = generateQrPngBytes(content, sizePx, margin = 2)
        val b64 = java.util.Base64.getEncoder().encodeToString(bytes)
        return "data:image/png;base64,$b64"
    }

    fun decodeQrBitmap(bmp: Bitmap): String? {
        val w = bmp.width
        val h = bmp.height
        if (w <= 0 || h <= 0) return null
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val source = RGBLuminanceSource(w, h, pixels)
        val hints = mapOf(DecodeHintType.TRY_HARDER to true)
        val reader = QRCodeReader()

        val candidates = listOf(
            BinaryBitmap(HybridBinarizer(source)),
            BinaryBitmap(GlobalHistogramBinarizer(source)),
            BinaryBitmap(HybridBinarizer(source.invert()))
        )
        for (bin in candidates) {
            try {
                reader.reset()
                val text = reader.decode(bin, hints).text
                if (!text.isNullOrBlank()) return text
            } catch (_: Exception) {}
        }
        return null
    }

    private fun bytesToHex(bytes: ByteArray): String = buildString(bytes.size * 2) {
        for (b in bytes) {
            val v = b.toInt() and 0xFF
            append("0123456789abcdef"[v ushr 4])
            append("0123456789abcdef"[v and 0x0F])
        }
    }

    private fun sha256Hex(input: String): String {
        val md = java.security.MessageDigest.getInstance("SHA-256")
        return bytesToHex(md.digest(input.toByteArray(Charsets.UTF_8)))
    }

    private fun hmacSha256Hex(secret: String, message: String): String {
        val mac = javax.crypto.Mac.getInstance("HmacSHA256")
        mac.init(javax.crypto.spec.SecretKeySpec(secret.toByteArray(Charsets.UTF_8), "HmacSHA256"))
        return bytesToHex(mac.doFinal(message.toByteArray(Charsets.UTF_8)))
    }

    /**
     * Deterministic, unguessable ntfy.sh beacon topic derived from the node's persistent bearer token.
     * Paired Slide-Out clients compute the same topic to auto-discover rotated Quick Tunnel URLs on HTTP 530.
     */
    fun deriveTunnelBeaconTopic(token: String): String {
        val digest = sha256Hex("atmosphere-tunnel-beacon-v1:${token.trim()}")
        return "atmsync-${digest.take(24)}"
    }

    fun buildSignedBeaconPayload(
        endpointUrl: String,
        token: String,
        lanUrl: String? = null,
        tsMs: Long = System.currentTimeMillis()
    ): String? {
        val cleanUrl = endpointUrl.trim().removeSuffix("/")
        val cleanTok = token.trim()
        if (!cleanUrl.startsWith("https://") || cleanTok.isBlank()) return null
        val finalUrl = if (cleanUrl.endsWith("/chat")) cleanUrl else "$cleanUrl/chat"
        val sig = hmacSha256Hex(cleanTok, "$finalUrl|$tsMs")
        val cleanLan = lanUrl?.trim()?.removeSuffix("/")?.takeIf {
            it.startsWith("http://") && !it.startsWith("http://127.0.0.1") && !it.startsWith("http://localhost")
        }?.let { if (it.endsWith("/chat")) it else "$it/chat" }
        return JSONObject().apply {
            put("v", 1)
            put("url", finalUrl)
            put("ts", tsMs)
            put("sig", sig)
            if (!cleanLan.isNullOrBlank()) {
                put("lanUrl", cleanLan)
                put("lanSig", hmacSha256Hex(cleanTok, "$cleanLan|$tsMs"))
            }
        }.toString()
    }

    /**
     * Publishes the current public endpoint URL signed with HMAC-SHA256(token, "$endpointUrl|$ts")
     * (plus optional HMAC-signed LAN fallback URL) to the node's private beacon topic on ntfy.sh
     * so paired clients seamlessly recover after APK updates or tunnel rotations.
     */
    fun publishTunnelBeacon(endpointUrl: String, token: String, lanUrl: String? = null): Boolean {
        val cleanTok = token.trim()
        // Privacy: never broadcast local/phone LAN IPs to external ntfy.sh topics.
        val payload = buildSignedBeaconPayload(endpointUrl, cleanTok, lanUrl = null) ?: return false
        return try {
            val topic = deriveTunnelBeaconTopic(cleanTok)
            val (code, _) = httpRequest(
                "https://ntfy.sh/$topic",
                method = "POST",
                headers = mapOf("X-Cache" to "yes"),
                body = payload,
                contentType = "text/plain; charset=utf-8",
                timeoutMs = 8_000
            )
            code in 200..299
        } catch (_: Exception) {
            false
        }
    }
}

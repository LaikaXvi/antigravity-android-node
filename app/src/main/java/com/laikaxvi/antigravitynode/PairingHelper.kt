package com.laikaxvi.antigravitynode

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Base64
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

object PairingHelper {

    data class ShortPairResult(
        val code: String,
        val shortUrl: String,
        val provider: String,
        val expiresInSec: Int = 900
    )

    fun encodePayload(endpointUrl: String, token: String, name: String = "Android Node"): String {
        val json = JSONObject().apply {
            put("url", endpointUrl)
            put("token", token)
            put("name", name)
        }.toString()
        return Base64.encodeToString(
            json.toByteArray(Charsets.UTF_8),
            Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING
        )
    }

    fun buildPairCode(endpointUrl: String, token: String, name: String = "Android Node"): String =
        "agpair://${encodePayload(endpointUrl, token, name)}"

    fun buildPairUrl(endpointUrl: String, token: String, name: String = "Android Node"): String {
        val base = endpointUrl.removeSuffix("/chat").removeSuffix("/")
        return "$base/pair#${encodePayload(endpointUrl, token, name)}"
    }

    fun buildShareText(endpointUrl: String, token: String, label: String = "Antigravity Node"): String {
        val code = buildPairCode(endpointUrl, token, label)
        val url = buildPairUrl(endpointUrl, token, label)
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
        timeoutMs: Int = 10_000
    ): Pair<Int, String> {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                instanceFollowRedirects = true
                useCaches = false
                setRequestProperty("User-Agent", "AntigravityNode/1.0")
                for ((k, v) in headers) setRequestProperty(k, v)
                if (method == "POST") {
                    doOutput = true
                    setRequestProperty("Content-Length", "0")
                }
            }
            if (method == "POST") {
                conn.outputStream.use { it.flush() }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
            code to body.trim()
        } finally {
            try { conn?.disconnect() } catch (_: Exception) {}
        }
    }

    private fun mintTicketOrFallbackUrl(endpointUrl: String, token: String, label: String): String {
        val base = endpointUrl.removeSuffix("/chat").removeSuffix("/")
        try {
            val hdrs = if (token.isNotBlank()) mapOf("Authorization" to "Bearer $token") else emptyMap()
            val (code, body) = httpRequest("$base/pair-ticket", method = "POST", headers = hdrs, timeoutMs = 8_000)
            if (code in 200..299 && body.startsWith("{")) {
                val obj = JSONObject(body)
                val tUrl = obj.optString("ticketUrl")
                if (tUrl.startsWith("http")) return tUrl
            }
        } catch (_: Exception) {}
        return buildPairUrl(endpointUrl, token, label)
    }

    /**
     * Generates a <= 6 character typable pairing code & short link (e.g. `aB3k7X` / `is.gd/aB3k7X`)
     * backed by a 15-minute pairing ticket on the active node.
     */
    fun createShortPairLink(endpointUrl: String, token: String, label: String = "Antigravity Node"): ShortPairResult {
        val targetUrl = mintTicketOrFallbackUrl(endpointUrl, token, label)
        val encoded = URLEncoder.encode(targetUrl, "UTF-8")

        // 1. Primary: is.gd (generates 6-character codes, supports /forward.php lookup)
        try {
            val (code, body) = httpRequest("https://is.gd/create.php?format=json&url=$encoded")
            if (code in 200..299 && body.startsWith("{")) {
                val shortUrl = JSONObject(body).optString("shorturl").trim()
                val slug = shortUrl.substringAfterLast('/').trim()
                if (shortUrl.startsWith("https://is.gd/") && slug.length in 1..6) {
                    return ShortPairResult(code = slug, shortUrl = shortUrl.removePrefix("https://"), provider = "is.gd")
                }
            }
        } catch (_: Exception) {}

        // 2. Fallback: da.gd (generates 4-5 character codes, supports /coshorten lookup)
        try {
            val (code, body) = httpRequest("https://da.gd/s?url=$encoded")
            val shortUrl = body.lineSequence().firstOrNull()?.trim() ?: ""
            val slug = shortUrl.substringAfterLast('/').trim()
            if (code in 200..299 && shortUrl.contains("da.gd/") && slug.length in 1..6) {
                return ShortPairResult(code = slug, shortUrl = shortUrl.removePrefix("https://").removePrefix("http://"), provider = "da.gd")
            }
        } catch (_: Exception) {}

        throw IllegalStateException("Short link requires a public tunnel URL (Cloudflare Tunnel).")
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

    private fun expandIsGd(slug: String): String? {
        return try {
            val enc = URLEncoder.encode(slug, "UTF-8")
            val (code, body) = httpRequest("https://is.gd/forward.php?format=json&shorturl=$enc")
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
            val (code, body) = httpRequest("https://da.gd/coshorten/$enc")
            val expanded = body.lineSequence().firstOrNull()?.trim() ?: ""
            if (code in 200..299 && expanded.startsWith("http")) expanded else null
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Resolves any pairing input — offline codes (`agpair://`, `/pair#`, JSON, URL+Token),
     * direct `/p/<ticket>` URLs, short links (`is.gd/aB3k7X`, `da.gd/ab12`), or bare 4-6 char codes (`aB3k7X`).
     * May perform network I/O; call off the main thread.
     */
    fun resolvePairingInput(raw: String): Pair<String, String>? {
        parsePairingString(raw)?.let { return it }
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null

        // Direct ticket URL: https://.../p/<ticket>
        val directTicket = Regex("https?://\\S+/p/[A-Za-z0-9]+").find(trimmed)?.value
        if (directTicket != null) {
            return try { redeemTicketUrl(directTicket) } catch (_: Exception) { null }
        }

        // Short link or bare <= 6 char code
        var expandedUrl: String? = null
        val isGdMatch = Regex("(?:https?://)?is\\.gd/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)
        val daGdMatch = Regex("(?:https?://)?da\\.gd/([A-Za-z0-9_-]{1,12})", RegexOption.IGNORE_CASE).find(trimmed)

        when {
            isGdMatch != null -> {
                expandedUrl = expandIsGd(isGdMatch.groupValues[1])
            }
            daGdMatch != null -> {
                expandedUrl = expandDaGd(daGdMatch.groupValues[1])
            }
            Regex("^[A-Za-z0-9]{4,6}$").matches(trimmed) -> {
                expandedUrl = expandIsGd(trimmed) ?: expandDaGd(trimmed)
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

        // 1. agpair://<b64> or https://.../pair#<b64> anywhere in pasted/shared text
        val agPairMatch = Regex("agpair://([A-Za-z0-9_\\-+/=]+)").find(trimmed)?.groupValues?.getOrNull(1)
        val urlFragMatch = Regex("/pair#([A-Za-z0-9_\\-+/=]+)").find(trimmed)?.groupValues?.getOrNull(1)
        val b64 = agPairMatch ?: urlFragMatch
        if (!b64.isNullOrBlank()) {
            try {
                val decoded = String(Base64.decode(b64, Base64.URL_SAFE or Base64.NO_WRAP), Charsets.UTF_8)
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
        val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)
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
}

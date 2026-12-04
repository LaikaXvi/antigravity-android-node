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

object PairingHelper {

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

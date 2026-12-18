package com.laikaxvi.atmosphere

import java.util.concurrent.CopyOnWriteArrayList

/**
 * Cleans AGY/PTY output so the WebView terminal never fills with unreadable TUI goop,
 * converts ANSI SGR color sequences to clean HTML spans, and routes interactive user input.
 */
object AgyConsoleHandler {

    data class Line(val html: String, val cssClass: String = "", val plain: String = "")

    private const val MAX_LINES = 2500
    private val buffer = ArrayDeque<Line>(MAX_LINES)
    private val listeners = CopyOnWriteArrayList<(Line) -> Unit>()
    private var lastCleanText = ""

    // Strip non-SGR CSI sequences (cursor move, erase, private modes), OSC title sequences, and control chars
    private val nonSgrCsi = Regex("\u001B\\[[0-9;?]*[A-LN-Za-ln-z]")
    private val oscSeq = Regex("\u001B\\][^\u0007\u001B]*(?:\u0007|\u001B\\\\)")
    private val sgrSeq = Regex("\u001B\\[([0-9;]*)m")
    private val boxBorderOnly = Regex("^[\\s\\u2500-\\u25FF\\u2800-\\u28FF•·_\\-=|/\\\\<>~`'^()\\[\\]{}+#@:;.,]+$")
    private val blockOrBoxChars = Regex("[\\u2500-\\u259F]")
    private val artSymbolChars = Regex("[\\u2500-\\u25FF\\u2800-\\u28FF/\\\\|_\\-=+*~^`'\".,:;()\\[\\]{}#@<>·•]")
    private val urlRegex = Regex("https://[A-Za-z0-9._~:/?#\\[\\]@!$&'()*+,;=%-]+")
    private val logPrefixRegex = Regex("^(\\[\\d{2}:\\d{2}:\\d{2}\\])\\s*(\\[[a-zA-Z0-9_-]+\\])?\\s*(.*)$")

    private fun isNoisyLine(plain: String): Boolean {
        if (plain.contains("logging before google.Init")) return true
        if (plain.contains("https://")) return false
        val m = logPrefixRegex.matchEntire(plain)
        val tagLow = m?.groupValues?.get(2)?.lowercase().orEmpty()
        if (tagLow == "[mind]" || tagLow == "[tool]" || tagLow == "[python]" || tagLow == "[sh]" || tagLow == "[web]") return false
        if (boxBorderOnly.matches(plain)) return true
        if (blockOrBoxChars.findAll(plain).count() >= 3) return true
        // Strip leading [HH:MM:SS] [tag] before checking ASCII-art ratio
        val body = m?.groupValues?.get(3)?.trim() ?: plain
        if (body.isEmpty()) return true
        val nonWs = body.filterNot { it.isWhitespace() }
        if (nonWs.length >= 4 && artSymbolChars.findAll(nonWs).count() * 100 / nonWs.length >= 55) return true
        return false
    }

    @Synchronized
    fun emitRaw(raw: String, defaultClass: String = "") {
        val stripped = oscSeq.replace(nonSgrCsi.replace(raw, ""), "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        val headerMatch = logPrefixRegex.matchEntire(sgrSeq.replace(stripped.lineSequence().firstOrNull().orEmpty(), "").trim())
        val inheritedPrefix = if (headerMatch != null && headerMatch.groupValues[2].equals("[mind]", ignoreCase = true)) {
            "${headerMatch.groupValues[1]} [mind] "
        } else {
            ""
        }

        for ((idx, rawPiece) in stripped.split("\n").withIndex()) {
            val piece = if (idx > 0 && inheritedPrefix.isNotEmpty() && rawPiece.isNotBlank() && !logPrefixRegex.matches(sgrSeq.replace(rawPiece, "").trim())) {
                "$inheritedPrefix  $rawPiece"
            } else {
                rawPiece
            }
            val plain = sgrSeq.replace(piece, "").trim()
            if (plain.isEmpty()) continue
            if (inheritedPrefix.isEmpty() && isNoisyLine(plain)) continue
            val dedupKey = logPrefixRegex.matchEntire(plain)?.let {
                "${it.groupValues[2]} ${it.groupValues[3]}".trim()
            } ?: plain
            if (dedupKey == lastCleanText) continue
            lastCleanText = dedupKey

            val lower = plain.lowercase()
            val cls = when {
                defaultClass.isNotEmpty() -> defaultClass
                lower.contains("error") || lower.contains("err ") || lower.contains("failed") -> "line-err"
                lower.contains("warn") -> "line-warn"
                lower.contains("live:") || lower.contains("ready!") || lower.contains("signed in") ||
                    lower.contains("running") || lower.contains("paired to") -> "line-ok"
                else -> ""
            }
            val html = formatStructuredLine(piece.trimEnd())
            push(Line(html, cls, plain))
        }
    }

    private fun formatStructuredLine(piece: String): String {
        val m = logPrefixRegex.matchEntire(piece) ?: return ansiToHtml(piece)
        val ts = m.groupValues[1]
        val tag = m.groupValues[2]
        val rest = m.groupValues[3]
        val sb = StringBuilder()
        sb.append("<span class=\"sol-ts\">").append(escapeHtml(ts)).append("</span> ")
        if (tag.isNotEmpty()) {
            val tagCls = when (tag.lowercase()) {
                "[auth]" -> "sol-blue"
                "[tunnel]", "[web]" -> "sol-cyan"
                "[node]", "[tool]" -> "sol-green"
                "[mcp]", "[python]" -> "sol-violet"
                "[bin]", "[warn]", "[sh]" -> "sol-yellow"
                "[err]", "[error]" -> "sol-red"
                else -> "sol-orange"
            }
            sb.append("<span class=\"sol-tag ").append(tagCls).append("\">")
                .append(escapeHtml(tag)).append("</span> ")
        }
        sb.append(ansiToHtml(rest))
        return sb.toString()
    }

    @Synchronized
    fun emitLink(label: String, url: String) {
        val html = "<a href=\"${escapeHtml(url)}\">${escapeHtml(label)}</a>"
        push(Line(html, "line-in", "$label ($url)"))
    }

    @Synchronized
    fun emitUserEcho(text: String) {
        val shown = when {
            text.isEmpty() -> "↵"
            (text.startsWith("4/0A") || text.startsWith("4%2F0A")) && text.length > 20 -> "(OAuth code submitted)"
            else -> text
        }
        push(Line("<span class=\"sol-prompt\">agy@node:~$</span> ${escapeHtml(shown)}", "line-in", "agy@node:~$ $shown"))
    }

    @Synchronized
    fun snapshot(): List<Line> = buffer.toList()

    fun subscribe(listener: (Line) -> Unit) {
        listeners.add(listener)
    }

    fun unsubscribe(listener: (Line) -> Unit) {
        listeners.remove(listener)
    }

    private fun push(line: Line) {
        if (buffer.size >= MAX_LINES) buffer.removeFirst()
        buffer.addLast(line)
        listeners.forEach { it(line) }
    }

    private fun escapeHtml(s: String): String = s
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\"", "&quot;")

    private fun linkify(escaped: String): String =
        urlRegex.replace(escaped) { m ->
            val u = m.value
            "<a href=\"$u\">$u</a>"
        }

    private fun ansiToHtml(input: String): String {
        val out = StringBuilder()
        var lastIdx = 0
        var openSpan = false

        for (match in sgrSeq.findAll(input)) {
            if (match.range.first > lastIdx) {
                out.append(linkify(escapeHtml(input.substring(lastIdx, match.range.first))))
            }
            if (openSpan) {
                out.append("</span>")
                openSpan = false
            }
            val codes = match.groupValues[1].split(";").mapNotNull { it.toIntOrNull() }
            val classes = mutableListOf<String>()
            for (c in codes) {
                when (c) {
                    0 -> classes.clear()
                    1 -> classes.add("ansi-bold")
                    2 -> classes.add("ansi-dim")
                    30, 90 -> classes.add("ansi-muted")
                    31, 91 -> classes.add("ansi-red")
                    32, 92 -> classes.add("ansi-green")
                    33, 93 -> classes.add("ansi-yellow")
                    34, 94 -> classes.add("ansi-blue")
                    35, 95 -> classes.add("ansi-magenta")
                    36, 96 -> classes.add("ansi-cyan")
                }
            }
            if (classes.isNotEmpty()) {
                out.append("<span class=\"").append(classes.joinToString(" ")).append("\">")
                openSpan = true
            }
            lastIdx = match.range.last + 1
        }

        if (lastIdx < input.length) {
            out.append(linkify(escapeHtml(input.substring(lastIdx))))
        }
        if (openSpan) out.append("</span>")
        return out.toString()
    }
}

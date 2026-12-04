package com.laikaxvi.antigravitynode

import java.util.concurrent.CopyOnWriteArrayList

/**
 * Cleans AGY/PTY output so the WebView terminal never fills with unreadable TUI goop,
 * converts ANSI SGR color sequences to clean HTML spans, and routes interactive user input.
 */
object AgyConsoleHandler {

    data class Line(val html: String, val cssClass: String = "")

    private const val MAX_LINES = 300
    private val buffer = ArrayDeque<Line>(MAX_LINES)
    private val listeners = CopyOnWriteArrayList<(Line) -> Unit>()
    private var lastCleanText = ""

    // Strip non-SGR CSI sequences (cursor move, erase, private modes), OSC title sequences, and control chars
    private val nonSgrCsi = Regex("\u001B\\[[0-9;?]*[A-LN-Za-ln-z]")
    private val oscSeq = Regex("\u001B\\][^\u0007\u001B]*(?:\u0007|\u001B\\\\)")
    private val sgrSeq = Regex("\u001B\\[([0-9;]*)m")
    private val boxBorderOnly = Regex("^[\\s─━│┃┌┐└┘├┤┬┴┼╭╮╰╯═║╔╗╚╝▀▄█▌▐░▒▓⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏•·]+$")
    private val urlRegex = Regex("https://[A-Za-z0-9._~:/?#\\[\\]@!$&'()*+,;=%-]+")

    @Synchronized
    fun emitRaw(raw: String, defaultClass: String = "") {
        val stripped = oscSeq.replace(nonSgrCsi.replace(raw, ""), "")
            .replace("\r\n", "\n")
            .replace("\r", "\n")

        for (piece in stripped.split("\n")) {
            val plain = sgrSeq.replace(piece, "").trim()
            if (plain.isEmpty()) continue
            // Filter out noisy glog pre-init warnings & pure TUI border/spinner redraw frames
            if (plain.contains("logging before google.Init")) continue
            if (boxBorderOnly.matches(plain)) continue
            if (plain == lastCleanText) continue
            lastCleanText = plain

            val cls = when {
                defaultClass.isNotEmpty() -> defaultClass
                plain.startsWith("Error:") || plain.contains("ERR ") || plain.contains("failed") -> "line-err"
                plain.contains("Live:") || plain.contains("ready") || plain.contains("Running") -> "line-ok"
                else -> ""
            }
            val html = ansiToHtml(piece.trimEnd())
            push(Line(html, cls))
        }
    }

    @Synchronized
    fun emitUserEcho(text: String) {
        val shown = if (text.isEmpty()) "↵ (Enter)" else text
        push(Line("&gt; ${escapeHtml(shown)}", "line-in"))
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

package com.laikaxvi.antigravitynode

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList

object NodeLog {
    private const val MAX_LINES = 200
    private val lines = ArrayDeque<String>(MAX_LINES)
    private val listeners = CopyOnWriteArrayList<() -> Unit>()
    private val fmt = SimpleDateFormat("HH:mm:ss", Locale.US)

    @Synchronized
    fun add(msg: String) {
        val entry = "[${fmt.format(Date())}] $msg"
        if (lines.size >= MAX_LINES) lines.removeFirst()
        lines.addLast(entry)
        AgyConsoleHandler.emitRaw(entry)
        listeners.forEach { it() }
    }

    @Synchronized
    fun dump(): String = lines.joinToString("\n")

    fun subscribe(listener: () -> Unit) {
        listeners.add(listener)
    }

    fun unsubscribe(listener: () -> Unit) {
        listeners.remove(listener)
    }
}

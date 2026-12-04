package com.laikaxvi.antigravitynode

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Persists conversations handled by this Android Node and tracks any live in-progress turn
 * in memory so any connected client (another Android phone, browser slide-out, etc.) can
 * immediately see the latest user prompt, live tool steps, partial text, and resume seamlessly.
 */
class NodeConversationStore(baseDir: File) {

    private data class LiveTurn(
        var conversationId: String,
        val userText: String,
        val startedAt: Long,
        var status: String = "Thinking…",
        val textBuf: StringBuilder = StringBuilder(),
        val tools: MutableList<JSONObject> = mutableListOf()
    )

    private val file = File(baseDir, "agy_conversations.json")
    private val lock = Any()
    private val maxConversations = 40
    private val maxMessagesPerConv = 60
    private var liveTurn: LiveTurn? = null

    private fun loadLocked(): MutableList<JSONObject> {
        if (!file.exists()) return mutableListOf()
        return try {
            val arr = JSONArray(file.readText(Charsets.UTF_8))
            val out = mutableListOf<JSONObject>()
            for (i in 0 until arr.length()) {
                arr.optJSONObject(i)?.let { out.add(it) }
            }
            out
        } catch (_: Exception) {
            mutableListOf()
        }
    }

    private fun saveLocked(list: List<JSONObject>) {
        try {
            val arr = JSONArray()
            for (obj in list.take(maxConversations)) arr.put(obj)
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(arr.toString(), Charsets.UTF_8)
            tmp.renameTo(file)
        } catch (e: Exception) {
            NodeLog.add("[conv] Save warning: ${e.message}")
        }
    }

    private fun findOrCreateLocked(
        list: MutableList<JSONObject>,
        cid: String,
        userText: String,
        priorMessages: JSONArray?,
        now: Long
    ): JSONObject {
        val existing = list.firstOrNull {
            it.optString("conversationId") == cid || it.optString("id") == cid
        }
        if (existing != null) return existing

        val seedMsgs = JSONArray()
        if (priorMessages != null) {
            val start = maxOf(0, priorMessages.length() - 20)
            for (i in start until priorMessages.length()) {
                val pm = priorMessages.optJSONObject(i) ?: continue
                val role = pm.optString("role")
                val content = pm.optString("content")
                if ((role == "user" || role == "assistant") && content.isNotBlank()) {
                    seedMsgs.put(JSONObject().apply {
                        put("role", role)
                        put("content", content)
                        put("createdAt", now - 1000L * (priorMessages.length() - i))
                    })
                }
            }
        }
        val firstTitle = (if (seedMsgs.length() > 0) seedMsgs.optJSONObject(0)?.optString("content") else userText)
            ?.trim()?.replace(Regex("\\s+"), " ")?.take(48)
            ?.ifBlank { "Conversation" } ?: "Conversation"
        return JSONObject().apply {
            put("id", cid)
            put("conversationId", cid)
            put("title", firstTitle)
            put("createdAt", now)
            put("updatedAt", now)
            put("messages", seedMsgs)
        }.also { list.add(0, it) }
    }

    /**
     * Marks a turn as started immediately so other clients see the user's message and
     * live working status before `agy` finishes generating. Returns the tracking key.
     */
    fun startTurn(
        requestedConversationId: String?,
        userText: String,
        priorMessages: JSONArray?
    ): String {
        val now = System.currentTimeMillis()
        val key = requestedConversationId?.takeIf { it.isNotBlank() } ?: "pending-${UUID.randomUUID().toString().take(8)}"
        synchronized(lock) {
            val list = loadLocked()
            val conv = findOrCreateLocked(list, key, userText, priorMessages, now)
            conv.put("updatedAt", now)
            list.sortByDescending { it.optLong("updatedAt", 0L) }
            saveLocked(list)
            liveTurn = LiveTurn(
                conversationId = key,
                userText = userText,
                startedAt = now
            )
        }
        return key
    }

    /**
     * Updates the in-memory live turn with streaming deltas, status, tool steps, or real conversationId.
     */
    fun updateLiveTurn(turnKey: String, ev: JSONObject) {
        synchronized(lock) {
            val lt = liveTurn ?: return
            if (lt.conversationId != turnKey && !turnKey.startsWith("pending-")) return

            val realCid = ev.optString("conversationId").ifBlank { ev.optString("conversation_id") }
            if (realCid.isNotBlank() && realCid != lt.conversationId) {
                val oldKey = lt.conversationId
                lt.conversationId = realCid
                // Migrate placeholder entry if one was created under pending-*
                if (oldKey.startsWith("pending-")) {
                    val list = loadLocked()
                    val pending = list.firstOrNull { it.optString("id") == oldKey }
                    if (pending != null) {
                        pending.put("id", realCid)
                        pending.put("conversationId", realCid)
                        saveLocked(list)
                    }
                }
            }

            ev.optString("status").takeIf { it.isNotBlank() }?.let { lt.status = it }
            val delta = ev.optString("delta")
            if (delta.isNotEmpty() && lt.textBuf.length < 32_000) {
                lt.textBuf.append(delta)
            }
            val tool = ev.optJSONObject("tool")
            if (tool != null) {
                val tName = tool.optString("name")
                val tStatus = tool.optString("status")
                if (tStatus == "done" || tStatus == "error") {
                    val idx = lt.tools.indexOfLast { it.optString("name") == tName && it.optString("status") == "running" }
                    if (idx >= 0) lt.tools[idx] = tool else lt.tools.add(tool)
                } else {
                    lt.tools.add(tool)
                }
            }
        }
    }

    /**
     * Finalizes the turn and persists both the user prompt and assistant reply to disk.
     */
    fun finishTurn(
        turnKey: String,
        finalConversationId: String?,
        userText: String,
        reply: String,
        tools: JSONArray?,
        priorMessages: JSONArray?
    ) {
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val lt = liveTurn
            val cid = finalConversationId?.takeIf { it.isNotBlank() }
                ?: lt?.conversationId?.takeIf { it.isNotBlank() }
                ?: turnKey
            val startedAt = lt?.startedAt ?: now
            liveTurn = null

            val list = loadLocked()
            // Remove temporary pending-* entry if a real conversationId arrived
            if (turnKey != cid && turnKey.startsWith("pending-")) {
                list.removeAll { it.optString("id") == turnKey }
            }
            val existing = findOrCreateLocked(list, cid, userText, priorMessages, now)
            val msgs = existing.optJSONArray("messages") ?: JSONArray().also { existing.put("messages", it) }

            if (userText.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "user")
                    put("content", userText)
                    put("createdAt", startedAt)
                })
            }
            if (reply.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", reply)
                    put("createdAt", startedAt)
                    put("completedAt", now)
                    put("durationMs", maxOf(0L, now - startedAt))
                    if (tools != null && tools.length() > 0) {
                        put("tools", tools)
                    }
                })
            }
            if (msgs.length() > maxMessagesPerConv) {
                val trimmed = JSONArray()
                for (i in (msgs.length() - maxMessagesPerConv) until msgs.length()) {
                    trimmed.put(msgs.get(i))
                }
                existing.put("messages", trimmed)
            }
            if (existing.optString("title").isBlank() || existing.optString("title") == "Conversation") {
                val t = userText.trim().replace(Regex("\\s+"), " ").take(48)
                if (t.isNotBlank()) existing.put("title", t)
            }
            existing.put("updatedAt", now)
            list.sortByDescending { it.optLong("updatedAt", 0L) }
            saveLocked(list)
        }
    }

    fun listSummaries(activeCid: String?): JSONArray {
        synchronized(lock) {
            val list = loadLocked()
            val lt = liveTurn
            val arr = JSONArray()
            for (c in list) {
                val cid = c.optString("conversationId", c.optString("id"))
                val msgs = c.optJSONArray("messages")
                val inProg = lt != null && (lt.conversationId == cid || c.optString("id") == lt.conversationId)
                val count = (msgs?.length() ?: 0) + (if (inProg) 2 else 0)
                val isLive = inProg || (!activeCid.isNullOrBlank() && cid == activeCid)
                arr.put(JSONObject().apply {
                    put("id", c.optString("id", cid))
                    put("conversationId", cid)
                    put("title", c.optString("title", "Conversation"))
                    put("updatedAt", if (inProg) System.currentTimeMillis() else c.optLong("updatedAt", 0L))
                    put("messageCount", count)
                    put("isLive", isLive)
                    put("inProgress", inProg)
                })
            }
            return arr
        }
    }

    fun getConversation(id: String): JSONObject? {
        synchronized(lock) {
            val found = loadLocked().firstOrNull {
                it.optString("id") == id || it.optString("conversationId") == id
            } ?: return null
            // Deep copy so attaching live in-progress messages never mutates saved data
            val copy = JSONObject(found.toString())
            val lt = liveTurn
            val cid = copy.optString("conversationId", copy.optString("id"))
            val inProg = lt != null && (lt.conversationId == cid || copy.optString("id") == lt.conversationId)
            copy.put("inProgress", inProg)
            if (inProg && lt != null) {
                val msgs = copy.optJSONArray("messages") ?: JSONArray().also { copy.put("messages", it) }
                if (lt.userText.isNotBlank()) {
                    msgs.put(JSONObject().apply {
                        put("role", "user")
                        put("content", lt.userText)
                        put("createdAt", lt.startedAt)
                    })
                }
                val liveTools = JSONArray()
                for (t in lt.tools) liveTools.put(t)
                msgs.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", lt.textBuf.toString().ifBlank { "…" })
                    put("status", lt.status)
                    put("startedAt", lt.startedAt)
                    put("createdAt", lt.startedAt)
                    put("tools", liveTools)
                })
            }
            return copy
        }
    }

    fun deleteConversation(id: String): Boolean {
        synchronized(lock) {
            val list = loadLocked()
            val before = list.size
            list.removeAll { it.optString("id") == id || it.optString("conversationId") == id }
            if (list.size != before) {
                saveLocked(list)
                return true
            }
            return false
        }
    }
}

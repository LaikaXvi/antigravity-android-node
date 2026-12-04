package com.laikaxvi.antigravitynode

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Persists conversations handled by this Android Node so any connected client
 * (another Android app, browser slide-out, etc.) can list and resume active threads.
 */
class NodeConversationStore(baseDir: File) {

    private val file = File(baseDir, "agy_conversations.json")
    private val lock = Any()
    private val maxConversations = 40
    private val maxMessagesPerConv = 60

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

    fun recordTurn(
        conversationId: String?,
        userText: String,
        reply: String,
        tools: JSONArray?,
        priorMessages: JSONArray?
    ) {
        val cid = conversationId?.takeIf { it.isNotBlank() } ?: return
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val list = loadLocked()
            var existing = list.firstOrNull {
                it.optString("conversationId") == cid || it.optString("id") == cid
            }
            if (existing == null) {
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
                existing = JSONObject().apply {
                    put("id", cid)
                    put("conversationId", cid)
                    put("title", firstTitle)
                    put("createdAt", now)
                    put("updatedAt", now)
                    put("messages", seedMsgs)
                }
                list.add(0, existing)
            }

            val msgs = existing.optJSONArray("messages") ?: JSONArray().also { existing.put("messages", it) }
            if (userText.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "user")
                    put("content", userText)
                    put("createdAt", now)
                })
            }
            if (reply.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", reply)
                    put("createdAt", now)
                    put("completedAt", now)
                    if (tools != null && tools.length() > 0) {
                        put("tools", tools)
                    }
                })
            }
            // Trim to maxMessagesPerConv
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
            val arr = JSONArray()
            for (c in list) {
                val cid = c.optString("conversationId", c.optString("id"))
                val msgs = c.optJSONArray("messages")
                val count = msgs?.length() ?: 0
                arr.put(JSONObject().apply {
                    put("id", c.optString("id", cid))
                    put("conversationId", cid)
                    put("title", c.optString("title", "Conversation"))
                    put("updatedAt", c.optLong("updatedAt", 0L))
                    put("messageCount", count)
                    put("isLive", !activeCid.isNullOrBlank() && cid == activeCid)
                })
            }
            return arr
        }
    }

    fun getConversation(id: String): JSONObject? {
        synchronized(lock) {
            return loadLocked().firstOrNull {
                it.optString("id") == id || it.optString("conversationId") == id
            }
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

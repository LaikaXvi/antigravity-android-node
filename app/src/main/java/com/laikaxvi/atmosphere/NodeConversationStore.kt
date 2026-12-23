package com.laikaxvi.atmosphere

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import kotlin.math.abs

/**
 * Persists conversations and user profiles handled by this Android Node and tracks any live
 * in-progress turn in memory so multiple connected clients can participate in real-time group
 * chats with per-user usernames, distinct colors, and shared Atmosphere AI turns.
 */
class NodeConversationStore(baseDir: File) {

    data class SenderInfo(
        val id: String,
        val name: String,
        val color: String,
        val tag: String,
        val avatar: String = ""
    )

    private data class TypingEntry(
        val conversationId: String,
        val userId: String,
        val name: String,
        val color: String,
        val avatar: String,
        val expiresAt: Long
    )

    private data class LiveTurn(
        var conversationId: String,
        val userText: String,
        val startedAt: Long,
        val sender: SenderInfo?,
        var status: String = "Thinking…",
        val textBuf: StringBuilder = StringBuilder(),
        val tools: MutableList<JSONObject> = mutableListOf(),
        val phases: MutableList<JSONObject> = mutableListOf(),
        var steps: JSONArray? = null
    )

    private val file = File(baseDir, "agy_conversations.json")
    private val usersFile = File(baseDir, "agy_users.json")
    private val nodeIdFile = File(baseDir, "agy_node_id.txt")
    private val lock = Any()
    private val maxConversations = 40
    private val maxMessagesPerConv = 80
    private var liveTurn: LiveTurn? = null
    private val typingEntries = java.util.concurrent.ConcurrentHashMap<String, TypingEntry>()

    val nodeId: String = loadOrCreateNodeId()
    val nodeTag: String = tagForId(nodeId)

    private fun loadOrCreateNodeId(): String {
        try {
            if (nodeIdFile.exists()) {
                val existing = nodeIdFile.readText(Charsets.UTF_8).trim()
                if (existing.isNotBlank()) return existing
            }
            val created = "node_" + UUID.randomUUID().toString().replace("-", "").take(10)
            nodeIdFile.writeText(created, Charsets.UTF_8)
            return created
        } catch (_: Exception) {
            return "node_" + UUID.randomUUID().toString().replace("-", "").take(10)
        }
    }

    private val palette = listOf(
        "#8ab4f8", "#f472b6", "#34d399", "#fbbf24", "#c084fc",
        "#38bdf8", "#fb7185", "#4ade80", "#fb923c", "#a78bfa"
    )

    fun colorForUser(seed: String): String {
        val idx = abs(seed.hashCode()) % palette.size
        return palette[idx]
    }

    fun tagForId(seed: String): String {
        val h = abs(seed.hashCode()) % 10000
        return h.toString().padStart(4, '0')
    }

    fun formatTaggedName(rawName: String, tag: String): String {
        val clean = rawName.trim().replace(Regex("#\\d{4}$"), "").trim().take(27)
        val base = clean.ifBlank { "Client" }
        return "$base#$tag"
    }

    private fun cleanAvatar(raw: String?): String {
        val v = raw?.trim().orEmpty()
        if (v.isEmpty() || v.length > 140_000) return ""
        return if (v.startsWith("data:image/", ignoreCase = true) ||
            v.startsWith("https://", ignoreCase = true) ||
            v.startsWith("http://", ignoreCase = true)
        ) v else ""
    }

    fun parseSender(obj: JSONObject?): SenderInfo? {
        if (obj == null) return null
        val rawName = obj.optString("name").trim().take(36)
        val id = obj.optString("id").trim().take(48).ifBlank {
            if (rawName.isNotBlank()) "cli_${abs(rawName.lowercase().hashCode()).toString(36)}" else ""
        }
        if (id.isBlank() && rawName.isBlank()) return null
        val finalId = id.ifBlank { "cli_" + UUID.randomUUID().toString().replace("-", "").take(8) }
        val rawTag = obj.optString("tag").trim()
        val tag = if (Regex("^\\d{4}$").matches(rawTag)) rawTag else tagForId(finalId)
        val finalName = formatTaggedName(rawName, tag)
        val rawColor = obj.optString("color").trim()
        val color = if (Regex("^#[0-9a-fA-F]{6}$").matches(rawColor)) rawColor else colorForUser(finalId)
        val avatar = cleanAvatar(obj.optString("avatar").ifBlank { obj.optString("senderAvatar") })
        return SenderInfo(id = finalId, name = finalName, color = color, tag = tag, avatar = avatar)
    }

    fun setTyping(conversationId: String, sender: SenderInfo, isTyping: Boolean, ttlMs: Long = 5_000L) {
        val cid = conversationId.trim()
        if (cid.isBlank() || sender.id.isBlank()) return
        val key = "$cid::${sender.id}"
        if (!isTyping) {
            typingEntries.remove(key)
            return
        }
        val storedAvatar = sender.avatar.ifBlank { lookupUserAvatar(sender.id) }
        typingEntries[key] = TypingEntry(
            conversationId = cid,
            userId = sender.id,
            name = sender.name,
            color = sender.color,
            avatar = storedAvatar,
            expiresAt = System.currentTimeMillis() + ttlMs.coerceIn(1_500L, 15_000L)
        )
    }

    fun clearTyping(conversationId: String?, userId: String?) {
        val uid = userId?.trim().orEmpty()
        if (uid.isBlank()) return
        val cid = conversationId?.trim().orEmpty()
        if (cid.isNotBlank()) {
            typingEntries.remove("$cid::$uid")
        } else {
            typingEntries.entries.removeIf { it.value.userId == uid }
        }
    }

    fun getTyping(conversationId: String, excludeUserId: String = ""): JSONArray {
        val now = System.currentTimeMillis()
        typingEntries.entries.removeIf { it.value.expiresAt <= now }
        val cid = conversationId.trim()
        val arr = JSONArray()
        if (cid.isBlank()) return arr
        for (entry in typingEntries.values) {
            if (entry.conversationId == cid && entry.userId != excludeUserId && entry.expiresAt > now) {
                arr.put(JSONObject().apply {
                    put("id", entry.userId)
                    put("name", entry.name)
                    put("color", entry.color)
                    if (entry.avatar.isNotBlank()) put("avatar", entry.avatar)
                })
            }
        }
        return arr
    }

    fun lookupUserAvatar(userId: String): String {
        if (userId.isBlank()) return ""
        synchronized(lock) {
            return loadUsersLocked().firstOrNull { it.optString("id") == userId }?.optString("avatar").orEmpty()
        }
    }

    fun enrichSender(sender: SenderInfo?): SenderInfo? {
        if (sender == null) return null
        if (sender.avatar.isNotBlank()) return sender
        val savedAvatar = lookupUserAvatar(sender.id)
        return if (savedAvatar.isNotBlank()) sender.copy(avatar = savedAvatar) else sender
    }

    private fun loadUsersLocked(): MutableList<JSONObject> {
        if (!usersFile.exists()) return mutableListOf()
        return try {
            val arr = JSONArray(usersFile.readText(Charsets.UTF_8))
            val out = mutableListOf<JSONObject>()
            for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { out.add(it) }
            out
        } catch (_: Exception) {
            mutableListOf()
        }
    }

    private fun saveUsersLocked(list: List<JSONObject>) {
        try {
            val arr = JSONArray()
            for (u in list.take(50)) arr.put(u)
            val tmp = File(usersFile.parentFile, "${usersFile.name}.tmp")
            tmp.writeText(arr.toString(), Charsets.UTF_8)
            java.nio.file.Files.move(
                tmp.toPath(),
                usersFile.toPath(),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING
            )
        } catch (e: Exception) {
            NodeLog.add("[users] Save warning: ${e.message}")
        }
    }

    fun upsertUser(sender: SenderInfo, overwriteAvatar: Boolean = false): JSONObject {
        val now = System.currentTimeMillis()
        val senderBase = sender.name.substringBefore("#").trim()
        synchronized(lock) {
            val list = loadUsersLocked()
            // Scrub any stale cross-account poisoned username duplicates on different user IDs
            if (senderBase.isNotBlank() && !senderBase.equals("Client", ignoreCase = true)) {
                for (other in list) {
                    val otherId = other.optString("id")
                    if (otherId.isNotBlank() && otherId != sender.id) {
                        val otherBase = other.optString("name").substringBefore("#").trim()
                        if (otherBase.equals(senderBase, ignoreCase = true)) {
                            val otherTag = other.optString("tag").takeIf { Regex("^\\d{4}$").matches(it) }
                                ?: (kotlin.math.abs(otherId.hashCode()) % 10000).toString().padStart(4, '0')
                            other.put("name", "Client#$otherTag")
                        }
                    }
                }
            }
            val existing = list.firstOrNull { it.optString("id") == sender.id }
            val obj = if (existing != null) {
                existing.put("name", sender.name)
                existing.put("tag", sender.tag)
                existing.put("color", sender.color)
                if (overwriteAvatar || sender.avatar.isNotBlank()) {
                    existing.put("avatar", sender.avatar)
                }
                existing.put("lastSeen", now)
                existing
            } else {
                JSONObject().apply {
                    put("id", sender.id)
                    put("name", sender.name)
                    put("tag", sender.tag)
                    put("color", sender.color)
                    put("avatar", sender.avatar)
                    put("joinedAt", now)
                    put("lastSeen", now)
                }.also { list.add(0, it) }
            }
            list.sortByDescending { it.optLong("lastSeen", 0L) }
            saveUsersLocked(list)
            return JSONObject(obj.toString())
        }
    }

    fun listUsers(): JSONArray {
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val arr = JSONArray()
            for (u in loadUsersLocked()) {
                val copy = JSONObject(u.toString())
                copy.put("online", now - copy.optLong("lastSeen", 0L) < 90_000L)
                arr.put(copy)
            }
            return arr
        }
    }

    fun deleteUser(id: String): Boolean {
        synchronized(lock) {
            val list = loadUsersLocked()
            val before = list.size
            list.removeAll { it.optString("id") == id }
            if (list.size != before) {
                saveUsersLocked(list)
                return true
            }
            return false
        }
    }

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

    private fun addParticipantLocked(conv: JSONObject, sender: SenderInfo?) {
        if (sender == null) return
        val parts = conv.optJSONArray("participants") ?: JSONArray().also { conv.put("participants", it) }
        for (i in 0 until parts.length()) {
            val p = parts.optJSONObject(i) ?: continue
            if (p.optString("id") == sender.id) {
                p.put("name", sender.name)
                p.put("color", sender.color)
                if (sender.avatar.isNotBlank()) p.put("avatar", sender.avatar)
                return
            }
        }
        parts.put(JSONObject().apply {
            put("id", sender.id)
            put("name", sender.name)
            put("color", sender.color)
            if (sender.avatar.isNotBlank()) put("avatar", sender.avatar)
        })
        if (parts.length() > 1) conv.put("isGroup", true)
    }

    private fun findOrCreateLocked(
        list: MutableList<JSONObject>,
        cid: String,
        userText: String,
        priorMessages: JSONArray?,
        now: Long,
        isGroup: Boolean = true
    ): JSONObject {
        val existing = list.firstOrNull {
            it.optString("conversationId") == cid || it.optString("id") == cid
        }
        if (existing != null) {
            if (isGroup) existing.put("isGroup", true)
            return existing
        }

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
                        pm.optString("senderId").takeIf { it.isNotBlank() }?.let { put("senderId", it) }
                        pm.optString("senderName").takeIf { it.isNotBlank() }?.let { put("senderName", it) }
                        pm.optString("senderColor").takeIf { it.isNotBlank() }?.let { put("senderColor", it) }
                        pm.optString("senderAvatar").takeIf { it.isNotBlank() }?.let { put("senderAvatar", it) }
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
            put("isGroup", isGroup)
            put("createdAt", now)
            put("updatedAt", now)
            put("messages", seedMsgs)
        }.also { list.add(0, it) }
    }

    private fun attachSenderFields(msg: JSONObject, sender: SenderInfo?) {
        if (sender == null) return
        msg.put("senderId", sender.id)
        msg.put("senderName", sender.name)
        msg.put("senderColor", sender.color)
        if (sender.avatar.isNotBlank()) msg.put("senderAvatar", sender.avatar)
    }

    /**
     * Records a human-to-human group chat message without invoking Atmosphere AI.
     */
    fun appendUserOnlyMessage(
        requestedConversationId: String?,
        userText: String,
        sender: SenderInfo?,
        priorMessages: JSONArray?
    ): String {
        val now = System.currentTimeMillis()
        val cid = requestedConversationId?.takeIf { it.isNotBlank() } ?: "grp-${UUID.randomUUID().toString().take(8)}"
        val enriched = enrichSender(sender)
        if (enriched != null) {
            upsertUser(enriched)
            clearTyping(cid, enriched.id)
        }
        synchronized(lock) {
            val list = loadLocked()
            val existing = findOrCreateLocked(list, cid, userText, priorMessages, now, isGroup = true)
            addParticipantLocked(existing, enriched)
            val msgs = existing.optJSONArray("messages") ?: JSONArray().also { existing.put("messages", it) }
            if (userText.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "user")
                    put("content", userText)
                    put("createdAt", now)
                    attachSenderFields(this, enriched)
                })
            }
            if (msgs.length() > maxMessagesPerConv) {
                val trimmed = JSONArray()
                for (i in (msgs.length() - maxMessagesPerConv) until msgs.length()) trimmed.put(msgs.get(i))
                existing.put("messages", trimmed)
            }
            existing.put("updatedAt", now)
            list.sortByDescending { it.optLong("updatedAt", 0L) }
            saveLocked(list)
        }
        return cid
    }

    /**
     * Returns the most recently updated user conversation ID (ignoring internal autonomous pulse logs).
     */
    fun mostRecentConversationId(): String? {
        synchronized(lock) {
            val list = loadLocked()
            return list.firstOrNull { c ->
                val id = c.optString("conversationId", c.optString("id")).trim()
                id.isNotBlank() && id != "mind_autonomous"
            }?.let { c -> c.optString("conversationId", c.optString("id")).trim() }
        }
    }

    /**
     * Appends an autonomous agent-initiated ("first interaction") assistant message directly into an
     * active/recent conversation so Android UI and Slideout clients sync and display it live.
     */
    fun appendAutonomousAssistantMessage(
        requestedConversationId: String?,
        content: String,
        phase: String = "REACHING_OUT"
    ): String {
        val clean = content.trim()
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val list = loadLocked()
            val cid = requestedConversationId
                ?.takeIf { it.isNotBlank() && it != "mind_autonomous" }
                ?: list.firstOrNull { c ->
                    val id = c.optString("conversationId", c.optString("id")).trim()
                    id.isNotBlank() && id != "mind_autonomous"
                }?.let { c -> c.optString("conversationId", c.optString("id")).trim() }
                ?: "mind-${UUID.randomUUID().toString().take(8)}"

            val existing = findOrCreateLocked(list, cid, clean.take(48), priorMessages = null, now = now, isGroup = true)
            val msgs = existing.optJSONArray("messages") ?: JSONArray().also { existing.put("messages", it) }
            if (clean.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", clean)
                    put("createdAt", now)
                    put("completedAt", now)
                    put("durationMs", 0L)
                    put("autonomous", true)
                    put("autonomousPhase", phase)
                })
            }
            if (msgs.length() > maxMessagesPerConv) {
                val trimmed = JSONArray()
                for (i in (msgs.length() - maxMessagesPerConv) until msgs.length()) {
                    trimmed.put(msgs.get(i))
                }
                existing.put("messages", trimmed)
            }
            existing.put("updatedAt", now)
            list.sortByDescending { it.optLong("updatedAt", 0L) }
            saveLocked(list)
            return cid
        }
    }

    fun startTurn(
        requestedConversationId: String?,
        userText: String,
        priorMessages: JSONArray?,
        sender: SenderInfo? = null,
        isGroup: Boolean = true
    ): String {
        val now = System.currentTimeMillis()
        val key = requestedConversationId?.takeIf { it.isNotBlank() } ?: "pending-${UUID.randomUUID().toString().take(8)}"
        val enriched = enrichSender(sender)
        if (enriched != null) {
            upsertUser(enriched)
            clearTyping(key, enriched.id)
        }
        synchronized(lock) {
            val list = loadLocked()
            val conv = findOrCreateLocked(list, key, userText, priorMessages, now, isGroup = isGroup)
            addParticipantLocked(conv, enriched)
            conv.put("updatedAt", now)
            list.sortByDescending { it.optLong("updatedAt", 0L) }
            saveLocked(list)
            liveTurn = LiveTurn(
                conversationId = key,
                userText = userText,
                startedAt = now,
                sender = enriched
            )
        }
        return key
    }

    fun updateLiveTurn(turnKey: String, ev: JSONObject) {
        synchronized(lock) {
            val lt = liveTurn ?: return
            if (lt.conversationId != turnKey && !turnKey.startsWith("pending-")) return

            val realCid = ev.optString("conversationId").ifBlank { ev.optString("conversation_id") }
            if (realCid.isNotBlank() && realCid != lt.conversationId) {
                val oldKey = lt.conversationId
                lt.conversationId = realCid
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
            val phase = ev.optJSONObject("phase")
            if (phase != null) {
                val pid = phase.optString("id")
                val pCopy = JSONObject(phase.toString())
                val idx = if (pid.isNotBlank()) lt.phases.indexOfFirst { it.optString("id") == pid } else -1
                if (idx >= 0) {
                    val prevStart = lt.phases[idx].optLong("startedAt", 0L)
                    if (prevStart > 0L && !pCopy.has("startedAt")) pCopy.put("startedAt", prevStart)
                    lt.phases[idx] = pCopy
                } else {
                    if (!pCopy.has("startedAt")) pCopy.put("startedAt", System.currentTimeMillis())
                    lt.phases.add(pCopy)
                }
            }
            val delta = ev.optString("delta")
            if (delta.isNotEmpty() && lt.textBuf.length < 32_000) {
                lt.textBuf.append(delta)
            }
            val stepsArr = ev.optJSONArray("steps")
            if (stepsArr != null) {
                lt.steps = JSONArray(stepsArr.toString())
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

    fun finishTurn(
        turnKey: String,
        finalConversationId: String?,
        userText: String,
        reply: String,
        tools: JSONArray?,
        priorMessages: JSONArray?,
        sender: SenderInfo? = null,
        isGroup: Boolean = true,
        phases: JSONArray? = null,
        steps: JSONArray? = null,
        userCancelled: Boolean = false
    ) {
        val now = System.currentTimeMillis()
        synchronized(lock) {
            val lt = liveTurn
            val cid = finalConversationId?.takeIf { it.isNotBlank() }
                ?: lt?.conversationId?.takeIf { it.isNotBlank() }
                ?: turnKey
            val startedAt = lt?.startedAt ?: now
            val resolvedSender = enrichSender(sender ?: lt?.sender)
            liveTurn = null

            val list = loadLocked()
            if (turnKey != cid && turnKey.startsWith("pending-")) {
                list.removeAll { it.optString("id") == turnKey }
            }
            val existing = findOrCreateLocked(list, cid, userText, priorMessages, now, isGroup = isGroup)
            addParticipantLocked(existing, resolvedSender)
            val msgs = existing.optJSONArray("messages") ?: JSONArray().also { existing.put("messages", it) }

            if (userText.isNotBlank()) {
                msgs.put(JSONObject().apply {
                    put("role", "user")
                    put("content", userText)
                    put("createdAt", startedAt)
                    attachSenderFields(this, resolvedSender)
                })
            }
            if (reply.isNotBlank() || userCancelled) {
                msgs.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", reply.ifBlank { "(Paused by user)" })
                    put("createdAt", startedAt)
                    put("completedAt", now)
                    put("durationMs", maxOf(0L, now - startedAt))
                    if (userCancelled) {
                        put("userCancelled", true)
                    }
                    if (tools != null && tools.length() > 0) {
                        put("tools", tools)
                    }
                    if (phases != null && phases.length() > 0) {
                        put("phases", phases)
                    }
                    val finalSteps = steps ?: lt?.steps
                    if (finalSteps != null && finalSteps.length() > 0) {
                        put("steps", finalSteps)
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
            if (!existing.optBoolean("customTitle", false) &&
                (existing.optString("title").isBlank() || existing.optString("title") == "Conversation")
            ) {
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
                val parts = c.optJSONArray("participants")
                val partCount = parts?.length() ?: 0
                arr.put(JSONObject().apply {
                    put("id", c.optString("id", cid))
                    put("conversationId", cid)
                    put("title", c.optString("title", "Conversation"))
                    put("customTitle", c.optBoolean("customTitle", false))
                    put("folder", c.optString("folder", ""))
                    put("updatedAt", if (inProg) System.currentTimeMillis() else c.optLong("updatedAt", 0L))
                    put("messageCount", count)
                    put("isLive", isLive)
                    put("inProgress", inProg)
                    put("isGroup", c.optBoolean("isGroup", false) || partCount > 1)
                    put("participantCount", partCount)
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
            val copy = JSONObject(found.toString())
            val lt = liveTurn
            val cid = copy.optString("conversationId", copy.optString("id"))
            val inProg = lt != null && (lt.conversationId == cid || copy.optString("id") == lt.conversationId)
            copy.put("inProgress", inProg)
            copy.put("typing", getTyping(cid))
            val usersById = loadUsersLocked().associateBy { it.optString("id") }
            val msgsArr = copy.optJSONArray("messages") ?: JSONArray().also { copy.put("messages", it) }
            if (inProg && lt != null) {
                if (lt.userText.isNotBlank()) {
                    msgsArr.put(JSONObject().apply {
                        put("role", "user")
                        put("content", lt.userText)
                        put("createdAt", lt.startedAt)
                        attachSenderFields(this, lt.sender)
                    })
                }
                val liveTools = JSONArray()
                for (t in lt.tools) liveTools.put(t)
                val livePhases = JSONArray()
                for (p in lt.phases) livePhases.put(p)
                msgsArr.put(JSONObject().apply {
                    put("role", "assistant")
                    put("content", lt.textBuf.toString().ifBlank { "…" })
                    put("status", lt.status)
                    put("startedAt", lt.startedAt)
                    put("createdAt", lt.startedAt)
                    put("tools", liveTools)
                    if (livePhases.length() > 0) put("phases", livePhases)
                })
            }
            // Refresh latest profile color and avatar onto messages from the node user roster
            for (i in 0 until msgsArr.length()) {
                val m = msgsArr.optJSONObject(i) ?: continue
                val sid = m.optString("senderId").trim()
                if (sid.isNotBlank()) {
                    val u = usersById[sid]
                    if (u != null) {
                        val uColor = u.optString("color").trim()
                        if (uColor.isNotBlank()) m.put("senderColor", uColor)
                        val uAvatar = u.optString("avatar").trim()
                        if (uAvatar.isNotBlank()) m.put("senderAvatar", uAvatar)
                        if (m.optString("senderName").isBlank()) {
                            val uName = u.optString("name").trim()
                            if (uName.isNotBlank()) m.put("senderName", uName)
                        }
                    }
                }
            }
            return copy
        }
    }

    fun createConversation(title: String, folder: String = ""): JSONObject {
        val now = System.currentTimeMillis()
        val cid = "conv-${UUID.randomUUID().toString().take(8)}"
        val cleanTitle = title.trim().replace(Regex("\\s+"), " ").take(80)
        val cleanFolder = folder.trim().replace(Regex("\\s+"), " ").take(40)
        val obj = JSONObject().apply {
            put("id", cid)
            put("conversationId", cid)
            put("title", cleanTitle.ifBlank { "Conversation" })
            put("customTitle", cleanTitle.isNotBlank())
            put("folder", cleanFolder)
            put("isGroup", false)
            put("createdAt", now)
            put("updatedAt", now)
            put("messages", JSONArray())
        }
        synchronized(lock) {
            val list = loadLocked()
            list.add(0, obj)
            saveLocked(list)
        }
        return JSONObject(obj.toString())
    }

    fun renameConversation(id: String, newTitle: String): Boolean {
        val clean = newTitle.trim().replace(Regex("\\s+"), " ").take(80)
        if (clean.isBlank()) return false
        synchronized(lock) {
            val list = loadLocked()
            val found = list.firstOrNull { it.optString("id") == id || it.optString("conversationId") == id }
                ?: return false
            found.put("title", clean)
            found.put("customTitle", true)
            saveLocked(list)
            return true
        }
    }

    fun setConversationFolder(id: String, folder: String): Boolean {
        val clean = folder.trim().replace(Regex("\\s+"), " ").take(40)
        synchronized(lock) {
            val list = loadLocked()
            val found = list.firstOrNull { it.optString("id") == id || it.optString("conversationId") == id }
                ?: return false
            found.put("folder", clean)
            saveLocked(list)
            return true
        }
    }

    fun renameFolder(oldName: String, newName: String): Int {
        val cleanNew = newName.trim().replace(Regex("\\s+"), " ").take(40)
        if (oldName.isBlank() || cleanNew.isBlank()) return 0
        synchronized(lock) {
            val list = loadLocked()
            var count = 0
            for (c in list) {
                if (c.optString("folder") == oldName) {
                    c.put("folder", cleanNew)
                    count++
                }
            }
            if (count > 0) saveLocked(list)
            return count
        }
    }

    fun deleteFolder(folderName: String): Int {
        if (folderName.isBlank()) return 0
        synchronized(lock) {
            val list = loadLocked()
            var count = 0
            for (c in list) {
                if (c.optString("folder") == folderName) {
                    c.put("folder", "")
                    count++
                }
            }
            if (count > 0) saveLocked(list)
            return count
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
